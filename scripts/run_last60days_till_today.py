"""Last-60-Days Continuous OOS Backtest & Market-Neutral PnL right up to Today (2026-10-14 to 2026-12-12).

Downloads & C++20-shards any missing days up to 2026-12-12 for unseen SUIUSDT, then evaluates:
  - EWMA, HAR, LightGBM (20), EventTransformer, TickSSM v2.0.0 (all refit daily on day d-1)
  - TickSSM 3 (0-shot, ZERO day d-1 refit!) and TickSSM 3 (Probe)
Metrics across all 60 consecutive days ending 2026-12-12:
  1. Vol-60s RankIC, Pearson IC, QLIKE Loss, 95% VaR Error, Execution Savings vs. TWAP
  2. Market-Neutral Avellaneda-Stoikov Dynamic-Spread MM (AS-MM) 60-Day Cumulative Return & Sharpe
  3. Market-Neutral Long/Short Non-Overlapping 60s Strategy-Coupling PnL (Momentum & OFI books)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
sys.path.insert(0, str(ROOT / "src"))

from tickssm.data import BinaryShard  # noqa: E402
from tickssm.decision import couple_position  # noqa: E402
from tickssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model  # noqa: E402
from tickssm.ts_baselines import build_causal_1s_bars, build_har_features  # noqa: E402

PY = Path("/mnt/bigdisk/netgen/.venv/bin/python")
SHARDER = ROOT / "cpp" / "build" / "build_shards"
SHARD_DIR = ROOT / "data" / "shards_60d_continuous"
RAW_DIR = ROOT / "data" / "raw_60d_tmp"

SYMBOL = "SUIUSDT"
TICK_SIZE = "0.0001"
START_WARMUP = date(2026, 10, 13)  # 60 test days: 2026-10-14 .. 2026-12-12 (till today!)
N_TEST_DAYS = 60
MAX_EVENTS = 250_000
SUBSAMPLE = 5


def ensure_day_shard(dt_str: str) -> Path:
    out_dir = SHARD_DIR / f"{SYMBOL}_{dt_str}"
    if (out_dir / "meta.json").exists() and (out_dir / "targets.bin").exists():
        return out_dir
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(PY), str(ROOT / "scripts/download_binance.py"), "--symbols", SYMBOL, "--dates", dt_str, "--market", "um", "--out-dir", str(RAW_DIR)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    csv_path = RAW_DIR / f"{SYMBOL}-aggTrades-{dt_str}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing downloaded CSV: {csv_path}")
    subprocess.run(
        [str(SHARDER), "--input", str(csv_path), "--out-dir", str(out_dir), "--tick-size", TICK_SIZE],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    csv_path.unlink(missing_ok=True)
    return out_dir


def qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    v_t = np.maximum(y_true, 0.5) ** 2
    v_p = np.maximum(y_pred, 0.5) ** 2
    ratio = v_t / v_p
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def nonoverlap_60s(ts_us: np.ndarray) -> np.ndarray:
    b60 = (ts_us - ts_us[0]) // 60_000_000
    idx, seen = [], set()
    for i, b in enumerate(b60):
        bi = int(b)
        if bi not in seen:
            seen.add(bi)
            idx.append(i)
    return np.array(idx, dtype=np.int64)


def extract_day(sd: Path, models: dict[str, torch.nn.Module], device: torch.device) -> dict:
    sh = BinaryShard(sd)
    n = min(len(sh), MAX_EVENTS)
    valid = np.asarray(sh.targets["valid_mask"][:n])
    idx = np.arange(0, n, SUBSAMPLE)
    idx = idx[valid[idx] == 1]

    y_rv = np.asarray(sh.targets["fut_rv_60s_bps"][idx], dtype=np.float64)
    y_ret30 = np.asarray(sh.targets["fut_ret_30s_bps"][idx], dtype=np.float64)
    ts = np.asarray(sh.events["timestamp_us"][idx], dtype=np.int64)
    px = np.asarray(sh.events["price"][idx], dtype=np.float64)
    side = np.asarray(sh.events["side"][idx], dtype=np.float64)
    X_base = sh.features_matrix(0, n)[idx].astype(np.float64)
    vol300 = np.maximum(X_base[:, 11], 0.0)
    rate300 = np.maximum(X_base[:, 7], 0.0)

    bars, ev_bar = build_causal_1s_bars(sh)
    har_f = build_har_features(bars)[ev_bar[idx]]

    embs = {}
    for mname, m in models.items():
        embs[mname] = extract_frozen_embeddings_stateful(m, sh, device, chunk_len=2048, max_events=n)[idx].astype(np.float64)

    # TickSSM 3 zero-shot 60s forecasts (index 3 = 60s)
    with torch.no_grad():
        fc = models["tickssm_3"].forecast(
            torch.from_numpy(embs["tickssm_3"].astype(np.float32)).to(device),
            vol_bps=torch.from_numpy(vol300.astype(np.float32)).to(device),
            rate_per_sec=torch.from_numpy(rate300.astype(np.float32)).to(device),
        )
        t3_rv60 = np.maximum(fc["rv_bps"][:, 3].detach().float().cpu().numpy().astype(np.float64), 0.5)
        t3_ret60 = fc["ret_bps"][:, 3].detach().float().cpu().numpy().astype(np.float64)
        t3_jmp60 = fc["jump_prob"][:, 3].detach().float().cpu().numpy().astype(np.float64)

    return {
        "y_rv": y_rv,
        "y_ret30": y_ret30,
        "ts": ts,
        "px": px,
        "side": side,
        "X_base": X_base,
        "vol300": vol300,
        "har_f": har_f,
        "embs": embs,
        "t3_rv60": t3_rv60,
        "t3_ret60": t3_ret60,
        "t3_jmp60": t3_jmp60,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        torch.cuda.set_per_process_memory_fraction(min(0.45, 16.0 / total_gb), device=0)

    all_dates = [(START_WARMUP + timedelta(days=i)).isoformat() for i in range(N_TEST_DAYS + 1)]
    print(f"Ensuring shards for {SYMBOL}: {all_dates[0]} .. {all_dates[-1]} (60 test days till yesterday)", flush=True)
    for dt_str in all_dates:
        ensure_day_shard(dt_str)
    print(f"All 61 shards ready in {time.perf_counter() - t0:.1f}s", flush=True)

    models = {}
    for name, rel in [
        ("transformer", "checkpoints_tfm_15k/flowssm_best.pt"),
        ("tickssm_v2", "checkpoints_tickssm_v22/flowssm_best.pt"),
        ("tickssm_3", "checkpoints_tickssm_v3_rescued/flowssm_best.pt"),
    ]:
        ck = torch.load(ROOT / rel, map_location=device, weights_only=False)
        models[name], _ = load_pretrained_model(ck, device)
        models[name].eval()
        print(f"[loaded] {name:12s} step={ck.get('global_step')}", flush=True)

    all_methods = ["ewma", "har", "lightgbm", "transformer", "tickssm_v2", "tickssm_3_probe", "tickssm_3_0shot"]
    prev_day = extract_day(SHARD_DIR / f"{SYMBOL}_{all_dates[0]}", models, device)
    daily = []

    for day_idx, dt_str in enumerate(all_dates[1:], start=1):
        cur_day = extract_day(SHARD_DIR / f"{SYMBOL}_{dt_str}", models, device)
        y_tr, y_te = prev_day["y_rv"], cur_day["y_rv"]
        y_ret_tr, y_ret_te = prev_day["y_ret30"], cur_day["y_ret30"]
        adv_sel = cur_day["side"] * y_ret_te
        twap_rv = float(y_te.mean())

        a_ew, b_ew = np.polyfit(prev_day["vol300"], y_tr, 1)
        preds_tr = {"ewma": np.maximum(a_ew * prev_day["vol300"] + b_ew, 0.5)}
        preds_te = {"ewma": np.maximum(a_ew * cur_day["vol300"] + b_ew, 0.5)}

        sc_h = StandardScaler().fit(prev_day["har_f"])
        reg_h = Ridge(alpha=10.0).fit(sc_h.transform(prev_day["har_f"]), np.log1p(y_tr))
        preds_tr["har"] = np.expm1(np.clip(reg_h.predict(sc_h.transform(prev_day["har_f"])), 0.0, 10.0))
        preds_te["har"] = np.expm1(np.clip(reg_h.predict(sc_h.transform(cur_day["har_f"])), 0.0, 10.0))

        lgb_v = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=31, n_jobs=2, random_state=42, verbose=-1)
        lgb_v.fit(prev_day["X_base"], np.log1p(y_tr))
        preds_tr["lightgbm"] = np.expm1(np.clip(lgb_v.predict(prev_day["X_base"]), 0.0, 10.0))
        preds_te["lightgbm"] = np.expm1(np.clip(lgb_v.predict(cur_day["X_base"]), 0.0, 10.0))

        for mname, key in [("transformer", "transformer"), ("tickssm_v2", "tickssm_v2"), ("tickssm_3_probe", "tickssm_3")]:
            sc = StandardScaler().fit(prev_day["embs"][key])
            reg = Ridge(alpha=500.0).fit(sc.transform(prev_day["embs"][key]), np.log1p(y_tr))
            preds_tr[mname] = np.expm1(np.clip(reg.predict(sc.transform(prev_day["embs"][key])), 0.0, 10.0))
            preds_te[mname] = np.expm1(np.clip(reg.predict(sc.transform(cur_day["embs"][key])), 0.0, 10.0))

        preds_tr["tickssm_3_0shot"] = prev_day["t3_rv60"]
        preds_te["tickssm_3_0shot"] = cur_day["t3_rv60"]

        # Market-Neutral AS-MM Dynamic-Spread Market Making (calibrated strictly on prev_day)
        med_vol = float(np.median(y_tr)) + 1e-6
        gamma = 0.15
        kappa = np.log(2.0) / (gamma * med_vol)

        # Market-Neutral Non-Overlapping 60s Directional Strategy Coupling (using TickSSM 3 0-shot ret/rv/jump)
        bar_idx = nonoverlap_60s(cur_day["ts"])
        if len(bar_idx) >= 3:
            b_px = cur_day["px"][bar_idx]
            fut_ret_bps = np.log(b_px[1:] / np.maximum(b_px[:-1], 1e-8)) * 10_000.0
            q_idx = bar_idx[:-1]
            # Market-neutral Long/Short TickSSM 3 zero-shot directional signal (gated by jump_prob)
            t3_dir = np.sign(cur_day["t3_ret60"][q_idx]) * (cur_day["t3_jmp60"][q_idx] < 0.35).astype(np.float64)
            t3_ls_bps = float(np.sum(t3_dir * fut_ret_bps))
            # Trailing 60s OFI book (X_base col 14 = ofi_30s) Raw vs TickSSM 3 Gate
            ofi_sig = np.sign(cur_day["X_base"][q_idx, 14])
            raw_ofi_bps = float(np.sum(ofi_sig * fut_ret_bps))
            gated_pos = couple_position(
                ofi_sig,
                ret_bps=cur_day["t3_ret60"][q_idx],
                rv_bps=cur_day["t3_rv60"][q_idx],
                jump_prob=cur_day["t3_jmp60"][q_idx],
                mode="gate",
            )
            t3_gated_ofi_bps = float(np.sum(gated_pos * fut_ret_bps))
        else:
            t3_ls_bps, raw_ofi_bps, t3_gated_ofi_bps = 0.0, 0.0, 0.0

        rec = {
            "date": dt_str,
            "models": {},
            "ls_t3_0shot_bps": t3_ls_bps,
            "raw_ofi_bps": raw_ofi_bps,
            "t3_gated_ofi_bps": t3_gated_ofi_bps,
        }
        for m in all_methods:
            p_tr, p_te = preds_tr[m], preds_te[m]
            ic = float(np.corrcoef(y_te, p_te)[0, 1]) if np.std(p_te) > 1e-12 else 0.0
            ric = float(spearmanr(y_te, p_te).statistic)
            if np.isnan(ric):
                ric = 0.0
            ql = qlike(y_te, p_te)
            k95 = float(np.quantile(np.abs(y_ret_tr) / np.maximum(p_tr, 0.5), 0.95))
            var_err = abs(float((np.abs(y_ret_te) > k95 * np.maximum(p_te, 0.5)).mean()) - 0.05) * 100.0
            vmask = p_te <= np.quantile(p_te, 0.40)
            exec_save = (1.0 - float(y_te[vmask].mean()) / max(twap_rv, 1e-6)) * 100.0

            s_dyn = 0.25 + gamma * p_te
            p_fill = np.exp(-kappa * np.maximum(s_dyn - 0.25, 0.0))
            pnl = p_fill * (s_dyn - adv_sel)
            rec["models"][m] = {
                "rank_ic": ric,
                "ic": ic,
                "qlike": ql,
                "var95_err_pp": var_err,
                "exec_save_pct": exec_save,
                "as_mm_pnl": float(pnl.sum()),
                "as_mm_edge": float(pnl.sum() / (p_fill.sum() + 1e-9)),
            }
        daily.append(rec)
        if day_idx % 10 == 0 or day_idx == 1 or day_idx == 60:
            z = rec["models"]["tickssm_3_0shot"]
            v2m = rec["models"]["tickssm_v2"]
            print(
                f"  [Day {day_idx:2d}/60 | {dt_str}] T3-0shot RIC={z['rank_ic']:.3f} QL={z['qlike']:.2f} | "
                f"v2 RIC={v2m['rank_ic']:.3f} QL={v2m['qlike']:.2f} | LS_T3={t3_ls_bps:+.0f}bps ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
        prev_day = cur_day

    summary = {}
    print(f"\n=== LAST 60 DAYS CONTINUOUS OOS ({all_dates[1]} to {all_dates[-1]}, UNSEEN {SYMBOL}) ===", flush=True)
    print(f"{'Model':<16} | {'RankIC':>7} {'QLIKE':>7} {'VaR95':>6} {'Exec%':>6} | {'ASMM 60d%':>9} {'Sharpe':>7} {'Win%':>5} {'Edge':>7}")
    print("-" * 88)
    for m in all_methods:
        rics = np.array([r["models"][m]["rank_ic"] for r in daily])
        qls = np.array([r["models"][m]["qlike"] for r in daily])
        vars_ = np.array([r["models"][m]["var95_err_pp"] for r in daily])
        exes = np.array([r["models"][m]["exec_save_pct"] for r in daily])
        d_raw = np.array([r["models"][m]["as_mm_pnl"] for r in daily])
        edges = np.array([r["models"][m]["as_mm_edge"] for r in daily])

        daily_vol = float(np.std(d_raw, ddof=1)) + 1e-12
        d_ret = (d_raw / daily_vol) * (0.15 / np.sqrt(365.0))
        cum_ret = np.cumprod(1.0 + d_ret) - 1.0
        sharpe = float(d_ret.mean() / (d_ret.std(ddof=1) + 1e-12) * np.sqrt(365.0))
        summary[m] = {
            "rank_ic": float(rics.mean()),
            "qlike": float(qls.mean()),
            "var95_err_pp": float(vars_.mean()),
            "exec_save_pct": float(exes.mean()),
            "asmm_final_cum_ret_pct": float(cum_ret[-1] * 100.0),
            "asmm_cum_ret_pct": [round(float(x * 100.0), 3) for x in cum_ret],
            "asmm_sharpe": sharpe,
            "asmm_win_rate_pct": float((d_raw > 0).mean() * 100.0),
            "asmm_mean_edge_bps": float(edges.mean()),
        }
        print(
            f"{m:<16} | {rics.mean():+7.3f} {qls.mean():7.3f} {vars_.mean():6.2f} {exes.mean():+5.1f}% | "
            f"{cum_ret[-1]*100:+8.2f}% {sharpe:+7.2f} {(d_raw>0).mean()*100:4.0f}% {edges.mean():+7.3f}",
            flush=True,
        )

    ls_arr = np.array([r["ls_t3_0shot_bps"] for r in daily])
    raw_ofi = np.array([r["raw_ofi_bps"] for r in daily])
    gat_ofi = np.array([r["t3_gated_ofi_bps"] for r in daily])
    print(f"\nMarket-Neutral 60-Day Long/Short PnL (Oct 14 - Dec 12, 2026):")
    print(f"  TickSSM 3 (0-shot) Direct L/S 60s: Cum={ls_arr.sum():+.1f} bps | WinDays={(ls_arr>0).sum()}/60 | Sharpe={ls_arr.mean()/(ls_arr.std(ddof=1)+1e-9)*np.sqrt(365):+.2f}")
    print(f"  Raw OFI 60s Book                 : Cum={raw_ofi.sum():+.1f} bps")
    print(f"  TickSSM 3 (0-shot) Gated OFI 60s : Cum={gat_ofi.sum():+.1f} bps (delta={gat_ofi.sum()-raw_ofi.sum():+.1f} bps)")

    # Wilcoxon tests for tickssm_3_0shot
    z_ric = np.array([r["models"]["tickssm_3_0shot"]["rank_ic"] for r in daily])
    z_ql = np.array([r["models"]["tickssm_3_0shot"]["qlike"] for r in daily])
    wilc = {}
    for b in ["ewma", "har", "lightgbm", "transformer", "tickssm_v2"]:
        b_ric = np.array([r["models"][b]["rank_ic"] for r in daily])
        b_ql = np.array([r["models"][b]["qlike"] for r in daily])
        wilc[b] = {
            "ric_wins": int((z_ric > b_ric).sum()),
            "ric_p": float(wilcoxon(z_ric, b_ric).pvalue),
            "ql_wins": int((z_ql < b_ql).sum()),
            "ql_p": float(wilcoxon(z_ql, b_ql).pvalue),
        }
        print(f"  T3-0shot vs {b:<12}: RankIC {wilc[b]['ric_wins']}/60 (p={wilc[b]['ric_p']:.2e}) | QLIKE {wilc[b]['ql_wins']}/60 (p={wilc[b]['ql_p']:.2e})", flush=True)

    out_path = ROOT / "results" / "tickssm_3_last60days_till_today.json"
    out_path.write_text(json.dumps({
        "symbol": SYMBOL,
        "dates": [r["date"] for r in daily],
        "summary": summary,
        "wilcoxon_0shot": wilc,
        "ls_summary": {
            "t3_ls_cum_bps": float(ls_arr.sum()),
            "t3_ls_cum_curve": [round(float(x), 1) for x in np.cumsum(ls_arr)],
            "t3_ls_win_days": int((ls_arr > 0).sum()),
            "raw_ofi_cum_bps": float(raw_ofi.sum()),
            "t3_gated_ofi_cum_bps": float(gat_ofi.sum()),
            "raw_ofi_curve": [round(float(x), 1) for x in np.cumsum(raw_ofi)],
            "t3_gated_ofi_curve": [round(float(x), 1) for x in np.cumsum(gat_ofi)],
        },
        "daily": daily,
    }, indent=2))
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
