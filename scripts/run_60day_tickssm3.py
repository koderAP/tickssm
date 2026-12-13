"""60-Consecutive-Day Continuous OOS Backtest & AS-MM PnL for TickSSM 3 (unseen SUIUSDT, Oct 1 - Nov 29, 2026)."""

from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
sys.path.insert(0, str(ROOT / "src"))

from tickssm.data import BinaryShard  # noqa: E402
from tickssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model  # noqa: E402

SHARD_DIR = ROOT / "data" / "shards_60d_continuous"
SYMBOL = "SUIUSDT"
START_WARMUP = date(2026, 9, 30)
N_TEST_DAYS = 60
MAX_EVENTS = 250_000
SUBSAMPLE = 5


def qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    v_t = np.maximum(y_true, 0.5) ** 2
    v_p = np.maximum(y_pred, 0.5) ** 2
    ratio = v_t / v_p
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def extract_day(sd: Path, model: torch.nn.Module, device: torch.device) -> dict:
    sh = BinaryShard(sd)
    n = min(len(sh), MAX_EVENTS)
    valid = np.asarray(sh.targets["valid_mask"][:n])
    idx = np.arange(0, n, SUBSAMPLE)
    idx = idx[valid[idx] == 1]

    y_rv = np.asarray(sh.targets["fut_rv_60s_bps"][idx], dtype=np.float64)
    y_ret = np.asarray(sh.targets["fut_ret_30s_bps"][idx], dtype=np.float64)
    side = np.asarray(sh.events["side"][idx], dtype=np.float64)
    X_base = sh.features_matrix(0, n)[idx].astype(np.float64)
    vol300 = np.maximum(X_base[:, 11], 0.0).astype(np.float32)
    rate300 = np.maximum(X_base[:, 7], 0.0).astype(np.float32)

    emb = extract_frozen_embeddings_stateful(model, sh, device, chunk_len=2048, max_events=n)[idx]
    with torch.no_grad():
        h_t = torch.from_numpy(emb).to(device)
        v_t = torch.from_numpy(vol300).to(device)
        r_t = torch.from_numpy(rate300).to(device)
        fc = model.forecast(h_t, vol_bps=v_t, rate_per_sec=r_t)
        # V3_HORIZONS_SEC = (5, 15, 30, 60, 300, 900) -> index 3 is 60s
        p_0shot = fc["rv_bps"][:, 3].detach().float().cpu().numpy().astype(np.float64)

    return {
        "y_rv": y_rv,
        "y_ret": y_ret,
        "side": side,
        "X_base": X_base,
        "emb": emb.astype(np.float64),
        "p_0shot": np.maximum(p_0shot, 0.5),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        torch.cuda.set_per_process_memory_fraction(min(0.4, 14.0 / total_gb), device=0)

    ckpt_path = ROOT / "checkpoints_tickssm_v3_rescued" / "flowssm_best.pt"
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model, _ = load_pretrained_model(ck, device)
    model.eval()
    print(f"[loaded] TickSSM 3 step={ck.get('global_step')} in_features={model.config.in_features}", flush=True)

    all_dates = [(START_WARMUP + timedelta(days=i)).isoformat() for i in range(N_TEST_DAYS + 1)]
    prev_day = extract_day(SHARD_DIR / f"{SYMBOL}_{all_dates[0]}", model, device)
    print(f"[warmup] {all_dates[0]} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    modes = ["tickssm_3_0shot", "tickssm_3_probe", "tickssm_3_h20"]
    daily = []

    for day_idx, dt_str in enumerate(all_dates[1:], start=1):
        cur_day = extract_day(SHARD_DIR / f"{SYMBOL}_{dt_str}", model, device)
        y_tr, y_te = prev_day["y_rv"], cur_day["y_rv"]
        y_ret_tr, y_ret_te = prev_day["y_ret"], cur_day["y_ret"]
        adv_sel = cur_day["side"] * y_ret_te
        twap_rv = float(y_te.mean())

        # 1. Zero-shot DecisionHead (no day d-1 refit)
        preds_tr = {"tickssm_3_0shot": prev_day["p_0shot"]}
        preds_te = {"tickssm_3_0shot": cur_day["p_0shot"]}

        # 2. Pure frozen state Ridge probe (apples-to-apples with v1/v2/Transformer)
        sc = StandardScaler().fit(prev_day["emb"])
        reg = Ridge(alpha=500.0).fit(sc.transform(prev_day["emb"]), np.log1p(y_tr))
        preds_tr["tickssm_3_probe"] = np.expm1(np.clip(reg.predict(sc.transform(prev_day["emb"])), 0.0, 10.0))
        preds_te["tickssm_3_probe"] = np.expm1(np.clip(reg.predict(sc.transform(cur_day["emb"])), 0.0, 10.0))

        # 3. Frozen state + 20 causal features Ridge probe
        Xtr_h20 = np.concatenate([prev_day["emb"], prev_day["X_base"]], axis=1)
        Xte_h20 = np.concatenate([cur_day["emb"], cur_day["X_base"]], axis=1)
        sc2 = StandardScaler().fit(Xtr_h20)
        reg2 = Ridge(alpha=500.0).fit(sc2.transform(Xtr_h20), np.log1p(y_tr))
        preds_tr["tickssm_3_h20"] = np.expm1(np.clip(reg2.predict(sc2.transform(Xtr_h20)), 0.0, 10.0))
        preds_te["tickssm_3_h20"] = np.expm1(np.clip(reg2.predict(sc2.transform(Xte_h20)), 0.0, 10.0))

        # Avellaneda-Stoikov Dynamic-Spread MM (identical calibration on prev_day)
        med_vol = float(np.median(y_tr)) + 1e-6
        gamma = 0.15
        kappa = np.log(2.0) / (gamma * med_vol)

        rec = {"date": dt_str, "models": {}}
        for m in modes:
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
            asmm_pnl = float(pnl.sum())
            asmm_edge = float(pnl.sum() / (p_fill.sum() + 1e-9))

            rec["models"][m] = {
                "rank_ic": ric,
                "ic": ic,
                "qlike": ql,
                "var95_err_pp": var_err,
                "exec_save_pct": exec_save,
                "as_mm_pnl": asmm_pnl,
                "as_mm_edge": asmm_edge,
            }
        daily.append(rec)
        if day_idx % 10 == 0 or day_idx == 1:
            m_p = rec["models"]["tickssm_3_probe"]
            m_h = rec["models"]["tickssm_3_h20"]
            m_z = rec["models"]["tickssm_3_0shot"]
            print(
                f"  [Day {day_idx:2d}/60 | {dt_str}] "
                f"0shot RIC={m_z['rank_ic']:.3f} QL={m_z['qlike']:.2f} | "
                f"Probe RIC={m_p['rank_ic']:.3f} QL={m_p['qlike']:.2f} | "
                f"H+20 RIC={m_h['rank_ic']:.3f} QL={m_h['qlike']:.2f} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
        prev_day = cur_day

    # Aggregate 60-day summary
    summary = {}
    for m in modes:
        rics = np.array([r["models"][m]["rank_ic"] for r in daily])
        ics = np.array([r["models"][m]["ic"] for r in daily])
        qls = np.array([r["models"][m]["qlike"] for r in daily])
        vars_ = np.array([r["models"][m]["var95_err_pp"] for r in daily])
        exes = np.array([r["models"][m]["exec_save_pct"] for r in daily])
        d_raw = np.array([r["models"][m]["as_mm_pnl"] for r in daily])
        edges = np.array([r["models"][m]["as_mm_edge"] for r in daily])

        daily_vol = float(np.std(d_raw, ddof=1)) + 1e-12
        d_ret = (d_raw / daily_vol) * (0.15 / np.sqrt(365.0))
        cum_ret = np.cumprod(1.0 + d_ret) - 1.0
        peak = np.maximum.accumulate(1.0 + cum_ret)
        dd = (1.0 + cum_ret) / peak - 1.0
        sharpe = float(d_ret.mean() / (d_ret.std(ddof=1) + 1e-12) * np.sqrt(365.0))

        summary[m] = {
            "rank_ic": float(rics.mean()),
            "ic": float(ics.mean()),
            "qlike": float(qls.mean()),
            "var95_err_pp": float(vars_.mean()),
            "exec_save_pct": float(exes.mean()),
            "asmm_final_cum_ret_pct": float(cum_ret[-1] * 100.0),
            "asmm_sharpe": sharpe,
            "asmm_max_dd_pct": float(dd.min() * 100.0),
            "asmm_win_rate_pct": float((d_raw > 0).mean() * 100.0),
            "asmm_mean_edge_bps": float(edges.mean()),
            "asmm_cum_ret_pct": [round(float(x * 100.0), 3) for x in cum_ret],
            "asmm_cum_pnl_raw": [round(float(x), 1) for x in np.cumsum(d_raw)],
            "asmm_total_pnl_raw": float(d_raw.sum()),
        }

    # Compare against saved v2 60-day continuous & ASMM baselines
    v2_cont = json.loads((ROOT / "results" / "tickssm_v22_60day_continuous.json").read_text())
    v2_asmm = json.loads((ROOT / "results" / "tickssm_v22_60day_asmm.json").read_text())

    print("\n=== 60-DAY CONTINUOUS OOS BACKTEST (UNSEEN SUIUSDT, OCT 1 - NOV 29, 2026) ===", flush=True)
    print(f"{'Model':<16} | {'RankIC':>7} {'IC':>7} {'QLIKE':>7} {'VaR95':>6} {'Exec%':>6} | {'ASMM 60d%':>9} {'Sharpe':>7} {'Edge':>7}")
    print("-" * 92)
    for bname in ["ewma", "har", "lightgbm", "transformer", "tickssm_v1", "tickssm_v22"]:
        # pull from v2_cont daily
        recs = [r["models"][bname] for r in v2_cont["daily"]]
        ric = float(np.mean([x["rank_ic"] for x in recs]))
        ic = float(np.mean([x["ic"] for x in recs]))
        ql = float(np.mean([x["qlike"] for x in recs]))
        ve = float(np.mean([x["var95_err_pp"] for x in recs]))
        ex = float(np.mean([x["exec_save_pct"] for x in recs]))
        as_s = v2_asmm["summary"][bname]
        print(
            f"{bname:<16} | {ric:+7.3f} {ic:+7.3f} {ql:7.3f} {ve:6.2f} {ex:+5.1f}% | "
            f"{as_s['final_cum_ret_pct']:+8.2f}% {as_s['sharpe']:+7.2f} {as_s['mean_edge_bps']:+7.3f}"
        )
    print("-" * 92)
    for m in modes:
        s = summary[m]
        print(
            f"{m:<16} | {s['rank_ic']:+7.3f} {s['ic']:+7.3f} {s['qlike']:7.3f} {s['var95_err_pp']:6.2f} {s['exec_save_pct']:+5.1f}% | "
            f"{s['asmm_final_cum_ret_pct']:+8.2f}% {s['asmm_sharpe']:+7.2f} {s['asmm_mean_edge_bps']:+7.3f}"
        )

    # Wilcoxon tests for tickssm_3_h20 vs har, lightgbm, transformer, tickssm_v22
    wilc = {}
    t3_ric = np.array([r["models"]["tickssm_3_h20"]["rank_ic"] for r in daily])
    t3_pnl = np.array([r["models"]["tickssm_3_h20"]["as_mm_pnl"] for r in daily])
    for bname in ["har", "lightgbm", "transformer", "tickssm_v22"]:
        b_ric = np.array([r["models"][bname]["rank_ic"] for r in v2_cont["daily"]])
        b_pnl = np.array([r["as_mm_pnl"][bname] for r in v2_asmm["daily"]])
        wins_ric = int((t3_ric > b_ric).sum())
        p_ric = float(wilcoxon(t3_ric, b_ric).pvalue)
        wins_pnl = int((t3_pnl > b_pnl).sum())
        p_pnl = float(wilcoxon(t3_pnl, b_pnl).pvalue)
        wilc[bname] = {"ric_wins": wins_ric, "ric_p": p_ric, "pnl_wins": wins_pnl, "pnl_p": p_pnl}
        print(f"  TickSSM 3 (H+20) vs {bname:<12}: RankIC {wins_ric}/60 (p={p_ric:.2e}) | AS-MM PnL {wins_pnl}/60 (p={p_pnl:.2e})", flush=True)

    out_path = ROOT / "results" / "tickssm_3_60day_continuous.json"
    out_path.write_text(json.dumps({
        "symbol": SYMBOL,
        "dates": [r["date"] for r in daily],
        "summary": summary,
        "wilcoxon_h20": wilc,
        "daily": daily,
    }, indent=2))
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
