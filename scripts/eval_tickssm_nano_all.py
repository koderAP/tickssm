"""Complete benchmark suite for TickSSM-Nano (140K params, 11 KB state) on the EXACT TickSSM 3 benchmarks:
  1. Strict 5-day-gap non-overlapping transfer (Table 1: 0-shot, Probe, h+20)
  2. Real-market strategy-coupling PnL (Table 4: 60s & 300s Momentum/OFI)
  3. Last-60-days continuous OOS through Dec 12, 2026 on unseen SUIUSDT (Table 5)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v3_corpus_benchmark as bench  # noqa: E402
from tickssm.data import BinaryShard  # noqa: E402
from tickssm.decision import couple_position  # noqa: E402
from tickssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model  # noqa: E402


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


def run_strict_5day_and_coupling(ckpt: Path, device: torch.device) -> dict:
    cache_dir = ROOT / "results" / "v3_corpus_cache"
    train_records = bench.build_cache(ROOT, cache_dir, bench.TRAIN_REL)
    test_records = bench.build_cache(ROOT, cache_dir, bench.TEST_REL)

    bench.ensure_embeddings(ROOT, cache_dir, train_records + test_records, ckpt, "h_nano", device)
    model, _ = bench.load_model(ckpt, device)

    # 1. Strictly zero-shot DecisionHead + coupling PnL
    coupling = []
    for rec in test_records:
        raw = bench.v3_forecasts(model, rec["h_nano"], device, features=rec["features"])
        for q in bench.QUANTITIES:
            for j in range(len(bench.HORIZONS)):
                bench.attach_predictions(rec, q, j, raw[bench.FORECAST_KEY[q]][:, j], "nano_0shot")
        coupling.append({"symbol": rec["symbol"], "date": rec["date"], **bench.coupling_report(rec, raw, "nano_0shot")})

    # 2. Fair Jan 8-10 Probe (h_nano) & Hybrid (h_nano + 20)
    for name, get_x in [
        ("nano_probe", lambda r: r["h_nano"]),
        ("nano_h20", lambda r: np.concatenate([r["h_nano"], r["features"]], axis=1)),
    ]:
        for q in bench.QUANTITIES:
            for j in range(len(bench.HORIZONS)):
                xs, ys, dates = [], [], []
                key = bench.TARGET_KEY[q]
                for rec in train_records:
                    valid = rec["valid"][:, j] > 0.5
                    keep = bench.nonoverlap_indices(rec["timestamp_us"], bench.HORIZONS[j], valid)
                    xs.append(get_x(rec)[keep])
                    ys.append(rec[key][keep, j].astype(np.float64))
                    dates.append(np.full(keep.shape[0], rec["date"]))
                head = bench.fit_ridge_head(np.concatenate(xs), np.concatenate(ys), np.concatenate(dates), q)
                for rec in test_records:
                    bench.attach_predictions(rec, q, j, bench.predict_ridge(head, get_x(rec), q), name)

    scores = bench.score_named_predictions(test_records, ("nano_0shot", "nano_probe", "nano_h20"))
    return {"scores": scores, "coupling": coupling}


def run_last60days(ckpt: Path, device: torch.device) -> dict:
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model, _ = load_pretrained_model(ck, device)
    model.eval()

    shard_dir = ROOT / "data" / "shards_60d_continuous"
    start_warmup = date(2026, 10, 13)
    all_dates = [(start_warmup + timedelta(days=i)).isoformat() for i in range(61)]

    def extract(dt_str: str) -> dict:
        sh = BinaryShard(shard_dir / f"SUIUSDT_{dt_str}")
        n = min(len(sh), 250_000)
        valid = np.asarray(sh.targets["valid_mask"][:n])
        idx = np.arange(0, n, 5)
        idx = idx[valid[idx] == 1]
        y_rv = np.asarray(sh.targets["fut_rv_60s_bps"][idx], dtype=np.float64)
        y_ret30 = np.asarray(sh.targets["fut_ret_30s_bps"][idx], dtype=np.float64)
        ts = np.asarray(sh.events["timestamp_us"][idx], dtype=np.int64)
        px = np.asarray(sh.events["price"][idx], dtype=np.float64)
        side = np.asarray(sh.events["side"][idx], dtype=np.float64)
        X_base = sh.features_matrix(0, n)[idx].astype(np.float64)
        vol300 = np.maximum(X_base[:, 11], 0.0)
        rate300 = np.maximum(X_base[:, 7], 0.0)
        emb = extract_frozen_embeddings_stateful(model, sh, device, chunk_len=2048, max_events=n)[idx].astype(np.float64)
        with torch.no_grad():
            fc = model.forecast(
                torch.from_numpy(emb.astype(np.float32)).to(device),
                vol_bps=torch.from_numpy(vol300.astype(np.float32)).to(device),
                rate_per_sec=torch.from_numpy(rate300.astype(np.float32)).to(device),
            )
            rv60 = np.maximum(fc["rv_bps"][:, 3].detach().float().cpu().numpy().astype(np.float64), 0.5)
            ret60 = fc["ret_bps"][:, 3].detach().float().cpu().numpy().astype(np.float64)
            jmp60 = fc["jump_prob"][:, 3].detach().float().cpu().numpy().astype(np.float64)
        return {"y_rv": y_rv, "y_ret30": y_ret30, "ts": ts, "px": px, "side": side, "X_base": X_base, "emb": emb, "rv60": rv60, "ret60": ret60, "jmp60": jmp60}

    prev = extract(all_dates[0])
    daily = []
    for dt_str in all_dates[1:]:
        cur = extract(dt_str)
        y_tr, y_te = prev["y_rv"], cur["y_rv"]
        y_ret_tr, y_ret_te = prev["y_ret30"], cur["y_ret30"]
        adv_sel = cur["side"] * y_ret_te
        twap_rv = float(y_te.mean())
        med_vol = float(np.median(y_tr)) + 1e-6
        gamma = 0.15
        kappa = np.log(2.0) / (gamma * med_vol)

        # Zero-shot & Probe
        sc = StandardScaler().fit(prev["emb"])
        reg = Ridge(alpha=500.0).fit(sc.transform(prev["emb"]), np.log1p(y_tr))
        preds_tr = {"nano_0shot": prev["rv60"], "nano_probe": np.expm1(np.clip(reg.predict(sc.transform(prev["emb"])), 0.0, 10.0))}
        preds_te = {"nano_0shot": cur["rv60"], "nano_probe": np.expm1(np.clip(reg.predict(sc.transform(cur["emb"])), 0.0, 10.0))}

        # Market-neutral 60s L/S and Gated OFI
        bar_idx = nonoverlap_60s(cur["ts"])
        if len(bar_idx) >= 3:
            b_px = cur["px"][bar_idx]
            fut_ret_bps = np.log(b_px[1:] / np.maximum(b_px[:-1], 1e-8)) * 10_000.0
            q_idx = bar_idx[:-1]
            ls_dir = np.sign(cur["ret60"][q_idx]) * (cur["jmp60"][q_idx] < 0.35).astype(np.float64)
            ls_bps = float(np.sum(ls_dir * fut_ret_bps))
            ofi_sig = np.sign(cur["X_base"][q_idx, 14])
            gated_pos = couple_position(
                ofi_sig, ret_bps=cur["ret60"][q_idx], rv_bps=cur["rv60"][q_idx], jump_prob=cur["jmp60"][q_idx], mode="gate"
            )
            gated_ofi_bps = float(np.sum(gated_pos * fut_ret_bps))
        else:
            ls_bps, gated_ofi_bps = 0.0, 0.0

        rec = {"date": dt_str, "models": {}, "ls_bps": ls_bps, "gated_ofi_bps": gated_ofi_bps}
        for m in ("nano_0shot", "nano_probe"):
            p_tr, p_te = preds_tr[m], preds_te[m]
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
            rec["models"][m] = {"rank_ic": ric, "qlike": ql, "var95_err_pp": var_err, "exec_save_pct": exec_save, "as_mm_pnl": float(pnl.sum())}
        daily.append(rec)
        prev = cur

    summary = {}
    for m in ("nano_0shot", "nano_probe"):
        rics = np.array([r["models"][m]["rank_ic"] for r in daily])
        qls = np.array([r["models"][m]["qlike"] for r in daily])
        vars_ = np.array([r["models"][m]["var95_err_pp"] for r in daily])
        exes = np.array([r["models"][m]["exec_save_pct"] for r in daily])
        d_raw = np.array([r["models"][m]["as_mm_pnl"] for r in daily])
        d_ret = (d_raw / (float(np.std(d_raw, ddof=1)) + 1e-12)) * (0.15 / np.sqrt(365.0))
        cum_ret = np.cumprod(1.0 + d_ret) - 1.0
        sharpe = float(d_ret.mean() / (d_ret.std(ddof=1) + 1e-12) * np.sqrt(365.0))
        summary[m] = {
            "rank_ic": float(rics.mean()),
            "qlike": float(qls.mean()),
            "var95_err_pp": float(vars_.mean()),
            "exec_save_pct": float(exes.mean()),
            "asmm_final_cum_ret_pct": float(cum_ret[-1] * 100.0),
            "asmm_sharpe": sharpe,
            "asmm_win_days": int((d_raw > 0).sum()),
        }
    ls_arr = np.array([r["ls_bps"] for r in daily])
    gat_arr = np.array([r["gated_ofi_bps"] for r in daily])
    return {
        "summary": summary,
        "ls_cum_bps": float(ls_arr.sum()),
        "ls_win_days": int((ls_arr > 0).sum()),
        "gated_ofi_cum_bps": float(gat_arr.sum()),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = ROOT / "checkpoints_tickssm_nano" / "flowssm_best.pt"
    print(f"Benchmarking TickSSM-Nano: {ckpt}", flush=True)

    res_5d = run_strict_5day_and_coupling(ckpt, device)
    print(f"[1/2] Strict 5-day + coupling done ({time.perf_counter()-t0:.1f}s)", flush=True)
    res_60d = run_last60days(ckpt, device)
    print(f"[2/2] Last 60 days SUIUSDT done ({time.perf_counter()-t0:.1f}s)", flush=True)

    out = {"strict_5day": res_5d, "last60days": res_60d}
    out_path = ROOT / "results" / "tickssm_nano_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}", flush=True)

    # Pretty print summary
    p = res_5d["scores"]["pooled"]
    print("\n=== TICKSSM-NANO (140K) STRICT 5-DAY-GAP TRANSFER ===")
    print("Qty    H    | Nano_0sh Nano_Prb Nano_H20")
    for q in ("ret", "ofi", "count", "rv", "jump"):
        m = "auroc" if q == "jump" else "spearman"
        for hk, hn in [("15", "15s"), ("60", "60s"), ("300", "5m"), ("900", "15m")]:
            print(f"{q:<6} {hn:<4} | {p[q][hk]['nano_0shot'][m]:+8.3f} {p[q][hk]['nano_probe'][m]:+8.3f} {p[q][hk]['nano_h20'][m]:+8.3f}")

    print("\n=== TICKSSM-NANO (140K) 5-DAY STRATEGY-COUPLING PnL (0-SHOT GATE) ===")
    for h in ("60", "300"):
        for strat in ("momentum", "ofi"):
            cg = sum(e["horizons"][h][strat]["gate"]["mean_bps"] * e["horizons"][h][strat]["gate"]["n"] for e in res_5d["coupling"])
            cn = sum(e["horizons"][h][strat]["gate"]["mean_bps_half_spread"] * e["horizons"][h][strat]["gate"]["n"] for e in res_5d["coupling"])
            print(f"  {h}s {strat:<8}: CumGross={cg:+8.1f} bps | CumNet={cn:+8.1f} bps")

    print("\n=== TICKSSM-NANO (140K) LAST 60 DAYS UNSEEN SUIUSDT (OCT 14 - DEC 12, 2026) ===")
    for m, s in res_60d["summary"].items():
        print(f"  {m:<10}: RankIC={s['rank_ic']:+.3f} | QLIKE={s['qlike']:.3f} | VaR95={s['var95_err_pp']:.2f} | Exec={s['exec_save_pct']:+.1f}% | ASMM={s['asmm_final_cum_ret_pct']:+.2f}% (Sharpe={s['asmm_sharpe']:+.2f})")
    print(f"  Market-Neutral 60d Direct L/S: {res_60d['ls_cum_bps']:+.1f} bps ({res_60d['ls_win_days']}/60 days) | Gated OFI: {res_60d['gated_ofi_cum_bps']:+.1f} bps")


if __name__ == "__main__":
    main()
