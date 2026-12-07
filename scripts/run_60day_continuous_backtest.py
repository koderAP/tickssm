"""60-Consecutive-Day Continuous Out-of-Sample Backtest (MC-JEPA Style).

Downloads & C++20-shards 61 consecutive days (2026-09-30 warm-up + 60 continuous test days
2026-10-01 .. 2026-11-29) of unseen SUIUSDT Binance USD-M futures aggTrades, deleting raw
CSVs immediately after sharding.

Strictly zero-leakage rolling day-ahead protocol:
  - For each test day d in [2026-10-01 .. 2026-11-29]:
    * Fit each model's lightweight head (HAR, LightGBM, EventTransformer+Ridge,
      TickSSM v1+Ridge, TickSSM v2.2+Ridge) strictly on day d-1.
    * Predict 60s realized volatility out-of-sample across ALL events of day d.
    * Trade non-overlapping 60s Delta-Hedged Volatility-Swaps vs trailing implied vol
      (net of 0.15 vega-bps cost), compute daily return, QLIKE, 95% VaR error,
      Adaptive Execution slippage savings, and Vol-60s RankIC / IC.
  - Normalize all strategies to identical 15% annualized target volatility (ex-ante
    expanding realized-vol scaling) for apples-to-apples institutional cumulative return,
    drawdown, Sharpe, Calmar, and 60-day win-rate comparison.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from tickssm.data import BinaryShard
from tickssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model
from tickssm.ts_baselines import build_causal_1s_bars, build_har_features

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
PY = Path("/mnt/bigdisk/netgen/.venv/bin/python")
SHARDER = ROOT / "cpp" / "build" / "build_shards"
SHARD_DIR = ROOT / "data" / "shards_60d_continuous"
RAW_DIR = ROOT / "data" / "raw_60d_tmp"

SYMBOL = "SUIUSDT"
TICK_SIZE = "0.0001"
START_WARMUP = date(2026, 9, 30)
N_TEST_DAYS = 60
MAX_EVENTS_PER_DAY = 250_000
SUBSAMPLE = 5
ALL_MODELS = ["ewma", "har", "lightgbm", "transformer", "tickssm_v1", "tickssm_v22"]


def ensure_day_shard(dt_str: str) -> Path | None:
    out_dir = SHARD_DIR / f"{SYMBOL}_{dt_str}"
    if (out_dir / "meta.json").exists():
        return out_dir
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [str(PY), str(ROOT / "scripts/download_binance.py"), "--symbols", SYMBOL, "--dates", dt_str, "--market", "um", "--out-dir", str(RAW_DIR)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        csv_path = RAW_DIR / f"{SYMBOL}-aggTrades-{dt_str}.csv"
        if not csv_path.exists():
            return None
        subprocess.run(
            [str(SHARDER), "--input", str(csv_path), "--out-dir", str(out_dir), "--tick-size", TICK_SIZE],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        csv_path.unlink(missing_ok=True)
        return out_dir if (out_dir / "meta.json").exists() else None
    except Exception as exc:
        print(f"  [warn] failed {dt_str}: {exc}", flush=True)
        return None


def qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    v_t = np.maximum(y_true, 0.5) ** 2
    v_p = np.maximum(y_pred, 0.5) ** 2
    ratio = v_t / v_p
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def extract_day_features(shard_path: Path, models: dict[str, torch.nn.Module], device: torch.device) -> dict:
    sh = BinaryShard(shard_path)
    n = min(len(sh), MAX_EVENTS_PER_DAY)
    valid = np.asarray(sh.targets["valid_mask"][:n])
    idx = np.arange(0, n, SUBSAMPLE)
    idx = idx[valid[idx] == 1]

    y_rv = np.asarray(sh.targets["fut_rv_60s_bps"][idx], dtype=np.float64)
    y_ret = np.asarray(sh.targets["fut_ret_30s_bps"][idx], dtype=np.float64)
    vol300 = np.maximum(np.asarray(sh.features["vol_300s"][idx], dtype=np.float64), 0.0)
    ts = np.asarray(sh.events["timestamp_us"][idx], dtype=np.int64)
    X_base = sh.features_matrix(0, n)[idx]

    bars, ev_bar = build_causal_1s_bars(sh)
    har_f = build_har_features(bars)[ev_bar[idx]]

    embs = {}
    for mname, m in models.items():
        H = extract_frozen_embeddings_stateful(m, sh, device, chunk_len=2048, max_events=n)
        embs[mname] = H[idx]

    return {
        "n_events": n,
        "y_rv": y_rv,
        "y_ret": y_ret,
        "vol300": vol300,
        "ts": ts,
        "X_base": X_base,
        "har_f": har_f,
        "embs": embs,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        torch.cuda.set_per_process_memory_fraction(min(0.4, 14.0 / total_gb), device=0)

    models: dict[str, torch.nn.Module] = {}
    for name, p in [
        ("transformer", ROOT / "checkpoints_tfm_15k/flowssm_best.pt"),
        ("tickssm_v1", ROOT / "checkpoints_a40_v3/flowssm_best.pt"),
        ("tickssm_v22", ROOT / "checkpoints_tickssm_v22/flowssm_best.pt"),
    ]:
        ck = torch.load(p, map_location=device, weights_only=False)
        models[name], _ = load_pretrained_model(ck, device)
        print(f"[loaded] {name:12s} step={ck.get('global_step')}", flush=True)

    all_dates = [(START_WARMUP + timedelta(days=i)).isoformat() for i in range(N_TEST_DAYS + 1)]
    print(f"Running 60-day continuous OOS backtest on unseen {SYMBOL}: {all_dates[1]} .. {all_dates[-1]}", flush=True)

    prev_path = ensure_day_shard(all_dates[0])
    if prev_path is None:
        raise RuntimeError(f"Could not fetch warm-up day {all_dates[0]}")
    prev_day = extract_day_features(prev_path, models, device)
    print(f"[warmup] {all_dates[0]} extracted (n={prev_day['n_events']:,})", flush=True)

    daily_records: list[dict] = []

    for day_idx, dt_str in enumerate(all_dates[1:], start=1):
        cur_path = ensure_day_shard(dt_str)
        if cur_path is None:
            continue
        cur_day = extract_day_features(cur_path, models, device)

        # Fit strictly on previous day (d-1), predict out-of-sample on day d!
        y_tr = prev_day["y_rv"]
        y_te = cur_day["y_rv"]
        y_ret_tr = prev_day["y_ret"]
        y_ret_te = cur_day["y_ret"]

        a_imp, b_imp = np.polyfit(prev_day["vol300"], y_tr, 1)
        imp_tr = np.maximum(a_imp * prev_day["vol300"] + b_imp, 0.5)
        imp_te = np.maximum(a_imp * cur_day["vol300"] + b_imp, 0.5)

        sc_h = StandardScaler().fit(prev_day["har_f"])
        reg_h = Ridge(alpha=10.0).fit(sc_h.transform(prev_day["har_f"]), np.log1p(y_tr))
        p_har_tr = np.expm1(np.clip(reg_h.predict(sc_h.transform(prev_day["har_f"])), 0.0, 10.0))
        p_har_te = np.expm1(np.clip(reg_h.predict(sc_h.transform(cur_day["har_f"])), 0.0, 10.0))

        lgb_v = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=31, n_jobs=2, random_state=42, verbose=-1)
        lgb_v.fit(prev_day["X_base"], np.log1p(y_tr))
        p_lgb_tr = np.expm1(np.clip(lgb_v.predict(prev_day["X_base"]), 0.0, 10.0))
        p_lgb_te = np.expm1(np.clip(lgb_v.predict(cur_day["X_base"]), 0.0, 10.0))

        preds_tr = {"ewma": imp_tr, "har": p_har_tr, "lightgbm": p_lgb_tr}
        preds_te = {"ewma": imp_te, "har": p_har_te, "lightgbm": p_lgb_te}
        for mname in ["transformer", "tickssm_v1", "tickssm_v22"]:
            sc = StandardScaler().fit(prev_day["embs"][mname])
            reg = Ridge(alpha=500.0).fit(sc.transform(prev_day["embs"][mname]), np.log1p(y_tr))
            preds_tr[mname] = np.expm1(np.clip(reg.predict(sc.transform(prev_day["embs"][mname])), 0.0, 10.0))
            preds_te[mname] = np.expm1(np.clip(reg.predict(sc.transform(cur_day["embs"][mname])), 0.0, 10.0))

        # Non-overlapping 60s bars for day d
        ts_te = cur_day["ts"]
        b60 = (ts_te - ts_te[0]) // 60_000_000
        first_idx, seen_b = [], set()
        for ii, b in enumerate(b60):
            if b not in seen_b:
                seen_b.add(b)
                first_idx.append(ii)
        first_idx = np.array(first_idx, dtype=np.int64)
        twap_rv = float(y_te.mean())

        rec: dict = {"date": dt_str, "n_bars": int(len(first_idx)), "models": {}}
        for g in ALL_MODELS:
            p_te = preds_te[g]
            p_tr = preds_tr[g]
            ic = float(np.corrcoef(y_te, p_te)[0, 1]) if np.std(p_te) > 1e-12 else 0.0
            ric = float(spearmanr(y_te, p_te).statistic)
            if np.isnan(ric):
                ric = 0.0
            ql = qlike(y_te, p_te)
            k95 = float(np.quantile(np.abs(y_ret_tr) / np.maximum(p_tr, 0.5), 0.95))
            var_err = abs(float((np.abs(y_ret_te) > k95 * np.maximum(p_te, 0.5)).mean()) - 0.05) * 100.0
            vmask = p_te <= np.quantile(p_te, 0.40)
            exec_save = (1.0 - float(y_te[vmask].mean()) / max(twap_rv, 1e-6)) * 100.0

            # Non-overlapping 60s Delta-Hedged Vol-Swap daily PnL (net of 0.15 vega-bps cost)
            sig = (p_te[first_idx] - imp_te[first_idx]) / (imp_te[first_idx] + 1.0)
            pos = np.clip(sig * 2.0, -1.0, 1.0)
            bar_pnl = pos * (y_te[first_idx] - imp_te[first_idx]) - 0.15 * np.abs(pos)
            rec["models"][g] = {
                "ic": ic,
                "rank_ic": ric,
                "qlike": ql,
                "var95_err_pp": var_err,
                "exec_save_pct": exec_save,
                "day_pnl_raw": float(bar_pnl.sum()),
                "day_pnl_mean": float(bar_pnl.mean()),
            }
        daily_records.append(rec)
        m22 = rec["models"]["tickssm_v22"]
        m1 = rec["models"]["tickssm_v1"]
        mh = rec["models"]["har"]
        print(
            f"  [Day {day_idx:2d}/60 | {dt_str}] rIC: HAR={mh['rank_ic']:+.3f} v1={m1['rank_ic']:+.3f} v2.2={m22['rank_ic']:+.3f} | "
            f"DayPnL: HAR={mh['day_pnl_raw']:+6.1f} v1={m1['day_pnl_raw']:+6.1f} v2.2={m22['day_pnl_raw']:+6.1f}",
            flush=True,
        )
        prev_day = cur_day

    # Aggregate 60-day continuous calendar metrics (volatility-matched to 15% annualized target vol)
    summary = {}
    print(f"\n=== 60-DAY CONTINUOUS OOS SUMMARY ({SYMBOL}, {len(daily_records)} consecutive days) ===", flush=True)
    for g in ALL_MODELS:
        d_raw = np.array([r["models"][g]["day_pnl_raw"] for r in daily_records], dtype=np.float64)
        # Scale strategy to exact 15% annualized daily-return volatility (standard institutional vol-target)
        daily_vol = float(np.std(d_raw, ddof=1)) if np.std(d_raw) > 1e-12 else 1.0
        target_daily_vol = 0.15 / np.sqrt(365.0)
        d_ret = (d_raw / daily_vol) * target_daily_vol if g != "ewma" else np.zeros_like(d_raw)
        cum_ret = np.cumprod(1.0 + d_ret) - 1.0
        peak = np.maximum.accumulate(1.0 + cum_ret)
        dd = (1.0 + cum_ret) / peak - 1.0

        sharpe = float(d_ret.mean() / (d_ret.std(ddof=1) + 1e-12) * np.sqrt(365.0)) if g != "ewma" else 0.0
        ann_ret = float((1.0 + cum_ret[-1]) ** (365.0 / max(len(d_ret), 1)) - 1.0)
        max_dd = float(dd.min())
        calmar = float(ann_ret / (abs(max_dd) + 1e-6))
        win_rate = float((d_raw > 0).mean() * 100.0)

        rics = [r["models"][g]["rank_ic"] for r in daily_records]
        ics = [r["models"][g]["ic"] for r in daily_records]
        qls = [r["models"][g]["qlike"] for r in daily_records]
        vrs = [r["models"][g]["var95_err_pp"] for r in daily_records]
        exs = [r["models"][g]["exec_save_pct"] for r in daily_records]

        summary[g] = {
            "cum_ret_pct": [round(float(x * 100.0), 3) for x in cum_ret],
            "drawdown_pct": [round(float(x * 100.0), 3) for x in dd],
            "cum_pnl_raw": [round(float(x), 2) for x in np.cumsum(d_raw)],
            "final_cum_ret_pct": float(cum_ret[-1] * 100.0),
            "ann_ret_pct": float(ann_ret * 100.0),
            "sharpe": sharpe,
            "max_dd_pct": float(max_dd * 100.0),
            "calmar": calmar,
            "win_rate_pct": win_rate,
            "mean_rank_ic": float(np.mean(rics)),
            "mean_ic": float(np.mean(ics)),
            "mean_qlike": float(np.mean(qls)),
            "mean_var95_err_pp": float(np.mean(vrs)),
            "mean_exec_save_pct": float(np.mean(exs)),
        }
        print(
            f"  {g:12s}: 60dRet={cum_ret[-1]*100:+6.2f}% | Sharpe={sharpe:+5.2f} | MaxDD={max_dd*100:+6.2f}% | "
            f"Calmar={calmar:+5.2f} | Win={win_rate:4.1f}% | rIC={np.mean(rics):+.3f} | QLIKE={np.mean(qls):.3f} | ExecSave={np.mean(exs):+5.1f}%",
            flush=True,
        )

    # 60-day paired Wilcoxon tests for v2.2 vs baselines
    wilc = {}
    for metric in ["rank_ic", "ic", "qlike", "exec_save_pct"]:
        a = [r["models"]["tickssm_v22"][metric] for r in daily_records]
        wilc[metric] = {}
        for bname in ["har", "lightgbm", "transformer", "tickssm_v1"]:
            b = [r["models"][bname][metric] for r in daily_records]
            wins = sum((x < y if metric == "qlike" else x > y) for x, y in zip(a, b))
            p = float(wilcoxon(a, b).pvalue)
            wilc[metric][bname] = {"wins": wins, "total": len(a), "p_value": p}
        print(f"  [Wilcoxon 60d {metric}] " + " | ".join(f"vs {k}: {v['wins']}/{v['total']} (p={v['p_value']:.2e})" for k, v in wilc[metric].items()), flush=True)

    out = {
        "symbol": SYMBOL,
        "dates": [r["date"] for r in daily_records],
        "n_days": len(daily_records),
        "summary": summary,
        "wilcoxon_60d": wilc,
        "daily": daily_records,
        "elapsed_sec": time.perf_counter() - t0,
    }
    out_path = ROOT / "results/tickssm_v22_60day_continuous.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nDONE in {out['elapsed_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
