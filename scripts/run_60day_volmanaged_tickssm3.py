"""Real 60-Consecutive-Day Multi-Asset Volatility-Managed Portfolio Backtest (Moreira & Muir 2017) for TickSSM 3.

Evaluates TickSSM 3 (strictly zero-shot DecisionHead + warm-up-day Probe) on the exact same
4 unseen Binance USD-M futures pairs (SUIUSDT, SOLUSDT, XRPUSDT, DOGEUSDT) over 60 consecutive
days (2026-10-01 .. 2026-11-29, 1,440 hourly bars per asset, net of 2.0 bps turnover cost)
and merges directly with saved baselines from results/tickssm_v2_60day_volmanaged.json.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
sys.path.insert(0, str(ROOT / "src"))

from tickssm.data import BinaryShard  # noqa: E402
from tickssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model  # noqa: E402

SHARD_DIR = ROOT / "data" / "shards_60d_continuous"
ASSETS = [
    ("SUIUSDT", "0.0001"),
    ("SOLUSDT", "0.01"),
    ("XRPUSDT", "0.0001"),
    ("DOGEUSDT", "0.00001"),
]
START_WARMUP = date(2026, 9, 30)
N_TEST_DAYS = 60
TURNOVER_FEE_BPS = 2.0
MODES = ["tickssm_3_0shot", "tickssm_3_probe"]


def hourly_boundary_indices(ts_us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hr = (ts_us - ts_us[0]) // 3_600_000_000
    idx, seen = [], set()
    for i, h in enumerate(hr):
        hi = int(h)
        if hi not in seen:
            seen.add(hi)
            idx.append(i)
    if len(idx) == 0 or idx[-1] != len(ts_us) - 1:
        idx.append(len(ts_us) - 1)
    return np.array(idx, dtype=np.int64), hr[idx]


def forecast_rv60_0shot(model: torch.nn.Module, h_np: np.ndarray, X_np: np.ndarray, device: torch.device) -> np.ndarray:
    vol300 = np.maximum(X_np[:, 11], 0.0).astype(np.float32)
    rate300 = np.maximum(X_np[:, 7], 0.0).astype(np.float32)
    with torch.no_grad():
        fc = model.forecast(
            torch.from_numpy(h_np).to(device),
            vol_bps=torch.from_numpy(vol300).to(device),
            rate_per_sec=torch.from_numpy(rate300).to(device),
        )
        return np.maximum(fc["rv_bps"][:, 3].detach().float().cpu().numpy().astype(np.float64), 0.5)


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        torch.cuda.set_per_process_memory_fraction(min(0.4, 14.0 / total_gb), device=0)

    ck = torch.load(ROOT / "checkpoints_tickssm_v3_rescued/flowssm_best.pt", map_location=device, weights_only=False)
    model, _ = load_pretrained_model(ck, device)
    model.eval()
    print(f"[loaded] TickSSM 3 step={ck.get('global_step')} in_features={model.config.in_features}", flush=True)

    all_dates = [(START_WARMUP + timedelta(days=i)).isoformat() for i in range(N_TEST_DAYS + 1)]
    test_dates = all_dates[1:]

    asset_daily_mkt: dict[str, list[float]] = {s: [] for s, _ in ASSETS}
    asset_daily_mod: dict[str, dict[str, list[float]]] = {s: {m: [] for m in MODES} for s, _ in ASSETS}

    for sym, _tick in ASSETS:
        print(f"\n=== 60-day Vol-Managed Portfolio for {sym} ===", flush=True)
        sh_w = BinaryShard(SHARD_DIR / f"{sym}_{all_dates[0]}")
        n_w = min(len(sh_w), 300_000)
        valid_w = np.asarray(sh_w.targets["valid_mask"][:n_w])
        idx_w = np.arange(0, n_w, 5)
        idx_w = idx_w[valid_w[idx_w] == 1]
        y_w = np.asarray(sh_w.targets["fut_rv_60s_bps"][idx_w], dtype=np.float64)
        X_w = sh_w.features_matrix(0, n_w)[idx_w]

        Hw = extract_frozen_embeddings_stateful(model, sh_w, device, chunk_len=4096, max_events=n_w)[idx_w]
        scaler = StandardScaler().fit(Hw)
        reg = Ridge(alpha=500.0).fit(scaler.transform(Hw), np.log1p(y_w))

        w_preds = {
            "tickssm_3_0shot": forecast_rv60_0shot(model, Hw, X_w, device),
            "tickssm_3_probe": np.expm1(np.clip(reg.predict(scaler.transform(Hw)), 0.0, 10.0)),
        }
        c_cal = {m: float(np.median(np.maximum(v, 1.0) ** 2)) for m, v in w_preds.items()}
        prev_w = {m: 1.0 for m in MODES}

        for d_idx, dt_str in enumerate(test_dates, start=1):
            sd = SHARD_DIR / f"{sym}_{dt_str}"
            if not (sd / "meta.json").exists():
                asset_daily_mkt[sym].append(0.0)
                for m in MODES:
                    asset_daily_mod[sym][m].append(0.0)
                continue
            sh = BinaryShard(sd)
            ts = np.asarray(sh.events["timestamp_us"], dtype=np.int64)
            px = np.asarray(sh.events["price"], dtype=np.float64)
            h_idx, _ = hourly_boundary_indices(ts)
            if len(h_idx) < 2:
                asset_daily_mkt[sym].append(0.0)
                for m in MODES:
                    asset_daily_mod[sym][m].append(0.0)
                continue

            eval_idx = h_idx[:-1]
            hr_rets = np.log(px[h_idx[1:]] / np.maximum(px[h_idx[:-1]], 1e-8))
            day_mkt = float(np.exp(hr_rets.sum()) - 1.0)
            asset_daily_mkt[sym].append(day_mkt)

            X_e = sh.features_matrix()[eval_idx]
            H = extract_frozen_embeddings_stateful(model, sh, device, chunk_len=4096)[eval_idx]

            preds = {
                "tickssm_3_0shot": forecast_rv60_0shot(model, H, X_e, device),
                "tickssm_3_probe": np.expm1(np.clip(reg.predict(scaler.transform(H)), 0.0, 10.0)),
            }
            for m in MODES:
                sig = np.maximum(preds[m], 1.0)
                w_hr = np.clip(c_cal[m] / (sig ** 2), 0.25, 2.0)
                w_prev_arr = np.concatenate([[prev_w[m]], w_hr[:-1]])
                to_hr = np.abs(w_hr - w_prev_arr)
                prev_w[m] = float(w_hr[-1])
                net_hr = w_hr * hr_rets - to_hr * (TURNOVER_FEE_BPS / 10000.0)
                asset_daily_mod[sym][m].append(float(np.prod(1.0 + net_hr) - 1.0))

            if d_idx % 20 == 0 or d_idx == 60:
                print(
                    f"  [{sym} Day {d_idx:2d}/60 | {dt_str}] Mkt={day_mkt*100:+5.2f}% | "
                    f"T3-0shot={asset_daily_mod[sym]['tickssm_3_0shot'][-1]*100:+5.2f}% | "
                    f"T3-Probe={asset_daily_mod[sym]['tickssm_3_probe'][-1]*100:+5.2f}% ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )

    mkt_port = np.mean([asset_daily_mkt[s] for s, _ in ASSETS], axis=0)
    mkt_cum = (np.cumprod(1.0 + mkt_port) - 1.0) * 100.0

    # Merge with saved v2 baselines
    base = json.loads((ROOT / "results" / "tickssm_v2_60day_volmanaged.json").read_text())
    summary = dict(base["summary"])

    for m in MODES:
        port_d = np.mean([asset_daily_mod[s][m] for s, _ in ASSETS], axis=0)
        exc_d = port_d - mkt_port
        cum_p = (np.cumprod(1.0 + port_d) - 1.0) * 100.0
        cum_e = (np.cumprod(1.0 + exc_d) - 1.0) * 100.0
        peak_e = np.maximum.accumulate(1.0 + cum_e / 100.0)
        dd_e = ((1.0 + cum_e / 100.0) / peak_e - 1.0) * 100.0
        ir = float(exc_d.mean() / (exc_d.std(ddof=1) + 1e-12) * np.sqrt(365.0))
        sharpe = float(port_d.mean() / (port_d.std(ddof=1) + 1e-12) * np.sqrt(365.0))
        summary[m] = {
            "port_cum_pct": [round(float(x), 3) for x in cum_p],
            "excess_cum_pct": [round(float(x), 3) for x in cum_e],
            "excess_dd_pct": [round(float(x), 3) for x in dd_e],
            "final_port_pct": float(cum_p[-1]),
            "final_excess_pct": float(cum_e[-1]),
            "max_excess_dd_pct": float(dd_e.min()),
            "info_ratio": ir,
            "sharpe": sharpe,
            "per_asset_excess": {
                s: [round(float(x), 3) for x in ((np.cumprod(1.0 + (np.array(asset_daily_mod[s][m]) - np.array(asset_daily_mkt[s]))) - 1.0) * 100.0)]
                for s, _ in ASSETS
            },
        }

    print("\n=== 60-DAY MULTI-ASSET VOL-MANAGED PORTFOLIO (4 Assets, Net 2bps Fee, Excess over Buy-and-Hold) ===", flush=True)
    for m in ["ewma", "har", "lightgbm", "transformer", "tickssm_v1", "tickssm_v2", "tickssm_3_0shot", "tickssm_3_probe"]:
        s = summary[m]
        print(
            f"  {m:16s}: Port={s['final_port_pct']:+6.2f}% (Mkt={mkt_cum[-1]:+6.2f}%) | "
            f"Excess={s['final_excess_pct']:+6.2f}% | MaxExcDD={s['max_excess_dd_pct']:+6.2f}% | "
            f"IR={s['info_ratio']:+5.2f} | Sharpe={s['sharpe']:+5.2f}",
            flush=True,
        )

    out_path = ROOT / "results" / "tickssm_3_60day_volmanaged.json"
    out_path.write_text(json.dumps({
        "assets": [s for s, _ in ASSETS],
        "dates": test_dates,
        "summary": summary,
        "elapsed_sec": time.perf_counter() - t0,
    }, indent=2))
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
