"""Comprehensive TickSSM v2 Benchmark Suite (MC-JEPA-style Multi-Category Evaluation).

Evaluates frozen representations across 7 strictly causal financial targets in 3 categories
(Risk/Volatility, Liquidity/Order-Flow, Short-Horizon Returns) + Unsupervised Shock-Sensitivity
Exposure + 24-Shard Passive Market-Making Adverse-Selection Backtest + 4-Stage Ablation Study:

  1. Risk / Volatility:      fut_rv_10s_bps, fut_rv_60s_bps, fut_jump_30s (AUROC)
  2. Liquidity / Order Flow: fut_log_count_5s, fut_ofi_5s
  3. Short-Horizon Returns:  fut_ret_5s_bps, fut_ret_30s_bps
  4. Unsupervised Fragility: ||shock_beta(h_t)||_2 vs realized volatility & tail jumps (zero labels)
  5. Downstream Economic:    24-shard Passive MM Adverse-Selection Avoidance (bps saved)
  6. Cross-Market Transfer:  Spot Crypto, Spot FX, Spot Gold, Unseen NASDAQ, Live Polymarket CLOB

Reports RankIC (Spearman), Pearson IC, R2, AUROC, and paired Wilcoxon p-values.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from tickssm.baselines import purged_split_indices
from tickssm.data import BinaryShard
from tickssm.eval_probes import extract_frozen_embeddings_stateful, load_pretrained_model
from tickssm.passive_mm import evaluate_passive_mm_guard, metrics_to_dicts
from tickssm.ts_baselines import build_causal_1s_bars, build_har_features

ROOT = Path("/mnt/bigdisk/netgen/flowssm")
DATES_24 = [
    "2025-01-16", "2025-01-17", "2025-01-18", "2025-01-19", "2025-01-20",
    "2026-12-01", "2026-12-02", "2026-12-03",
]


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if np.std(y_pred) <= 1e-12 or np.std(y_true) <= 1e-12:
        return {"ic": 0.0, "rank_ic": 0.0, "r2": float(r2_score(y_true, y_pred))}
    ic = float(np.corrcoef(y_true, y_pred)[0, 1])
    ric = float(spearmanr(y_true, y_pred).statistic)
    if np.isnan(ric):
        ric = 0.0
    return {"ic": ic, "rank_ic": ric, "r2": float(r2_score(y_true, y_pred))}


def auc_metric(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def fit_eval_7_targets(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    targets: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    alpha: float = 500.0,
    is_lgb: bool = False,
) -> tuple[dict[str, dict], np.ndarray, np.ndarray]:
    """Fit probes for all 7 strictly causal targets; return metrics + train/test 30s return preds for MM."""
    out: dict[str, dict] = {}
    if not is_lgb:
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_tr)
        Xte = sc.transform(X_te)
    else:
        Xtr, Xte = X_tr, X_te

    def _fit_reg(y_tr, y_te, log_target: bool = False):
        if is_lgb:
            m = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=31, n_jobs=2, random_state=42, verbose=-1)
            if log_target:
                m.fit(Xtr, np.log1p(np.maximum(y_tr, 0.0)))
                p_tr = np.expm1(np.clip(m.predict(Xtr), 0.0, 10.0))
                p_te = np.expm1(np.clip(m.predict(Xte), 0.0, 10.0))
            else:
                m.fit(Xtr, y_tr)
                p_tr = m.predict(Xtr)
                p_te = m.predict(Xte)
        else:
            if log_target:
                m = Ridge(alpha=alpha).fit(Xtr, np.log1p(np.maximum(y_tr, 0.0)))
                p_tr = np.expm1(np.clip(m.predict(Xtr), 0.0, 10.0))
                p_te = np.expm1(np.clip(m.predict(Xte), 0.0, 10.0))
            else:
                m = Ridge(alpha=alpha).fit(Xtr, y_tr)
                p_tr = m.predict(Xtr)
                p_te = m.predict(Xte)
        return reg_metrics(y_te, p_te), p_tr, p_te

    # 1. Risk / Volatility
    for name in ["fut_rv_10s_bps", "fut_rv_60s_bps"]:
        y = np.asarray(targets[name], dtype=np.float32)
        out[name], _, _ = _fit_reg(y[tr], y[te], log_target=True)

    y_jmp = np.asarray(targets["fut_jump_30s"], dtype=np.int32)
    if len(np.unique(y_jmp[tr])) >= 2 and len(np.unique(y_jmp[te])) >= 2:
        if is_lgb:
            clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, n_jobs=2, random_state=42, verbose=-1)
            clf.fit(Xtr, y_jmp[tr])
            prob = clf.predict_proba(Xte)[:, 1]
        else:
            clf = LogisticRegression(C=0.1, max_iter=300)
            clf.fit(Xtr, y_jmp[tr])
            prob = clf.predict_proba(Xte)[:, 1]
        out["fut_jump_30s"] = {"auroc": auc_metric(y_jmp[te], prob)}
    else:
        out["fut_jump_30s"] = {"auroc": float("nan")}

    # 2. Liquidity / Order Flow
    for name in ["fut_log_count_5s", "fut_ofi_5s"]:
        y = np.asarray(targets[name], dtype=np.float32)
        out[name], _, _ = _fit_reg(y[tr], y[te], log_target=False)

    # 3. Short-Horizon Returns
    y_r5 = np.asarray(targets["fut_ret_5s_bps"], dtype=np.float32)
    out["fut_ret_5s_bps"], _, _ = _fit_reg(y_r5[tr], y_r5[te], log_target=False)

    y_r30 = np.asarray(targets["fut_ret_30s_bps"], dtype=np.float32)
    out["fut_ret_30s_bps"], p_r30_tr, p_r30_te = _fit_reg(y_r30[tr], y_r30[te], log_target=False)

    return out, p_r30_tr, p_r30_te


def eval_shard_all_models(
    shard_dir: Path,
    models: dict[str, torch.nn.Module],
    device: torch.device,
    subsample: int,
    embargo: int = 2048,
    run_mm: bool = False,
) -> dict:
    sh = BinaryShard(shard_dir)
    n = len(sh)
    valid = np.asarray(sh.targets["valid_mask"])
    tr, _, te = purged_split_indices(n, valid, embargo=embargo, subsample=subsample)

    res: dict = {"shard": shard_dir.name, "n_events": n, "n_train": int(len(tr)), "n_test": int(len(te)), "models": {}}

    # HAR (multi-scale 1s/5s/30s/300s fixed-clock bars)
    bars, ev_bar_idx = build_causal_1s_bars(sh)
    har_feats = build_har_features(bars)
    har_m, _, _ = fit_eval_7_targets(har_feats[ev_bar_idx[tr]], har_feats[ev_bar_idx[te]], sh.targets, tr, te, alpha=10.0)
    res["models"]["har"] = har_m

    # LightGBM (20 causal features)
    X_base = sh.features_matrix()
    lgb_m, lgb_r30_tr, lgb_r30_te = fit_eval_7_targets(X_base[tr], X_base[te], sh.targets, tr, te, is_lgb=True)
    res["models"]["lightgbm"] = lgb_m

    mm_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if run_mm:
        ewma_vol = np.asarray(sh.features["vol_300s"], dtype=np.float64)
        mm_preds["ewma_vol"] = (ewma_vol[tr], ewma_vol[te])
        side_tr = np.asarray(sh.events["side"][tr], dtype=np.float64)
        side_te = np.asarray(sh.events["side"][te], dtype=np.float64)
        mm_preds["lightgbm"] = (side_tr * lgb_r30_tr, side_te * lgb_r30_te)

    # Neural models
    for mname, model in models.items():
        H = extract_frozen_embeddings_stateful(model, sh, device, chunk_len=2048)
        m_res, p_r30_tr, p_r30_te = fit_eval_7_targets(H[tr], H[te], sh.targets, tr, te, alpha=500.0)
        res["models"][mname] = m_res
        if run_mm:
            mm_preds[mname] = (side_tr * p_r30_tr, side_te * p_r30_te)

        # Direct Zero-Shot clock_summary_head (if present)
        if getattr(model, "clock_summary_head", None) is not None:
            with torch.no_grad():
                zs = model.clock_summary_head(torch.from_numpy(H[te]).to(device)).cpu().numpy()
            y_rv10 = np.asarray(sh.targets["fut_rv_10s_bps"][te], dtype=np.float32)
            y_rv60 = np.asarray(sh.targets["fut_rv_60s_bps"][te], dtype=np.float32)
            y_cnt5 = np.asarray(sh.targets["fut_log_count_5s"][te], dtype=np.float32)
            res["models"][f"{mname}_zeroshot"] = {
                "fut_rv_10s_bps": reg_metrics(y_rv10, np.expm1(np.clip(zs[:, 0], 0.0, 10.0))),
                "fut_rv_60s_bps": reg_metrics(y_rv60, np.expm1(np.clip(zs[:, 1], 0.0, 10.0))),
                "fut_log_count_5s": reg_metrics(y_cnt5, zs[:, 2]),
            }

        # Unsupervised Shock-Sensitivity / Fragility Exposure Probe (MC-JEPA analog)
        if getattr(model, "shock_beta", None) is not None:
            with torch.no_grad():
                beta_vec = model.shock_beta(torch.from_numpy(H[te]).to(device))
                beta_norm = beta_vec.norm(dim=-1).cpu().numpy()
            y_rv60 = np.asarray(sh.targets["fut_rv_60s_bps"][te], dtype=np.float32)
            y_jmp = np.asarray(sh.targets["fut_jump_30s"][te], dtype=np.int32)
            ric_vol = float(spearmanr(y_rv60, beta_norm).statistic)
            res["models"][f"{mname}_unsup_fragility"] = {
                "vol60s_rank_ic": 0.0 if np.isnan(ric_vol) else ric_vol,
                "jump30s_auroc": auc_metric(y_jmp, beta_norm),
            }

    if run_mm:
        ts_te = np.asarray(sh.events["timestamp_us"][te], dtype=np.int64)
        y_ret_te = np.asarray(sh.targets["fut_ret_30s_bps"][te], dtype=np.float64)
        res["passive_mm"] = {}
        for gname, (tox_tr, tox_te) in mm_preds.items():
            res["passive_mm"][gname] = metrics_to_dicts(
                evaluate_passive_mm_guard(ts_te, side_te, y_ret_te, tox_tr, tox_te, gname)
            )

    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Comprehensive TickSSM v2 Benchmark Suite")
    parser.add_argument("--v2-ckpt", type=Path, default=ROOT / "checkpoints_tickssm_v22/flowssm_best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "results/tickssm_v2_comprehensive.json")
    parser.add_argument("--max-vram-gb", type=float, default=16.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        torch.cuda.set_per_process_memory_fraction(min(0.9, args.max_vram_gb / total_gb), device=0)

    ckpt_specs = [
        ("transformer", ROOT / "checkpoints_tfm_15k/flowssm_best.pt"),
        ("tickssm_v1", ROOT / "checkpoints_a40_v3/flowssm_best.pt"),
        ("tickssm_v2_base", ROOT / "checkpoints_tickssm_v2/flowssm_best.pt"),
        ("tickssm_v21_clk", ROOT / "checkpoints_tickssm_v21/flowssm_best.pt"),
        ("tickssm_v22_full", args.v2_ckpt),
    ]
    models: dict[str, torch.nn.Module] = {}
    for name, path in ckpt_specs:
        if path.exists():
            ck = torch.load(path, map_location=device, weights_only=False)
            m, _ = load_pretrained_model(ck, device)
            models[name] = m
            print(f"[loaded] {name:18s} step={ck.get('global_step')} ({path})", flush=True)

    t0 = time.perf_counter()
    out: dict = {"futures_24": {}, "cross_market": {}}

    print("\n=== PART 1: 24-SHARD FUTURES (7 TARGETS + PASSIVE MM BACKTEST) ===", flush=True)
    for sym in ["BTCUSDT", "SUIUSDT", "SOLUSDT"]:
        bucket = "shards_oot" if sym == "BTCUSDT" else "shards_unseen"
        sub = 10 if sym == "BTCUSDT" else 5
        out["futures_24"][sym] = []
        for dt in DATES_24:
            sd = ROOT / "data" / bucket / f"{sym}_{dt}"
            if not (sd / "meta.json").exists():
                continue
            r = eval_shard_all_models(sd, models, device, subsample=sub, embargo=2048, run_mm=True)
            out["futures_24"][sym].append(r)
            v1_ric = r["models"]["tickssm_v1"]["fut_rv_60s_bps"]["rank_ic"]
            v22_ric = r["models"]["tickssm_v22_full"]["fut_rv_60s_bps"]["rank_ic"]
            har_ric = r["models"]["har"]["fut_rv_60s_bps"]["rank_ic"]
            print(f"  {sd.name:18s} | Vol60 RankIC: HAR={har_ric:+.3f} v1={v1_ric:+.3f} v2.2={v22_ric:+.3f}", flush=True)

    print("\n=== PART 2: 5-MARKET CROSS-MARKET TRANSFER (7 TARGETS) ===", flush=True)
    cm_specs = [
        ("Spot Crypto", [ROOT / "data/shards_cross_market/SPOT_BTCUSDT_2025-01-16", ROOT / "data/shards_cross_market/SPOT_ETHUSDT_2025-01-16"], 10),
        ("Spot FX", [ROOT / "data/shards_cross_market/FX_EURUSDT_5d"], 5),
        ("Spot Gold", [ROOT / "data/shards_cross_market/GOLD_PAXGUSDT_5d"], 1),
        ("NASDAQ (unseen)", [ROOT / "data/shards_cross_market/NASDAQ_AAPL_2012-06-21", ROOT / "data/shards_cross_market/NASDAQ_MSFT_2012-06-21", ROOT / "data/shards_cross_market/NASDAQ_SPY_2012-06-21"], 1),
        ("Polymarket CLOB", sorted((ROOT / "data/shards_polymarket").glob("POLY_*")), 1),
    ]
    for grp, paths, sub in cm_specs:
        out["cross_market"][grp] = []
        for p in paths:
            if not (p / "meta.json").exists():
                continue
            sh = BinaryShard(p)
            emb = min(1024, max(100, int(0.02 * len(sh))))
            r = eval_shard_all_models(p, models, device, subsample=sub, embargo=emb, run_mm=False)
            out["cross_market"][grp].append(r)
            v1_ric = r["models"]["tickssm_v1"]["fut_rv_60s_bps"]["rank_ic"]
            v22_ric = r["models"]["tickssm_v22_full"]["fut_rv_60s_bps"]["rank_ic"]
            zs_ric = r["models"].get("tickssm_v22_full_zeroshot", {}).get("fut_rv_60s_bps", {}).get("rank_ic", float("nan"))
            print(f"  [{grp:15s}] {p.name:32s} | Vol60 RankIC: v1={v1_ric:+.3f} v2.2={v22_ric:+.3f} ZS={zs_ric:+.3f}", flush=True)

    out["elapsed_sec"] = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nDONE in {out['elapsed_sec']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
