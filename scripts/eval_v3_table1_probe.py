"""Option A: Fair Jan 8-10 fitted probe evaluation for TickSSM v3 on Table 1."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v3_corpus_benchmark as bench  # noqa: E402


def eval_feature_probe(
    train_records: list[dict],
    test_records: list[dict],
    get_x,
    name: str,
) -> dict:
    for quantity in bench.QUANTITIES:
        for j in range(len(bench.HORIZONS)):
            xs, ys, dates = [], [], []
            key = bench.TARGET_KEY[quantity]
            for rec in train_records:
                valid = rec["valid"][:, j] > 0.5
                keep = bench.nonoverlap_indices(rec["timestamp_us"], bench.HORIZONS[j], valid)
                xs.append(get_x(rec)[keep])
                ys.append(rec[key][keep, j].astype(np.float64))
                dates.append(np.full(keep.shape[0], rec["date"]))
            x = np.concatenate(xs)
            y = np.concatenate(ys)
            d = np.concatenate(dates)
            head = bench.fit_ridge_head(x, y, d, quantity)
            for rec in test_records:
                pred = bench.predict_ridge(head, get_x(rec), quantity)
                bench.attach_predictions(rec, quantity, j, pred, name)
    return bench.score_named_predictions(test_records, (name,))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = ROOT / "results" / "v3_corpus_cache"
    ckpt = ROOT / "checkpoints_tickssm_v3_rescued" / "flowssm_best.pt"
    t0 = time.perf_counter()

    train_records = bench.build_cache(ROOT, cache_dir, bench.TRAIN_REL)
    test_records = bench.build_cache(ROOT, cache_dir, bench.TEST_REL)
    print(f"Loaded caches in {time.perf_counter() - t0:.1f}s", flush=True)

    bench.ensure_embeddings(ROOT, cache_dir, train_records + test_records, ckpt, "h_v3_rescued", device)
    print(f"Attached h_v3_rescued in {time.perf_counter() - t0:.1f}s", flush=True)

    # 1. Pure frozen state probe: h_v3 (216-dim)
    res_h = eval_feature_probe(
        train_records, test_records, lambda r: r["h_v3_rescued"], "v3_probe_h"
    )
    # 2. Frozen state + 20 causal features: [h_v3, features] (236-dim)
    res_h20 = eval_feature_probe(
        train_records,
        test_records,
        lambda r: np.concatenate([r["h_v3_rescued"], r["features"]], axis=1),
        "v3_probe_h20",
    )

    out = {"v3_probe_h": res_h, "v3_probe_h20": res_h20}
    out_path = ROOT / "results" / "tickssm_v3_table1_probe.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}\n", flush=True)

    # Pretty print comparison against saved Table 1 baselines
    base = json.loads((ROOT / "results" / "tickssm_v3_rescued_final.json").read_text())
    h_idxs = [1, 3, 4, 5]  # 15s, 60s, 300s, 900s
    h_names = ["15s", "60s", "5m", "15m"]
    print(f"{'Qty':<6} {'H':<4} | {'Lin20':>7} {'LGBM20':>7} {'v2_Prb':>7} {'v3_0sh':>7} | {'v3_PrbH':>7} {'v3_H+20':>7}")
    print("-" * 74)
    wins_h, wins_h20 = 0, 0
    for q in ("ret", "ofi", "count", "rv", "jump"):
        metric = "auroc" if q == "jump" else "spearman"
        for idx, hn in zip(h_idxs, h_names):
            hkey = str(int(bench.HORIZONS[idx]))
            lin = base["baselines"]["zero_shot"]["linear"][q][hkey][metric]
            lgb = base["baselines"]["zero_shot"]["lgbm"][q][hkey][metric]
            v2p = base["v2"]["zero_shot"]["tickssm_v2_ridge"][q][hkey][metric]
            v3z = base["v3"]["zero_shot"]["tickssm_v3"][q][hkey][metric]
            v3h = res_h["v3_probe_h"][q][hkey][metric]
            v3h20 = res_h20["v3_probe_h20"][q][hkey][metric]
            best_base = max(lin, lgb)
            if max(v3z, v3h) >= best_base:
                wins_h += 1
            if max(v3z, v3h20) >= best_base:
                wins_h20 += 1
            print(f"{q:<6} {hn:<4} | {lin:7.3f} {lgb:7.3f} {v2p:7.3f} {v3z:7.3f} | {v3h:7.3f} {v3h20:7.3f}")
    print(f"\nRows where TickSSM v3 (0-shot or ProbeH) >= max(Lin20, LGBM20): {wins_h}/20")
    print(f"Rows where TickSSM v3 (0-shot or ProbeH+20) >= max(Lin20, LGBM20): {wins_h20}/20")


if __name__ == "__main__":
    main()
