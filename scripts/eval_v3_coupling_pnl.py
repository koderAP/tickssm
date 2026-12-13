"""Compute complete strategy-coupling PnL for all models (including Linear-20 & LightGBM-20) on the 5 held-out BTC/ETH sessions."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v3_corpus_benchmark as bench  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = ROOT / "results" / "v3_corpus_cache"
    train_records = bench.build_cache(ROOT, cache_dir, bench.TRAIN_REL)
    test_records = bench.build_cache(ROOT, cache_dir, bench.TEST_REL)

    # Fit ridge20 and lightgbm on Jan 8-10 (exact same protocol as Table 1)
    for quantity in bench.QUANTITIES:
        for j in range(len(bench.HORIZONS)):
            x, y, _ts, dates = bench._rows_for(train_records, quantity, j, mask_nonoverlap=True)
            ridge = bench.fit_ridge_head(x, y, dates, quantity)
            lgb_head = bench.fit_lgb_head(x, y, dates, quantity)
            for rec in test_records:
                bench.attach_predictions(rec, quantity, j, bench.predict_ridge(ridge, rec["features"], quantity), "ridge20")
                bench.attach_predictions(rec, quantity, j, bench.predict_lgb(lgb_head, rec["features"], quantity), "lightgbm")

    out = {"ridge20": [], "lightgbm": []}
    for rec in test_records:
        for name in ("ridge20", "lightgbm"):
            raw = bench._forecast_matrix(rec, name)
            out[name].append({"symbol": rec["symbol"], "date": rec["date"], **bench.coupling_report(rec, raw, name)})

    out_path = ROOT / "results" / "tickssm_v3_baseline_coupling_pnl.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s")

    # Print full comparison table including saved v2/v3 coupling
    d = json.loads((ROOT / "results" / "tickssm_v3_rescued_final.json").read_text())
    b = json.loads((ROOT / "results" / "tickssm_v3_corpus_baselines.json").read_text())

    def agg(entries, key_path=None):
        res = {}
        for h in ("60", "300"):
            for strat in ("momentum", "ofi"):
                for mode in ("raw", "scale", "gate"):
                    gross, net, ns, flats = [], [], [], []
                    for e in entries:
                        obj = e[key_path] if key_path else e
                        m = obj["horizons"][h][strat][mode]
                        gross.append(m["mean_bps"])
                        net.append(m["mean_bps_half_spread"])
                        ns.append(m["n"])
                        flats.append(m["flat_frac"])
                    w = np.array(ns, dtype=float)
                    res[(h, strat, mode)] = (
                        float(np.sum(w * np.array(gross)) / np.sum(w)),
                        float(np.sum(w * np.array(net)) / np.sum(w)),
                        float(np.sum(w * np.array(gross))),
                        float(np.sum(w * np.array(net))),
                        float(np.mean(flats)),
                        int(np.sum(w)),
                    )
        return res

    models = {
        "persistence": agg([e for e in b["baselines"]["coupling"] if e["model"] == "persistence"]),
        "ridge20": agg(out["ridge20"]),
        "lightgbm": agg(out["lightgbm"]),
        "v2_ridge": agg(d["v2"]["coupling"]),
        "v3_frozen": agg(d["v3"]["coupling"], "frozen"),
        "v3_adapt": agg(d["v3"]["coupling"], "adaptive"),
    }

    for h in ("60", "300"):
        for strat in ("momentum", "ofi"):
            print(f"\n=== Horizon {h}s | Strategy: {strat} ===")
            print("Model          | Gross/dec   Net/dec |  CumGross    CumNet |  Flat%    N")
            g, n, cg, cn, fl, cnt = models["v3_frozen"][(h, strat, "raw")]
            print(f"Raw (uncoupl)  | {g:+9.3f} {n:+9.3f} | {cg:+9.1f} {cn:+9.1f} | {fl*100:5.1f}% {cnt:4d}")
            for mname in ("persistence", "ridge20", "lightgbm", "v2_ridge", "v3_frozen", "v3_adapt"):
                g, n, cg, cn, fl, cnt = models[mname][(h, strat, "gate")]
                print(f"{mname:<14} | {g:+9.3f} {n:+9.3f} | {cg:+9.1f} {cn:+9.1f} | {fl*100:5.1f}% {cnt:4d}")


if __name__ == "__main__":
    main()
