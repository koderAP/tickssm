"""Upload pretrained TickSSM-3-3.5M weights and Model Card to HuggingFace Hub."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfApi


MODEL_CARD = """---
license: mit
tags:
  - state-space-model
  - mamba
  - time-series
  - finance
  - quantitative-finance
  - order-flow
  - temporal-point-process
  - jepa
  - triton
  - pytorch
library_name: pytorch
---

# TickSSM 3 (3.54M)

**TickSSM 3** is a 3.54M-parameter continuous-time order-flow foundation model built on a $\\Delta t$-conditioned Selective State-Space Model (SSM) with exact unit-DC-gain Zero-Order Hold (ZOH) discretization, a fused Triton parallel scan (`34.2x` speedup), an anchored nested multi-horizon `DecisionHead` (5s to 15min), and causal session-local `RunAdapter` adaptation.

- **Paper (alphaXiv):** [alphaxiv.org/abs/2612.tickssm-nested-order-flow-forecasting](https://www.alphaxiv.org/abs/2612.tickssm-nested-order-flow-forecasting) ([PDF](https://huggingface.co/koderAP/TickSSM-3-3.5M/blob/main/tickssm_3_report.pdf))
- **Code & Release:** [github.com/koderAP/tickssm (v3.0.0)](https://github.com/koderAP/tickssm/releases/tag/v3.0.0)
- **Parameters:** 3,537,111 (6 layers, $d_{\\text{model}} = 216$, $d_{\\text{state}} = 16$, $d_{\\text{conv}} = 4$, 16-dim causal input, $a_{\\min} = 10^{-4}\\text{ s}^{-1}$)
- **Streaming State:** 192 KB constant, exact $O(1)$ per tick

## What Is New in TickSSM 3
1. **Fused Triton ZOH Scan (`34.2x` faster) & 16-Dim Causal Microstructure Parity:** Warp-coalesced Triton forward/backward kernel (`403.3 ms -> 11.8 ms` per layer on A40, error `< 3.8e-6`, `4.89 GB` peak VRAM at `B=24, L=1024`) with 16 strictly causal microstructure channels and full VICReg (`lambda_VIC = 1.0`, `val_std = 0.94`).
2. **Anchored Nested Multi-Horizon `DecisionHead`:** Emits six monotone wall-clock forecasts at `H = (5, 15, 30, 60, 300, 900)` seconds for realized volatility, trade count, return, order-flow imbalance, and jump probability, anchored end-to-end to trailing `(vol_300s, rate_300s)` for 100% monotonicity by construction.
3. **Causal `RunAdapter` & Strategy Coupling:** Calibrates forecasts online strictly after each horizon elapses while keeping all 3.54M weights frozen, and couples to any external strategy signal in `[-1, 1]` without altering its directional sign.

## Benchmark Highlights
- **Last 60 Consecutive Days Through Dec 12, 2026 (Unseen `SUIUSDT`, 15M Events, Zero Day-Ahead Refit):** Sweeps **6/6 metrics #1 overall strictly zero-shot**: Vol-60s RankIC **`+0.809`** (beats EventTransformer & EWMA 60/60 days, $p = 1.6 \\times 10^{-11}$; TickSSM v2.0.0 46/60 days, $p = 3.2 \\times 10^{-6}$; HAR 40/60 days, $p = 4.0 \\times 10^{-5}$; LightGBM 38/60 days, $p = 5.2 \\times 10^{-3}$), QLIKE loss **`1.182`** (`5.40x` lower than LightGBM `6.379`), 95% VaR error **`1.67 pp`**, **`+37.9%`** execution savings vs. TWAP, and #1 market-neutral Avellaneda-Stoikov market-making return (**`+172.83%`**, Sharpe **`+41.12`**, 60/60 profitable days). On market-neutral 60s directional PnL (gross), zero-shot gating flips a `-6,994.4 bps` losing OFI book into **`+15,631.3 bps`** (`+22,625.6 bps` uplift), while direct zero-shot L/S reaches **`+43,606.6 bps`** (60/60 profitable days).
- **Strict 5-Day-Gap Non-Overlapping Transfer (Held-Out BTC/ETH):** Sweeps OFI 4/4 zero-shot (`+0.222, +0.180, +0.185, +0.113` vs. LightGBM `-0.006` at 5min), ranks 1st on 15s/60s returns (`+0.070, +0.059`), 1st on 5min/15min trade counts (`+0.881, +0.850`), and 1st on 15min Jump AUROC (`0.738`). Under the same Jan 8 to 10 probe protocol as LightGBM and Linear-20, frozen-state TickSSM 3 beats TickSSM v2.0.0 on **19/20 targets** and wins **13/20 targets outright** (Vol-15s `+0.756`, Jump-15s `0.838`, Ret-5m `+0.073`), tying LightGBM within `0.002` on three more.
- **Real-Market Strategy-Coupling PnL (5 Held-Out BTC/ETH Sessions, Zero Refit):** Sweeps **4/4 gross PnL benchmarks #1**: lifts 60s OFI gross PnL **`3.19x`** over Raw (`+352.7 -> +1,126.2 bps`, `+300 bps` above LightGBM), reaches **`+1,609.7 bps`** on 60s Momentum, and cuts 300s adverse-regime losses by **70.6% to 87.3%** (saving `+952` to `+1,353 bps` net vs. LightGBM).
- **Cross-Market Transfer (5 Venues) & 24-Shard Futures (40.97M Events):** Improves zero-shot transfer over TickSSM v2.0.0 on all five venues, ranking **1st overall strictly zero-shot on live Polymarket CLOBs (`+0.418` vs. LightGBM `+0.350`)** and **1st overall on Spot Crypto (`+0.480`)**, while setting new all-time highs on Jump-30s AUROC (`0.768`) and OFI-5s (`+0.254`).

## Quickstart
```python
import torch
from huggingface_hub import hf_hub_download
from tickssm import FlowSSM, FlowSSMConfig, OnlineRunSession

ckpt_path = hf_hub_download(repo_id="{repo_id}", filename="tickssm_v3_3.5m.pt")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = FlowSSM(FlowSSMConfig.from_dict(ckpt["config"]))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Exact O(1) streaming inference (192 KB constant state)
session = OnlineRunSession(model, tau_sec=120.0)
x_t = torch.zeros(16)
out = session.step(x_t, log_dt_t=0.0, timestamp_us=0, ret_bps=0.0, side=1.0, vol_300s=10.0, rate_300s=5.0)
print(out["rv_bps"], out["event_count"], out["ofi"], out["jump_prob"])
```
"""


def main() -> None:
    api = HfApi()
    me = api.whoami()
    username = me["name"]
    repo_id = f"{username}/TickSSM-3-3.5M"
    print(f"Authenticated as HuggingFace user: {username} -> target repo: {repo_id}")

    ckpt_path = Path("checkpoints_tickssm_v3/flowssm_best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    clean_ckpt = {
        "config": ckpt["config"],
        "model_state_dict": ckpt["model_state_dict"],
        "global_step": ckpt.get("global_step"),
        "epoch": ckpt.get("epoch"),
    }

    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "config.json").write_text(json.dumps(ckpt["config"], indent=2))
        torch.save(clean_ckpt, tmp_dir / "tickssm_v3_3.5m.pt")
        (tmp_dir / "README.md").write_text(MODEL_CARD.replace("{repo_id}", repo_id))
        api.upload_folder(
            folder_path=str(tmp_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload TickSSM-3-3.5M pretrained weights and model card",
        )
    print(f"Uploaded successfully to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
