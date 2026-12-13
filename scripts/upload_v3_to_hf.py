"""Upload pretrained TickSSM-v3-3.5M weights and Model Card to HuggingFace Hub."""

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

# TickSSM-v3-3.5M

**TickSSM v3** is a 3.54M-parameter continuous-time order-flow foundation model built on a $\\Delta t$-conditioned Selective State-Space Model (SSM) with exact unit-DC-gain Zero-Order Hold (ZOH) discretization, a fused Triton parallel scan (`34.2x` speedup), an anchored nested multi-horizon `DecisionHead` (5s to 15min), and causal session-local `RunAdapter` adaptation.

- **Paper:** [TickSSM v3 PDF](https://github.com/koderAP/tickssm/blob/v3/paper/tickssm_v3_report.pdf)
- **Code:** [github.com/koderAP/tickssm](https://github.com/koderAP/tickssm)
- **Parameters:** 3,537,111 (6 layers, $d_{\\text{model}} = 216$, $d_{\\text{state}} = 16$, $d_{\\text{conv}} = 4$, 16-dim causal input, $a_{\\min} = 10^{-4}\\text{ s}^{-1}$)
- **Streaming State:** 192 KB constant, exact $O(1)$ per tick

## What Is New in TickSSM v3
1. **Fused Triton ZOH Scan (`34.2x` faster) & 16-Dim Causal Microstructure Parity:** Warp-coalesced Triton forward/backward kernel (`403.3 ms -> 11.8 ms`, error `< 3.8e-6`, `4.89 GB` peak VRAM at `B=24, L=1024`) with 16 strictly causal microstructure channels and full VICReg (`lambda_VIC = 1.0`, `val_std = 0.94`).
2. **Anchored Nested Multi-Horizon `DecisionHead`:** Emits six monotone wall-clock forecasts at `H = (5, 15, 30, 60, 300, 900)` seconds for realized volatility, trade count, return, order-flow imbalance, and jump probability, anchored end-to-end to trailing `(vol_300s, rate_300s)` for 100% monotonicity by construction.
3. **Causal `RunAdapter` & Strategy Coupling:** Calibrates forecasts online strictly after each horizon elapses while keeping all 3.54M weights frozen, and couples to any external strategy signal in `[-1, 1]` without altering its directional sign.

## Highlights
- **Strict 5-Day-Gap Non-Overlapping Transfer (zero train-day refit):** Sweeps OFI 4/4 zero-shot (`+0.222, +0.180, +0.185, +0.113` vs. LightGBM `-0.006` at 5min), ranks 1st on 15s/60s returns (`+0.070, +0.059`), 1st on 5min/15min trade counts (`+0.881, +0.850`, tying LightGBM at 60s `+0.871`), 1st on 15min Jump AUROC (`0.738`), and ties LightGBM zero-shot on 15min volatility (`+0.621`). Causal `RunAdapter` boosts 15s/60s volatility online to `+0.742` and `+0.738`.
- **Cross-Market Transfer (5 Venues):** Improves zero-shot transfer over TickSSM v2.0.0 on all five venues, ranking 1st overall strictly zero-shot on live Polymarket CLOBs (`+0.418` vs. LightGBM `+0.350`) and 1st overall on Spot Crypto (`+0.480`).
- **24-Shard Futures (40.97M events):** New all-time highs on Jump-30s AUROC (`0.768`) and OFI-5s (`+0.254`).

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
    repo_id = f"{username}/TickSSM-v3-3.5M"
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
            commit_message="Upload TickSSM-v3-3.5M pretrained weights and model card",
        )
    print(f"Uploaded successfully to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
