"""Upload pretrained TickSSM-v2-2.7M weights and Model Card to HuggingFace Hub."""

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
  - pytorch
library_name: pytorch
---

# TickSSM-v2-2.7M

**TickSSM v2** is a strictly self-supervised continuous-time order-flow foundation model built on a $\\Delta t$-conditioned Selective State-Space Model (SSM) with exact unit-DC-gain Zero-Order Hold (ZOH) discretization.

- **Paper:** [TickSSM v2 PDF](https://github.com/koderAP/tickssm/blob/v2/paper/tickssm_v2_report.pdf)
- **Code:** [github.com/koderAP/tickssm](https://github.com/koderAP/tickssm)
- **Parameters:** 2.73M (6 layers, $d_{\\text{model}} = 192$, $d_{\\text{state}} = 16$, $d_{\\text{conv}} = 4$, $a_{\\min} = 10^{-4}\\text{ s}^{-1}$)
- **Streaming State:** 171 KB constant, exact $O(1)$ per tick

## What Is New in TickSSM v2
1. **9-Dimensional Scale-Invariant Causal Inputs & Ultra-Slow Decay ($a_{\\min} = 10^{-4}\\text{ s}^{-1}$):** Normalizes instantaneous tick returns by trailing 300-second volatility and extends slow memory $50\\times$ across 63 inverse-square-root balanced multi-market shards (40 crypto futures, 3 NASDAQ equities, 10d Spot FX, 10d Spot Gold).
2. **Clock-Time Summary Head (+579 params):** Aligns frozen recurrent states directly to physical wall-clock horizons (`RV-10s`, `RV-60s`, `Count-5s`), enabling true zero-shot risk forecasting on sparse venues.
3. **Shock-Conditioned Market-JEPA:** Conditions multi-horizon latent predictions ($H \\in \\{16, 64, 192, 384\\}$) on detached exogenous window shocks through state-dependent factor loadings $\\beta(h_t)$ (discarded at inference for zero latency overhead).

## Highlights
- **24-Shard Futures (40.97M events):** 1st overall 7-target average (`0.468`), 1st Jump-30s AUROC (`0.753`), 1st RV-60s $R^2$ (`+0.248`), collapse-free `RankMe` effective rank (`97.3 / 192`).
- **Direct TSFM Head-to-Head (640 aligned 5s windows):** 1st of all six models (`+0.212` Vol-60s IC), $3.37\\times$ higher than Kronos-small (24.7M) and $2.02\\times$ higher than Chronos-Bolt-Small (48M).
- **Zero-Shot Live Polymarket CLOB:** 1st overall (`+0.407` RidgeCV, `+0.379` strictly zero-shot).
- **60-Consecutive-Day Continuous OOS Backtest (unseen `SUIUSDT`):** 1st RankIC (`+0.799`), beats `EventTransformer` on 59/60 days ($p = 4.2 \\times 10^{-11}$), cuts QLIKE loss by 37% vs. v1, and reduces adaptive execution slippage by `+40.5%` vs. TWAP.

## Quickstart
```python
import torch
from huggingface_hub import hf_hub_download
from tickssm import TickSSM, TickSSMConfig

ckpt_path = hf_hub_download(repo_id="{repo_id}", filename="tickssm_v2_2.7m.pt")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = TickSSM(TickSSMConfig.from_dict(ckpt["config"]))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Exact O(1) streaming inference (171 KB constant state)
states = model.init_states(batch_size=1, device=torch.device("cpu"))
x_t = torch.zeros(1, 9)       # 9-dim scale-invariant causal input
log_dt = torch.zeros(1, 1)
emb, states = model.step(x_t, log_dt, states)
zero_shot_risk = model.clock_summary_head(emb)  # [log1p(rv_10s), log1p(rv_60s), log_count_5s]
```
"""


def main() -> None:
    api = HfApi()
    me = api.whoami()
    username = me["name"]
    repo_id = f"{username}/TickSSM-v2-2.7M"
    print(f"Authenticated as HuggingFace user: {username} -> target repo: {repo_id}")

    ckpt_path = Path("checkpoints_tickssm_v22/flowssm_best.pt")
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
        torch.save(clean_ckpt, tmp_dir / "tickssm_v2_2.7m.pt")
        (tmp_dir / "README.md").write_text(MODEL_CARD.replace("{repo_id}", repo_id))
        api.upload_folder(
            folder_path=str(tmp_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload TickSSM-v2-2.7M pretrained weights and model card",
        )
    print(f"Uploaded successfully to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
