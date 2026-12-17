"""Upload pretrained TickSSM-Nano-140K weights, Rust .tssm binaries, and Model Card to HuggingFace Hub."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfApi

from scripts.export_tickssm_rs import export_model
from tickssm.eval_probes import load_pretrained_model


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
  - rust
  - int8
  - fpga
  - pytorch
  - arxiv:2612.26164
library_name: pytorch
---

# TickSSM-Nano (140K)

[![arXiv](https://img.shields.io/badge/arXiv-2612.26164-b31b1b.svg)](https://arxiv.org/pdf/2612.26164)
[![GitHub](https://img.shields.io/badge/GitHub-tickssm-24292e.svg)](https://github.com/koderAP/tickssm)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/koderAP/tickssm/blob/main/LICENSE)

**TickSSM-Nano** is a `140,138`-parameter ultra-low-latency continuous-time order-flow foundation model ($d_{\\text{model}} = 64$, 2 ZOH Selective SSM layers, $d_{\\text{state}} = 8$, 16-dim causal stream) engineered for **sub-15-microsecond single-core CPU inference (`12.1 us` p50 / `12.6 us` p99, `82,474 ticks/s`)** in zero-dependency Rust (`tickssm-rs`) and **sub-microsecond on-chip FPGA deployment** (`117 KB` INT8 weights, `11.0 KB` FP32 / `5.5 KB` FP16 constant state).

## Highlights (Same Benchmarks as TickSSM 3, `25x` Fewer Parameters)
- **Last 60 Consecutive Days Through Dec 12, 2026 (Unseen `SUIUSDT`, 15M Events, Zero Day-Ahead Refit):**
  - **Vol-60s RankIC:** **`+0.799`** (0-shot) / **`+0.805`** (Probe) — beats EWMA (`+0.762`), EventTransformer (`+0.741`), HAR (`+0.791`), LightGBM (`+0.794`), and TickSSM v2.0.0 (`+0.795`) strictly zero-shot!
  - **QLIKE Loss:** **`1.040`** (all-time best overall, `6.13x` lower than LightGBM `6.379` and lower than 3.54M TickSSM 3 `1.182`)!
  - **95% VaR Calibration Error:** **`1.43 pp`** (all-time best overall, `2.41x` lower than LightGBM `3.45 pp`)!
  - **Market-Neutral PnL:** AS-MM `+161.34%` (0-shot) / `+166.35%` (Probe, Sharpe `+40.13`, 60/60 profitable days); zero-shot Gated OFI flips `-6,994.4 bps` Raw OFI into **`+7,509.2 bps`** (`+14,503.6 bps` uplift).
- **Strict 5-Day-Gap Non-Overlapping Transfer (Held-Out BTC/ETH):**
  - **Jump-15s AUROC:** **`0.853`** (`H+20`) / **`0.833`** (`Probe`) — new all-time high across all models!
  - **OFI 4/4 Sweep:** `15s +0.231`, `60s +0.188`, `5m +0.163`, **`15m +0.168`** (all-time high, `3x` LightGBM)!
  - **300s Momentum Adverse-Regime Strategy Coupling (0-shot):** Cuts gross loss by **`86.6%`** (`-831.6 -> -111.6 bps`, saving `+1,042.8 bps` net vs. LightGBM `-1,551.9 bps`)!

## Included Files
- `tickssm_nano_140k.pt` — Clean PyTorch checkpoint (no optimizer state)
- `tickssm_nano_fp32.tssm` (`397 KB`) — Zero-dependency Rust `tickssm-rs` FP32 binary (`16.0 us` p50, `0.999983` cosine)
- `tickssm_nano_int8.tssm` (`117 KB`) — Zero-dependency Rust `tickssm-rs` ARMv8.2 `sdot` INT8 binary (`12.1 us` p50 / `12.6 us` p99, `0.999913` cosine)
- `config.json` — Model configuration
"""


def main() -> None:
    api = HfApi()
    me = api.whoami()
    username = me["name"]
    repo_id = f"{username}/TickSSM-Nano-140K"
    print(f"Authenticated as {username} -> target repo: {repo_id}")

    ckpt_path = Path("checkpoints_tickssm_nano/flowssm_best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, _ = load_pretrained_model(ckpt, torch.device("cpu"))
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
        torch.save(clean_ckpt, tmp_dir / "tickssm_nano_140k.pt")
        export_model(model, tmp_dir / "tickssm_nano_fp32.tssm", quant_int8=False, write_ref=False)
        export_model(model, tmp_dir / "tickssm_nano_int8.tssm", quant_int8=True, write_ref=False)
        (tmp_dir / "README.md").write_text(MODEL_CARD)
        api.upload_folder(
            folder_path=str(tmp_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Release TickSSM-Nano-140K weights, Rust .tssm binaries, and Model Card",
        )
    print(f"Uploaded successfully to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
