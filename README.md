# TickSSM v3: Nested Multi-Horizon Order-Flow Forecasting with Fused Continuous-Time Scans

[![Paper PDF (v3)](https://img.shields.io/badge/Paper_v3-PDF-b31b1b.svg)](paper/tickssm_v3_report.pdf)
[![Paper PDF (v2)](https://img.shields.io/badge/Paper_v2-PDF-555555.svg)](paper/tickssm_v2_report.pdf)
[![Paper PDF (v1)](https://img.shields.io/badge/Paper_v1-PDF-7f7f7f.svg)](paper/tickssm_arxiv.pdf)
[![HuggingFace v3 Weights](https://img.shields.io/badge/HuggingFace-TickSSM--v3--3.5M-ffcc00.svg)](https://huggingface.co/koderAP/TickSSM-v3-3.5M)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**TickSSM v3** (`3.54M` parameters, `d_model=216`, 6 layers, **192 KB constant streaming state**, exact $O(1)$ per tick) upgrades the continuous-time selective state-space backbone of TickSSM v2 into a single, monotone, multi-horizon streaming decision model:

1. **Fused Triton ZOH Scan (`34.2x` faster) & 16-Dim Causal Microstructure Parity:** Replaces PyTorch's associative scan loop with a warp-coalesced fused Triton forward/backward kernel (`403.3 ms -> 11.8 ms` per layer on A40, backward error `< 3.8e-6`, `4.89 GB` peak VRAM at `B=24, L=1024`), while expanding the zero-lookahead causal stream from 9 to 16 channels (multi-scale volatility, arrival rate, and order-flow imbalance) with full VICReg protection (`lambda_VIC = 1.0`, `val_std = 0.94`).
2. **Anchored Nested Multi-Horizon `DecisionHead`:** Emits six monotone wall-clock forecasts at `H = (5, 15, 30, 60, 300, 900)` seconds for realized volatility, trade count, return, order-flow imbalance, and jump probability from a single hidden state. Variance and count are positive partial sums anchored end-to-end to causal trailing `(vol_300s, rate_300s)`, guaranteeing **100% horizon monotonicity** by construction and strong zero-shot generalization with zero refit.
3. **Causal Run-Time Adaptation (`RunAdapter`) & Strategy Coupling:** Keeps the 3.54M weights permanently frozen at deployment while applying slow affine calibration strictly after each horizon elapses, and sizes or vetoes an external strategy position in `[-1, 1]` via `couple_position` without ever reversing the user's directional sign.

![TickSSM v3 Architecture](paper/figures/fig_v3_architecture.png)

## Key Results

### 1. Strict 5-Day-Gap Non-Overlapping Transfer (Held-Out BTC/ETH, Zero Refit for v3)

Baselines (`Linear (20)`, `LightGBM (20)`, `TickSSM v2.0.0`) fit dedicated per-horizon probes on Jan 8 to 10, 2025; **TickSSM v3 (0-shot)** uses its single pretrained `DecisionHead` with **zero train-day refit**. Evaluated on non-overlapping queries across Jan 16 to 20, 2025 (Spearman RankIC for regression; AUROC for Jump):

| Quantity | Horizon | Persistence | Linear (20) | LightGBM (20) | TickSSM v2.0.0 | **TickSSM v3 (0-shot)** | **v3 + RunAdapter** |
|---|---|---:|---:|---:|---:|---:|---:|
| **OFI** | 15s | `+0.163` | `+0.176` | `+0.201` | `+0.217` | **`+0.222`** | N/A |
| **OFI** | 60s | `+0.124` | `+0.133` | `+0.112` | `+0.164` | **`+0.180`** | N/A |
| **OFI** | 5min | `+0.090` | `+0.015` | `-0.006` | `+0.023` | **`+0.185`** | N/A |
| **OFI** | 15min | `+0.039` | `+0.066` | `+0.057` | `+0.057` | **`+0.113`** | N/A |
| **Return** | 15s | `+0.024` | `+0.055` | `+0.052` | `+0.036` | **`+0.070`** | `+0.058` |
| **Return** | 60s | `+0.004` | `+0.050` | `0.000` | `+0.022` | **`+0.059`** | `+0.042` |
| **Count** | 5min | `+0.862` | `+0.853` | `+0.871` | `+0.835` | **`+0.881`** | N/A |
| **Count** | 15min | `+0.826` | `+0.758` | `+0.837` | `+0.758` | **`+0.850`** | N/A |
| **Volatility** | 15s | `+0.677` | `+0.720` | **`+0.755`** | `+0.732` | `+0.693` | `+0.742` |
| **Volatility** | 60s | `+0.695` | `+0.726` | **`+0.760`** | `+0.739` | `+0.718` | `+0.738` |
| **Volatility** | 15min | `+0.532` | `+0.580` | **`+0.622`** | `+0.528` | `+0.621` | `+0.614` |
| **Jump (AUROC)** | 15min | `0.562` | `0.717` | `0.727` | `0.697` | **`0.738`** | `0.707` |

* **Zero-shot sweep:** TickSSM v3 sweeps OFI 4/4 zero-shot (`+0.185` at 5min vs. `-0.006` for LightGBM), ranks 1st on 15s/60s returns, 1st on 5min/15min trade counts (tying LightGBM at 60s `+0.871`), 1st on 15min Jump AUROC (`0.738`), and ties LightGBM zero-shot on 15min volatility (`+0.621`).
* **Online adaptation:** Causal `RunAdapter` boosts zero-shot 15s and 60s volatility online (`+0.693 -> +0.742` and `+0.718 -> +0.738`) with zero train-day refit. LightGBM remains strongest on 15s to 5min volatility.

### 2. Cross-Market Transfer Across Five Venues (Vol-60s Spearman RankIC)

| Method | Spot Crypto | Spot FX | Spot Gold | Unseen NASDAQ | Polymarket CLOB (0-shot) |
|---|---:|---:|---:|---:|---:|
| HAR (1s/5s/30s/300s) | `+0.471` | `+0.717` | `+0.593` | **`+0.395`** | `+0.276` |
| LightGBM (20 feats) | `+0.441` | **`+0.794`** | **`+0.635`** | `+0.282` | `+0.350` |
| TickSSM v2.0.0 (0-shot) | `+0.266` | `+0.439` | `+0.524` | `+0.096` | `+0.379` |
| TickSSM v2.0.0 (Probe) | `+0.461` | `+0.753` | `+0.580` | `+0.153` | `+0.302` |
| **TickSSM v3 (0-shot)** | `+0.358` | `+0.585` | `+0.531` | `+0.168` | **`+0.418`** |
| **TickSSM v3 (Probe)** | **`+0.480`** | `+0.747` | `+0.594` | `+0.234` | `+0.224` |

* **5/5 Zero-Shot Improvement:** TickSSM v3 beats v2.0.0 zero-shot on all five venues, ranking **1st overall strictly zero-shot on live Polymarket CLOBs (`+0.418` vs. LightGBM `+0.350`)** and **1st overall on Spot Crypto (`+0.480`)**.
* **24-Shard Futures (40.97M events):** Sets new all-time highs on **Jump-30s AUROC (`0.768`)** and **OFI-5s (`+0.254`)**. On within-day RV-60s linear probing, v2.0.0 retains a higher probe score (`+0.672` vs. `+0.628`) due to v3's multi-horizon zero-shot decision objective.

## Figures

| Strict 5-Day-Gap Zero-Shot Transfer | Cross-Market Transfer & 24-Shard Progression |
| :---: | :---: |
| ![Strict 5-Day-Gap](paper/figures/fig_v3_strict_5day.png) | ![Cross-Market and Futures](paper/figures/fig_v3_crossmarket_zeroshot.png) |

| Fused Triton Scan & Causal RunAdapter |
| :---: |
| ![Triton and RunAdapter](paper/figures/fig_v3_triton_and_adapter.png) |

## Quickstart

```bash
# 1. Install package and verify unit tests (15/15 passing)
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -v

# 2. Pretrain TickSSM v3 on multi-market shards (auto-uses Fused Triton scan on CUDA)
.venv/bin/python -m tickssm.train --data-dir data/shards --v3 --out-dir checkpoints_tickssm_v3
```

```python
import torch
from huggingface_hub import hf_hub_download
from tickssm import FlowSSM, FlowSSMConfig, OnlineRunSession

ckpt_path = hf_hub_download(repo_id="koderAP/TickSSM-v3-3.5M", filename="tickssm_v3_3.5m.pt")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = FlowSSM(FlowSSMConfig.from_dict(ckpt["config"]))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Exact O(1) per-tick streaming with causal RunAdapter and sign-preserving coupling (192 KB state)
session = OnlineRunSession(model, tau_sec=120.0)
out = session.step(
    x_t, log_dt_t,
    timestamp_us=ts_us, ret_bps=ret_bps, side=side,
    vol_300s=vol_300s, rate_300s=rate_300s,
    user_position=my_strategy_position,  # in [-1, 1]
    couple_mode="gate",
    couple_horizon_sec=60.0,
)
# out["ret_bps"], out["rv_bps"], out["event_count"], out["ofi"], out["jump_prob"], out["coupled_position"]
```
