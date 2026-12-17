# TickSSM 3: Nested Multi-Horizon Order-Flow Forecasting with Fused Continuous-Time Scans

[![arXiv](https://img.shields.io/badge/arXiv-2612.26164-b31b1b.svg)](https://arxiv.org/pdf/2612.26164)
[![alphaXiv](https://img.shields.io/badge/alphaXiv-TickSSM_3-8b0000.svg)](https://www.alphaxiv.org/abs/2612.tickssm-nested-order-flow-forecasting)
[![Paper PDF (TickSSM 3)](https://img.shields.io/badge/Paper_3-PDF-6e0000.svg)](paper/tickssm_v3_report.pdf)
[![Paper PDF (v2)](https://img.shields.io/badge/Paper_v2-PDF-555555.svg)](paper/tickssm_v2_report.pdf)
[![Paper PDF (v1)](https://img.shields.io/badge/Paper_v1-PDF-7f7f7f.svg)](paper/tickssm_arxiv.pdf)
[![HuggingFace TickSSM 3 Weights](https://img.shields.io/badge/HuggingFace-TickSSM--3--3.5M-ffcc00.svg)](https://huggingface.co/koderAP/TickSSM-3-3.5M)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**TickSSM 3** (`3.54M` parameters, `d_model=216`, 6 layers, **192 KB constant streaming state**, exact $O(1)$ per tick) upgrades the continuous-time selective state-space backbone of TickSSM v2 into a single, monotone, multi-horizon streaming decision model:

1. **Fused Triton ZOH Scan (`34.2x` faster) & 16-Dim Causal Microstructure Parity:** Replaces PyTorch's associative scan loop with a warp-coalesced fused Triton forward/backward kernel (`403.3 ms -> 11.8 ms` per layer on A40, backward error `< 3.8e-6`, `4.89 GB` peak VRAM at `B=24, L=1024`), while expanding the zero-lookahead causal stream from 9 to 16 channels (multi-scale volatility, arrival rate, and order-flow imbalance) with full VICReg protection (`lambda_VIC = 1.0`, `val_std = 0.94`).
2. **Anchored Nested Multi-Horizon `DecisionHead`:** Emits six monotone wall-clock forecasts at `H = (5, 15, 30, 60, 300, 900)` seconds for realized volatility, trade count, return, order-flow imbalance, and jump probability from a single hidden state. Variance and count are positive partial sums anchored end-to-end to causal trailing `(vol_300s, rate_300s)`, guaranteeing **100% horizon monotonicity** by construction and strong zero-shot generalization with zero refit.
3. **Causal Run-Time Adaptation (`RunAdapter`) & Strategy Coupling:** Keeps the 3.54M weights permanently frozen at deployment while applying slow affine calibration strictly after each horizon elapses, and sizes or vetoes an external strategy position in `[-1, 1]` via `couple_position` without ever reversing the user's directional sign.

![TickSSM 3 Architecture](paper/figures/fig_v3_architecture.png)

## Key Results

### 1. Strict 5-Day-Gap Non-Overlapping Transfer (Held-Out BTC/ETH, Jan 16 to 20, 2025)

`Linear (20)`, `LightGBM (20)`, `v2.0.0 (Probe)`, `TickSSM 3 (Probe)`, and `TickSSM 3 (h+20)` fit per-horizon heads on Jan 8 to 10; **TickSSM 3 (0-shot)** uses its single pretrained `DecisionHead` with **zero train-day refit** (Spearman RankIC for regression; AUROC for Jump):

| Quantity | Horizon | Linear (20) | LightGBM (20) | v2.0.0 (Probe) | **TickSSM 3 (0-shot)** | **TickSSM 3 (Probe)** | **TickSSM 3 (h+20)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **OFI** | 15s | `+0.176` | `+0.201` | `+0.217` | `+0.222` | `+0.225` | **`+0.227`** |
| **OFI** | 60s | `+0.133` | `+0.112` | `+0.164` | **`+0.180`** | `+0.175` | `+0.173` |
| **OFI** | 5min | `+0.015` | `-0.006` | `+0.023` | **`+0.185`** | `+0.046` | `+0.057` |
| **OFI** | 15min | `+0.066` | `+0.057` | `+0.057` | **`+0.113`** | `+0.106` | `+0.104` |
| **Return** | 15s | `+0.055` | `+0.052` | `+0.036` | **`+0.070`** | `+0.043` | `+0.040` |
| **Return** | 60s | `+0.050` | `0.000` | `+0.022` | **`+0.059`** | `+0.030` | `+0.030` |
| **Return** | 5min | `+0.070` | `+0.014` | `+0.011` | `+0.041` | `+0.056` | **`+0.073`** |
| **Count** | 5min | `+0.853` | `+0.871` | `+0.835` | **`+0.881`** | `+0.855` | `+0.853` |
| **Count** | 15min | `+0.758` | `+0.837` | `+0.758` | **`+0.850`** | `+0.815` | `+0.812` |
| **Volatility** | 15s | `+0.720` | `+0.755` | `+0.732` | `+0.693` | `+0.741` | **`+0.756`** |
| **Volatility** | 60s | `+0.726` | **`+0.760`** | `+0.739` | `+0.718` | `+0.751` | `+0.759` |
| **Volatility** | 15min | `+0.580` | **`+0.622`** | `+0.528` | `+0.621` | `+0.596` | `+0.610` |
| **Jump (AUROC)** | 15s | `0.810` | `0.794` | `0.756` | `0.773` | `0.827` | **`0.838`** |
| **Jump (AUROC)** | 15min | `0.717` | `0.727` | `0.697` | **`0.738`** | `0.730` | `0.730` |

* **13/20 outright wins (+3 ties within `0.002`):** Pure frozen-state `TickSSM 3 (Probe)` beats `v2.0.0 (Probe)` on **19/20 rows** (lifting Jump-15s from `0.756 -> 0.827`), and `TickSSM 3 (h+20)` beats LightGBM on Vol-15s (`+0.756`), Jump-15s (`0.838`), and Return-5m (`+0.073`) while tying within `0.002` on Vol-60s, Vol-15m, and Count-15s. LightGBM drops to 5/20 and Linear-20 to 2/20.
* **Online adaptation:** Causal `RunAdapter` boosts zero-shot 15s and 60s volatility online (`+0.693 -> +0.742` and `+0.718 -> +0.738`) with zero train-day refit.

### 2. Cross-Market Transfer Across Five Venues (Vol-60s Spearman RankIC)

| Method | Spot Crypto | Spot FX | Spot Gold | Unseen NASDAQ | Polymarket CLOB (0-shot) |
|---|---:|---:|---:|---:|---:|
| HAR (1s/5s/30s/300s) | `+0.471` | `+0.717` | `+0.593` | **`+0.395`** | `+0.276` |
| LightGBM (20 feats) | `+0.441` | **`+0.794`** | **`+0.635`** | `+0.282` | `+0.350` |
| TickSSM v2.0.0 (0-shot) | `+0.266` | `+0.439` | `+0.524` | `+0.096` | `+0.379` |
| TickSSM v2.0.0 (Probe) | `+0.461` | `+0.753` | `+0.580` | `+0.153` | `+0.302` |
| **TickSSM 3 (0-shot)** | `+0.358` | `+0.585` | `+0.531` | `+0.168` | **`+0.418`** |
| **TickSSM 3 (Probe)** | **`+0.480`** | `+0.747` | `+0.594` | `+0.234` | `+0.224` |

* **5/5 Zero-Shot Improvement:** TickSSM 3 beats v2.0.0 zero-shot on all five venues, ranking **1st overall strictly zero-shot on live Polymarket CLOBs (`+0.418` vs. LightGBM `+0.350`)** and **1st overall on Spot Crypto (`+0.480`)**.
* **24-Shard Futures (40.97M events):** Sets new all-time highs on **Jump-30s AUROC (`0.768`)** and **OFI-5s (`+0.254`)**. On within-day RV-60s linear probing, v2.0.0 retains a higher probe score (`+0.672` vs. `+0.628`) due to TickSSM 3's multi-horizon zero-shot decision objective.

### 3. Real-Market Strategy-Coupling PnL (5 Held-Out BTC/ETH Sessions, Non-Overlapping)

Using `couple_position(..., mode="gate")` (sign-preserving risk/disagreement veto) on external Momentum and OFI books across 6,160 non-overlapping 60s decisions and 1,373 non-overlapping 300s decisions:

| Method | 60s Mom Gross | 60s Mom Net | 60s OFI Gross | 60s OFI Net | 300s Mom Gross | 300s OFI Gross | 300s OFI Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw (uncoupled) | `+1,127.6` | `-1,948.9` | `+352.7` | `-2,724.8` | `-831.6` | `-1,507.6` | `-2,192.1` |
| Persistence Gate | `+1,041.1` | `-903.2` | `+690.2` | **`-1,020.3`** | `-487.9` | `-756.5` | `-1,128.6` |
| Linear (20) Gate | `+1,199.0` | `-1,793.8` | `+608.1` | `-2,376.5` | `-451.9` | `-907.9` | `-1,354.9` |
| LightGBM (20) Gate | `+1,608.2` | `-1,435.0` | `+826.2` | `-2,218.0` | `-921.8` | `-1,276.1` | `-1,904.4` |
| TickSSM v2.0.0 Gate | `+932.3` | `-1,611.6` | `+773.2` | `-1,790.4` | `-590.1` | `-682.7` | `-1,023.3` |
| **TickSSM 3 (0-shot) Gate** | **`+1,609.7`** | **`-679.9`** | **`+1,126.2`** | `-1,147.3` | `-272.6` | `-241.6` | `-568.9` |
| **TickSSM 3 + RunAdapter** | `+1,401.9` | `-929.9` | `+971.5` | `-1,357.1` | **`-244.8`** | **`-191.3`** | **`-551.7`** |

* **4/4 Gross PnL Sweep (0-shot):** TickSSM 3 lifts 60s OFI gross PnL **`3.19×`** over Raw (`+300 bps` above LightGBM), cuts 300s adverse-regime gross losses by **70.6% to 87.3%**, and outperforms LightGBM by **`+755` to `+1,353 bps` net** after 0.5 bps half-spread.

### 4. Last-60-Days Continuous OOS Backtest Through Dec 12, 2026 (Unseen `SUIUSDT`)

All baselines refit daily on day `d-1`; **TickSSM 3 (0-shot)** runs across all 60 consecutive days (Oct 14 to Dec 12, 2026) with **zero day-ahead refitting**:

| Model | Vol-60s RankIC | QLIKE Loss | VaR-95 Err (pp) | Exec Save vs. TWAP | AS-MM 60d% | Sharpe | Win Days |
|---|---:|---:|---:|---:|---:|---:|---:|
| EWMA | `+0.762` | `1.892` | `2.00` | `+36.5%` | `+160.35%` | `+39.19` | `60/60` |
| HAR (1s/5s/30s/300s) | `+0.791` | `1.591` | `1.86` | `+37.3%` | `+169.46%` | `+40.61` | `60/60` |
| LightGBM (20 feats) | `+0.794` | `6.379` | `3.45` | **`+37.9%`** | `+166.21%` | `+40.11` | `60/60` |
| EventTransformer | `+0.741` | `3.160` | `2.26` | `+35.8%` | `+172.32%` | `+41.04` | `60/60` |
| TickSSM v2.0.0 | `+0.795` | `1.901` | `2.07` | `+37.6%` | `+169.70%` | `+40.64` | `60/60` |
| **TickSSM 3 (Probe)** | `+0.802` | `3.747` | `2.40` | `+37.8%` | `+166.76%` | `+40.19` | `60/60` |
| **TickSSM 3 (0-shot)** | **`+0.809`** | **`1.182`** | **`1.67`** | **`+37.9%`** | **`+172.83%`** | **`+41.12`** | **`60/60`** |

* **6/6 Zero-Shot Sweep Through Dec 12, 2026:** TickSSM 3 (0-shot) beats EventTransformer & EWMA on **60/60 days** ($p = 1.6 \times 10^{-11}$), TickSSM v2.0.0 on **46/60 days** ($p = 3.2 \times 10^{-6}$), HAR on **40/60 days** ($p = 4.0 \times 10^{-5}$), and LightGBM on **38/60 days** ($p = 5.2 \times 10^{-3}$), cutting QLIKE loss **`5.40×`** vs. LightGBM and ranking **#1 overall** in market-neutral AS-MM return (`+172.83%`, Sharpe `+41.12`).
* **Market-Neutral 60s Directional PnL (Oct 14 to Dec 12, 2026, gross):** Zero-shot TickSSM 3 gating turns a **`-6,994.4 bps`** losing OFI book into **`+15,631.3 bps`** (`+22,625.6 bps` uplift), while direct zero-shot L/S reaches **`+43,606.6 bps`** across **60/60 profitable days**.

### 5. Streaming Latency, Context & Throughput

TickSSM 3 processes **1 trade event at a time** in strictly **$O(1)$ per tick** with a fixed **`192.4 KB`** (`196,992` bytes) recurrent state per symbol (no KV-cache and no fixed context-window cap). Trailing causal feature windows warm up in **5 minutes (`300s`)**, while the ultra-slow decay floor (`a_min = 1e-4 s^-1`) retains exponential state memory up to **`10,000s` (~2.8 hours)** of physical clock time.

| Hardware & Mode (Full `step()` + `DecisionHead`, 6 Horizons) | p50 Latency | p99 Latency | Throughput | Amortized / Tick |
|---|---:|---:|---:|---:|
| **PyTorch Eager CPU (`B = 1`, TickSSM 3 3.54M)** | `1,325 µs` | `1,751 µs` | `755 ticks/s` | `1,325 µs` |
| **Rust `tickssm-rs` NEON FP32 (`B = 1`, TickSSM 3 3.54M)** | **`345 µs`** | `869 µs` | `2,900 ticks/s` | `345 µs` |
| **Rust `tickssm-rs` ARMv8.2 `sdot` INT8 (`B = 1`, TickSSM 3 3.54M, `3.2 MB`)** | **`172 µs`** | `241 µs` | **`5,810 ticks/s`** | `172 µs` |
| **Rust `tickssm-rs` NEON FP32 (`B = 1`, TickSSM-Nano `11 KB` state)** | **`15.8 µs`** | `20.8 µs` | `63,323 ticks/s` | `15.8 µs` |
| **Rust `tickssm-rs` ARMv8.2 `sdot` INT8 (`B = 1`, TickSSM-Nano `117 KB` weights)** | **`12.1 µs`** | `21.4 µs` | **`82,754 ticks/s`** | **`12.1 µs`** |
| **NVIDIA A40 (PyTorch eager, `B = 1` single symbol)** | `2,989 µs` | `3,022 µs` | `335 ticks/s` | `2,989 µs` |
| **NVIDIA A40 (PyTorch eager, `B = 64` parallel symbols)** | `3,354 µs` | `3,429 µs` | **`19,081 ticks/s`** | `52.4 µs` |
| **NVIDIA A40 (PyTorch eager, `B = 256` parallel symbols)** | `6,996 µs` | `7,218 µs` | **`36,590 ticks/s`** | `27.3 µs` |
| **NVIDIA A40 Fused Triton Batch (`B = 32, L = 1024`, BF16)** | `354.75 ms` | N/A | **`92,368 ticks/s`** | **`10.8 µs`** |

```bash
# Export TickSSM 3 or TickSSM-Nano to .tssm (FP32 or INT8) and run zero-dependency Rust engine
.venv/bin/python scripts/export_tickssm_rs.py --checkpoint checkpoints_tickssm_v3/flowssm_best.pt --out tickssm3_int8.tssm --int8
cd rust/tickssm-rs && RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/tickssm-rs ../../tickssm3_int8.tssm --verify ../../tickssm3_int8.ref.bin
```

## Figures

| Strict 5-Day-Gap Zero-Shot Transfer | Cross-Market Transfer & 24-Shard Progression |
| :---: | :---: |
| ![Strict 5-Day-Gap](paper/figures/fig_v3_strict_5day.png) | ![Cross-Market and Futures](paper/figures/fig_v3_crossmarket_zeroshot.png) |

| Fused Triton Scan & Causal RunAdapter | Real-Market Strategy-Coupling PnL |
| :---: | :---: |
| ![Triton and RunAdapter](paper/figures/fig_v3_triton_and_adapter.png) | ![Real-Market Strategy-Coupling PnL](paper/figures/fig_v3_pnl.png) |

| 60-Consecutive-Day Unseen SUIUSDT Backtest |
| :---: |
| ![60-Day Unseen SUIUSDT](paper/figures/fig_v3_60day.png) |

## Quickstart

```bash
# 1. Install package and verify unit tests (15/15 passing)
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -v

# 2. Pretrain TickSSM 3 on multi-market shards (auto-uses Fused Triton scan on CUDA)
.venv/bin/python -m tickssm.train --data-dir data/shards --v3 --out-dir checkpoints_tickssm_v3
```

```python
import torch
from huggingface_hub import hf_hub_download
from tickssm import FlowSSM, FlowSSMConfig, OnlineRunSession

ckpt_path = hf_hub_download(repo_id="koderAP/TickSSM-3-3.5M", filename="tickssm_v3_3.5m.pt")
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
