# TickSSM v2: Continuous-Time Selective State-Space Foundation Model for High-Frequency Order Flow

[![Paper PDF (v2)](https://img.shields.io/badge/Paper_v2-PDF-b31b1b.svg)](paper/tickssm_v2_report.pdf)
[![Paper PDF (v1)](https://img.shields.io/badge/Paper_v1-PDF-7f7f7f.svg)](paper/tickssm_arxiv.pdf)
[![HuggingFace v2 Weights](https://img.shields.io/badge/HuggingFace-TickSSM--v2--2.7M-ffcc00.svg)](https://huggingface.co/koderAP/TickSSM-v2-2.7M)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**TickSSM v2** is a strictly self-supervised continuous-time order-flow foundation model built on a $\Delta t$-conditioned **Selective State-Space Model (SSM)** with exact **unit-DC-gain Zero-Order Hold (ZOH)** discretization. Preserving the exact **$O(1)$ per-tick step** and **171 KB constant recurrent state** of v1 (`2.73M` parameters), TickSSM v2 introduces:

1. **9-Dimensional Scale-Invariant Causal Inputs & Ultra-Slow Decay Floor ($a_{\min} = 10^{-4}\text{ s}^{-1}$):** Normalizes instantaneous tick returns by trailing 300-second realized volatility and extends slow regime memory $50\times$ (up to $10{,}000\text{ s}$) across 63 inverse-square-root balanced multi-market shards (crypto futures, NASDAQ equities, spot FX, and spot gold).
2. **Clock-Time Summary Head (`+579` params):** Aligns frozen recurrent states directly to physical wall-clock horizons (`RV-10s`, `RV-60s`, `Count-5s`), enabling true zero-shot risk forecasting on sparse venues.
3. **Shock-Conditioned Market-JEPA:** Modulates multi-horizon latent predictions through state-dependent factor loadings $\beta(h_t)$ on detached exogenous window shocks during training (zero inference overhead), while $\|\beta(h_t)\|_2$ provides an interpretable label-free shock-fragility score.

![TickSSM v2 Architecture](paper/figures/fig1_architecture.png)

## Key Results

### 1. Multi-Category Probing Across 24 Futures Shards (40.97M Held-Out Events)

| Model | RV-10s | RV-60s | Jump-30s AUROC | Risk Avg | Cnt-5s | OFI-5s | Ret-5s | 7-Tgt Avg | RV-60s $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HAR (1s/5s/30s/300s) | `+0.622` | `+0.650` | `0.723` | `0.665` | `+0.660` | `+0.197` | `+0.033` | `0.413` | `+0.143` |
| LightGBM (20 feats) | `+0.642` | `+0.598` | `0.610` | `0.617` | **`+0.723`** | `+0.188` | `+0.124` | `0.416` | `-0.685` |
| EventTransformer (3.24M) | `+0.636` | `+0.635` | `0.627` | `0.633` | `+0.666` | `+0.217` | `+0.158` | `0.428` | `+0.094` |
| TickSSM v1 (2.73M) | **`+0.683`** | **`+0.675`** | `0.689` | `0.682` | `+0.721` | **`+0.246`** | **`+0.180`** | `0.463` | `+0.223` |
| **TickSSM v2 (2.73M)** | `+0.678` | `+0.672` | **`0.753`** | **`0.701`** | `+0.712` | `+0.239` | `+0.172` | **`0.468`** | **`+0.248`** |

* **RankMe Effective Rank:** `97.3 / 192` (collapse-free).
* **Direct Head-to-Head vs. Open-Source TSFMs (640 aligned 5s windows):** **TickSSM v2 (2.73M)** ranks **1st of all six models (`+0.212` Vol-60s IC, $R^2 = +0.04$)**, delivering **`3.37×`** higher IC than Kronos-small (24.7M, `+0.063`) and **`2.02×`** higher than Chronos-Bolt-Small (48M, `+0.105`).
* **Zero-Shot Live Polymarket CLOB Transfer:** Ranks **1st overall (`+0.407` RidgeCV, `+0.379` strictly zero-shot)** vs. LightGBM (`+0.350`) and HAR (`+0.276`, $R^2 = -8.88$).

### 2. Continuous 60-Consecutive-Day Out-of-Sample Backtest (Oct 1 to Nov 29, 2026, Unseen `SUIUSDT`)

| Model | Vol-60s RankIC | Pearson IC | QLIKE Loss | VaR-95 Err (pp) | Exec Save vs. TWAP |
|---|---:|---:|---:|---:|---:|
| EWMA | `+0.756` | `+0.405` | `2.521` | `1.92` | `+36.2%` |
| HAR (1s/5s/30s/300s) | `+0.787` | `+0.471` | `2.871` | `1.68` | `+39.6%` |
| LightGBM (20 feats) | `+0.793` | `+0.453` | `7.236` | `2.15` | `+40.1%` |
| EventTransformer | `+0.752` | `+0.450` | `3.184` | `1.84` | `+37.4%` |
| TickSSM v1 | `+0.796` | `+0.493` | `3.637` | `1.61` | `+40.3%` |
| **TickSSM v2** | **`+0.799`** | **`+0.506`** | **`2.300`** | **`1.49`** | **`+40.5%`** |

* Beats `EventTransformer` on **59/60 days** ($p = 4.2 \times 10^{-11}$) and HAR on **41/60 days** ($p = 2.7 \times 10^{-3}$), cuts QLIKE loss by **37%** vs. v1 and **`3.1×`** vs. LightGBM, and ranks 1st in 24-shard Vol-Swap Sharpe (`+264.9`).
* **Streaming Efficiency:** Exact $O(1)$ per-tick step with **171 KB constant state** (`4.46×` lower p50 / `7.30×` lower p99 CPU latency and `431×` smaller state than KV-cached `EventTransformer` at $L = 8{,}192$).

## Figures

| 60-Day Continuous Rolling OOS Backtest | TSFM Head-to-Head & Controlled Ablation |
| :---: | :---: |
| ![60-Day Continuous](paper/figures/fig2_60day_continuous.png) | ![TSFM and Ablation](paper/figures/fig3_tsfm_and_ablation.png) |

| 60-Day Market-Making Cumulative Excess Return | Qualitative Volatility Spike Trace |
| :---: | :---: |
| ![60-Day Excess PnL](paper/figures/fig5_60day_pnl.png) | ![Qualitative Volatility Spike Trace](paper/figures/fig4_qualitative_spike.png) |

## Quickstart

```bash
# 1. Build C++20 zero-lookahead binary sharder
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j

# 2. Install and verify unit tests (parallel == stateful == O(1) step equivalence)
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]" && .venv/bin/pytest -v

# 3. Live real-time O(1) streaming on Binance USD-M Futures (no API key required)
.venv/bin/python scripts/live_stream.py --checkpoint checkpoints_tickssm_v22/flowssm_best.pt --symbol BTCUSDT --seconds 60
```
