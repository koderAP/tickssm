"""Generate 3 additional publication-grade MC-JEPA/NeurIPS-style vector figures for TickSSM v2:
  1. fig_futures_24shard_dist.{pdf,png}: 24-shard paired scatter (v2 vs HAR/EventTfm) + category profile
  2. fig_crossmarket_5venue.{pdf,png}:   5-venue cross-market transfer + unsupervised ||beta(h_t)||_2
  3. fig_streaming_efficiency.{pdf,png}: 24-shard economic Pareto frontier + O(1) vs O(L) state scaling
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E2E2E2", linewidth=0.6, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def make_fig_futures_24shard_dist() -> None:
    comp = json.loads((RES_DIR / "tickssm_v2_comprehensive.json").read_text())

    # Panel (a): Paired 24-shard scatter of RV-60s Pearson IC: TickSSM v2 vs HAR
    sym_colors = {"BTCUSDT": "#1F77B4", "SUIUSDT": "#D95F02", "SOLUSDT": "#2CA02C"}
    sym_markers = {"BTCUSDT": "o", "SUIUSDT": "s", "SOLUSDT": "^"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.45), dpi=300)

    all_x, all_y = [], []
    for sym, shards in comp["futures_24"].items():
        xs = [s["models"]["har"]["fut_rv_60s_bps"]["ic"] for s in shards]
        ys = [s["models"]["tickssm_v22_full"]["fut_rv_60s_bps"]["ic"] for s in shards]
        all_x.extend(xs)
        all_y.extend(ys)
        lbl = f"{sym} (unseen)" if sym != "BTCUSDT" else f"{sym} (OOT)"
        ax1.scatter(xs, ys, s=40, color=sym_colors[sym], marker=sym_markers[sym],
                    edgecolor="#FFFFFF", linewidth=0.5, alpha=0.92, label=lbl, zorder=4)

    lo = min(min(all_x), min(all_y)) - 0.04
    hi = max(max(all_x), max(all_y)) + 0.04
    ax1.plot([lo, hi], [lo, hi], color="#666666", lw=1.0, ls="--", zorder=2)
    ax1.fill_between([lo, hi], [lo, hi], [hi, hi], color="#EEF5FC", alpha=0.45, zorder=1)
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("HAR RV-60s Pearson IC")
    ax1.set_ylabel("TickSSM v2 RV-60s Pearson IC")
    ax1.set_title("(a) Per-shard paired wins: 21/24 vs. HAR (p = 3.7e-5)", pad=8)
    style_ax(ax1)
    ax1.grid(axis="x", color="#E2E2E2", linewidth=0.6, zorder=0)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", framealpha=0.9)

    # Panel (b): Grouped multi-category bar profile across 6 core targets
    all_shards = [s for sl in comp["futures_24"].values() for s in sl]
    target_specs = [
        ("RV-10s", "fut_rv_10s_bps", "rank_ic"),
        ("RV-60s", "fut_rv_60s_bps", "rank_ic"),
        ("Jump-30s", "fut_jump_30s", "auroc"),
        ("Cnt-5s", "fut_log_count_5s", "rank_ic"),
        ("OFI-5s", "fut_ofi_5s", "rank_ic"),
        ("Ret-5s", "fut_ret_5s_bps", "rank_ic"),
    ]
    models_plot = [
        ("har", "HAR", "#2CA02C"),
        ("lightgbm", "LightGBM", "#9467BD"),
        ("transformer", "EventTfm", "#8C564B"),
        ("tickssm_v1", "TickSSM v1", "#D95F02"),
        ("tickssm_v22_full", "TickSSM v2", "#1F77B4"),
    ]
    x = np.arange(len(target_specs))
    w = 0.155
    for idx, (mkey, mlbl, mcol) in enumerate(models_plot):
        vals = []
        for _, tkey, met in target_specs:
            arr = [s["models"][mkey][tkey][met] for s in all_shards if not np.isnan(s["models"][mkey][tkey][met])]
            vals.append(float(np.mean(arr)))
        offset = (idx - 2) * w
        ec = "#111111" if mkey == "tickssm_v22_full" else "#444444"
        lw = 0.7 if mkey == "tickssm_v22_full" else 0.35
        ax2.bar(x + offset, vals, width=w, color=mcol, edgecolor=ec, linewidth=lw, label=mlbl, zorder=3)

    ax2.set_xticks(x)
    ax2.set_xticklabels([t[0] for t in target_specs])
    ax2.set_ylabel("RankIC / AUROC (24-shard mean)")
    ax2.set_ylim(0.0, 0.94)
    ax2.set_title("(b) Multi-category probing profile (40.97M events)", pad=8)
    style_ax(ax2)
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=7.2)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig_futures_24shard_dist.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_futures_24shard_dist.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("[saved] fig_futures_24shard_dist.{pdf,png}")


def make_fig_crossmarket_5venue() -> None:
    venues = ["Spot\nCrypto", "Spot\nFX", "Spot\nGold", "Unseen\nNASDAQ", "Polymarket\n(0-shot)"]
    # Exact verified numbers from Table 4 (tickssm_v2_comprehensive.json)
    data = {
        "HAR":                [0.448, 0.717, 0.593, 0.395, 0.276],
        "LightGBM":           [0.453, 0.794, 0.635, 0.244, 0.350],
        "TickSSM v1":         [0.342, 0.722, 0.540, 0.116, 0.300],
        "TickSSM v2 (0-shot)":[0.371, 0.684, 0.551, 0.121, 0.379],
        "TickSSM v2 (Probe)": [0.399, 0.753, 0.599, 0.153, 0.407],
    }
    colors = {
        "HAR":                "#2CA02C",
        "LightGBM":           "#9467BD",
        "TickSSM v1":         "#D95F02",
        "TickSSM v2 (0-shot)":"#6BAED6",
        "TickSSM v2 (Probe)": "#1F77B4",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.45), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(venues))
    w = 0.155
    for idx, (lbl, vals) in enumerate(data.items()):
        offset = (idx - 2) * w
        ec = "#111111" if "v2" in lbl else "#444444"
        lw = 0.65 if "v2" in lbl else 0.35
        ax1.bar(x + offset, vals, width=w, color=colors[lbl], edgecolor=ec, linewidth=lw, label=lbl, zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(venues)
    ax1.set_ylabel("Vol-60s Spearman RankIC")
    ax1.set_ylim(0.0, 0.90)
    ax1.set_title("(a) Cross-market transfer across five venues", pad=8)
    style_ax(ax1)
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=7.2)

    # Panel (b): Unsupervised Shock-Fragility ||beta(h_t)||_2 (Zero Labels)
    u_labels = ["24 Futures\nShards", "Spot FX\n(EURUSDT)", "Polymarket\nCLOB (0-shot)"]
    u_vals = [0.201, 0.215, 0.242]
    u_cols = ["#4A7BB7", "#2B8CBE", "#1F4E79"]
    ux = np.arange(len(u_labels))
    bars = ax2.bar(ux, u_vals, width=0.52, color=u_cols, edgecolor="#111111", linewidth=0.6, zorder=3)
    for b, v in zip(bars, u_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(ux)
    ax2.set_xticklabels(u_labels)
    ax2.set_ylabel(r"Mean $|\mathrm{RankIC}|$ with RV-60s (zero labels)")
    ax2.set_ylim(0.0, 0.30)
    ax2.set_title(r"(b) Label-free fragility $\|\beta(h_t)\|_2$", pad=8)
    style_ax(ax2)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig_crossmarket_5venue.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_crossmarket_5venue.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("[saved] fig_crossmarket_5venue.{pdf,png}")


def make_fig_streaming_efficiency() -> None:
    raw = json.loads((RES_DIR / "tickssm_v22_24shard_economic.json").read_text())
    econ = raw.get("summary", raw.get("overall", raw))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.35), dpi=300)

    # Panel (a): 24-Shard Institutional Economic Pareto Frontier (Exec Save vs Vol-Swap Sharpe)
    specs = [
        ("har", "HAR", "#2CA02C", "D", (-4, -14)),
        ("lightgbm", "LightGBM", "#9467BD", "^", (6, -4)),
        ("transformer", "EventTfm", "#8C564B", "s", (-48, 6)),
        ("tickssm_v1", "TickSSM v1", "#D95F02", "o", (-54, -13)),
        ("tickssm_v22", "TickSSM v2", "#1F77B4", "*", (-64, -15)),
    ]
    for mkey, lbl, col, mk, (dx, dy) in specs:
        ex = float(econ[mkey]["mean_exec_save_pct"])
        sh = float(econ[mkey]["mean_sharpe"])
        sz = 160 if mkey == "tickssm_v22" else 62
        ax1.scatter([ex], [sh], s=sz, color=col, marker=mk, edgecolor="#111111", linewidth=0.7, zorder=5)
        ax1.annotate(lbl, (ex, sh), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.0, fontweight="bold" if mkey == "tickssm_v22" else "normal", color="#1A1A1A")

    ax1.set_xlabel("Adaptive execution slippage saved vs. TWAP (%)")
    ax1.set_ylabel("Vol-Swap Sharpe ratio (24-shard mean)")
    ax1.set_xlim(20.5, 28.0)
    ax1.set_ylim(145.0, 285.0)
    ax1.set_title("(a) 24-shard institutional economic frontier", pad=8)
    style_ax(ax1)
    ax1.grid(axis="x", color="#E2E2E2", linewidth=0.6, zorder=0)

    # Panel (b): Streaming State Memory Footprint vs Context Length L (Exact formulas verified in paper)
    # TickSSM v2: 6 layers * (384*16 + 384*3) * 4 bytes = 175,104 bytes = 171 KB constant
    # EventTransformer (6 layers, d=192, K+V in fp32): 6 * 2 * L * 192 * 4 bytes = 9,216 * L bytes
    Ls = np.array([512, 1024, 2048, 4096, 8192, 16384, 32768], dtype=float)
    ssm_kb = np.full_like(Ls, 171.0)
    tfm_kb = (6 * 2 * Ls * 192 * 4) / 1024.0  # 4,608 KB at 512 -> 73,728 KB (72 MB) at 8192

    ax2.plot(Ls, tfm_kb / 1024.0, marker="s", color="#8C564B", lw=1.8, markersize=5.0, label=r"EventTransformer ($O(L)$ KV-cache)", zorder=4)
    ax2.plot(Ls, ssm_kb / 1024.0, marker="o", color="#1F77B4", lw=2.0, markersize=5.5, label=r"TickSSM v2 ($O(1)$, 171 KB constant)", zorder=5)
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks([512, 2048, 8192, 32768])
    ax2.set_xticklabels(["512", "2,048", "8,192", "32,768"])
    ax2.set_xlabel("Streaming context length $L$ (events)")
    ax2.set_ylabel("Inference state memory (MB, log scale)")
    ax2.set_ylim(0.08, 600.0)
    ax2.set_title("(b) Constant-memory streaming vs. KV-cache", pad=8)
    style_ax(ax2)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=7.6)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig_streaming_efficiency.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_streaming_efficiency.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("[saved] fig_streaming_efficiency.{pdf,png}")


if __name__ == "__main__":
    make_fig_futures_24shard_dist()
    make_fig_crossmarket_5venue()
    make_fig_streaming_efficiency()
