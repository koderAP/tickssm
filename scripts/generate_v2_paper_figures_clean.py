"""Generate ultra-clean MC-JEPA / NeurIPS-style vector figures for TickSSM v2 paper.

Aesthetic standards (matching arXiv:2611.13572v1):
  - Pure white canvas, top/right spines removed, subtle horizontal gridlines
  - Clean serif typography (STIX / Times)
  - Horizontal top legends with frameon=False
  - Zero cluttered callout boxes, zero gaudy shading, zero en/em-dashes
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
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
    "legend.fontsize": 8.0,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})

# Muted academic palette (colorblind-safe, matching MC-JEPA)
PALETTE = {
    "tickssm_v22": "#1F77B4",   # Crisp deep blue (ours, highlighted)
    "tickssm_v1":  "#D95F02",   # Muted orange
    "har":         "#2CA02C",   # Muted green
    "lightgbm":    "#9467BD",   # Muted purple
    "transformer": "#8C564B",   # Muted brown
    "ewma":        "#7F7F7F",   # Neutral gray
}

LABELS = {
    "tickssm_v22": "TickSSM v2",
    "tickssm_v1":  "TickSSM v1",
    "har":         "HAR (1s/5s/30s/300s)",
    "lightgbm":    "LightGBM (20 feats)",
    "transformer": "EventTransformer",
    "ewma":        "EWMA",
}


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E2E2E2", linewidth=0.6, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def rolling_mean(arr: np.ndarray, w: int = 7) -> np.ndarray:
    out = np.empty_like(arr, dtype=float)
    for i in range(len(arr)):
        lo = max(0, i - w + 1)
        out[i] = float(np.mean(arr[lo : i + 1]))
    return out


def make_fig2_60day() -> None:
    d = json.loads((RES_DIR / "tickssm_v22_60day_continuous.json").read_text())
    daily = d["daily"]
    dates = [datetime.strptime(row["date"], "%Y-%m-%d") for row in daily]

    order = ["ewma", "transformer", "lightgbm", "har", "tickssm_v1", "tickssm_v22"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.35), dpi=300)

    for m in order:
        rics = np.array([row["models"][m]["rank_ic"] for row in daily], dtype=float)
        esav = np.array([row["models"][m]["exec_save_pct"] for row in daily], dtype=float)
        lw = 1.9 if m == "tickssm_v22" else 1.15
        ls = "-" if m in ("tickssm_v22", "tickssm_v1", "har") else ("--" if m == "lightgbm" else ":")
        alpha = 1.0 if m == "tickssm_v22" else 0.85
        z = 5 if m == "tickssm_v22" else 3

        ax1.plot(dates, rolling_mean(rics, 7), label=LABELS[m], color=PALETTE[m], lw=lw, ls=ls, alpha=alpha, zorder=z)
        cum_avg_esav = np.cumsum(esav) / np.arange(1, len(esav) + 1)
        ax2.plot(dates, cum_avg_esav, label=LABELS[m], color=PALETTE[m], lw=lw, ls=ls, alpha=alpha, zorder=z)

    for ax, title, ylabel in [
        (ax1, "(a) 7-day rolling Vol-60s RankIC", "Spearman RankIC"),
        (ax2, "(b) Cumulative average execution slippage reduction", "Mean slippage saved vs. TWAP (%)"),
    ]:
        style_ax(ax)
        ax.set_title(title, pad=8)
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.tick_params(axis="x", rotation=0)

    ax1.set_ylim(0.70, 0.87)
    # Auto-fit Panel (b) with generous headroom so no curve ever clips
    all_cum_max = max(float(np.max(np.cumsum([r["models"][m]["exec_save_pct"] for r in daily]) / np.arange(1, len(daily) + 1))) for m in order)
    all_cum_min = min(float(np.min(np.cumsum([r["models"][m]["exec_save_pct"] for r in daily]) / np.arange(1, len(daily) + 1))) for m in order)
    pad = (all_cum_max - all_cum_min) * 0.10
    ax2.set_ylim(max(0.0, all_cum_min - pad), all_cum_max + pad)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=6,
        frameon=False,
        columnspacing=1.2,
        handlelength=2.0,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(FIG_DIR / "fig2_60day_continuous.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_60day_continuous.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("[saved] fig2_60day_continuous.{pdf,png}")


def make_fig3_tsfm_and_ablation() -> None:
    tsfm = json.loads((RES_DIR / "tickssm_v2_tsfm_rankme_spike.json").read_text())["tsfm_v2_640w"]
    comp = json.loads((RES_DIR / "tickssm_v2_comprehensive.json").read_text())

    # Panel (a): Direct TSFM Head-to-Head on 640 aligned 5s windows
    # Exact verified values from tickssm_v2_tsfm_rankme_spike.json + tsfm_head_to_head.json
    v2_ic = float(np.mean([x["vol_ic"] for x in tsfm]))
    tsfm_items = [
        ("Kronos-small (24.7M)", 0.063, "#9E9E9E"),
        ("Chronos-Bolt-S (48M)", 0.105, "#9E9E9E"),
        ("TickSSM v1 (2.73M)", 0.161, "#D95F02"),
        ("EventTfm (3.24M)", 0.178, "#8C564B"),
        ("HAR (1s/5s/30s/300s)", 0.195, "#2CA02C"),
        ("TickSSM v2 (2.73M)", v2_ic, "#1F77B4"),
    ]

    # Panel (b): 24-shard controlled progression from tickssm_v2_comprehensive.json
    all_shards = []
    for sym_list in comp["futures_24"].values():
        all_shards.extend(sym_list)

    stages = [
        ("v1", "tickssm_v1"),
        ("+Scale-Inv\n& Multi-Mkt", "tickssm_v2_base"),
        ("+Clock-Time\nHead", "tickssm_v21_clk"),
        ("TickSSM v2\n(+Shock-JEPA)", "tickssm_v22_full"),
    ]
    jump_aucs = []
    rv60_r2s = []
    for _, key in stages:
        aucs = [s["models"][key]["fut_jump_30s"]["auroc"] for s in all_shards if not np.isnan(s["models"][key]["fut_jump_30s"]["auroc"])]
        r2s = [s["models"][key]["fut_rv_60s_bps"]["r2"] for s in all_shards]
        jump_aucs.append(float(np.mean(aucs)))
        rv60_r2s.append(float(np.mean(r2s)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.35), dpi=300)

    # Panel (a)
    names = [x[0] for x in tsfm_items]
    vals = [x[1] for x in tsfm_items]
    cols = [x[2] for x in tsfm_items]
    y_pos = np.arange(len(names))
    bars = ax1.barh(y_pos, vals, color=cols, height=0.58, edgecolor="#222222", linewidth=0.5, zorder=3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names)
    ax1.set_xlabel("Vol-60s Pearson IC (640 aligned 5s windows)")
    ax1.set_title("(a) Direct head-to-head vs. open-source TSFMs", pad=8)
    ax1.set_xlim(0.0, 0.255)
    style_ax(ax1)
    ax1.grid(axis="x", color="#E2E2E2", linewidth=0.6, zorder=0)
    ax1.grid(axis="y", visible=False)
    for bar, v in zip(bars, vals):
        ax1.text(v + 0.004, bar.get_y() + bar.get_height() / 2.0, f"+{v:.3f}", va="center", ha="left", fontsize=8.0)

    # Panel (b)
    x = np.arange(len(stages))
    ax2_r = ax2.twinx()
    l1 = ax2.plot(x, jump_aucs, marker="o", color="#1F77B4", lw=1.8, markersize=5.5, label="Jump-30s AUROC (left)", zorder=4)
    l2 = ax2_r.plot(x, rv60_r2s, marker="s", color="#D95F02", lw=1.8, ls="--", markersize=5.0, label="RV-60s R^2 (right)", zorder=4)

    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in stages])
    ax2.set_ylabel("Jump-30s AUROC", color="#1F77B4")
    ax2_r.set_ylabel(r"RV-60s $R^2$", color="#D95F02")
    ax2.set_ylim(0.675, 0.770)
    ax2_r.set_ylim(0.210, 0.260)
    ax2.set_title("(b) Controlled ablation across 24 futures shards", pad=8)
    style_ax(ax2)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#D95F02")
    ax2.spines["left"].set_color("#1F77B4")

    for xi, (ja, r2) in enumerate(zip(jump_aucs, rv60_r2s)):
        if xi == 0:
            ax2.text(xi, ja - 0.004, f"{ja:.3f}", ha="center", va="top", fontsize=7.6, color="#1F77B4")
            ax2_r.text(xi, r2 + 0.0025, f"+{r2:.3f}", ha="center", va="bottom", fontsize=7.6, color="#D95F02")
        else:
            ax2.text(xi, ja + 0.004, f"{ja:.3f}", ha="center", va="bottom", fontsize=7.6, color="#1F77B4")
            ax2_r.text(xi, r2 - 0.0035, f"+{r2:.3f}", ha="center", va="top", fontsize=7.6, color="#D95F02")

    lines = l1 + l2
    lbls = ["Jump-30s AUROC", r"RV-60s $R^2$"]
    ax2.legend(lines, lbls, loc="upper left", frameon=False, fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig3_tsfm_and_ablation.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_tsfm_and_ablation.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("[saved] fig3_tsfm_and_ablation.{pdf,png}")


def make_fig4_qualitative_spike() -> None:
    st = json.loads((RES_DIR / "tickssm_v2_tsfm_rankme_spike.json").read_text())["spike_trace"]
    t_min = np.asarray(st["minutes"], dtype=float)
    y_true = np.asarray(st["realized_rv"], dtype=float)
    y_v2 = np.asarray(st["v2_rv"], dtype=float)
    y_har = np.asarray(st["har_rv"], dtype=float)

    fig, ax = plt.subplots(figsize=(8.6, 2.75), dpi=300)
    ax.fill_between(t_min, 0, y_true, color="#D6E4F0", alpha=0.55, label="Realized 60s volatility", zorder=1)
    ax.plot(t_min, y_true, color="#7A9BB8", lw=0.8, zorder=2)
    ax.plot(t_min, y_har, color="#2CA02C", lw=1.15, ls="--", label="HAR (1s/5s/30s/300s)", zorder=3)
    ax.plot(t_min, y_v2, color="#1F77B4", lw=1.6, label="TickSSM v2", zorder=4)

    style_ax(ax)
    ax.set_xlabel("Elapsed time on held-out 2026-12-01 BTCUSDT window (minutes)")
    ax.set_ylabel("60s realized volatility (bps)")
    ax.set_xlim(float(t_min[0]), float(t_min[-1]))
    ax.set_ylim(0.0, float(np.percentile(y_true, 99.5)) * 1.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_qualitative_spike.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_qualitative_spike.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("[saved] fig4_qualitative_spike.{pdf,png}")


def make_fig5_60day_pnl() -> None:
    """MC-JEPA Figure 3-style cumulative excess return over Naive Constant-Spread MM (60 unbroken days)."""
    a = json.loads((RES_DIR / "tickssm_v22_60day_asmm.json").read_text())
    dates = [datetime.strptime(dt, "%Y-%m-%d") for dt in a["dates"]]
    naive = np.asarray(a["summary"]["naive_const"]["cum_ret_pct"], dtype=float)

    order = ["ewma", "har", "lightgbm", "transformer", "tickssm_v1", "tickssm_v22"]

    fig, ax = plt.subplots(figsize=(8.6, 3.15), dpi=300)
    for m in order:
        curve = np.asarray(a["summary"][m]["cum_ret_pct"], dtype=float) - naive
        lw = 2.0 if m == "tickssm_v22" else 1.2
        ls = "-" if m in ("tickssm_v22", "tickssm_v1", "har") else ("--" if m == "lightgbm" else ":")
        alpha = 1.0 if m == "tickssm_v22" else 0.88
        z = 5 if m == "tickssm_v22" else 3
        ax.plot(dates, curve, label=LABELS[m], color=PALETTE[m], lw=lw, ls=ls, alpha=alpha, zorder=z)

    style_ax(ax)
    ax.axhline(0.0, color="#555555", lw=0.7, ls="-", zorder=1)
    ax.set_ylabel("Cumulative excess return (%)")
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.set_ylim(-2.0, 65.0)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=6,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.9,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_60day_pnl.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_60day_pnl.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("[saved] fig5_60day_pnl.{pdf,png}")


if __name__ == "__main__":
    make_fig2_60day()
    make_fig3_tsfm_and_ablation()
    make_fig4_qualitative_spike()
    make_fig5_60day_pnl()
