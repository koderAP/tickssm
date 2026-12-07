"""Generate publication-grade Kronos/TickSSM-style vector architecture diagram for TickSSM v2.

Left panel:  Continuous-Time Unit-DC-Gain ZOH Selective SSM Block (a_min=1e-4 + outer Regime-Skip).
Right panel: Self-Supervised Multi-Horizon Pretraining (MTPP + Shock-Conditioned Market-JEPA +
             Clock-Time Summary Head + VICReg) over 12-dim scale-invariant causal event tokens.
Outputs both vector PDF and high-DPI PNG to paper/figures/fig1_architecture.{pdf,png}.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "pdf.fonttype": 42,
    }
)


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str,
    lw: float = 1.4,
    fontsize: float = 9.0,
    bold: bool = False,
    rounding: float = 0.14,
    ls: str = "-",
    zorder: int = 3,
    text_color: str = "#111111",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=text_color,
            zorder=zorder + 1,
            linespacing=1.18,
        )


def arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#222222",
    lw: float = 1.3,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    a = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(a)


def draw_irregular_trades(ax: plt.Axes, x0: float, y0: float, width: float, height: float) -> None:
    """Mini irregular trade-arrival impulse chart (green=buy, red=sell)."""
    ax.plot([x0, x0 + width], [y0 + height * 0.48, y0 + height * 0.48], color="#333333", lw=1.0, zorder=3)
    xs = np.array([0.04, 0.09, 0.13, 0.17, 0.30, 0.35, 0.39, 0.56, 0.60, 0.63, 0.67, 0.71, 0.85, 0.93])
    heights = np.array([0.38, 0.25, -0.32, 0.44, -0.22, -0.38, 0.28, 0.46, 0.34, -0.40, 0.30, 0.22, -0.35, 0.26])
    base = y0 + height * 0.48
    for frac, hval in zip(xs, heights):
        col = "#2E9E46" if hval > 0 else "#D63636"
        bx = x0 + frac * width
        bh = hval * height * 0.95
        ax.bar(
            bx,
            bh,
            width=width * 0.032,
            bottom=base,
            color=col,
            edgecolor="#222222",
            linewidth=0.45,
            zorder=4,
        )


def v2_badge(ax: plt.Axes, x: float, y: float, label: str = "v2") -> None:
    """Small understated publication pill badge highlighting v2 upgrades."""
    patch = FancyBboxPatch(
        (x, y),
        0.34,
        0.18,
        boxstyle="round,pad=0.015,rounding_size=0.07",
        facecolor="#1F4E79",
        edgecolor="#143352",
        linewidth=0.7,
        zorder=7,
    )
    ax.add_patch(patch)
    ax.text(x + 0.17, y + 0.09, label, ha="center", va="center", fontsize=6.6, fontweight="bold", color="#FFFFFF", zorder=8)


def build_v2_architecture_figure() -> None:
    fig, ax = plt.subplots(figsize=(13.4, 5.7))
    ax.set_xlim(0.0, 13.4)
    ax.set_ylim(0.0, 5.7)
    ax.axis("off")

    # =========================================================================
    # VERTICAL DASHED DIVIDER
    # =========================================================================
    ax.plot([4.38, 4.38], [0.18, 5.42], color="#222222", lw=1.8, ls=(0, (6, 4)), zorder=2)

    # Panel headers
    ax.text(2.16, 5.42, "Continuous-Time ZOH SSM Block", ha="center", va="center", fontsize=12.5, fontweight="bold")
    ax.text(8.95, 5.42, "Self-Supervised Multi-Horizon Pretraining", ha="center", va="center", fontsize=12.5, fontweight="bold")

    # =========================================================================
    # LEFT PANEL: Continuous-Time Unit-DC-Gain ZOH Selective SSM Block (v2)
    # =========================================================================
    draw_irregular_trades(ax, 0.55, 4.50, 3.22, 0.64)
    ax.text(
        2.16,
        4.34,
        r"9-dim Scale-Invariant Stream $x_i = (\Delta t_i, m_i, \tilde{r}_i, \sigma_{30\mathrm{s}}, \sigma_{300\mathrm{s}})$",
        ha="center",
        va="center",
        fontsize=7.9,
        color="#333333",
    )
    arrow(ax, 2.16, 4.20, 2.16, 3.92, lw=1.5)

    # Outer block container
    box(ax, 0.32, 0.72, 3.68, 3.20, "", fc="#F9FBFF", ec="#4A6FA5", lw=1.2, rounding=0.18, zorder=1)

    # Step 1: RMSNorm + Gated Linear + Conv1D
    box(ax, 0.56, 3.26, 3.20, 0.50, "RMSNorm  +  Gated Linear  +  Causal Conv1D", fc="#FCE8D5", ec="#B86B2B", fontsize=8.4, bold=True)
    arrow(ax, 1.55, 3.24, 1.55, 2.94)
    arrow(ax, 3.30, 3.24, 3.30, 1.44, color="#666666", ls="--")
    ax.text(3.56, 2.38, r"Gate $z_i$", ha="center", va="center", fontsize=7.8, color="#555555", rotation=90)

    # Step 2: Physical Δt-conditioned Discretization (a_min = 1e-4)
    box(
        ax,
        0.52,
        2.32,
        2.52,
        0.60,
        r"$\Delta_i^{\mathrm{eff}} = \mathrm{softplus}(W_\Delta \tilde{x}_i + w_t \log(1{+}\Delta t_i/\tau_0))$"
        + "\n"
        + r"$a_i = \exp(-\Delta_i^{\mathrm{eff}} \odot e^{A_{\log}}),\;\; a_{\min}{=}10^{-4}\mathrm{s}^{-1}$",
        fc="#D6F5F0",
        ec="#1F4E79",
        lw=1.45,
        fontsize=7.2,
    )
    v2_badge(ax, 2.68, 2.82)
    arrow(ax, 1.78, 2.30, 1.78, 2.02)

    # Step 3: Exact Unit-DC-Gain ZOH Recurrence
    box(
        ax,
        0.52,
        1.40,
        2.52,
        0.60,
        "Unit-DC-Gain ZOH Recurrence\n" + r"$s_i = a_i \odot s_{i-1} + (1 - a_i) \odot (\tilde{x}_i \otimes B_i)$",
        fc="#DCF2D4",
        ec="#3C8D3E",
        fontsize=7.7,
        bold=True,
    )
    arrow(ax, 1.78, 1.38, 1.78, 1.12)

    # Step 4: Output projection + Gating
    box(
        ax,
        0.56,
        0.80,
        3.20,
        0.34,
        r"$y_i = (C_i s_i + D \odot \tilde{x}_i) \odot \mathrm{SiLU}(z_i) + x_i$",
        fc="#E7EBF8",
        ec="#4A6FA5",
        lw=1.2,
        fontsize=8.0,
    )

    # Bottom dual-mode badges
    box(ax, 0.32, 0.14, 1.76, 0.42, "Train: Parallel Scan\n" + r"$O(\log L)$ depth (bf16/fp32)", fc="#FFF3CC", ec="#B8860B", fontsize=7.5, rounding=0.10)
    box(ax, 2.24, 0.14, 1.76, 0.42, "Infer: Streaming Step\n" + r"$O(1)$ / tick (171 KB)", fc="#D9ECFF", ec="#1D6FA5", fontsize=7.5, rounding=0.10)
    arrow(ax, 1.20, 0.72, 1.20, 0.58, color="#8A6D0B", lw=1.1)
    arrow(ax, 3.12, 0.72, 3.12, 0.58, color="#1D6FA5", lw=1.1)

    # =========================================================================
    # RIGHT PANEL: Self-Supervised Multi-Horizon Pretraining (TickSSM v2)
    # =========================================================================
    # Legend box in top-right (dashed teal Kronos style)
    box(ax, 9.75, 3.82, 3.42, 1.28, "", fc="#F9FDFC", ec="#1F7A70", lw=1.3, ls=(0, (5, 3)), rounding=0.16, zorder=2)
    box(ax, 9.90, 4.70, 0.34, 0.26, "", fc="#C9F3EE", ec="#2B8A7E", lw=1.0, rounding=0.05)
    ax.text(10.36, 4.83, r"Physical $\Delta t_i$ (continuous)", ha="left", va="center", fontsize=8.0)
    box(ax, 9.90, 4.32, 0.34, 0.26, "", fc="#FFF1B8", ec="#C29B2B", lw=1.0, rounding=0.05)
    ax.text(10.36, 4.45, r"Causal Marks $(s_i, q_i, \Delta p_i, r_i)$", ha="left", va="center", fontsize=8.0)
    box(ax, 9.90, 3.94, 0.34, 0.26, "", fc="#E8E0F8", ec="#6B4C9A", lw=1.0, rounding=0.05)
    ax.text(10.36, 4.07, r"Scale-Inv $(\tilde{r}_i, \sigma_{30\mathrm{s}}, \sigma_{300\mathrm{s}})$", ha="left", va="center", fontsize=7.8)
    v2_badge(ax, 12.76, 4.98)

    # Bottom row: 3-part irregular event tokens e_1, e_2, ..., e_t, ..., e_{t+H}
    token_xs = [4.90, 6.72, 9.42, 11.58]
    token_labels = [
        (r"$\Delta t_1$", r"$m_1$", r"$r_1$"),
        (r"$\Delta t_2$", r"$m_2$", r"$r_2$"),
        (r"$\Delta t_t$", r"$m_t$", r"$r_t$"),
        (r"$\Delta t_{t+H}$", r"$m_{t+H}$", r"$r_{t+H}$"),
    ]
    for tx, (lt, lm, lr) in zip(token_xs, token_labels):
        box(ax, tx - 0.06, 0.14, 1.38, 0.46, "", fc="#FFFFFF", ec="#888888", lw=0.9, rounding=0.10, zorder=2)
        box(ax, tx, 0.20, 0.40, 0.34, lt, fc="#C9F3EE", ec="#2B8A7E", lw=0.95, fontsize=7.3, rounding=0.06)
        box(ax, tx + 0.43, 0.20, 0.40, 0.34, lm, fc="#FFF1B8", ec="#C29B2B", lw=0.95, fontsize=7.3, rounding=0.06)
        box(ax, tx + 0.86, 0.20, 0.40, 0.34, lr, fc="#E8E0F8", ec="#6B4C9A", lw=0.95, fontsize=7.3, rounding=0.06)
        arrow(ax, tx + 0.63, 0.62, tx + 0.63, 0.88)
        # Input projection linear box
        box(ax, tx - 0.02, 0.90, 1.30, 0.36, "Linear + SiLU", fc="#FCE4CF", ec="#B86B2B", lw=1.1, fontsize=7.9, rounding=0.08)
        arrow(ax, tx + 0.63, 1.28, tx + 0.63, 1.54)

    # Dots between tokens
    ax.text(8.72, 0.37, r"$\bullet\;\bullet\;\bullet$", ha="center", va="center", fontsize=11, color="#333333")
    ax.text(8.72, 1.08, r"$\bullet\;\bullet\;\bullet$", ha="center", va="center", fontsize=11, color="#333333")

    # Wide TickSSM v2 Backbone bar
    box(
        ax,
        4.72,
        1.56,
        8.45,
        0.54,
        r"TickSSM v2 Backbone  (Continuous-Time ZOH Selective SSM $\times\,6$,  $a_{\min}{=}10^{-4}$)",
        fc="#FFFDF9",
        ec="#8C4A1E",
        lw=1.8,
        fontsize=9.8,
        bold=True,
        rounding=0.14,
    )
    ax.text(12.96, 1.67, r"63 shards, no symbol_id", ha="right", va="center", fontsize=7.2, style="italic", color="#7A4420")

    # =========================================================================
    # FOUR SELF-SUPERVISED HEADS ABOVE THE BACKBONE
    # =========================================================================
    # 1. MTPP Head (Left-most)
    box(ax, 4.72, 2.52, 2.78, 2.52, "", fc="#F6F9FF", ec="#3F5D99", lw=1.2, rounding=0.16, zorder=1)
    ax.text(6.48, 2.68, "MTPP Head (Next Event)", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#2B4270")
    box(ax, 4.88, 4.34, 1.08, 0.50, "Log-Normal\nMix (K=8)", fc="#FAD4DC", ec="#B84B63", lw=1.1, fontsize=7.7, bold=True)
    box(ax, 6.24, 4.34, 1.08, 0.50, "Mark Heads\n" + r"$(s, q, \Delta p)$", fc="#FAD4DC", ec="#B84B63", lw=1.1, fontsize=7.7, bold=True)
    box(ax, 5.76, 3.34, 1.54, 0.50, "Causal Mark\nFusion MLP", fc="#DCF2D4", ec="#3C8D3E", lw=1.1, fontsize=7.7)
    box(ax, 4.96, 2.90, 0.52, 0.42, r"$h_t$", fc="#D5D8DC", ec="#555555", lw=1.0, fontsize=8.5, bold=True, rounding=0.08)

    arrow(ax, 5.22, 2.12, 5.22, 2.88)
    arrow(ax, 5.22, 3.34, 5.22, 4.32)
    ax.plot([5.48, 6.53], [3.11, 3.11], color="#222222", lw=1.25, zorder=4)
    arrow(ax, 6.53, 3.10, 6.53, 3.33, lw=1.25)
    arrow(ax, 6.78, 3.86, 6.78, 4.32, lw=1.25)
    arrow(ax, 5.98, 4.52, 6.22, 3.86, color="#333333", ls="--", lw=1.1, rad=-0.20)
    ax.text(6.39, 4.10, r"$\Delta t_{t+1}$", ha="center", va="center", fontsize=7.5)

    # 2. Shock-Conditioned Market-JEPA + EMA Target (Middle)
    box(
        ax,
        7.68,
        2.52,
        2.68,
        1.08,
        "Shock-Conditioned Market-JEPA\n"
        + r"$\hat{h}_{t+H} = g_H(h_t) + \beta(h_t) \odot \phi(\mathrm{sg}(c_{t\to t+H}))$"
        + "\n"
        + r"$H \in \{16, 64, 192, 384\}$ (train only)",
        fc="#E3E8FA",
        ec="#1F4E79",
        lw=1.45,
        fontsize=7.2,
    )
    v2_badge(ax, 9.98, 3.49)
    box(
        ax,
        7.68,
        3.92,
        1.88,
        0.60,
        "EMA Target Backbone\n" + r"($\tau{=}0.99$, stop-grad)",
        fc="#ECEFF1",
        ec="#607D8B",
        lw=1.1,
        ls="--",
        fontsize=7.5,
    )
    arrow(ax, 9.02, 2.12, 9.02, 2.50)
    arrow(ax, 8.62, 3.62, 8.62, 3.90, color="#4A5FA5", ls="--")

    # 3. Clock-Time Summary Head (+579 params) + VICReg (Right)
    box(
        ax,
        10.52,
        2.52,
        1.52,
        1.08,
        "Clock-Time Head\n"
        + r"$(\mathrm{RV}_{10\mathrm{s}}, \mathrm{RV}_{60\mathrm{s}},$"
        + "\n"
        + r"$\log N_{5\mathrm{s}})$"
        + "\n(+579 params)",
        fc="#DCF2D4",
        ec="#1F4E79",
        lw=1.45,
        fontsize=7.1,
        bold=False,
    )
    v2_badge(ax, 11.66, 3.49)
    box(
        ax,
        12.18,
        2.52,
        0.99,
        1.08,
        "VICReg\n" + r"$\mathrm{std}(h)\geq 1$" + "\n+ Cov.\nDecorrel.",
        fc="#FFF1C2",
        ec="#B8860B",
        lw=1.2,
        fontsize=7.2,
        bold=True,
    )
    arrow(ax, 11.28, 2.12, 11.28, 2.50)
    arrow(ax, 12.67, 2.12, 12.67, 2.50)

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {FIG_DIR / 'fig1_architecture.pdf'} & .png")


if __name__ == "__main__":
    build_v2_architecture_figure()
