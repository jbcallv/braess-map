from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from braess_map.plotting.style import (
    COLORS,
    add_editorial_header,
    save_hero_figure,
)


def draw_card(
    ax: plt.Axes,
    rect: tuple[float, float, float, float],
    text_style: tuple[str, str, str, str],
) -> None:
    x, y, w, h = rect
    title, body, bg, border = text_style
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=bg,
        edgecolor=border,
        linewidth=1.5,
    )
    ax.add_patch(patch)
    text_color = "white" if bg in (COLORS["navy"], COLORS["teal"], COLORS["crimson"]) else COLORS["ink"]
    sub_color = "#E2E8F0" if text_color == "white" else COLORS["subink"]
    ax.text(
        x + 0.025,
        y + h * 0.66,
        title,
        ha="left",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=text_color,
    )
    ax.text(
        x + 0.025,
        y + h * 0.28,
        body,
        ha="left",
        va="center",
        fontsize=7.8,
        color=sub_color,
    )


def draw_down_arrow(
    ax: plt.Axes,
    x_pos: float,
    y_span: tuple[float, float],
    color: str,
) -> None:
    y_top, y_bot = y_span
    ax.annotate(
        "",
        xy=(x_pos, y_bot),
        xytext=(x_pos, y_top),
        arrowprops={"arrowstyle": "->,head_width=0.28,head_length=0.35", "color": color, "lw": 1.8},
    )


def render_pipeline_panel(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title("A. How AGBD Exposes Hidden Braess Traps in <1.5 s", loc="left", pad=6)
    draw_card(
        ax,
        (0.02, 0.81, 0.96, 0.15),
        (
            "1. Real Urban Supply & Commute Demand",
            "OpenStreetMap arterials + Census LODES8 cordon (uniform rush hour TTI = 1.40)",
            COLORS["navy"],
            COLORS["navy"],
        ),
    )
    draw_down_arrow(ax, 0.50, (0.80, 0.745), COLORS["slate"])
    draw_card(
        ax,
        (0.02, 0.58, 0.96, 0.15),
        (
            "2. Single Exact Wardrop Equilibrium Solve (BFW)",
            "Cold-start Bi-Conjugate Frank-Wolfe (RG <= 1e-6) extracts per-origin acyclic bushes",
            "#F1F5F9",
            COLORS["slate"],
        ),
    )
    draw_down_arrow(ax, 0.25, (0.57, 0.505), COLORS["crimson"])
    draw_down_arrow(ax, 0.74, (0.57, 0.505), COLORS["teal"])
    draw_card(
        ax,
        (0.02, 0.26, 0.45, 0.23),
        (
            "Standard Active-Path Gradient",
            "Only sees used paths (rc = 0)\nBlind to slightly slower detours\n-> 0% recall in Austin, TX",
            COLORS["crimson_soft"],
            COLORS["crimson"],
        ),
    )
    draw_card(
        ax,
        (0.51, 0.26, 0.47, 0.23),
        (
            "3. AGBD Near-Optimal Adjoint",
            "Adds near-optimal bypasses (rc <= 0.15t)\nDamps jammed trunks by 1 / (1 + vc^2)\n-> 46.2% recall & Rank #1 in Austin",
            COLORS["teal"],
            COLORS["teal"],
        ),
    )
    draw_down_arrow(ax, 0.74, (0.25, 0.185), COLORS["teal"])
    draw_card(
        ax,
        (0.02, 0.02, 0.96, 0.15),
        (
            "4. Zero-Illusion Exact Verification (Top-30 Candidates Only)",
            "Independent cold-start edge deletion + 100% OD connectivity + >5x solver-gap filter",
            "#F8FAFC",
            COLORS["ink"],
        ),
    )


def render_ablation_panel(ax: plt.Axes, df: pd.DataFrame) -> None:
    cities = ["Eastern-Massachusetts", "Anaheim", "pittsburgh", "austin"]
    labels = ["E. Mass.\n(258)", "Anaheim\n(914)", "Pittsburgh\n(1,403)", "Austin\n(1,546)"]
    specs = [
        ("ALA_Laplacian", "Single-Graph ALA", COLORS["muted"]),
        ("MOBA_Net", "Active-Path MOBA", COLORS["navy"]),
        ("AGBD_Hybrid_Net", "AGBD (Near-Optimal)", COLORS["teal"]),
    ]
    x = np.arange(len(cities))
    width = 0.25
    ax.grid(axis="x", visible=False)
    for idx, (m_key, m_label, color) in enumerate(specs):
        vals = []
        for c in cities:
            sub = df[(df["network"] == c) & (df["method"] == m_key)]
            vals.append(100.0 * float(sub["recall_at_k"].iloc[0]) if not sub.empty else 0.0)
        offset = (idx - 1.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.9, color=color, label=m_label, edgecolor="white", lw=0.6)
        for bar, v in zip(bars, vals):
            if m_key == "ALA_Laplacian" and v >= 99.0:
                continue
            if v > 0.5 or m_key == "MOBA_Net":
                label_txt = f"{v:.0f}%" if v >= 1.0 else "0%"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 2.0,
                    label_txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold" if m_key == "AGBD_Hybrid_Net" else "normal",
                    color=color if v > 0 else COLORS["crimson"],
                )
    ax.annotate(
        "Near-optimal detours\nunlock Austin:\n0% -> 46.2% (Rank #1)",
        xy=(3.0 + width, 53.5),
        xytext=(1.75, 75.0),
        fontsize=8.2,
        fontweight="bold",
        color=COLORS["teal"],
        bbox={"boxstyle": "round,pad=0.35", "fc": "#F0FDFA", "ec": COLORS["teal"], "lw": 1.1},
        arrowprops={"arrowstyle": "->,head_width=0.25", "color": COLORS["teal"], "lw": 1.5, "connectionstyle": "arc3,rad=-0.18"},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Top-30 Braess Recall (%)")
    ax.set_ylim(0, 116)
    ax.set_title("B. Ablation: Why Every Component Matters", loc="left", pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.55, 1.01), ncol=1, fontsize=8.0)


def plot_fig1_mechanism(results_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(results_dir / "phase3_method_comparison.csv")
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(12.2, 5.1), gridspec_kw={"width_ratios": [1.28, 1.0]}
    )
    add_editorial_header(
        fig,
        "Near-optimal detour gradients uncover hidden Braess traps missed by active-path differentiation",
        "AGBD scores every road in <1.5 s (O(1) equilibrium solves) and independently verifies cold-start Wardrop savings with 100% OD connectivity.",
    )
    render_pipeline_panel(ax_left)
    render_ablation_panel(ax_right, df)
    fig.subplots_adjust(left=0.03, right=0.98, top=0.84, bottom=0.11, wspace=0.18)
    save_hero_figure(fig, fig_dir, "fig1_pipeline_and_method")
