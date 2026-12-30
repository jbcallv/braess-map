from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from braess_map.plotting.style import (
    COLORS,
    add_editorial_header,
    save_hero_figure,
)


def plot_high_k_panel(ax_pos: plt.Axes, ax_neg: plt.Axes, hk_df: pd.DataFrame) -> None:
    specs = [
        ("boston", "Boston (k*=8, 6.6x)", COLORS["teal"], "o", (10.18, 0.095)),
        ("manhattan", "Manhattan (k*=8)", COLORS["navy"], "s", (10.18, 0.080)),
        ("seattle", "Seattle (k*=6)", COLORS["blue"], "^", (10.18, 0.054)),
        ("washington_dc", "Washington DC (k*=6)", COLORS["purple"], "P", (10.18, 0.042)),
        ("pittsburgh", "Pittsburgh (k*=5)", COLORS["amber"], "D", (10.18, 0.028)),
        ("Anaheim", "Anaheim (k*=3)", "#334155", "v", (10.18, -0.541)),
        ("austin", "Austin (k*=2)", COLORS["crimson"], "X", (10.18, -0.375)),
    ]
    ax_pos.axhspan(0.0, 0.125, color=COLORS["teal_soft"], alpha=0.22, zorder=0)
    ax_neg.axhspan(-0.62, 0.0, color=COLORS["crimson_soft"], alpha=0.26, zorder=0)
    for key, label, color, marker, end_xy in specs:
        sub = hk_df[hk_df["network"] == key].sort_values("k")
        if sub.empty:
            continue
        ks = sub["k"].to_numpy()
        savings = -sub["pct_change"].to_numpy()
        for ax in (ax_pos, ax_neg):
            ax.plot(ks, savings, color=color, lw=2.1, marker=marker, markersize=5.0, zorder=4)
        best_idx = int(np.argmax(savings))
        ax_pos.scatter(
            [ks[best_idx]],
            [savings[best_idx]],
            s=85,
            facecolors="white",
            edgecolors=color,
            linewidths=2.0,
            zorder=6,
        )
        target_ax = ax_pos if end_xy[1] >= 0.0 else ax_neg
        target_ax.text(
            end_xy[0],
            end_xy[1],
            label,
            fontsize=7.9,
            fontweight="bold",
            color=color,
            va="center",
            ha="left",
        )
    ax_pos.annotate(
        "Boston peaks at -0.101%\n(6.6x single-street gain;\n1,913-3,826 veh-hr/yr)",
        xy=(8.0, 0.1025),
        xytext=(3.2, 0.123),
        fontsize=7.6,
        fontweight="bold",
        color=COLORS["teal"],
        va="center",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": COLORS["teal"], "lw": 1.0},
        arrowprops={"arrowstyle": "->,head_width=0.22", "color": COLORS["teal"], "lw": 1.3, "connectionstyle": "arc3,rad=-0.10"},
    )
    ax_pos.text(5.2, 0.008, "Net Travel-Time Savings (Faster Traffic)", fontsize=7.6, fontweight="bold", color=COLORS["teal"])
    ax_neg.text(1.15, -0.56, "Capacity Exhausted Past k* (Slower Traffic)", fontsize=7.6, fontweight="bold", color=COLORS["crimson"])
    ax_pos.set_xlim(0.7, 13.7)
    ax_neg.set_xlim(0.7, 13.7)
    ax_pos.set_ylim(0.0, 0.144)
    ax_neg.set_ylim(-0.62, 0.0)
    ax_pos.set_yticks([0.0, 0.04, 0.08, 0.12])
    ax_neg.set_yticks([-0.2, -0.4, -0.6])
    ax_pos.set_xticks(range(1, 11))
    ax_neg.set_xticks(range(1, 11))
    ax_pos.tick_params(labelbottom=False)
    ax_pos.spines["bottom"].set_color(COLORS["ink"])
    ax_pos.spines["bottom"].set_linewidth(1.2)
    ax_neg.spines["top"].set_visible(False)
    ax_pos.set_ylabel("Citywide Savings (%)")
    ax_neg.set_ylabel("Penalty (%)")
    ax_neg.set_xlabel("Simultaneous Rush-Hour Street Closures (k)")
    ax_pos.set_title("A. Cumulative Savings Peak at Each City's Finite Ceiling k*", loc="left", pad=8)


def plot_greedy_disaster_panel(ax: plt.Axes, multi_df: pd.DataFrame) -> None:
    greedy = multi_df[multi_df["method"] == "Greedy_Congestion"].copy()
    worst = greedy.sort_values("k").groupby("network", as_index=False).last()
    name_map = {
        "washington_dc": "Washington DC (k=3)",
        "boston": "Boston (k=3)",
        "pittsburgh": "Pittsburgh (k=3)",
        "austin": "Austin (k=2)",
        "seattle": "Seattle (k=3)",
        "manhattan": "Manhattan (k=1)",
        "san_francisco": "San Francisco (k=3)",
        "Anaheim": "Anaheim (k=3)",
        "Winnipeg": "Winnipeg (k=3)",
    }
    worst = worst[worst["network"].isin(name_map.keys())].sort_values("pct_change")
    labels = [name_map[n] for n in worst["network"]]
    vals = worst["pct_change"].to_numpy()
    y = np.arange(len(labels))
    ax.grid(axis="y", visible=False)
    bars = ax.barh(y, vals, color=COLORS["crimson"], height=0.62, alpha=0.88)
    for bar, v in zip(bars, vals):
        ax.text(
            v * 1.15,
            bar.get_y() + bar.get_height() / 2.0,
            f"+{v:,.0f}%" if v >= 100 else f"+{v:.1f}%",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=COLORS["crimson"],
        )
    ax.set_xscale("log")
    ax.set_xlim(4.0, 14000.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.1)
    ax.set_xlabel("Travel-Time Penalty (%, Log Scale)")
    ax.set_title("B. Naive 'Close Busiest Streets' Blows Up Gridlock", loc="left", pad=8)


def plot_fig4_finite_capacity(results_dir: Path, fig_dir: Path) -> None:
    hk_df = pd.read_csv(results_dir / "high_k_closures.csv")
    multi_df = pd.read_csv(results_dir / "multi_edge_discoveries.csv")
    fig = plt.figure(figsize=(12.6, 5.2))
    add_editorial_header(
        fig,
        "Coordinated closures multiply rush-hour savings up to each city's natural ceiling k*",
        "Iterative AGBD scales to k = 10 simultaneous closures (circled k* peaks), while closing the busiest roads causes +9% to +3,085% gridlock.",
    )
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.48, 1.0], height_ratios=[2.1, 1.0], hspace=0.04, wspace=0.28)
    ax_pos = fig.add_subplot(gs[0, 0])
    ax_neg = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[:, 1])
    plot_high_k_panel(ax_pos, ax_neg, hk_df)
    plot_greedy_disaster_panel(ax_bar, multi_df)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.83, bottom=0.12)
    save_hero_figure(fig, fig_dir, "fig4_high_k_and_bandpass")
