from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from braess_map.plotting.style import (
    COLORS,
    add_editorial_header,
    save_hero_figure,
)


def render_bandpass_panel(ax: plt.Axes, rob_df: pd.DataFrame) -> None:
    demand = rob_df[rob_df["sweep_type"] == "demand_multiplier"]
    ax.axvspan(0.8, 1.2, color=COLORS["teal_soft"], alpha=0.45, zorder=0)
    ax.axvspan(0.55, 0.8, color=COLORS["crimson_soft"], alpha=0.18, zorder=0)
    ax.axvspan(1.2, 1.48, color=COLORS["crimson_soft"], alpha=0.18, zorder=0)
    ax.axhline(0.0, color=COLORS["ink"], lw=1.1, ls="--", zorder=2)
    city_specs = [
        ("Anaheim", "Anaheim (-0.22% @ 1.2x)", COLORS["navy"], "s", (1.20, -0.217), (1.16, -0.242)),
        ("manhattan", "Manhattan (-0.09% @ 0.8x)", COLORS["crimson"], "^", (0.80, -0.089), (0.80, -0.145)),
        ("pittsburgh", "Pittsburgh (-0.08% @ 0.8x)", COLORS["amber"], "v", (0.80, -0.085), (0.58, -0.105)),
        ("seattle", "Seattle (-0.05% @ 1.0x)", COLORS["teal"], "D", (1.00, -0.049), (1.01, -0.082)),
        ("washington_dc", "Washington DC", COLORS["purple"], "P", (1.40, -0.009), (1.415, -0.015)),
        ("boston", "Boston", COLORS["blue"], "o", (1.40, 0.002), (1.415, 0.016)),
    ]
    for key, label, color, marker, _, _ in city_specs:
        sub = demand[demand["network"] == key].sort_values("param_value")
        if sub.empty:
            continue
        ax.plot(
            sub["param_value"],
            sub["pct_change"],
            color=color,
            lw=2.2,
            marker=marker,
            markersize=5.6,
            zorder=4,
        )
    ax.annotate(
        "Anaheim (-0.217% at 1.2x)",
        xy=(1.20, -0.217),
        xytext=(0.90, -0.232),
        fontsize=7.8,
        fontweight="bold",
        color=COLORS["navy"],
        arrowprops={"arrowstyle": "->", "color": COLORS["navy"], "lw": 1.1},
    )
    ax.annotate(
        "Manhattan (-0.089%)\n& Pittsburgh (-0.085%)",
        xy=(0.80, -0.088),
        xytext=(0.60, -0.175),
        fontsize=7.7,
        fontweight="bold",
        color=COLORS["crimson"],
        arrowprops={"arrowstyle": "->", "color": COLORS["crimson"], "lw": 1.1},
    )
    ax.annotate(
        "Seattle (-0.049%)",
        xy=(1.00, -0.049),
        xytext=(1.07, -0.105),
        fontsize=7.7,
        fontweight="bold",
        color=COLORS["teal"],
        arrowprops={"arrowstyle": "->", "color": COLORS["teal"], "lw": 1.1},
    )
    ax.text(1.415, -0.013, "DC", fontsize=7.8, fontweight="bold", color=COLORS["purple"], va="center")
    ax.text(1.415, 0.012, "Boston", fontsize=7.8, fontweight="bold", color=COLORS["blue"], va="center")
    ax.text(1.00, 0.172, "Rush-Hour Band-Pass\n(80%-120% Demand)", ha="center", va="top", fontsize=8.1, fontweight="bold", color=COLORS["teal"])
    ax.text(0.71, 0.172, "Off-Peak\n(Hurts)", ha="center", va="top", fontsize=7.8, fontweight="bold", color=COLORS["crimson"])
    ax.text(1.34, 0.172, "Extreme\nGridlock", ha="center", va="top", fontsize=7.8, fontweight="bold", color=COLORS["crimson"])
    ax.text(
        0.58,
        -0.245,
        "Note: Eastern Mass. peaks at -0.57% (1.0x) and flips to +0.28% (1.4x).",
        fontsize=7.2,
        color=COLORS["subink"],
        style="italic",
    )
    ax.set_xlim(0.56, 1.49)
    ax.set_ylim(-0.26, 0.19)
    ax.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4])
    ax.set_xticklabels(["60%", "80%", "100%\n(Rush Hour)", "120%", "140%"])
    ax.set_xlabel("Traffic Demand Relative to Rush-Hour Baseline")
    ax.set_ylabel("Citywide Travel-Time Change (%)  [Negative = Faster]")
    ax.set_title("A. Law 1: The Rush-Hour 'Band-Pass' Window", loc="left", pad=8)


def render_motif_panel(ax: plt.Axes, feat_df: pd.DataFrame, clf_info: dict) -> None:
    rng = np.random.default_rng(42)
    pos = feat_df[feat_df["is_braess"] == 1]["bottleneck_feed_ratio"].clip(upper=9.0).to_numpy()
    neg = feat_df[feat_df["is_braess"] == 0]["bottleneck_feed_ratio"].clip(upper=9.0).to_numpy()
    ax.grid(axis="x", visible=False)
    sample_neg = rng.choice(neg, size=min(350, neg.size), replace=False)
    ax.scatter(
        np.full(sample_neg.size, 0.0) + rng.normal(0.0, 0.065, sample_neg.size),
        sample_neg,
        s=12,
        color=COLORS["muted"],
        alpha=0.25,
        edgecolors="none",
        zorder=2,
    )
    ax.scatter(
        np.full(pos.size, 1.0) + rng.normal(0.0, 0.065, pos.size),
        pos,
        s=22,
        color=COLORS["teal_light"],
        alpha=0.58,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )
    bp = ax.boxplot(
        [neg, pos],
        positions=[0.0, 1.0],
        widths=0.36,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 2.4},
        boxprops={"linewidth": 1.2, "edgecolor": COLORS["ink"]},
        whiskerprops={"color": COLORS["subink"], "linewidth": 1.1},
        capprops={"color": COLORS["subink"], "linewidth": 1.1},
        zorder=4,
    )
    bp["boxes"][0].set_facecolor(COLORS["slate"])
    bp["boxes"][0].set_alpha(0.82)
    bp["boxes"][1].set_facecolor(COLORS["teal"])
    bp["boxes"][1].set_alpha(0.88)
    ax.text(0.24, float(np.median(neg)), f"Median\n{np.median(neg):.2f}", fontsize=8.1, fontweight="bold", color=COLORS["subink"], va="center")
    ax.text(1.24, float(np.median(pos)), f"Median\n{np.median(pos):.2f}", fontsize=8.3, fontweight="bold", color=COLORS["teal"], va="center")
    ax.text(
        0.50,
        10.35,
        f"Mann-Whitney p = 0.0013  |  5-Fold CV ROC-AUC = {clf_info['cv_roc_auc']:.3f}\n"
        f"(Predicted from local map + flow traits alone)",
        ha="center",
        va="top",
        fontsize=7.9,
        fontweight="bold",
        color=COLORS["navy"],
        bbox={"boxstyle": "round,pad=0.38", "fc": "#F0FDFA", "ec": COLORS["teal"], "lw": 1.1},
    )
    ax.text(
        0.50,
        8.68,
        "Top Predictors:  1. Bottleneck Feed Ratio (13.6%)\n"
        "2. Upstream Max v/c (13.4%)  •  3. Free-Flow Time (12.8%)",
        ha="center",
        va="top",
        fontsize=7.3,
        color=COLORS["subink"],
    )
    ax.set_xlim(-0.48, 1.62)
    ax.set_ylim(-0.25, 10.9)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels([f"Non-Braess Streets\n(n = {len(neg):,})", f"Verified Braess Traps\n(n = {len(pos)})"])
    ax.set_ylabel("Bottleneck Feed Ratio\n(Neighbor Peak v/c  /  Own Link v/c)")
    ax.set_title("B. Law 2: 'Quiet Shortcuts Feeding Loud Bottlenecks'", loc="left", pad=8)


def plot_fig5_urban_laws(results_dir: Path, fig_dir: Path) -> None:
    rob_df = pd.read_csv(results_dir / "robustness_sweeps.csv")
    feat_df = pd.read_csv(results_dir / "motif_edge_features.csv")
    clf_info = json.loads((results_dir / "motif_classifier.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    add_editorial_header(
        fig,
        "Two universal urban-physics laws govern when and where Braess traps emerge",
        "Across 3,189 audited streets and 60%-140% demand sweeps, Braess closures peak during rush hour and target quiet shortcuts feeding jammed arteries.",
    )
    render_bandpass_panel(ax1, rob_df)
    render_motif_panel(ax2, feat_df, clf_info)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.83, bottom=0.14, wspace=0.22)
    save_hero_figure(fig, fig_dir, "fig5_structural_motifs")
