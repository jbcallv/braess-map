from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from braess_map.plotting.style import (
    COLORS,
    add_editorial_header,
    save_hero_figure,
)


def render_recall_matrix(ax: plt.Axes, df: pd.DataFrame) -> None:
    nets = ["Eastern-Massachusetts", "Anaheim", "pittsburgh", "austin"]
    net_labels = ["E. Mass.\n(258 edges)", "Anaheim\n(914 edges)", "Pittsburgh\n(1,403 streets)", "Austin\n(1,546 streets)"]
    methods = [
        ("AGBD_Hybrid_Net", "AGBD Hybrid (Ours)", COLORS["teal"]),
        ("MOBA_BER", "MOBA-BER (Ours)", COLORS["navy"]),
        ("ALA_Laplacian", "Single-Graph ALA", COLORS["muted"]),
        ("Betweenness_High", "Edge Betweenness", "#94A3B8"),
        ("EffResistance_Low", "Effective Resistance", COLORS["amber"]),
        ("Congestion_High", "Busiest / Congestion", COLORS["crimson"]),
        ("Random_5seed", "Random (5-seed avg)", "#CBD5E1"),
    ]
    x = np.arange(len(nets))
    width = 0.115
    ax.grid(axis="x", visible=False)
    for idx, (m_key, m_label, color) in enumerate(methods):
        vals = []
        for net in nets:
            sub = df[(df["network"] == net) & (df["method"] == m_key)]
            vals.append(100.0 * float(sub["recall_at_k"].iloc[0]) if not sub.empty else 0.0)
        offset = (idx - 3.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, color=color, label=m_label, edgecolor="white", lw=0.5)
        if m_key == "AGBD_Hybrid_Net":
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 2.2,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color=COLORS["teal"],
                )
    ax.annotate(
        "Every graph & congestion\nheuristic scores 0/30 on\nAnaheim & Pittsburgh",
        xy=(2.18, 2.0),
        xytext=(1.10, 48.0),
        fontsize=8.0,
        fontweight="bold",
        color=COLORS["crimson"],
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FEF2F2", "ec": COLORS["crimson"], "lw": 1.0},
        arrowprops={"arrowstyle": "->,head_width=0.25", "color": COLORS["crimson"], "lw": 1.3, "connectionstyle": "arc3,rad=-0.14"},
    )
    ax.annotate(
        "Austin: Rank #1,060 -> #1\n(0% -> 46.2% recall)",
        xy=(3.0 - 3.0 * width, 53.5),
        xytext=(2.14, 78.0),
        fontsize=8.0,
        fontweight="bold",
        color=COLORS["teal"],
        bbox={"boxstyle": "round,pad=0.35", "fc": "#F0FDFA", "ec": COLORS["teal"], "lw": 1.0},
        arrowprops={"arrowstyle": "->,head_width=0.25", "color": COLORS["teal"], "lw": 1.3, "connectionstyle": "arc3,rad=-0.15"},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(net_labels)
    ax.set_ylabel("Top-30 Braess Recall (%)")
    ax.set_ylim(0, 114)
    ax.set_title("A. Top-30 Discovery Recall vs. 100% Exhaustive Ground Truth", loc="left", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.47, 1.01), ncol=2, fontsize=7.5, columnspacing=1.0)


def render_speedup_panel(ax: plt.Axes, df: pd.DataFrame) -> None:
    agbd = df[df["method"] == "AGBD_Hybrid_Net"].sort_values("num_edges")
    moba = df[df["method"] == "MOBA_BER"].sort_values("num_edges")
    ax.plot(
        moba["num_edges"],
        moba["speedup_vs_bf"],
        marker="s",
        lw=1.9,
        ls="--",
        markersize=5.5,
        color=COLORS["navy"],
        alpha=0.85,
    )
    ax.plot(
        agbd["num_edges"],
        agbd["speedup_vs_bf"],
        marker="o",
        lw=2.6,
        markersize=6.5,
        color=COLORS["teal"],
    )
    ax.text(1585, 46.4, "MOBA-BER\n(38x-46x)", fontsize=8.0, fontweight="bold", color=COLORS["navy"], va="center")
    ax.text(1585, 33.1, "AGBD Hybrid\n(33.1x on Austin)", fontsize=8.1, fontweight="bold", color=COLORS["teal"], va="center")
    city_tags = {76: "Sioux Falls", 258: "E. Mass.", 914: "Anaheim", 1403: "Pittsburgh", 1546: "Austin"}
    for row in agbd.itertuples(index=False):
        n_e = int(row.num_edges)
        if n_e == 1546:
            ax.annotate(
                "Austin",
                (row.num_edges, row.speedup_vs_bf),
                textcoords="offset points",
                xytext=(0, -14),
                ha="center",
                fontsize=7.5,
                color=COLORS["subink"],
            )
            continue
        y_off = -14 if n_e in (258, 914, 1403) else 9
        ax.annotate(
            f"{row.speedup_vs_bf:.1f}x",
            (row.num_edges, row.speedup_vs_bf),
            textcoords="offset points",
            xytext=(4, y_off),
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color=COLORS["teal"],
        )
        if n_e in (258, 914, 1403):
            ax.annotate(
                city_tags[n_e],
                (row.num_edges, row.speedup_vs_bf),
                textcoords="offset points",
                xytext=(4, -24),
                ha="center",
                fontsize=7.3,
                color=COLORS["subink"],
            )
    ax.text(
        0.04,
        0.79,
        "Combinatorial k = 10 Scaling (Washington, DC)\n"
        "• Brute Force:  1.8 x 10^29 solves (intractable)\n"
        "• Iterative AGBD:  ~140 solves (minutes)",
        transform=ax.transAxes,
        fontsize=8.1,
        color="white",
        fontweight="bold",
        va="top",
        bbox={"boxstyle": "round,pad=0.45", "fc": COLORS["navy"], "ec": COLORS["navy"]},
    )
    ax.set_xlabel("Network Size (Directed Edges |E|)")
    ax.set_ylabel("Wall-Clock Speedup vs. Brute Force (x)")
    ax.set_xlim(0, 1890)
    ax.set_ylim(0, 52)
    ax.set_title("B. Wall-Clock Speedup Scales Linearly With City Size", loc="left", pad=8)


def plot_fig2_baselines(results_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(results_dir / "phase3_method_comparison.csv")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    add_editorial_header(
        fig,
        "AGBD accelerates Braess discovery up to 38x while every classic heuristic scores 0/30 on major cities",
        "Head-to-head Top-30 recall and wall-clock speedup against 100% exhaustive single-edge ground truth (TNTP + real OSM cities).",
    )
    render_recall_matrix(ax1, df)
    render_speedup_panel(ax2, df)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.83, bottom=0.13, wspace=0.22)
    save_hero_figure(fig, fig_dir, "fig2_benchmark_recall_speedup")
