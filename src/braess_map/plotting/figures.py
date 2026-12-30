from dataclasses import dataclass
from pathlib import Path
import json
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch

from braess_map.config import load_config
from braess_map.data.osm import calibrate_rush_hour_demand, load_osm_city_network
from braess_map.models import ExperimentConfig, RoadNetwork
from braess_map.solver.wardrop import EquilibriumOptions, solve_wardrop_equilibrium

PALETTE = {
    "navy": "#1B365D",
    "teal": "#0D9488",
    "crimson": "#DC2626",
    "amber": "#D97706",
    "slate": "#64748B",
    "light": "#E2E8F0",
    "purple": "#7C3AED",
    "blue": "#2563EB",
}


@dataclass(frozen=True)
class MapPanelSpec:
    city_key: str
    title: str
    highlight_label: str


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_dual_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_pipeline_box(
    ax: plt.Axes,
    coords: tuple[float, float, float, float],
    text_and_color: tuple[str, str],
) -> None:
    x, y, w, h = coords
    text, color = text_and_color
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=color,
        edgecolor="white",
        linewidth=1.5,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.5 * w,
        y + 0.5 * h,
        text,
        ha="center",
        va="center",
        color="white",
        fontsize=8.8,
        fontweight="bold",
    )


def plot_fig1_pipeline_and_mechanism(results_dir: Path, fig_dir: Path) -> None:
    fig, (ax_pipe, ax_ablate) = plt.subplots(
        1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    ax_pipe.set_xlim(0.0, 1.0)
    ax_pipe.set_ylim(0.0, 1.0)
    ax_pipe.axis("off")
    ax_pipe.set_title("A. Adjoint-Guided Braess Discovery (AGBD) Pipeline", loc="left")
    stages = [
        (0.03, 0.75, 0.94, 0.18, "1. Real-World Urban Supply & Demand\nOpenStreetMap Arterials + U.S. Census LODES8 Cordon (TTI = 1.40)", PALETTE["navy"]),
        (0.03, 0.51, 0.94, 0.18, "2. Exact Wardrop User Equilibrium (BFW)\nSingle Cold-Start Solve (RG <= 1e-6) + Per-Origin Flow Bushes", PALETTE["blue"]),
        (0.03, 0.27, 0.94, 0.18, "3. O(1) Multi-Origin Bush Adjoint (MOBA + RC-MOBA)\nExact & Near-Optimal Detour Sensitivity / Self-Congestion (1 + vc^2)", PALETTE["teal"]),
        (0.03, 0.03, 0.94, 0.18, "4. Zero-Illusion Independent Verification\nCold-Start Edge Deletion + 100% OD Connectivity + >5x Gap Filter", PALETTE["crimson"]),
    ]
    for x, y, w, h, label, color in stages:
        draw_pipeline_box(ax_pipe, (x, y, w, h), (label, color))
    for y_top in (0.75, 0.51, 0.27):
        ax_pipe.annotate(
            "",
            xy=(0.50, y_top - 0.055),
            xytext=(0.50, y_top - 0.005),
            arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 2.0},
        )
    df = pd.read_csv(results_dir / "phase3_method_comparison.csv")
    cities = ["Eastern-Massachusetts", "Anaheim", "pittsburgh", "austin"]
    city_labels = ["E. Mass.", "Anaheim", "Pittsburgh", "Austin"]
    methods = [
        ("ALA_Laplacian", "Single-Graph\nLaplacian (ALA)", PALETTE["slate"]),
        ("MOBA_Net", "Exact Bush\n(MOBA)", PALETTE["blue"]),
        ("RC_MOBA_Net", "Near-Optimal\n(RC-MOBA)", PALETTE["amber"]),
        ("AGBD_Hybrid_Net", "Unified AGBD\n(Hybrid)", PALETTE["teal"]),
    ]
    x_pos = np.arange(len(cities))
    width = 0.19
    for idx, (m_key, m_label, color) in enumerate(methods):
        vals = []
        for c in cities:
            sub = df[(df["network"] == c) & (df["method"] == m_key)]
            vals.append(100.0 * float(sub["recall_at_k"].iloc[0]) if not sub.empty else 0.0)
        offset = (idx - 1.5) * width
        bars = ax_ablate.bar(x_pos + offset, vals, width=width, label=m_label, color=color)
        if m_key == "AGBD_Hybrid_Net":
            for bar, v in zip(bars, vals):
                ax_ablate.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 2.0,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color=PALETTE["navy"],
                )
    ax_ablate.set_xticks(x_pos)
    ax_ablate.set_xticklabels(city_labels)
    ax_ablate.set_ylabel("Top-30 Braess Recall (%)")
    ax_ablate.set_ylim(0, 118)
    ax_ablate.set_title("B. Component Ablation (Austin 0% -> 46% Jump)", loc="left")
    ax_ablate.legend(loc="upper right", ncol=2, fontsize=7.5)
    fig.tight_layout()
    save_dual_figure(fig, fig_dir, "fig1_pipeline_and_method")


def plot_fig2_benchmark_comparison(results_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(results_dir / "phase3_method_comparison.csv")
    nets = ["Eastern-Massachusetts", "Anaheim", "pittsburgh", "austin"]
    net_labels = ["E. Mass.\n(258)", "Anaheim\n(914)", "Pittsburgh\n(1,403)", "Austin\n(1,546)"]
    methods = [
        ("AGBD_Hybrid_Net", "AGBD (Ours)", PALETTE["teal"]),
        ("MOBA_BER", "MOBA-BER (Ours)", PALETTE["blue"]),
        ("Betweenness_High", "Betweenness", PALETTE["slate"]),
        ("EffResistance_Low", "Eff. Resistance", PALETTE["amber"]),
        ("Congestion_High", "High Congestion", PALETTE["crimson"]),
        ("Random_5seed", "Random (5-seed)", "#CBD5E1"),
    ]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 3.9))
    x_pos = np.arange(len(nets))
    width = 0.13
    for idx, (m_key, m_label, color) in enumerate(methods):
        recalls = []
        for net in nets:
            sub = df[(df["network"] == net) & (df["method"] == m_key)]
            recalls.append(100.0 * float(sub["recall_at_k"].iloc[0]) if not sub.empty else 0.0)
        ax1.bar(x_pos + (idx - 2.5) * width, recalls, width=width, label=m_label, color=color)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(net_labels)
    ax1.set_ylabel("Top-30 Braess Recall (%)")
    ax1.set_ylim(0, 115)
    ax1.set_title("A. Recall vs. Exhaustive Ground Truth", loc="left")
    ax1.legend(loc="upper right", fontsize=7.2, ncol=2)

    recov_methods = [
        ("AGBD_Hybrid_Net", "AGBD (Ours)", PALETTE["teal"]),
        ("Betweenness_High", "Betweenness", PALETTE["slate"]),
        ("EffResistance_Low", "Eff. Resistance", PALETTE["amber"]),
        ("Congestion_High", "High Congestion", PALETTE["crimson"]),
        ("Random_5seed", "Random", "#CBD5E1"),
    ]
    w2 = 0.16
    for idx, (m_key, m_label, color) in enumerate(recov_methods):
        vals = []
        for net in nets:
            sub = df[(df["network"] == net) & (df["method"] == m_key)]
            vals.append(100.0 * float(sub["best_recovery_ratio"].iloc[0]) if not sub.empty else 0.0)
        ax2.bar(x_pos + (idx - 2.0) * w2, vals, width=w2, label=m_label, color=color)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(net_labels)
    ax2.set_ylabel("Best-Closure Recovery (%)")
    ax2.set_ylim(0, 115)
    ax2.set_title("B. Recovery of #1 Best Braess Street", loc="left")

    agbd_rows = df[df["method"] == "AGBD_Hybrid_Net"].sort_values("num_edges")
    moba_rows = df[df["method"] == "MOBA_BER"].sort_values("num_edges")
    ax3.plot(
        agbd_rows["num_edges"],
        agbd_rows["speedup_vs_bf"],
        marker="o",
        lw=2.2,
        color=PALETTE["teal"],
        label="AGBD Hybrid",
    )
    ax3.plot(
        moba_rows["num_edges"],
        moba_rows["speedup_vs_bf"],
        marker="s",
        lw=2.0,
        ls="--",
        color=PALETTE["blue"],
        label="MOBA-BER",
    )
    for row in agbd_rows.itertuples(index=False):
        ax3.annotate(
            f"{row.speedup_vs_bf:.1f}x",
            (row.num_edges, row.speedup_vs_bf),
            textcoords="offset points",
            xytext=(6, -13),
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["teal"],
        )
    ax3.set_xlabel("Network Size (Directed Edges |E|)")
    ax3.set_ylabel("Wall-Clock Speedup vs. Brute Force")
    ax3.set_ylim(0, 52)
    ax3.set_title("C. Speedup Scaling With Network Size", loc="left")
    ax3.legend(loc="upper left")
    fig.tight_layout()
    save_dual_figure(fig, fig_dir, "fig2_benchmark_recall_speedup")


def render_single_city_map(
    ax: plt.Axes,
    network: RoadNetwork,
    eq_pair_and_spec: tuple[np.ndarray, np.ndarray, int, MapPanelSpec, str],
) -> None:
    base_times, new_times, removed_id, spec, subtitle = eq_pair_and_spec
    lat = network.node_lat
    lon = network.node_lon
    u_idx = network.edge_u
    v_idx = network.edge_v
    delta_pct = 100.0 * (new_times - base_times) / np.maximum(base_times, 1e-9)
    bg_segs = []
    relief_segs = []
    reroute_segs = []
    for eid in range(network.num_edges):
        if eid == removed_id:
            continue
        seg = [(lon[u_idx[eid]], lat[u_idx[eid]]), (lon[v_idx[eid]], lat[v_idx[eid]])]
        if delta_pct[eid] < -0.25:
            relief_segs.append(seg)
        elif delta_pct[eid] > 0.25:
            reroute_segs.append(seg)
        else:
            bg_segs.append(seg)
    if bg_segs:
        ax.add_collection(LineCollection(bg_segs, colors="#CBD5E1", linewidths=0.55, alpha=0.65))
    if reroute_segs:
        ax.add_collection(LineCollection(reroute_segs, colors=PALETTE["amber"], linewidths=1.5, alpha=0.85))
    if relief_segs:
        ax.add_collection(LineCollection(relief_segs, colors=PALETTE["teal"], linewidths=2.2, alpha=0.92))
    rx = [lon[u_idx[removed_id]], lon[v_idx[removed_id]]]
    ry = [lat[u_idx[removed_id]], lat[v_idx[removed_id]]]
    ax.plot(rx, ry, color=PALETTE["crimson"], linewidth=4.2, solid_capstyle="round", zorder=6)
    mx = 0.5 * (rx[0] + rx[1])
    my = 0.5 * (ry[0] + ry[1])
    ax.scatter([mx], [my], color=PALETTE["crimson"], edgecolor="white", s=70, zorder=7, linewidth=1.2)
    lon_span = float(lon.max() - lon.min())
    lat_span = float(lat.max() - lat.min())
    zoom = 0.24
    ax.set_xlim(mx - zoom * lon_span, mx + zoom * lon_span)
    ax.set_ylim(my - zoom * lat_span, my + zoom * lat_span)
    ax.annotate(
        spec.highlight_label,
        xy=(mx, my),
        xytext=(mx + 0.05 * lon_span, my + 0.06 * lat_span),
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["crimson"],
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": PALETTE["crimson"], "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 1.3},
        zorder=8,
    )
    ax.set_title(f"{spec.title}\n{subtitle}", loc="left", fontsize=8.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#94A3B8")
        spine.set_linewidth(0.8)


def plot_fig3_city_braess_maps(cfg: ExperimentConfig, fig_dir: Path) -> None:
    results_dir = cfg.root_dir / "results"
    local_df = pd.read_csv(results_dir / "local_corridor_impact.csv")
    specs = [
        MapPanelSpec("manhattan", "A. Manhattan, NY", "Closed: East 23rd St\n(FDR Feeder)"),
        MapPanelSpec("seattle", "B. Seattle, WA", "Closed: Boren Ave\n(SLU Diagonal)"),
        MapPanelSpec("pittsburgh", "C. Pittsburgh, PA", "Closed: North Shore\nMotorway Ramp"),
        MapPanelSpec("boston", "D. Boston, MA", "Closed: Tremont St\n(Downtown Feeder)"),
    ]
    city_map = {c.name: c for c in cfg.osm_cities}
    raw_dir = cfg.root_dir / "data" / "raw"
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 9.4))
    for ax, spec in zip(axes.flat, specs):
        row = local_df[local_df["network"] == spec.city_key].iloc[0]
        eid = int(row["edge_id"])
        raw_net = load_osm_city_network(city_map[spec.city_key], raw_dir)
        cal_net, _ = calibrate_rush_hour_demand(raw_net, cfg.discovery.target_tti, cfg.solver)
        base_eq = solve_wardrop_equilibrium(cal_net, EquilibriumOptions(solver=cfg.solver))
        mask = np.ones(cal_net.num_edges, dtype=np.bool_)
        mask[eid] = False
        new_eq = solve_wardrop_equilibrium(
            cal_net, EquilibriumOptions(solver=cfg.solver, active_mask=mask)
        )
        subtitle = (
            f"Citywide: {row['citywide_pct']:+.3f}% | "
            f"Affected ODs: {row['affected_od_pct_change']:+.2f}% | "
            f"Peak Relief: -{row['top_bottleneck_relief_pct']:.1f}%"
        )
        render_single_city_map(
            ax, cal_net, (base_eq.link_times, new_eq.link_times, eid, spec, subtitle)
        )
    legend_handles = [
        plt.Line2D([0], [0], color=PALETTE["crimson"], lw=3.5, label="Removed Braess Street"),
        plt.Line2D([0], [0], color=PALETTE["teal"], lw=2.5, label="Relieved Bottleneck (Faster >0.25%)"),
        plt.Line2D([0], [0], color=PALETTE["amber"], lw=2.0, label="Reroute Absorption (Slower >0.25%)"),
        plt.Line2D([0], [0], color="#CBD5E1", lw=1.2, label="Unchanged Arterial Grid"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), fontsize=8.6)
    fig.subplots_adjust(wspace=0.16, hspace=0.18, bottom=0.05)
    save_dual_figure(fig, fig_dir, "fig3_city_braess_maps")


def plot_fig4_high_k_and_bandpass(results_dir: Path, fig_dir: Path) -> None:
    hk_df = pd.read_csv(results_dir / "high_k_closures.csv")
    rob_df = pd.read_csv(results_dir / "robustness_sweeps.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))
    city_styles = [
        ("Anaheim", "Anaheim (TNTP)", PALETTE["navy"], "o"),
        ("manhattan", "Manhattan, NY", PALETTE["crimson"], "s"),
        ("seattle", "Seattle, WA", PALETTE["teal"], "^"),
        ("pittsburgh", "Pittsburgh, PA", PALETTE["amber"], "D"),
        ("boston", "Boston, MA", PALETTE["blue"], "v"),
        ("washington_dc", "Washington, DC", PALETTE["purple"], "P"),
        ("austin", "Austin, TX", PALETTE["slate"], "X"),
    ]
    for key, label, color, marker in city_styles:
        sub = hk_df[hk_df["network"] == key].sort_values("k")
        if sub.empty:
            continue
        ax1.plot(
            sub["k"],
            -sub["pct_change"],
            marker=marker,
            lw=2.0,
            markersize=5.2,
            color=color,
            label=label,
        )
    ax1.axhspan(0.0, 0.14, color=PALETTE["teal"], alpha=0.07)
    ax1.axhline(0.0, color="#475569", lw=1.0, ls="--")
    ax1.set_xlabel("Simultaneous Street Closures (k)")
    ax1.set_ylabel("Citywide Travel-Time Reduction (%)  [Positive = Faster]")
    ax1.set_xticks(range(1, 11))
    ax1.set_ylim(-0.58, 0.13)
    ax1.set_title("A. Cumulative Savings & Finite Capacity up to k = 10", loc="left")
    ax1.legend(loc="lower left", fontsize=7.6, ncol=2)

    demand_df = rob_df[rob_df["sweep_type"] == "demand_multiplier"]
    band_cities = [
        ("Eastern-Massachusetts", "E. Mass.", PALETTE["navy"], "o"),
        ("Anaheim", "Anaheim", PALETTE["blue"], "s"),
        ("manhattan", "Manhattan", PALETTE["crimson"], "^"),
        ("seattle", "Seattle", PALETTE["teal"], "D"),
        ("pittsburgh", "Pittsburgh", PALETTE["amber"], "v"),
        ("washington_dc", "Washington DC", PALETTE["purple"], "P"),
    ]
    ax2.axvspan(0.8, 1.2, color=PALETTE["teal"], alpha=0.10, label="Rush-Hour Band-Pass")
    ax2.axhline(0.0, color="#475569", lw=1.0, ls="--")
    for key, label, color, marker in band_cities:
        sub = demand_df[demand_df["network"] == key].sort_values("param_value")
        if sub.empty:
            continue
        ax2.plot(
            sub["param_value"],
            sub["pct_change"],
            marker=marker,
            lw=2.0,
            markersize=5.5,
            color=color,
            label=label,
        )
    ax2.set_xlabel("Demand Multiplier (Relative to Rush-Hour Baseline)")
    ax2.set_ylabel("Citywide Travel-Time Change (%)  [Negative = Faster]")
    ax2.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4])
    ax2.set_ylim(-0.62, 0.36)
    ax2.set_title("B. Universal Rush-Hour Band-Pass Phase Transition", loc="left")
    ax2.legend(loc="lower right", fontsize=7.5, ncol=1, framealpha=0.9)
    fig.tight_layout()
    save_dual_figure(fig, fig_dir, "fig4_high_k_and_bandpass")


def plot_fig5_structural_motifs(results_dir: Path, fig_dir: Path) -> None:
    feat_df = pd.read_csv(results_dir / "motif_edge_features.csv")
    clf_info = json.loads((results_dir / "motif_classifier.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
    pos = feat_df[feat_df["is_braess"] == 1]["bottleneck_feed_ratio"].clip(upper=10.0)
    neg = feat_df[feat_df["is_braess"] == 0]["bottleneck_feed_ratio"].clip(upper=10.0)
    bp = ax1.boxplot(
        [neg, pos],
        tick_labels=[f"Non-Braess\n(n={len(neg):,})", f"Verified Braess\n(n={len(pos)})"],
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 2.0},
    )
    bp["boxes"][0].set_facecolor(PALETTE["slate"])
    bp["boxes"][1].set_facecolor(PALETTE["teal"])
    ax1.set_ylabel("Bottleneck Feed Ratio\n(Neighbor Peak v/c  /  Own v/c)")
    ax1.set_title("A. Quiet Shortcuts Feeding Loud Bottlenecks (p = 0.0013)", loc="left")
    ax1.annotate(
        f"Median: {pos.median():.2f} vs. {neg.median():.2f}\nMann-Whitney p = 0.0013",
        xy=(2.0, pos.median()),
        xytext=(1.15, 5.4),
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F8FAFC", "ec": PALETTE["teal"]},
    )

    nice_names = {
        "bottleneck_feed_ratio": "Bottleneck Feed Ratio",
        "upstream_max_vc": "Upstream Max v/c",
        "free_flow_time": "Free-Flow Travel Time",
        "capacity": "Link Capacity",
        "pigouvian_externality": "Own Pigouvian Externality",
        "detour_ratio": "Detour Ratio",
        "vc_ratio": "Own Utilization (v/c)",
        "downstream_max_vc": "Downstream Max v/c",
        "delay_ratio": "Own Delay Ratio",
        "u_out_degree": "Origin Out-Degree",
    }
    imp = clf_info["feature_importances"]
    top_items = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)[:9]
    labels = [nice_names.get(k, k) for k, _ in top_items][::-1]
    vals = [v for _, v in top_items][::-1]
    colors = [PALETTE["teal"] if i >= len(vals) - 2 else PALETTE["blue"] for i in range(len(vals))]
    ax2.barh(labels, vals, color=colors)
    ax2.set_xlabel("Random Forest Feature Importance")
    ax2.set_title(f"B. Out-of-Sample Motif Predictors (5-Fold CV AUC = {clf_info['cv_roc_auc']:.3f})", loc="left")
    fig.tight_layout()
    save_dual_figure(fig, fig_dir, "fig5_structural_motifs")


def generate_all_figures(config_path: Path) -> None:
    apply_publication_style()
    cfg = load_config(config_path)
    results_dir = cfg.root_dir / "results"
    fig_dir = cfg.root_dir / "paper" / "figures"
    plot_fig1_pipeline_and_mechanism(results_dir, fig_dir)
    plot_fig2_benchmark_comparison(results_dir, fig_dir)
    plot_fig3_city_braess_maps(cfg, fig_dir)
    plot_fig4_high_k_and_bandpass(results_dir, fig_dir)
    plot_fig5_structural_motifs(results_dir, fig_dir)
    print(f"[Figures] Saved 5 publication vector PDF + PNG figures to {fig_dir}")


if __name__ == "__main__":
    generate_all_figures(Path("config.yaml"))
