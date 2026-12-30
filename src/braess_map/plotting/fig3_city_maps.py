from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from braess_map.config import load_config
from braess_map.data.osm import calibrate_rush_hour_demand, load_osm_city_network
from braess_map.models import ExperimentConfig, RoadNetwork
from braess_map.plotting.style import (
    COLORS,
    add_editorial_header,
    save_hero_figure,
)
from braess_map.solver.wardrop import EquilibriumOptions, solve_wardrop_equilibrium


@dataclass(frozen=True)
class CityMapSpec:
    city_key: str
    title: str
    callout_text: str
    text_offset: tuple[float, float]
    zoom_frac: float


def add_scale_bar(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
    center_lat: float,
) -> None:
    x0, x1, y0, y1 = bounds
    deg_per_500m = 500.0 / (111320.0 * np.cos(np.radians(center_lat)))
    bx = x0 + 0.05 * (x1 - x0)
    by = y0 + 0.06 * (y1 - y0)
    ax.plot([bx, bx + deg_per_500m], [by, by], color=COLORS["ink"], lw=2.2, solid_capstyle="butt", zorder=9)
    ax.text(
        bx + 0.5 * deg_per_500m,
        by + 0.02 * (y1 - y0),
        "500 m",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=COLORS["ink"],
        zorder=9,
    )


def render_citylab_panel(
    ax: plt.Axes,
    network: RoadNetwork,
    render_data: tuple[np.ndarray, np.ndarray, int, CityMapSpec, str],
) -> None:
    base_times, new_times, removed_id, spec, metric_line = render_data
    lat = network.node_lat
    lon = network.node_lon
    u_idx = network.edge_u
    v_idx = network.edge_v
    delta_pct = 100.0 * (new_times - base_times) / np.maximum(base_times, 1e-9)
    bg_minor = []
    bg_major = []
    reroute_segs = []
    relief_med = []
    relief_high = []
    for eid in range(network.num_edges):
        if eid == removed_id:
            continue
        seg = [(lon[u_idx[eid]], lat[u_idx[eid]]), (lon[v_idx[eid]], lat[v_idx[eid]])]
        hw = network.edge_highways[eid]
        if delta_pct[eid] < -2.0:
            relief_high.append(seg)
        elif delta_pct[eid] < -0.25:
            relief_med.append(seg)
        elif delta_pct[eid] > 0.35:
            reroute_segs.append(seg)
        elif hw in ("motorway", "trunk", "primary"):
            bg_major.append(seg)
        else:
            bg_minor.append(seg)
    ax.set_facecolor(COLORS["bg_map"])
    ax.grid(False)
    if bg_minor:
        ax.add_collection(LineCollection(bg_minor, colors="#E2E8F0", linewidths=0.55, alpha=0.85, zorder=1))
    if bg_major:
        ax.add_collection(LineCollection(bg_major, colors="#CBD5E1", linewidths=0.95, alpha=0.90, zorder=2))
    if reroute_segs:
        ax.add_collection(LineCollection(reroute_segs, colors=COLORS["amber"], linewidths=1.35, alpha=0.45, zorder=3))
    if relief_med:
        ax.add_collection(LineCollection(relief_med, colors=COLORS["teal_light"], linewidths=2.2, alpha=0.85, zorder=4))
    if relief_high:
        ax.add_collection(LineCollection(relief_high, colors=COLORS["teal"], linewidths=3.4, alpha=0.98, zorder=5))
    rx = [lon[u_idx[removed_id]], lon[v_idx[removed_id]]]
    ry = [lat[u_idx[removed_id]], lat[v_idx[removed_id]]]
    ax.plot(rx, ry, color="#FECACA", linewidth=9.0, solid_capstyle="round", alpha=0.9, zorder=6)
    ax.plot(rx, ry, color=COLORS["crimson"], linewidth=4.2, solid_capstyle="round", zorder=7)
    mx = 0.5 * (rx[0] + rx[1])
    my = 0.5 * (ry[0] + ry[1])
    center_lat = float(np.mean(lat))
    aspect = 1.0 / np.cos(np.radians(center_lat))
    half_lat = spec.zoom_frac * float(lat.max() - lat.min())
    half_lon = half_lat * aspect * 1.18
    x0, x1 = mx - half_lon, mx + half_lon
    y0, y1 = my - half_lat, my + half_lat
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(aspect)
    dx, dy = spec.text_offset
    ax.annotate(
        spec.callout_text,
        xy=(mx, my),
        xytext=(mx + dx * half_lon, my + dy * half_lat),
        fontsize=8.0,
        fontweight="bold",
        color=COLORS["ink"],
        va="center",
        ha="center",
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": COLORS["crimson"], "lw": 1.3, "alpha": 0.96},
        arrowprops={"arrowstyle": "->,head_width=0.25", "color": COLORS["crimson"], "lw": 1.6, "connectionstyle": "arc3,rad=0.12"},
        zorder=10,
    )
    add_scale_bar(ax, (x0, x1, y0, y1), center_lat)
    ax.set_title(spec.title, loc="left", fontsize=10.5, pad=14)
    ax.text(0.0, 1.015, metric_line, transform=ax.transAxes, fontsize=8.0, color=COLORS["subink"], va="bottom")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#CBD5E1")
        spine.set_linewidth(0.8)


def plot_fig3_city_maps(cfg: ExperimentConfig, fig_dir: Path) -> None:
    results_dir = cfg.root_dir / "results"
    local_df = pd.read_csv(results_dir / "local_corridor_impact.csv")
    specs = [
        CityMapSpec(
            "manhattan",
            "A. Manhattan, NY",
            "East 23rd St feeder closed\n-> -17.0% bottleneck jam\n-> -1.01% across 479 affected ODs",
            (0.28, 0.56),
            0.22,
        ),
        CityMapSpec(
            "boston",
            "B. Boston, MA",
            "Tremont St closed\n-> -14.3% bottleneck jam\n-> -8.8% max commuter speedup",
            (0.22, 0.58),
            0.22,
        ),
        CityMapSpec(
            "seattle",
            "C. Seattle, WA",
            "Boren Ave diagonal closed\n-> -8.2% bottleneck jam\n-> 22% of commuters impacted",
            (-0.34, -0.44),
            0.22,
        ),
        CityMapSpec(
            "washington_dc",
            "D. Washington, DC",
            "7th St NW/SW closed\n-> -7.5% bottleneck jam\n-> 533-1,066 veh-hr saved/yr",
            (0.32, 0.52),
            0.22,
        ),
    ]
    city_map = {c.name: c for c in cfg.osm_cities}
    raw_dir = cfg.root_dir / "data" / "raw"
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 10.4))
    add_editorial_header(
        fig,
        "Closing one quiet street measurably relieves major rush-hour bottlenecks in four U.S. cities",
        "Minimalist OpenStreetMap arterial cartography at rush-hour equilibrium (TTI = 1.40): removed Braess link (crimson) vs. verified congestion relief (teal).",
    )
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
        metric_line = (
            f"Citywide: {row['citywide_pct']:+.3f}%  |  "
            f"Annual peak savings: {row['annual_vh_saved_250hr']:.0f}-{row['annual_vh_saved_500hr']:.0f} veh-hr/yr"
        )
        render_citylab_panel(
            ax, cal_net, (base_eq.link_times, new_eq.link_times, eid, spec, metric_line)
        )
    handles = [
        plt.Line2D([0], [0], color=COLORS["crimson"], lw=4.0, label="Removed Braess Shortcut"),
        plt.Line2D([0], [0], color=COLORS["teal"], lw=3.2, label="Major Relief (Faster >2%)"),
        plt.Line2D([0], [0], color=COLORS["teal_light"], lw=2.2, label="Moderate Relief (0.25-2%)"),
        plt.Line2D([0], [0], color=COLORS["amber"], lw=1.6, alpha=0.65, label="Minor Reroute Absorption"),
        plt.Line2D([0], [0], color="#CBD5E1", lw=1.2, label="Unchanged Arterial Grid"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.008), fontsize=8.3)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.865, bottom=0.06, wspace=0.10, hspace=0.18)
    save_hero_figure(fig, fig_dir, "fig3_city_braess_maps")
