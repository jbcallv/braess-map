from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from braess_map.config import load_config
from braess_map.data.osm import calibrate_rush_hour_demand, load_osm_city_network
from braess_map.data.tntp import load_tntp_network
from braess_map.discovery.adjoint import compute_hybrid_ber_scores
from braess_map.discovery.search import physical_road_mask, rank_active_edges
from braess_map.experiments.benchmark import is_verified_braess
from braess_map.models import (
    ClosureEvaluation,
    EquilibriumResult,
    ExperimentConfig,
    RoadNetwork,
)
from braess_map.solver.wardrop import (
    EquilibriumOptions,
    evaluate_edge_removal,
    solve_wardrop_equilibrium,
)

AM_PEAK_HOURS_PER_YEAR = 250.0
AM_PM_PEAK_HOURS_PER_YEAR = 500.0
HIGH_K_TARGETS = (
    "Anaheim",
    "manhattan",
    "seattle",
    "pittsburgh",
    "boston",
    "washington_dc",
    "austin",
)


@dataclass(frozen=True)
class LocalImpactStats:
    network: str
    edge_id: int
    edge_name: str
    citywide_pct: float
    delta_tstt_veh_min: float
    affected_od_pairs: int
    total_od_pairs: int
    affected_demand_share_pct: float
    affected_od_pct_change: float
    improved_od_pairs: int
    improved_od_pct_change: float
    max_single_od_speedup_pct: float
    top_bottleneck_relief_pct: float
    vh_saved_per_peak_hr: float
    annual_vh_saved_250hr: float
    annual_vh_saved_500hr: float


def compute_od_travel_times(
    network: RoadNetwork,
    link_times: np.ndarray,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    mask = (
        np.ones(network.num_edges, dtype=np.bool_)
        if active_mask is None
        else active_mask
    )
    ids = np.flatnonzero(mask)
    mat = sparse.csr_matrix(
        (link_times[ids], (network.edge_u[ids], network.edge_v[ids])),
        shape=(network.num_nodes, network.num_nodes),
    )
    return dijkstra(mat, directed=True, indices=network.origins)


def compute_local_corridor_impact(
    network: RoadNetwork,
    edge_id: int,
    base_and_cfg: tuple[EquilibriumResult, ExperimentConfig],
) -> LocalImpactStats:
    base_eq, cfg = base_and_cfg
    active_mask = np.ones(network.num_edges, dtype=np.bool_)
    active_mask[edge_id] = False
    new_eq = solve_wardrop_equilibrium(
        network,
        EquilibriumOptions(solver=cfg.strict_solver, active_mask=active_mask),
    )
    d_base = compute_od_travel_times(network, base_eq.link_times, None)
    d_new = compute_od_travel_times(network, new_eq.link_times, active_mask)
    od = network.od_matrix
    pos = (od > 0.0) & np.isfinite(d_base) & np.isfinite(d_new) & (d_base > 1e-9)
    rel_diff = np.zeros_like(d_base)
    rel_diff[pos] = (d_new[pos] - d_base[pos]) / d_base[pos]
    tol = max(10.0 * max(base_eq.relative_gap, new_eq.relative_gap), 5e-4)
    affected = pos & (np.abs(rel_diff) > tol)
    improved = pos & (rel_diff < -tol)
    aff_base_tt = float(np.sum(od[affected] * d_base[affected]))
    aff_new_tt = float(np.sum(od[affected] * d_new[affected]))
    aff_pct = (
        100.0 * (aff_new_tt - aff_base_tt) / aff_base_tt
        if aff_base_tt > 1e-9
        else 0.0
    )
    imp_base_tt = float(np.sum(od[improved] * d_base[improved]))
    imp_new_tt = float(np.sum(od[improved] * d_new[improved]))
    imp_pct = (
        100.0 * (imp_new_tt - imp_base_tt) / imp_base_tt
        if imp_base_tt > 1e-9
        else 0.0
    )
    max_speedup = (
        float(-100.0 * np.min(rel_diff[improved])) if np.any(improved) else 0.0
    )
    link_pct = np.where(
        (base_eq.flows > 1e-6) & active_mask,
        100.0 * (new_eq.link_times - base_eq.link_times) / np.maximum(base_eq.link_times, 1e-9),
        0.0,
    )
    top_bn_relief = float(-np.min(link_pct))
    delta_tstt = new_eq.tstt - base_eq.tstt
    city_pct = 100.0 * delta_tstt / max(base_eq.tstt, 1e-12)
    vh_peak = max(-delta_tstt, 0.0) / 60.0
    return LocalImpactStats(
        network=network.name,
        edge_id=edge_id,
        edge_name=network.edge_names[edge_id],
        citywide_pct=city_pct,
        delta_tstt_veh_min=delta_tstt,
        affected_od_pairs=int(np.sum(affected)),
        total_od_pairs=int(np.sum(pos)),
        affected_demand_share_pct=100.0 * float(np.sum(od[affected])) / max(network.total_demand, 1e-9),
        affected_od_pct_change=aff_pct,
        improved_od_pairs=int(np.sum(improved)),
        improved_od_pct_change=imp_pct,
        max_single_od_speedup_pct=max_speedup,
        top_bottleneck_relief_pct=top_bn_relief,
        vh_saved_per_peak_hr=vh_peak,
        annual_vh_saved_250hr=vh_peak * AM_PEAK_HOURS_PER_YEAR,
        annual_vh_saved_500hr=vh_peak * AM_PM_PEAK_HOURS_PER_YEAR,
    )


def select_best_next_closure(
    network: RoadNetwork,
    current_set: tuple[int, ...],
    base_and_cfg: tuple[EquilibriumResult, ExperimentConfig],
) -> ClosureEvaluation | None:
    baseline, cfg = base_and_cfg
    active_mask = np.ones(network.num_edges, dtype=np.bool_)
    if current_set:
        active_mask[list(current_set)] = False
    curr_eq = solve_wardrop_equilibrium(
        network,
        EquilibriumOptions(
            solver=cfg.solver,
            active_mask=active_mask,
            track_origin_flows=True,
        ),
    )
    scores, _, _ = compute_hybrid_ber_scores(network, curr_eq, cfg.discovery)
    allowed = physical_road_mask(network) & active_mask
    ranked = rank_active_edges(scores, (curr_eq.flows, allowed), ascending=True)
    best_ev: ClosureEvaluation | None = None
    seen_names: set[str] = set()
    tried = 0
    for cand in ranked:
        eid = int(cand)
        name = network.edge_names[eid]
        if name in seen_names and not name.startswith("unnamed") and "->" not in name:
            continue
        seen_names.add(name)
        trial = tuple(sorted((*current_set, eid)))
        ev = evaluate_edge_removal(network, trial, (baseline, cfg.solver))
        tried += 1
        if ev.connected and (best_ev is None or ev.delta_tstt < best_ev.delta_tstt):
            best_ev = ev
        if tried >= 14:
            break
    return best_ev


def run_high_k_adjoint_search(
    network: RoadNetwork,
    baseline: EquilibriumResult,
    cfg: ExperimentConfig,
) -> list[dict]:
    rows: list[dict] = []
    current_set: tuple[int, ...] = ()
    best_so_far = 0.0
    for k in range(1, 11):
        prev_set = set(current_set)
        step_ev = select_best_next_closure(network, current_set, (baseline, cfg))
        if step_ev is None:
            break
        current_set = step_ev.removed_edges
        added_ids = set(current_set) - prev_set
        added_name = (
            network.edge_names[next(iter(added_ids))] if added_ids else ""
        )
        need_strict = k in (1, 3, 5, 10)
        final_ev = (
            evaluate_edge_removal(network, current_set, (baseline, cfg.strict_solver))
            if need_strict
            else step_ev
        )
        if final_ev.delta_tstt < best_so_far:
            best_so_far = final_ev.delta_tstt
        names = " + ".join(network.edge_names[e] for e in current_set)
        vh_peak = max(-final_ev.delta_tstt, 0.0) / 60.0
        rows.append(
            {
                "network": network.name,
                "k": k,
                "removed_edges": ",".join(str(e) for e in current_set),
                "edge_names": names,
                "connected": final_ev.connected,
                "verified_braess": is_verified_braess(final_ev, baseline.relative_gap),
                "strict_verified": need_strict,
                "baseline_tstt": final_ev.baseline_tstt,
                "new_tstt": final_ev.new_tstt,
                "delta_tstt": final_ev.delta_tstt,
                "pct_change": final_ev.pct_change,
                "vh_saved_per_peak_hr": vh_peak,
                "annual_vh_saved_250hr": vh_peak * AM_PEAK_HOURS_PER_YEAR,
                "annual_vh_saved_500hr": vh_peak * AM_PM_PEAK_HOURS_PER_YEAR,
                "relative_gap": final_ev.relative_gap,
            }
        )
        print(
            f"  [{network.name}] k={k:2d} pct={final_ev.pct_change:+.4f}% "
            f"({-final_ev.delta_tstt:+.1f} veh-min) rg={final_ev.relative_gap:.1e} "
            f"added={added_name}"
        )
    return rows


def load_named_network(name: str, cfg: ExperimentConfig) -> RoadNetwork:
    raw_dir = cfg.root_dir / "data" / "raw"
    for spec in cfg.tntp_networks:
        if spec.name == name:
            return load_tntp_network(spec, raw_dir)
    for city in cfg.osm_cities:
        if city.name == name:
            raw_net = load_osm_city_network(city, raw_dir)
            cal_net, _ = calibrate_rush_hour_demand(
                raw_net, cfg.discovery.target_tti, cfg.solver
            )
            return cal_net
    raise ValueError(f"Unknown network: {name}")


def run_additions(config_path: Path) -> None:
    cfg = load_config(config_path)
    out_dir = cfg.root_dir / "results"
    single_df = pd.read_csv(out_dir / "single_edge_discoveries.csv")
    top_edges = (
        single_df.sort_values("pct_change")
        .groupby("network", as_index=False)
        .first()
    )
    local_rows: list[dict] = []
    high_k_rows: list[dict] = []
    for row in top_edges.itertuples(index=False):
        net = load_named_network(str(row.network), cfg)
        print(f"[Additions] {net.name}: top edge {row.edge_id} ({row.edge_name})")
        base_eq = solve_wardrop_equilibrium(
            net,
            EquilibriumOptions(solver=cfg.strict_solver, track_origin_flows=True),
        )
        stats = compute_local_corridor_impact(
            net, int(row.edge_id), (base_eq, cfg)
        )
        local_rows.append(stats.__dict__)
        if net.name in HIGH_K_TARGETS:
            high_k_rows.extend(run_high_k_adjoint_search(net, base_eq, cfg))
    pd.DataFrame(local_rows).to_csv(out_dir / "local_corridor_impact.csv", index=False)
    pd.DataFrame(high_k_rows).to_csv(out_dir / "high_k_closures.csv", index=False)
    print(f"[Complete] Saved local_corridor_impact.csv and high_k_closures.csv")


if __name__ == "__main__":
    run_additions(Path("config.yaml"))
