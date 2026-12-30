from dataclasses import replace
import numpy as np

from braess_map.models import (
    DemandSweepConfig,
    RoadNetwork,
    SolverConfig,
)
from braess_map.solver.wardrop import (
    EquilibriumOptions,
    evaluate_edge_removal,
    solve_wardrop_equilibrium,
)


def scale_network_demand(network: RoadNetwork, multiplier: float) -> RoadNetwork:
    return replace(network, od_matrix=network.od_matrix * multiplier)


def set_network_bpr_beta(network: RoadNetwork, beta_value: float) -> RoadNetwork:
    return replace(
        network,
        bpr_beta=np.full(network.num_edges, beta_value, dtype=np.float64),
    )


def run_demand_robustness_sweep(
    network: RoadNetwork,
    removed_edges: tuple[int, ...],
    sweep_and_solver: tuple[DemandSweepConfig, SolverConfig],
) -> list[dict]:
    sweep_cfg, solver = sweep_and_solver
    records: list[dict] = []
    for mult in sweep_cfg.multipliers:
        scaled = scale_network_demand(network, mult)
        base = solve_wardrop_equilibrium(scaled, EquilibriumOptions(solver=solver))
        ev = evaluate_edge_removal(scaled, removed_edges, (base, solver))
        records.append(
            {
                "network": network.name,
                "removed_edges": ",".join(str(e) for e in removed_edges),
                "sweep_type": "demand_multiplier",
                "param_value": mult,
                "connected": ev.connected,
                "baseline_tstt": ev.baseline_tstt,
                "new_tstt": ev.new_tstt,
                "delta_tstt": ev.delta_tstt,
                "pct_change": ev.pct_change,
                "relative_gap": ev.relative_gap,
            }
        )
    return records


def run_beta_robustness_sweep(
    network: RoadNetwork,
    removed_edges: tuple[int, ...],
    sweep_and_solver: tuple[DemandSweepConfig, SolverConfig],
) -> list[dict]:
    sweep_cfg, solver = sweep_and_solver
    records: list[dict] = []
    for beta_val in sweep_cfg.bpr_betas:
        modified = set_network_bpr_beta(network, beta_val)
        base = solve_wardrop_equilibrium(modified, EquilibriumOptions(solver=solver))
        ev = evaluate_edge_removal(modified, removed_edges, (base, solver))
        records.append(
            {
                "network": network.name,
                "removed_edges": ",".join(str(e) for e in removed_edges),
                "sweep_type": "bpr_beta",
                "param_value": beta_val,
                "connected": ev.connected,
                "baseline_tstt": ev.baseline_tstt,
                "new_tstt": ev.new_tstt,
                "delta_tstt": ev.delta_tstt,
                "pct_change": ev.pct_change,
                "relative_gap": ev.relative_gap,
            }
        )
    return records
