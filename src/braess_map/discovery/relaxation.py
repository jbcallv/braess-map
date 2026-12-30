from dataclasses import dataclass
import time
import numpy as np

from braess_map.discovery.adjoint import compute_multi_origin_adjoint
from braess_map.models import DiscoveryConfig, RoadNetwork, SolverConfig
from braess_map.solver.wardrop import EquilibriumOptions, solve_wardrop_equilibrium


@dataclass(frozen=True)
class RelaxationContext:
    solver: SolverConfig
    discovery: DiscoveryConfig
    use_multi_origin: bool = True


@dataclass(frozen=True)
class RelaxationResult:
    final_tolls: np.ndarray
    normalized_tolls: np.ndarray
    best_tstt: float
    tstt_history: tuple[float, ...]
    runtime_sec: float


def build_relaxed_solver(base: SolverConfig) -> SolverConfig:
    return SolverConfig(
        max_iterations=min(base.max_iterations, 300),
        relative_gap_tol=max(base.relative_gap_tol, 1e-4),
        step_search_iters=base.step_search_iters,
        min_positive_flow=base.min_positive_flow,
    )


def run_impedance_mask_relaxation(
    network: RoadNetwork,
    ctx: RelaxationContext,
) -> RelaxationResult:
    start_time = time.perf_counter()
    fast_solver = build_relaxed_solver(ctx.solver)
    tau = np.zeros(network.num_edges, dtype=np.float64)
    tau_cap = network.free_flow_time * ctx.discovery.relax_penalty_scale
    best_tstt = float("inf")
    best_tau = tau.copy()
    history: list[float] = []
    for _ in range(ctx.discovery.relax_steps):
        eq = solve_wardrop_equilibrium(
            network,
            EquilibriumOptions(
                solver=fast_solver,
                extra_toll=tau,
                track_origin_flows=ctx.use_multi_origin,
            ),
        )
        history.append(eq.tstt)
        if eq.tstt < best_tstt:
            best_tstt = eq.tstt
            best_tau = tau.copy()
        adj = compute_multi_origin_adjoint(network, eq, ctx.discovery)
        step_vec = adj.lambda_vec
        scale = float(np.max(np.abs(step_vec)))
        if scale <= 1e-12:
            break
        normalized = step_vec / scale
        tau = np.clip(
            tau + ctx.discovery.relax_lr * network.free_flow_time * normalized,
            0.0,
            tau_cap,
        )
    norm_tolls = best_tau / np.maximum(network.free_flow_time, 1e-6)
    return RelaxationResult(
        final_tolls=best_tau,
        normalized_tolls=norm_tolls,
        best_tstt=best_tstt,
        tstt_history=tuple(history),
        runtime_sec=time.perf_counter() - start_time,
    )
