from dataclasses import dataclass
import numpy as np

from braess_map.discovery.adjoint import (
    compute_hybrid_ber_scores,
    compute_laplacian_adjoint,
    compute_multi_origin_adjoint,
)
from braess_map.models import (
    ClosureEvaluation,
    DiscoveryConfig,
    EquilibriumResult,
    RoadNetwork,
    SolverConfig,
)
from braess_map.solver.wardrop import (
    EquilibriumOptions,
    evaluate_edge_removal,
    solve_wardrop_equilibrium,
)


@dataclass(frozen=True)
class VerifyRequest:
    scores: np.ndarray
    baseline: EquilibriumResult
    solver: SolverConfig
    top_k: int
    ascending: bool = True


@dataclass(frozen=True)
class BeamSearchConfig:
    solver: SolverConfig
    discovery: DiscoveryConfig
    use_multi_origin: bool = True
    score_mode: str = "d_tstt_d_tau"


def physical_road_mask(network: RoadNetwork) -> np.ndarray:
    return np.array(
        [h != "connector" for h in network.edge_highways], dtype=np.bool_
    )


def rank_active_edges(
    scores: np.ndarray,
    flows_and_mask: tuple[np.ndarray, np.ndarray],
    ascending: bool,
) -> np.ndarray:
    flows, allowed = flows_and_mask
    active = np.flatnonzero((flows > 1e-9) & allowed)
    if active.size == 0:
        return np.array([], dtype=np.int64)
    active_scores = scores[active]
    order = np.argsort(active_scores if ascending else -active_scores, kind="mergesort")
    return active[order]


def verify_ranked_candidates(
    network: RoadNetwork,
    request: VerifyRequest,
) -> list[ClosureEvaluation]:
    allowed = physical_road_mask(network)
    ranked = rank_active_edges(
        request.scores, (request.baseline.flows, allowed), request.ascending
    )
    selected = ranked[: request.top_k]
    evaluations: list[ClosureEvaluation] = []
    for edge_id in selected:
        ev = evaluate_edge_removal(
            network, (int(edge_id),), (request.baseline, request.solver)
        )
        evaluations.append(
            ClosureEvaluation(
                removed_edges=ev.removed_edges,
                connected=ev.connected,
                baseline_tstt=ev.baseline_tstt,
                new_tstt=ev.new_tstt,
                delta_tstt=ev.delta_tstt,
                pct_change=ev.pct_change,
                relative_gap=ev.relative_gap,
                runtime_sec=ev.runtime_sec,
                score=float(request.scores[edge_id]),
            )
        )
    return evaluations


def extract_adjoint_scores(
    network: RoadNetwork,
    eq: EquilibriumResult,
    cfg: BeamSearchConfig,
) -> np.ndarray:
    if cfg.score_mode == "hybrid_net":
        score, _, _ = compute_hybrid_ber_scores(network, eq, cfg.discovery)
        return score
    adj = (
        compute_multi_origin_adjoint(network, eq, cfg.discovery)
        if cfg.use_multi_origin
        else compute_laplacian_adjoint(network, eq, cfg.discovery)
    )
    if cfg.score_mode == "flow_weighted":
        return adj.flow_weighted_score
    if cfg.score_mode == "rel_time":
        return adj.d_tstt_d_rel_time
    if cfg.score_mode == "ber":
        return adj.ber_score
    return adj.d_tstt_d_tau


def expand_closure_state(
    network: RoadNetwork,
    state: tuple[int, ...],
    baseline: EquilibriumResult,
    cfg: BeamSearchConfig,
) -> list[ClosureEvaluation]:
    active_mask = np.ones(network.num_edges, dtype=np.bool_)
    if state:
        active_mask[list(state)] = False
    eq = solve_wardrop_equilibrium(
        network,
        EquilibriumOptions(
            solver=cfg.solver,
            active_mask=active_mask,
            track_origin_flows=cfg.use_multi_origin,
        ),
    )
    scores = extract_adjoint_scores(network, eq, cfg)
    allowed = physical_road_mask(network) & active_mask
    ranked = rank_active_edges(scores, (eq.flows, allowed), ascending=True)
    candidates: list[ClosureEvaluation] = []
    budget = max(cfg.discovery.multi_edge_beam, 6)
    for next_edge in ranked[:budget]:
        new_set = tuple(sorted((*state, int(next_edge))))
        ev = evaluate_edge_removal(network, new_set, (baseline, cfg.solver))
        if ev.connected:
            candidates.append(ev)
    return candidates


def run_multi_edge_beam_search(
    network: RoadNetwork,
    baseline: EquilibriumResult,
    cfg: BeamSearchConfig,
) -> dict[int, list[ClosureEvaluation]]:
    beam: list[tuple[int, ...]] = [()]
    results_by_k: dict[int, list[ClosureEvaluation]] = {}
    for k in range(1, cfg.discovery.multi_edge_k + 1):
        seen: dict[tuple[int, ...], ClosureEvaluation] = {}
        for state in beam:
            for ev in expand_closure_state(network, state, baseline, cfg):
                seen[ev.removed_edges] = ev
        ordered = sorted(seen.values(), key=lambda item: item.delta_tstt)
        results_by_k[k] = ordered
        width = min(cfg.discovery.multi_edge_beam, len(ordered))
        beam = [ev.removed_edges for ev in ordered[: max(width // 2, 1)]]
        if not beam:
            break
    return results_by_k
