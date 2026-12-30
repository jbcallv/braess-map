import numpy as np

from braess_map.discovery.baselines import compute_congestion_scores
from braess_map.discovery.relaxation import (
    RelaxationContext,
    run_impedance_mask_relaxation,
)
from braess_map.discovery.search import (
    BeamSearchConfig,
    physical_road_mask,
    rank_active_edges,
    run_multi_edge_beam_search,
)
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


def compute_synergy_pct(
    network: RoadNetwork,
    combo_ev: ClosureEvaluation,
    single_map_and_base: tuple[dict[int, ClosureEvaluation], EquilibriumResult, ExperimentConfig],
) -> float:
    single_map, baseline, cfg = single_map_and_base
    sum_single_gain = 0.0
    for edge_id in combo_ev.removed_edges:
        ev = single_map.get(edge_id)
        if ev is None:
            ev = evaluate_edge_removal(network, (edge_id,), (baseline, cfg.solver))
            single_map[edge_id] = ev
        if ev.connected and ev.delta_tstt < 0.0:
            sum_single_gain += -ev.delta_tstt
    combo_gain = max(-combo_ev.delta_tstt, 0.0)
    return 100.0 * (combo_gain - sum_single_gain) / max(baseline.tstt, 1e-12)


def run_greedy_congestion_multi_edge(
    network: RoadNetwork,
    baseline: EquilibriumResult,
    cfg: ExperimentConfig,
) -> dict[int, ClosureEvaluation]:
    selected: list[int] = []
    best_by_k: dict[int, ClosureEvaluation] = {}
    for k in range(1, cfg.discovery.multi_edge_k + 1):
        active_mask = np.ones(network.num_edges, dtype=np.bool_)
        if selected:
            active_mask[selected] = False
        eq = solve_wardrop_equilibrium(
            network, EquilibriumOptions(solver=cfg.solver, active_mask=active_mask)
        )
        scores = compute_congestion_scores(network, eq)
        allowed = physical_road_mask(network) & active_mask
        ranked = rank_active_edges(scores, (eq.flows, allowed), ascending=False)
        best_ev: ClosureEvaluation | None = None
        for cand in ranked[:6]:
            trial = tuple(sorted((*selected, int(cand))))
            ev = evaluate_edge_removal(network, trial, (baseline, cfg.solver))
            if ev.connected and (best_ev is None or ev.delta_tstt < best_ev.delta_tstt):
                best_ev = ev
        if best_ev is None:
            break
        selected = list(best_ev.removed_edges)
        best_by_k[k] = best_ev
    return best_by_k


def format_multi_edge_row(
    network: RoadNetwork,
    method_and_k: tuple[str, int],
    ev_and_synergy: tuple[ClosureEvaluation, float, float],
) -> dict:
    method_name, k = method_and_k
    ev, synergy_pct, base_rg = ev_and_synergy
    names = " + ".join(network.edge_names[e] for e in ev.removed_edges)
    return {
        "network": network.name,
        "method": method_name,
        "k": k,
        "removed_edges": ",".join(str(e) for e in ev.removed_edges),
        "edge_names": names,
        "connected": ev.connected,
        "verified_braess": is_verified_braess(ev, base_rg),
        "baseline_tstt": ev.baseline_tstt,
        "new_tstt": ev.new_tstt,
        "delta_tstt": ev.delta_tstt,
        "pct_change": ev.pct_change,
        "synergy_pct": synergy_pct,
        "relative_gap": ev.relative_gap,
    }


def run_multi_edge_study(
    network: RoadNetwork,
    baseline: EquilibriumResult,
    cfg_and_single_map: tuple[ExperimentConfig, dict[int, ClosureEvaluation]],
) -> list[dict]:
    cfg, single_map = cfg_and_single_map
    rows: list[dict] = []
    beam_cfg = BeamSearchConfig(
        solver=cfg.solver,
        discovery=cfg.discovery,
        use_multi_origin=True,
        score_mode="hybrid_net",
    )
    beam_res = run_multi_edge_beam_search(network, baseline, beam_cfg)
    for k, evals in beam_res.items():
        if not evals:
            continue
        best_ev = evals[0]
        strict_ev = evaluate_edge_removal(
            network, best_ev.removed_edges, (baseline, cfg.strict_solver)
        )
        syn = compute_synergy_pct(network, strict_ev, (single_map, baseline, cfg))
        rows.append(
            format_multi_edge_row(
                network,
                ("AGBD_Beam", k),
                (strict_ev, syn, baseline.relative_gap),
            )
        )
    greedy_res = run_greedy_congestion_multi_edge(network, baseline, cfg)
    for k, ev in greedy_res.items():
        syn = compute_synergy_pct(network, ev, (single_map, baseline, cfg))
        rows.append(
            format_multi_edge_row(
                network,
                ("Greedy_Congestion", k),
                (ev, syn, baseline.relative_gap),
            )
        )
    if network.num_edges <= 1800:
        relax = run_impedance_mask_relaxation(
            network, RelaxationContext(cfg.solver, cfg.discovery)
        )
        allowed = physical_road_mask(network)
        ranked = rank_active_edges(
            relax.normalized_tolls, (baseline.flows, allowed), ascending=False
        )
        chosen: list[int] = []
        for cand in ranked[:12]:
            trial = tuple(sorted((*chosen, int(cand))))
            ev = evaluate_edge_removal(network, trial, (baseline, cfg.solver))
            if ev.connected:
                chosen = list(trial)
                k = len(chosen)
                syn = compute_synergy_pct(network, ev, (single_map, baseline, cfg))
                rows.append(
                    format_multi_edge_row(
                        network,
                        ("DIMR_TopK", k),
                        (ev, syn, baseline.relative_gap),
                    )
                )
                if k >= cfg.discovery.multi_edge_k:
                    break
    return rows
