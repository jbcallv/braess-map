from dataclasses import dataclass
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from braess_map.discovery.adjoint import (
    compute_hybrid_ber_scores,
    compute_laplacian_adjoint,
)
from braess_map.discovery.baselines import (
    compute_betweenness_scores,
    compute_congestion_scores,
    compute_effective_resistance_scores,
    run_exhaustive_single_edge,
)
from braess_map.discovery.relaxation import (
    RelaxationContext,
    run_impedance_mask_relaxation,
)
from braess_map.discovery.search import (
    VerifyRequest,
    physical_road_mask,
    rank_active_edges,
    verify_ranked_candidates,
)
from braess_map.models import (
    ClosureEvaluation,
    EquilibriumResult,
    ExperimentConfig,
    RoadNetwork,
)


@dataclass(frozen=True)
class RankedMethod:
    name: str
    scores: np.ndarray
    ascending: bool
    scoring_sec: float


@dataclass(frozen=True)
class BenchmarkBundle:
    methods_df: pd.DataFrame
    exhaustive_map: dict[int, ClosureEvaluation]
    best_candidates: list[ClosureEvaluation]
    hybrid_scores: np.ndarray
    moba_grad: np.ndarray
    adjoint_sec: float


def is_verified_braess(ev: ClosureEvaluation, base_rg: float) -> bool:
    if not ev.connected or not np.isfinite(ev.delta_tstt):
        return False
    noise_floor = 5.0 * max(base_rg, ev.relative_gap) * ev.baseline_tstt
    return ev.delta_tstt < -max(noise_floor, 1e-5 * ev.baseline_tstt)


def compute_all_method_scores(
    network: RoadNetwork,
    eq: EquilibriumResult,
    cfg: ExperimentConfig,
) -> tuple[list[RankedMethod], np.ndarray, np.ndarray, float]:
    vc = eq.flows / np.maximum(network.capacity, 1e-6)
    vc_damp = 1.0 + vc * vc
    hybrid_net, moba, rc_moba = compute_hybrid_ber_scores(
        network, eq, cfg.discovery
    )
    t_lap = time.perf_counter()
    ala = compute_laplacian_adjoint(network, eq, cfg.discovery)
    lap_sec = time.perf_counter() - t_lap
    t_bet = time.perf_counter()
    bet = compute_betweenness_scores(network, cfg.seed)
    bet_sec = time.perf_counter() - t_bet
    t_res = time.perf_counter()
    eff_res = compute_effective_resistance_scores(network, cfg.seed)
    res_sec = time.perf_counter() - t_res
    t_cong = time.perf_counter()
    cong = compute_congestion_scores(network, eq)
    cong_sec = time.perf_counter() - t_cong
    methods = [
        RankedMethod(
            "AGBD_Hybrid_Net",
            hybrid_net,
            True,
            moba.runtime_sec + rc_moba.runtime_sec,
        ),
        RankedMethod(
            "MOBA_Net",
            moba.d_tstt_d_tau / vc_damp,
            True,
            moba.runtime_sec,
        ),
        RankedMethod(
            "RC_MOBA_Net",
            rc_moba.d_tstt_d_tau / vc_damp,
            True,
            rc_moba.runtime_sec,
        ),
        RankedMethod("MOBA_Raw", moba.d_tstt_d_tau, True, moba.runtime_sec),
        RankedMethod("MOBA_BER", moba.ber_score, True, moba.runtime_sec),
        RankedMethod("ALA_Laplacian", ala.d_tstt_d_tau, True, lap_sec),
        RankedMethod("Betweenness_High", bet, False, bet_sec),
        RankedMethod("Betweenness_Low", bet, True, bet_sec),
        RankedMethod("EffResistance_Low", eff_res, True, res_sec),
        RankedMethod("EffResistance_High", eff_res, False, res_sec),
        RankedMethod("Congestion_High", cong, False, cong_sec),
    ]
    if network.num_edges <= 1600:
        relax = run_impedance_mask_relaxation(
            network, RelaxationContext(cfg.solver, cfg.discovery)
        )
        methods.append(
            RankedMethod(
                "DIMR_Relaxation",
                relax.normalized_tolls,
                False,
                relax.runtime_sec,
            )
        )
    return (
        methods,
        hybrid_net,
        moba.d_tstt_d_tau,
        moba.runtime_sec + rc_moba.runtime_sec,
    )


def evaluate_method_against_truth(
    network: RoadNetwork,
    method: RankedMethod,
    truth_bundle: tuple[dict[int, ClosureEvaluation], EquilibriumResult, float, int],
) -> dict:
    truth_map, eq, brute_sec, top_k = truth_bundle
    allowed = physical_road_mask(network)
    order = rank_active_edges(method.scores, (eq.flows, allowed), method.ascending)
    braess_ids = {
        eid
        for eid, ev in truth_map.items()
        if is_verified_braess(ev, eq.relative_gap)
    }
    connected_truth = [
        ev for ev in truth_map.values() if ev.connected and np.isfinite(ev.delta_tstt)
    ]
    gt_best_ev = (
        min(connected_truth, key=lambda x: x.delta_tstt)
        if connected_truth
        else None
    )
    gt_best_id = gt_best_ev.removed_edges[0] if gt_best_ev else -1
    gt_best_pct = gt_best_ev.pct_change if (gt_best_ev and gt_best_ev.delta_tstt < 0) else 0.0
    top_ids = [int(e) for e in order[:top_k]]
    top15 = set(top_ids[:15])
    top_set = set(top_ids)
    ver_sec = sum(truth_map[e].runtime_sec for e in top_ids if e in truth_map)
    hits15 = len(top15 & braess_ids)
    hits_k = len(top_set & braess_ids)
    found_evs = [
        truth_map[e]
        for e in top_ids
        if e in truth_map and is_verified_braess(truth_map[e], eq.relative_gap)
    ]
    best_found = min((ev.pct_change for ev in found_evs), default=0.0)
    rank_best = (
        int(np.where(order == gt_best_id)[0][0]) + 1
        if gt_best_id in order
        else -1
    )
    valid_eids = [
        int(e) for e in order if int(e) in truth_map and truth_map[int(e)].connected
    ]
    if len(valid_eids) > 5:
        s_vals = np.array([method.scores[e] for e in valid_eids])
        d_vals = np.array([truth_map[e].delta_tstt for e in valid_eids])
        rho = float(spearmanr(s_vals if method.ascending else -s_vals, d_vals).statistic)
    else:
        rho = 0.0
    total_sec = eq.runtime_sec + method.scoring_sec + ver_sec
    return {
        "network": network.name,
        "method": method.name,
        "num_edges": network.num_edges,
        "gt_braess_count": len(braess_ids),
        "hits_at_15": hits15,
        "hits_at_k": hits_k,
        "recall_at_k": hits_k / max(len(braess_ids), 1),
        "precision_at_k": hits_k / max(len(top_ids), 1),
        "gt_best_pct": gt_best_pct,
        "best_found_pct": best_found,
        "best_recovery_ratio": best_found / gt_best_pct if gt_best_pct < -1e-9 else 1.0,
        "rank_of_best": rank_best,
        "spearman_rho": rho if np.isfinite(rho) else 0.0,
        "scoring_sec": method.scoring_sec,
        "verify_sec": ver_sec,
        "total_sec": total_sec,
        "brute_force_sec": brute_sec,
        "speedup_vs_bf": brute_sec / max(total_sec, 1e-6),
    }


def evaluate_random_baseline(
    network: RoadNetwork,
    truth_bundle: tuple[dict[int, ClosureEvaluation], EquilibriumResult, float, int],
    base_seed: int,
) -> dict:
    rows: list[dict] = []
    for offset in range(5):
        rng = np.random.default_rng(base_seed + offset)
        rand_method = RankedMethod(
            "Random_5seed", rng.random(network.num_edges), True, 0.0
        )
        rows.append(evaluate_method_against_truth(network, rand_method, truth_bundle))
    df = pd.DataFrame(rows)
    avg = df.mean(numeric_only=True).to_dict()
    avg["network"] = network.name
    avg["method"] = "Random_5seed"
    return avg


def run_single_edge_benchmark(
    network: RoadNetwork,
    eq: EquilibriumResult,
    cfg_and_exhaustive: tuple[ExperimentConfig, bool],
) -> BenchmarkBundle:
    cfg, run_exhaustive = cfg_and_exhaustive
    methods, hybrid_net, moba_grad, adj_sec = compute_all_method_scores(
        network, eq, cfg
    )
    if run_exhaustive:
        t0 = time.perf_counter()
        exh_list = run_exhaustive_single_edge(network, eq, cfg.solver)
        brute_sec = time.perf_counter() - t0
        truth_map = {ev.removed_edges[0]: ev for ev in exh_list}
        truth_bundle = (truth_map, eq, brute_sec, cfg.discovery.top_k_verify)
        rows = [
            evaluate_method_against_truth(network, m, truth_bundle)
            for m in methods
        ]
        rows.append(evaluate_random_baseline(network, truth_bundle, cfg.seed))
        best_cands = sorted(
            [ev for ev in exh_list if is_verified_braess(ev, eq.relative_gap)],
            key=lambda x: x.delta_tstt,
        )
        return BenchmarkBundle(
            methods_df=pd.DataFrame(rows),
            exhaustive_map=truth_map,
            best_candidates=best_cands,
            hybrid_scores=hybrid_net,
            moba_grad=moba_grad,
            adjoint_sec=adj_sec,
        )
    verified = verify_ranked_candidates(
        network,
        VerifyRequest(
            scores=hybrid_net,
            baseline=eq,
            solver=cfg.solver,
            top_k=cfg.discovery.top_k_verify,
            ascending=True,
        ),
    )
    best_cands = sorted(
        [ev for ev in verified if is_verified_braess(ev, eq.relative_gap)],
        key=lambda x: x.delta_tstt,
    )
    return BenchmarkBundle(
        methods_df=pd.DataFrame(),
        exhaustive_map={ev.removed_edges[0]: ev for ev in verified},
        best_candidates=best_cands,
        hybrid_scores=hybrid_net,
        moba_grad=moba_grad,
        adjoint_sec=adj_sec,
    )
