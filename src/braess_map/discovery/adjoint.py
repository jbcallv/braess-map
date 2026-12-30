from dataclasses import dataclass
import time
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu, spsolve

from braess_map.models import DiscoveryConfig, EquilibriumResult, RoadNetwork
from braess_map.solver.wardrop import compute_bpr_derivatives


@dataclass(frozen=True)
class AdjointResult:
    lambda_vec: np.ndarray
    d_tstt_d_tau: np.ndarray
    ber_score: np.ndarray
    d_tstt_d_rel_time: np.ndarray
    flow_weighted_score: np.ndarray
    runtime_sec: float
    sweeps: int


@dataclass(frozen=True)
class OriginBushFactor:
    edge_ids: np.ndarray
    incidence: sparse.csc_matrix
    conductance: np.ndarray
    hess_local: np.ndarray
    scale: float
    factor: object


def build_incidence_matrix(
    num_nodes: int,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
) -> sparse.csc_matrix:
    num_edges = edge_u.shape[0]
    edge_idx = np.arange(num_edges, dtype=np.int64)
    rows = np.concatenate([edge_u, edge_v])
    cols = np.concatenate([edge_idx, edge_idx])
    vals = np.concatenate(
        [np.full(num_edges, -1.0), np.full(num_edges, 1.0)]
    )
    return sparse.csc_matrix((vals, (rows, cols)), shape=(num_nodes, num_edges))


def solve_laplacian_projection(
    incidence: sparse.csc_matrix,
    conductance: np.ndarray,
    target_flow: np.ndarray,
) -> np.ndarray:
    num_nodes = incidence.shape[0]
    scale = max(float(np.median(conductance)), 1e-12)
    norm_cond = conductance / scale
    diag_w = sparse.diags(norm_cond, format="csc")
    laplacian = incidence @ diag_w @ incidence.T
    reg = sparse.eye(num_nodes, format="csc") * 1e-10
    rhs = -(incidence @ target_flow) / scale
    potentials = spsolve(laplacian + reg, rhs)
    return target_flow + conductance * (incidence.T @ potentials)


def compute_ber_score(flows: np.ndarray, d_tstt_d_tau: np.ndarray) -> np.ndarray:
    positive = flows[flows > 1e-9]
    floor = 0.1 * float(np.median(positive)) if positive.size > 0 else 1.0
    return d_tstt_d_tau / (np.maximum(flows, 0.0) + max(floor, 1e-9))


def package_adjoint_result(
    eq: EquilibriumResult,
    lambda_vec: np.ndarray,
    stats: tuple[float, int],
) -> AdjointResult:
    runtime_sec, sweeps = stats
    d_tstt_d_tau = -lambda_vec
    ber_score = compute_ber_score(eq.flows, d_tstt_d_tau)
    d_tstt_d_rel_time = -lambda_vec * eq.link_times
    flow_weighted = -lambda_vec * eq.flows
    return AdjointResult(
        lambda_vec=lambda_vec,
        d_tstt_d_tau=d_tstt_d_tau,
        ber_score=ber_score,
        d_tstt_d_rel_time=d_tstt_d_rel_time,
        flow_weighted_score=flow_weighted,
        runtime_sec=runtime_sec,
        sweeps=sweeps,
    )


def compute_laplacian_adjoint(
    network: RoadNetwork,
    eq: EquilibriumResult,
    cfg: DiscoveryConfig,
) -> AdjointResult:
    start_time = time.perf_counter()
    active_ids = np.flatnonzero(eq.flows > 1e-9)
    lambda_full = np.zeros(network.num_edges, dtype=np.float64)
    if active_ids.size == 0:
        return package_adjoint_result(
            eq, lambda_full, (time.perf_counter() - start_time, 1)
        )
    deriv = compute_bpr_derivatives(network, eq.flows)
    h_active = deriv[active_ids] + cfg.adjoint_damping
    conductance = 1.0 / h_active
    pigouvian = eq.flows[active_ids] * deriv[active_ids]
    target_flow = conductance * pigouvian
    incidence = build_incidence_matrix(
        network.num_nodes,
        network.edge_u[active_ids],
        network.edge_v[active_ids],
    )
    lambda_active = solve_laplacian_projection(incidence, conductance, target_flow)
    lambda_full[active_ids] = lambda_active
    return package_adjoint_result(
        eq, lambda_full, (time.perf_counter() - start_time, 1)
    )


def build_origin_bush_factor(
    network: RoadNetwork,
    active_edges: np.ndarray,
    hess_origin: np.ndarray,
) -> OriginBushFactor | None:
    if active_edges.size < 2:
        return None
    u_raw = network.edge_u[active_edges]
    v_raw = network.edge_v[active_edges]
    unique_nodes = np.unique(np.concatenate([u_raw, v_raw]))
    if active_edges.size <= unique_nodes.size - 1:
        return None
    u_local = np.searchsorted(unique_nodes, u_raw)
    v_local = np.searchsorted(unique_nodes, v_raw)
    incidence = build_incidence_matrix(unique_nodes.size, u_local, v_local)
    hess_local = hess_origin[active_edges]
    cond = 1.0 / hess_local
    scale = max(float(np.median(cond)), 1e-12)
    norm_cond = cond / scale
    laplacian = incidence @ sparse.diags(norm_cond, format="csc") @ incidence.T
    reg = sparse.eye(unique_nodes.size, format="csc") * 1e-10
    return OriginBushFactor(
        edge_ids=active_edges,
        incidence=incidence,
        conductance=cond,
        hess_local=hess_local,
        scale=scale,
        factor=splu(laplacian + reg),
    )


def compute_origin_potentials(
    network: RoadNetwork,
    link_times: np.ndarray,
) -> np.ndarray:
    graph_csr = sparse.csr_matrix(
        (link_times, (network.edge_u, network.edge_v)),
        shape=(network.num_nodes, network.num_nodes),
    )
    return dijkstra(graph_csr, directed=True, indices=network.origins)


def build_origin_factors(
    network: RoadNetwork,
    eq: EquilibriumResult,
    hess_and_rc: tuple[np.ndarray, float, float],
) -> list[OriginBushFactor]:
    hess_base, rc_mult, rc_gamma = hess_and_rc
    dists = compute_origin_potentials(network, eq.link_times)
    mean_time = max(float(np.mean(eq.link_times)), 1e-6)
    rc_tol = rc_mult * mean_time
    factors: list[OriginBushFactor] = []
    num_origins = network.origins.shape[0]
    for row in range(num_origins):
        d_o = dists[row]
        rc = eq.link_times + d_o[network.edge_u] - d_o[network.edge_v]
        if rc_gamma <= 0.0 and eq.origin_flows is not None:
            row_flows = eq.origin_flows[row]
            max_flow = float(row_flows.max())
            if max_flow <= 1e-12:
                continue
            active_edges = np.flatnonzero(
                (row_flows > max_flow * 1e-5) & np.isfinite(rc) & (rc <= rc_tol)
            )
            hess_origin = hess_base
        else:
            active_edges = np.flatnonzero(np.isfinite(rc) & (rc <= rc_tol))
            hess_origin = hess_base + rc_gamma * np.maximum(rc, 0.0)
        bush = build_origin_bush_factor(network, active_edges, hess_origin)
        if bush is not None:
            factors.append(bush)
    return factors


def project_bush_residual(
    bush: OriginBushFactor,
    residual: np.ndarray,
) -> np.ndarray:
    rhs = -(bush.incidence @ residual) / bush.scale
    potentials = bush.factor.solve(rhs)
    return residual + bush.conductance * (bush.incidence.T @ potentials)


def solve_bush_qp(
    factors: list[OriginBushFactor],
    qp_terms: tuple[np.ndarray, np.ndarray, int],
    cfg: DiscoveryConfig,
) -> tuple[np.ndarray, int]:
    pigouvian, hess_base, num_edges = qp_terms
    lambda_total = np.zeros(num_edges, dtype=np.float64)
    if not factors:
        return lambda_total, 0
    bush_lambdas = [np.zeros(b.edge_ids.size, dtype=np.float64) for b in factors]
    sweeps = 0
    for sweeps in range(1, cfg.adjoint_cg_max_iter + 1):
        prev_norm = float(np.linalg.norm(lambda_total))
        diff_sq = 0.0
        for idx, bush in enumerate(factors):
            e_ids = bush.edge_ids
            old_lam = bush_lambdas[idx]
            lam_other = lambda_total[e_ids] - old_lam
            residual = (pigouvian[e_ids] - hess_base[e_ids] * lam_other) / bush.hess_local
            new_lam = project_bush_residual(bush, residual)
            delta = new_lam - old_lam
            lambda_total[e_ids] += delta
            bush_lambdas[idx] = new_lam
            diff_sq += float(np.dot(delta, delta))
        rel_change = np.sqrt(diff_sq) / max(prev_norm, 1e-12)
        if rel_change < cfg.adjoint_cg_tol:
            break
    return lambda_total, sweeps


def compute_multi_origin_adjoint(
    network: RoadNetwork,
    eq: EquilibriumResult,
    cfg: DiscoveryConfig,
) -> AdjointResult:
    start_time = time.perf_counter()
    if eq.origin_flows is None:
        return compute_laplacian_adjoint(network, eq, cfg)
    deriv = compute_bpr_derivatives(network, eq.flows)
    hess_base = deriv + cfg.adjoint_damping
    pigouvian = eq.flows * deriv
    factors = build_origin_factors(network, eq, (hess_base, 0.01, 0.0))
    lambda_total, sweeps = solve_bush_qp(
        factors, (pigouvian, hess_base, network.num_edges), cfg
    )
    return package_adjoint_result(
        eq, lambda_total, (time.perf_counter() - start_time, sweeps)
    )


def compute_rc_moba_adjoint(
    network: RoadNetwork,
    eq: EquilibriumResult,
    cfg: DiscoveryConfig,
) -> AdjointResult:
    start_time = time.perf_counter()
    deriv = compute_bpr_derivatives(network, eq.flows)
    hess_base = deriv + max(cfg.adjoint_damping, 1e-4)
    pigouvian = eq.flows * deriv
    factors = build_origin_factors(network, eq, (hess_base, 0.15, 0.01))
    max_sweeps = min(cfg.adjoint_cg_max_iter, 80)
    capped_cfg = DiscoveryConfig(
        top_k_verify=cfg.top_k_verify,
        multi_edge_k=cfg.multi_edge_k,
        multi_edge_beam=cfg.multi_edge_beam,
        adjoint_damping=cfg.adjoint_damping,
        adjoint_cg_tol=cfg.adjoint_cg_tol,
        adjoint_cg_max_iter=max_sweeps,
        finite_diff_eps=cfg.finite_diff_eps,
        relax_steps=cfg.relax_steps,
        relax_lr=cfg.relax_lr,
        relax_penalty_scale=cfg.relax_penalty_scale,
    )
    lambda_total, sweeps = solve_bush_qp(
        factors, (pigouvian, hess_base, network.num_edges), capped_cfg
    )
    return package_adjoint_result(
        eq, lambda_total, (time.perf_counter() - start_time, sweeps)
    )


def compute_hybrid_ber_scores(
    network: RoadNetwork,
    eq: EquilibriumResult,
    cfg: DiscoveryConfig,
) -> tuple[np.ndarray, AdjointResult, AdjointResult]:
    moba = compute_multi_origin_adjoint(network, eq, cfg)
    rc_moba = compute_rc_moba_adjoint(network, eq, cfg)
    combined_grad = np.minimum(moba.d_tstt_d_tau, rc_moba.d_tstt_d_tau)
    vc = eq.flows / np.maximum(network.capacity, 1e-6)
    net_braess_score = combined_grad / (1.0 + vc * vc)
    return net_braess_score, moba, rc_moba
