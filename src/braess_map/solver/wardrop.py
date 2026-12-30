from dataclasses import dataclass
import time
import numpy as np
from numba import njit, prange

from braess_map.models import (
    ClosureEvaluation,
    EquilibriumResult,
    RoadNetwork,
    SolverConfig,
)
from braess_map.solver.connectivity import (
    CsrGraph,
    build_csr_adjacency,
    is_od_connected,
)


@dataclass(frozen=True)
class EquilibriumOptions:
    solver: SolverConfig
    extra_toll: np.ndarray | None = None
    active_mask: np.ndarray | None = None
    track_origin_flows: bool = False


@dataclass(frozen=True)
class BfwState:
    flows: np.ndarray
    aon_flows: np.ndarray
    prev_s1: np.ndarray
    prev_s2: np.ndarray
    has_s2: bool


def compute_bpr_times(
    network: RoadNetwork,
    flows: np.ndarray,
    extra_toll: np.ndarray | None = None,
) -> np.ndarray:
    ratio = np.maximum(flows, 0.0) / network.capacity
    times = network.free_flow_time * (
        1.0 + network.bpr_alpha * np.power(ratio, network.bpr_beta)
    )
    if extra_toll is not None:
        return times + extra_toll
    return times


def compute_bpr_derivatives(network: RoadNetwork, flows: np.ndarray) -> np.ndarray:
    positive = np.maximum(flows, 0.0)
    ratio = positive / network.capacity
    exponent = np.maximum(network.bpr_beta - 1.0, 0.0)
    return (
        network.free_flow_time
        * network.bpr_alpha
        * network.bpr_beta
        / network.capacity
        * np.power(ratio, exponent)
    )


@njit(cache=True)
def dijkstra_single_origin(
    csr_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    edge_weights: np.ndarray,
    origin: int,
) -> tuple[np.ndarray, np.ndarray]:
    indptr, indices, edge_ids = csr_arrays
    num_nodes = indptr.shape[0] - 1
    dist = np.full(num_nodes, np.inf, dtype=np.float64)
    pred_node = np.full(num_nodes, -1, dtype=np.int64)
    pred_edge = np.full(num_nodes, -1, dtype=np.int64)
    heap_node = np.empty(num_nodes * 4 + 16, dtype=np.int64)
    heap_dist = np.empty(num_nodes * 4 + 16, dtype=np.float64)
    dist[origin] = 0.0
    heap_size = 1
    heap_node[0] = origin
    heap_dist[0] = 0.0
    while heap_size > 0:
        u = heap_node[0]
        d_u = heap_dist[0]
        heap_size -= 1
        if heap_size > 0:
            last_node = heap_node[heap_size]
            last_dist = heap_dist[heap_size]
            pos = 0
            while True:
                left = 2 * pos + 1
                if left >= heap_size:
                    break
                right = left + 1
                smallest = (
                    right
                    if (right < heap_size and heap_dist[right] < heap_dist[left])
                    else left
                )
                if last_dist <= heap_dist[smallest]:
                    break
                heap_node[pos] = heap_node[smallest]
                heap_dist[pos] = heap_dist[smallest]
                pos = smallest
            heap_node[pos] = last_node
            heap_dist[pos] = last_dist
        if d_u > dist[u]:
            continue
        for ptr in range(indptr[u], indptr[u + 1]):
            v = indices[ptr]
            e_id = edge_ids[ptr]
            cand = d_u + edge_weights[e_id]
            if cand < dist[v]:
                dist[v] = cand
                pred_node[v] = u
                pred_edge[v] = e_id
                if heap_size >= heap_node.shape[0]:
                    new_cap = heap_node.shape[0] * 2
                    new_nodes = np.empty(new_cap, dtype=np.int64)
                    new_dists = np.empty(new_cap, dtype=np.float64)
                    new_nodes[:heap_size] = heap_node[:heap_size]
                    new_dists[:heap_size] = heap_dist[:heap_size]
                    heap_node = new_nodes
                    heap_dist = new_dists
                pos = heap_size
                heap_size += 1
                while pos > 0:
                    parent = (pos - 1) // 2
                    if heap_dist[parent] <= cand:
                        break
                    heap_node[pos] = heap_node[parent]
                    heap_dist[pos] = heap_dist[parent]
                    pos = parent
                heap_node[pos] = v
                heap_dist[pos] = cand
    return pred_node, pred_edge


@njit(parallel=True, cache=True)
def compute_all_origin_trees(
    csr_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    edge_weights: np.ndarray,
    origins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    indptr = csr_arrays[0]
    num_origins = origins.shape[0]
    num_nodes = indptr.shape[0] - 1
    pred_nodes = np.empty((num_origins, num_nodes), dtype=np.int64)
    pred_edges = np.empty((num_origins, num_nodes), dtype=np.int64)
    for row in prange(num_origins):
        p_n, p_e = dijkstra_single_origin(csr_arrays, edge_weights, origins[row])
        pred_nodes[row] = p_n
        pred_edges[row] = p_e
    return pred_nodes, pred_edges


@njit(cache=True)
def accumulate_aon_flows(
    trees: tuple[np.ndarray, np.ndarray],
    demand_spec: tuple[np.ndarray, np.ndarray, int],
    track_origin: bool,
) -> tuple[np.ndarray, np.ndarray]:
    pred_nodes, pred_edges = trees
    origins, od_matrix, num_edges = demand_spec
    num_origins = origins.shape[0]
    num_nodes = od_matrix.shape[1]
    total_flows = np.zeros(num_edges, dtype=np.float64)
    origin_flows = (
        np.zeros((num_origins, num_edges), dtype=np.float64)
        if track_origin
        else np.zeros((0, 0), dtype=np.float64)
    )
    for row in range(num_origins):
        origin = origins[row]
        for dest in range(num_nodes):
            demand = od_matrix[row, dest]
            if demand <= 0.0 or dest == origin:
                continue
            curr = dest
            while curr != origin:
                e_id = pred_edges[row, curr]
                if e_id < 0:
                    break
                total_flows[e_id] += demand
                if track_origin:
                    origin_flows[row, e_id] += demand
                curr = pred_nodes[row, curr]
    return total_flows, origin_flows


def all_or_nothing_assignment(
    csr: CsrGraph,
    network: RoadNetwork,
    weights_and_flag: tuple[np.ndarray, bool],
) -> tuple[np.ndarray, np.ndarray]:
    weights, track_origin = weights_and_flag
    trees = compute_all_origin_trees(
        (csr.indptr, csr.indices, csr.edge_ids), weights, network.origins
    )
    return accumulate_aon_flows(
        trees, (network.origins, network.od_matrix, network.num_edges), track_origin
    )


def exact_line_search(
    network: RoadNetwork,
    flow_and_dir: tuple[np.ndarray, np.ndarray],
    options: EquilibriumOptions,
) -> float:
    flows, direction = flow_and_dir
    low = 0.0
    high = 1.0
    for _ in range(options.solver.step_search_iters):
        mid = 0.5 * (low + high)
        cand_times = compute_bpr_times(
            network, flows + mid * direction, options.extra_toll
        )
        if float(np.dot(cand_times, direction)) < 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def compute_bfw_weights(
    network: RoadNetwork,
    state: BfwState,
    prev_step: float,
) -> tuple[float, float, float]:
    hess = compute_bpr_derivatives(network, state.flows)
    d_fw = state.aon_flows - state.flows
    d1 = state.prev_s1 - state.flows
    a11 = float(np.dot(d1 * hess, d1))
    if prev_step > 0.9999 or a11 <= 1e-18:
        return 1.0, 0.0, 0.0
    b1 = float(-np.dot(d1 * hess, d_fw))
    if not state.has_s2:
        nu = max(b1 / a11, 0.0)
        total = 1.0 + nu
        return 1.0 / total, nu / total, 0.0
    d2 = state.prev_s2 - state.flows
    a22 = float(np.dot(d2 * hess, d2))
    a12 = float(np.dot(d1 * hess, d2))
    b2 = float(-np.dot(d2 * hess, d_fw))
    det = a11 * a22 - a12 * a12
    if a22 <= 1e-18 or det <= 1e-18 * a11 * a22:
        nu = max(b1 / a11, 0.0)
        total = 1.0 + nu
        return 1.0 / total, nu / total, 0.0
    nu = (a22 * b1 - a12 * b2) / det
    mu = (a11 * b2 - a12 * b1) / det
    if mu < 0.0:
        mu = 0.0
        nu = max(b1 / a11, 0.0)
    elif nu < 0.0:
        nu = 0.0
        mu = max(b2 / a22, 0.0)
    total = 1.0 + nu + mu
    if total > 2000.0:
        scale = 1999.0 / (nu + mu)
        nu *= scale
        mu *= scale
        total = 2000.0
    return 1.0 / total, nu / total, mu / total


def solve_wardrop_equilibrium(
    network: RoadNetwork,
    options: EquilibriumOptions,
) -> EquilibriumResult:
    start_time = time.perf_counter()
    csr = build_csr_adjacency(network, options.active_mask)
    zero_flows = np.zeros(network.num_edges, dtype=np.float64)
    init_times = compute_bpr_times(network, zero_flows, options.extra_toll)
    flows, origin_flows = all_or_nothing_assignment(
        csr, network, (init_times, options.track_origin_flows)
    )
    s1 = flows.copy()
    s2 = flows.copy()
    s1_orig = origin_flows.copy() if options.track_origin_flows else None
    s2_orig = origin_flows.copy() if options.track_origin_flows else None
    prev_step = 0.0
    rel_gap = 1.0
    iteration = 0
    for iteration in range(1, options.solver.max_iterations + 1):
        times = compute_bpr_times(network, flows, options.extra_toll)
        aon_flows, aon_orig = all_or_nothing_assignment(
            csr, network, (times, options.track_origin_flows)
        )
        tstt_eff = float(np.dot(times, flows))
        sptt_eff = float(np.dot(times, aon_flows))
        rel_gap = max((tstt_eff - sptt_eff) / max(tstt_eff, 1e-12), 0.0)
        if rel_gap <= options.solver.relative_gap_tol:
            break
        if iteration == 1:
            w0, w1, w2 = 1.0, 0.0, 0.0
        else:
            state = BfwState(flows, aon_flows, s1, s2, iteration > 2)
            w0, w1, w2 = compute_bfw_weights(network, state, prev_step)
        cand_s = w0 * aon_flows + w1 * s1 + w2 * s2
        direction = cand_s - flows
        if float(np.dot(times, direction)) >= 0.0:
            w0, w1, w2 = 1.0, 0.0, 0.0
            cand_s = aon_flows
            direction = aon_flows - flows
        step = exact_line_search(network, (flows, direction), options)
        flows = flows + step * direction
        s2 = step * cand_s + (1.0 - step) * s1
        s1 = cand_s
        prev_step = step
        if options.track_origin_flows and s1_orig is not None and s2_orig is not None:
            cand_orig = w0 * aon_orig + w1 * s1_orig + w2 * s2_orig
            origin_flows = (1.0 - step) * origin_flows + step * cand_orig
            s2_orig = step * cand_orig + (1.0 - step) * s1_orig
            s1_orig = cand_orig
    physical_times = compute_bpr_times(network, flows, None)
    physical_tstt = float(np.dot(physical_times, flows))
    return EquilibriumResult(
        flows=flows,
        link_times=physical_times,
        tstt=physical_tstt,
        relative_gap=rel_gap,
        iterations=iteration,
        runtime_sec=time.perf_counter() - start_time,
        origin_flows=origin_flows if options.track_origin_flows else None,
    )


def evaluate_edge_removal(
    network: RoadNetwork,
    removed_edges: tuple[int, ...],
    baseline_and_solver: tuple[EquilibriumResult, SolverConfig],
) -> ClosureEvaluation:
    baseline, solver = baseline_and_solver
    start_time = time.perf_counter()
    active_mask = np.ones(network.num_edges, dtype=np.bool_)
    active_mask[list(removed_edges)] = False
    if not is_od_connected(network, active_mask):
        return ClosureEvaluation(
            removed_edges=removed_edges,
            connected=False,
            baseline_tstt=baseline.tstt,
            new_tstt=float("inf"),
            delta_tstt=float("inf"),
            pct_change=float("inf"),
            relative_gap=1.0,
            runtime_sec=time.perf_counter() - start_time,
        )
    result = solve_wardrop_equilibrium(
        network,
        EquilibriumOptions(solver=solver, active_mask=active_mask),
    )
    delta = result.tstt - baseline.tstt
    pct = 100.0 * delta / max(baseline.tstt, 1e-12)
    return ClosureEvaluation(
        removed_edges=removed_edges,
        connected=True,
        baseline_tstt=baseline.tstt,
        new_tstt=result.tstt,
        delta_tstt=delta,
        pct_change=pct,
        relative_gap=result.relative_gap,
        runtime_sec=time.perf_counter() - start_time,
    )
