import networkx as nx
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from braess_map.models import (
    ClosureEvaluation,
    EquilibriumResult,
    RoadNetwork,
    SolverConfig,
)
from braess_map.solver.wardrop import evaluate_edge_removal


def build_weighted_digraph(network: RoadNetwork) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(range(network.num_nodes))
    for idx in range(network.num_edges):
        graph.add_edge(
            int(network.edge_u[idx]),
            int(network.edge_v[idx]),
            weight=float(network.free_flow_time[idx]),
            edge_id=idx,
        )
    return graph


def compute_betweenness_scores(network: RoadNetwork, seed: int) -> np.ndarray:
    graph = build_weighted_digraph(network)
    sample_k = min(network.num_nodes, 120)
    eb = nx.edge_betweenness_centrality(
        graph,
        k=sample_k if sample_k < network.num_nodes else None,
        weight="weight",
        seed=seed,
    )
    scores = np.zeros(network.num_edges, dtype=np.float64)
    for idx in range(network.num_edges):
        key = (int(network.edge_u[idx]), int(network.edge_v[idx]))
        scores[idx] = float(eb.get(key, 0.0))
    return scores


def compute_effective_resistance_scores(
    network: RoadNetwork,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    conductance = 1.0 / np.maximum(network.free_flow_time, 1e-6)
    num_edges = network.num_edges
    edge_idx = np.arange(num_edges, dtype=np.int64)
    rows = np.concatenate([network.edge_u, network.edge_v])
    cols = np.concatenate([edge_idx, edge_idx])
    vals = np.concatenate([np.full(num_edges, -1.0), np.full(num_edges, 1.0)])
    inc = sparse.csc_matrix((vals, (rows, cols)), shape=(network.num_nodes, num_edges))
    laplacian = inc @ sparse.diags(conductance, format="csc") @ inc.T
    reg = sparse.eye(network.num_nodes, format="csc") * 1e-9
    proj_dim = min(48, network.num_nodes)
    rademacher = rng.choice([-1.0, 1.0], size=(num_edges, proj_dim)) / np.sqrt(proj_dim)
    rhs = inc @ (np.sqrt(conductance)[:, None] * rademacher)
    sol = spsolve(laplacian + reg, rhs)
    if sol.ndim == 1:
        sol = sol[:, None]
    diff = inc.T @ sol
    return np.sum(diff * diff, axis=1)


def compute_congestion_scores(
    network: RoadNetwork,
    eq: EquilibriumResult,
) -> np.ndarray:
    vc_ratio = eq.flows / np.maximum(network.capacity, 1e-6)
    return eq.flows * vc_ratio


def run_exhaustive_single_edge(
    network: RoadNetwork,
    baseline: EquilibriumResult,
    solver: SolverConfig,
) -> list[ClosureEvaluation]:
    results: list[ClosureEvaluation] = []
    for edge_id in range(network.num_edges):
        if (
            baseline.flows[edge_id] <= solver.min_positive_flow
            or network.edge_highways[edge_id] == "connector"
        ):
            results.append(
                ClosureEvaluation(
                    removed_edges=(edge_id,),
                    connected=True,
                    baseline_tstt=baseline.tstt,
                    new_tstt=baseline.tstt,
                    delta_tstt=0.0,
                    pct_change=0.0,
                    relative_gap=baseline.relative_gap,
                    runtime_sec=0.0,
                )
            )
            continue
        results.append(
            evaluate_edge_removal(network, (edge_id,), (baseline, solver))
        )
    return results
