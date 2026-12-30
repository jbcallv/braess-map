import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

from braess_map.models import EquilibriumResult, RoadNetwork
from braess_map.solver.wardrop import compute_bpr_derivatives


def build_flow_digraph(network: RoadNetwork) -> nx.DiGraph:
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


def compute_node_congestion_stats(
    network: RoadNetwork,
    eq: EquilibriumResult,
) -> tuple[np.ndarray, np.ndarray]:
    vc = eq.flows / np.maximum(network.capacity, 1e-6)
    in_max = np.zeros(network.num_nodes, dtype=np.float64)
    out_max = np.zeros(network.num_nodes, dtype=np.float64)
    for idx in range(network.num_edges):
        u = int(network.edge_u[idx])
        v = int(network.edge_v[idx])
        if vc[idx] > in_max[v]:
            in_max[v] = vc[idx]
        if vc[idx] > out_max[u]:
            out_max[u] = vc[idx]
    return in_max, out_max


def compute_detour_ratio(
    graph: nx.DiGraph,
    u: int,
    v: int,
    direct_fft: float,
) -> float:
    data = graph[u][v]
    graph.remove_edge(u, v)
    try:
        alt_time = nx.shortest_path_length(graph, u, v, weight="weight")
    except nx.NetworkXNoPath:
        alt_time = float("inf")
    finally:
        graph.add_edge(u, v, **data)
    if not np.isfinite(alt_time):
        return 100.0
    return float(alt_time / max(direct_fft, 1e-6))


def count_directed_two_hop_bypasses(
    graph: nx.DiGraph,
    u: int,
    v: int,
) -> int:
    succ_u = set(graph.successors(u))
    pred_v = set(graph.predecessors(v))
    return len(succ_u.intersection(pred_v))


def extract_edge_motif_features(
    network: RoadNetwork,
    eq: EquilibriumResult,
    edge_ids: np.ndarray,
) -> pd.DataFrame:
    graph = build_flow_digraph(network)
    in_max, out_max = compute_node_congestion_stats(network, eq)
    deriv = compute_bpr_derivatives(network, eq.flows)
    vc = eq.flows / np.maximum(network.capacity, 1e-6)
    out_deg = np.array([graph.out_degree(n) for n in range(network.num_nodes)])
    in_deg = np.array([graph.in_degree(n) for n in range(network.num_nodes)])
    rows: list[dict] = []
    for edge_id in edge_ids:
        idx = int(edge_id)
        u = int(network.edge_u[idx])
        v = int(network.edge_v[idx])
        delay_ratio = float(eq.link_times[idx] / max(network.free_flow_time[idx], 1e-6))
        pigouvian = float(eq.flows[idx] * deriv[idx])
        rows.append(
            {
                "edge_id": idx,
                "edge_name": network.edge_names[idx],
                "highway": network.edge_highways[idx],
                "flow": float(eq.flows[idx]),
                "vc_ratio": float(vc[idx]),
                "delay_ratio": delay_ratio,
                "pigouvian_externality": pigouvian,
                "free_flow_time": float(network.free_flow_time[idx]),
                "capacity": float(network.capacity[idx]),
                "u_out_degree": int(out_deg[u]),
                "v_in_degree": int(in_deg[v]),
                "upstream_max_vc": float(in_max[u]),
                "downstream_max_vc": float(out_max[v]),
                "bottleneck_feed_ratio": float(
                    (in_max[u] + out_max[v]) / max(vc[idx] + 0.1, 0.1)
                ),
                "detour_ratio": compute_detour_ratio(
                    graph, u, v, float(network.free_flow_time[idx])
                ),
                "two_hop_bypasses": count_directed_two_hop_bypasses(graph, u, v),
                "is_link_ramp": int(str(network.edge_highways[idx]).endswith("_link")),
            }
        )
    return pd.DataFrame(rows)


def summarize_motif_enrichment(
    features_df: pd.DataFrame,
    label_col: str,
) -> pd.DataFrame:
    feature_cols = [
        "vc_ratio",
        "delay_ratio",
        "pigouvian_externality",
        "free_flow_time",
        "capacity",
        "u_out_degree",
        "v_in_degree",
        "upstream_max_vc",
        "downstream_max_vc",
        "bottleneck_feed_ratio",
        "detour_ratio",
        "two_hop_bypasses",
        "is_link_ramp",
    ]
    pos = features_df[features_df[label_col] == 1]
    neg = features_df[features_df[label_col] == 0]
    summary_rows: list[dict] = []
    for col in feature_cols:
        if pos.empty or neg.empty:
            continue
        p_vals = pos[col].to_numpy(dtype=np.float64)
        n_vals = neg[col].to_numpy(dtype=np.float64)
        stat, pval = mannwhitneyu(p_vals, n_vals, alternative="two-sided")
        y_true = features_df[label_col].to_numpy(dtype=np.int64)
        y_score = features_df[col].to_numpy(dtype=np.float64)
        auc = float(roc_auc_score(y_true, y_score)) if np.std(y_score) > 0 else 0.5
        summary_rows.append(
            {
                "feature": col,
                "braess_median": float(np.median(p_vals)),
                "non_braess_median": float(np.median(n_vals)),
                "braess_mean": float(np.mean(p_vals)),
                "non_braess_mean": float(np.mean(n_vals)),
                "auc": auc,
                "mwu_stat": float(stat),
                "p_value": float(pval),
            }
        )
    return pd.DataFrame(summary_rows).sort_values("p_value").reset_index(drop=True)
