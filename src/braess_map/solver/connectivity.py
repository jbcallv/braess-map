from dataclasses import dataclass
import numpy as np
from numba import njit

from braess_map.models import RoadNetwork


@dataclass(frozen=True)
class CsrGraph:
    indptr: np.ndarray
    indices: np.ndarray
    edge_ids: np.ndarray
    num_nodes: int


def build_csr_adjacency(
    network: RoadNetwork,
    active_mask: np.ndarray | None = None,
) -> CsrGraph:
    mask = (
        np.ones(network.num_edges, dtype=np.bool_)
        if active_mask is None
        else active_mask
    )
    active_ids = np.flatnonzero(mask).astype(np.int64)
    u = network.edge_u[active_ids]
    v = network.edge_v[active_ids]
    order = np.argsort(u, kind="mergesort")
    u_sorted = u[order]
    v_sorted = v[order].astype(np.int64)
    e_sorted = active_ids[order]
    counts = np.bincount(u_sorted, minlength=network.num_nodes)
    indptr = np.zeros(network.num_nodes + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return CsrGraph(
        indptr=indptr,
        indices=v_sorted,
        edge_ids=e_sorted,
        num_nodes=network.num_nodes,
    )


@njit(cache=True)
def check_origins_reach_destinations(
    indptr: np.ndarray,
    indices: np.ndarray,
    origins: np.ndarray,
    dest_indptr: np.ndarray,
    dest_nodes: np.ndarray,
) -> bool:
    num_nodes = indptr.shape[0] - 1
    visited = np.full(num_nodes, -1, dtype=np.int64)
    queue = np.empty(num_nodes, dtype=np.int64)
    for row in range(origins.shape[0]):
        start = origins[row]
        head = 0
        tail = 0
        queue[tail] = start
        tail += 1
        visited[start] = row
        while head < tail:
            u = queue[head]
            head += 1
            for ptr in range(indptr[u], indptr[u + 1]):
                v = indices[ptr]
                if visited[v] != row:
                    visited[v] = row
                    queue[tail] = v
                    tail += 1
        for d_ptr in range(dest_indptr[row], dest_indptr[row + 1]):
            if visited[dest_nodes[d_ptr]] != row:
                return False
    return True


def extract_od_destination_csr(od_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    num_origins = od_matrix.shape[0]
    counts = np.count_nonzero(od_matrix > 0.0, axis=1)
    indptr = np.zeros(num_origins + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    dest_nodes = np.empty(int(indptr[-1]), dtype=np.int64)
    pos = 0
    for row in range(num_origins):
        dests = np.flatnonzero(od_matrix[row] > 0.0)
        end = pos + dests.shape[0]
        dest_nodes[pos:end] = dests
        pos = end
    return indptr, dest_nodes


def is_od_connected(network: RoadNetwork, active_mask: np.ndarray) -> bool:
    csr = build_csr_adjacency(network, active_mask)
    dest_indptr, dest_nodes = extract_od_destination_csr(network.od_matrix)
    return bool(
        check_origins_reach_destinations(
            csr.indptr,
            csr.indices,
            network.origins,
            dest_indptr,
            dest_nodes,
        )
    )
