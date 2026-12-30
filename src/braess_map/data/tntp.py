from pathlib import Path
import numpy as np
import requests

from braess_map.models import RoadNetwork, TntpSpec

TNTP_BASE_URL = (
    "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master"
)


def download_file_if_missing(url: str, destination: Path) -> Path:
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def parse_tntp_metadata(lines: list[str]) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if stripped.upper().startswith("<END OF METADATA>"):
            break
        if stripped.startswith("<") and ">" in stripped:
            key, val = stripped.split(">", 1)
            metadata[key[1:].strip().upper()] = val.strip()
    return metadata


def parse_tntp_net_rows(net_path: Path) -> tuple[int, int, list[tuple]]:
    lines = net_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    metadata = parse_tntp_metadata(lines)
    num_nodes = int(metadata["NUMBER OF NODES"])
    first_thru = int(metadata.get("FIRST THRU NODE", "1")) - 1
    rows: list[tuple] = []
    past_header = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("~"):
            past_header = True
            continue
        if not past_header:
            continue
        cleaned = stripped.split(";")[0].strip()
        if not cleaned:
            continue
        parts = cleaned.split()
        if len(parts) < 8:
            continue
        rows.append(
            (
                int(parts[0]) - 1,
                int(parts[1]) - 1,
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
                float(parts[5]),
                float(parts[6]),
            )
        )
    return num_nodes, first_thru, rows


def parse_tntp_trips(trips_path: Path, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    lines = trips_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    origin_rows: dict[int, dict[int, float]] = {}
    current_origin: int | None = None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("<"):
            continue
        if stripped.lower().startswith("origin"):
            current_origin = int(stripped.split()[1]) - 1
            origin_rows.setdefault(current_origin, {})
            continue
        if current_origin is None:
            continue
        for entry in stripped.split(";"):
            entry = entry.strip()
            if ":" not in entry:
                continue
            dest_str, flow_str = entry.split(":", 1)
            flow = float(flow_str.strip())
            if flow > 0.0:
                dest = int(dest_str.strip()) - 1
                origin_rows[current_origin][dest] = (
                    origin_rows[current_origin].get(dest, 0.0) + flow
                )
    active_origins = sorted(o for o, dests in origin_rows.items() if dests)
    od_matrix = np.zeros((len(active_origins), num_nodes), dtype=np.float64)
    for row_idx, origin in enumerate(active_origins):
        for dest, flow in origin_rows[origin].items():
            if dest != origin:
                od_matrix[row_idx, dest] = flow
    return np.array(active_origins, dtype=np.int64), od_matrix


def load_tntp_network(spec: TntpSpec, raw_dir: Path) -> RoadNetwork:
    folder_dir = raw_dir / "tntp" / spec.folder
    net_path = download_file_if_missing(
        f"{TNTP_BASE_URL}/{spec.folder}/{spec.net_file}",
        folder_dir / spec.net_file,
    )
    trips_path = download_file_if_missing(
        f"{TNTP_BASE_URL}/{spec.folder}/{spec.trips_file}",
        folder_dir / spec.trips_file,
    )
    num_nodes, first_thru, rows = parse_tntp_net_rows(net_path)
    origins, od_matrix = parse_tntp_trips(trips_path, num_nodes)
    edge_u = np.array([r[0] for r in rows], dtype=np.int64)
    edge_v = np.array([r[1] for r in rows], dtype=np.int64)
    capacity = np.maximum(np.array([r[2] for r in rows], dtype=np.float64), 1.0)
    lengths = np.array([r[3] for r in rows], dtype=np.float64)
    free_flow = np.maximum(np.array([r[4] for r in rows], dtype=np.float64), 1e-6)
    alpha = np.array([r[5] for r in rows], dtype=np.float64)
    beta = np.array([r[6] for r in rows], dtype=np.float64)
    edge_names = tuple(f"{r[0] + 1}->{r[1] + 1}" for r in rows)
    edge_highways = tuple(
        "connector" if (r[0] < first_thru or r[1] < first_thru or r[5] <= 0.0) else "road"
        for r in rows
    )
    return RoadNetwork(
        name=spec.name,
        num_nodes=num_nodes,
        edge_u=edge_u,
        edge_v=edge_v,
        free_flow_time=free_flow,
        capacity=capacity,
        bpr_alpha=alpha,
        bpr_beta=beta,
        origins=origins,
        od_matrix=od_matrix,
        edge_names=edge_names,
        edge_highways=edge_highways,
        edge_lengths_m=lengths,
    )
