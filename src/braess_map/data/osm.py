from dataclasses import replace
from pathlib import Path
import networkx as nx
import numpy as np
import osmnx as ox

from braess_map.data.lodes import build_lodes_od_matrix
from braess_map.models import OsmCitySpec, RoadNetwork, SolverConfig
from braess_map.solver.wardrop import EquilibriumOptions, solve_wardrop_equilibrium

ARTERIAL_FILTER = (
    '["highway"~"motorway|motorway_link|trunk|trunk_link|'
    'primary|primary_link|secondary|secondary_link|tertiary|tertiary_link"]'
    '["area"!~"yes"]["access"!~"private"]'
)

DEFAULT_SPEED_KPH = {
    "motorway": 88.0,
    "motorway_link": 56.0,
    "trunk": 72.0,
    "trunk_link": 48.0,
    "primary": 50.0,
    "primary_link": 40.0,
    "secondary": 45.0,
    "secondary_link": 35.0,
    "tertiary": 40.0,
    "tertiary_link": 30.0,
}

DEFAULT_LANES = {
    "motorway": 3.0,
    "motorway_link": 1.5,
    "trunk": 2.5,
    "trunk_link": 1.5,
    "primary": 2.0,
    "primary_link": 1.5,
    "secondary": 1.5,
    "secondary_link": 1.0,
    "tertiary": 1.0,
    "tertiary_link": 1.0,
}

LANE_CAPACITY_PER_HOUR = {
    "motorway": 1900.0,
    "motorway_link": 1400.0,
    "trunk": 1500.0,
    "trunk_link": 1200.0,
    "primary": 1000.0,
    "primary_link": 850.0,
    "secondary": 850.0,
    "secondary_link": 750.0,
    "tertiary": 700.0,
    "tertiary_link": 650.0,
}


def first_scalar(value: object, fallback: str) -> str:
    if isinstance(value, list) and value:
        return str(value[0])
    if value is None:
        return fallback
    return str(value)


def parse_numeric_tag(value: object, fallback: float) -> float:
    text = first_scalar(value, "")
    digits = "".join(ch if (ch.isdigit() or ch == ".") else " " for ch in text).split()
    if not digits:
        return fallback
    parsed = float(digits[0])
    if "mph" in text.lower():
        parsed *= 1.60934
    return parsed if parsed > 0.0 else fallback


def parse_oneway(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "yes", "1"}


def extract_edge_attributes(data: dict) -> tuple[str, str, float, float, float]:
    highway = first_scalar(data.get("highway"), "tertiary")
    name = first_scalar(data.get("name"), f"unnamed_{highway}")
    length_m = max(float(data.get("length", 50.0)), 5.0)
    speed_kph = float(
        np.clip(
            parse_numeric_tag(
                data.get("maxspeed"),
                DEFAULT_SPEED_KPH.get(highway, 40.0),
            ),
            15.0,
            120.0,
        )
    )
    lanes = float(
        np.clip(
            parse_numeric_tag(
                data.get("lanes"),
                DEFAULT_LANES.get(highway, 1.0),
            ),
            1.0,
            8.0,
        )
    )
    oneway = parse_oneway(data.get("oneway", False))
    directional_lanes = lanes if oneway else max(lanes / 2.0, 1.0)
    capacity = directional_lanes * LANE_CAPACITY_PER_HOUR.get(highway, 700.0)
    free_flow_min = (length_m / 1000.0) / speed_kph * 60.0
    return name, highway, length_m, max(free_flow_min, 1e-4), capacity


def collapse_parallel_edges(graph: nx.MultiDiGraph) -> nx.DiGraph:
    simple = nx.DiGraph()
    for node_id, attrs in graph.nodes(data=True):
        simple.add_node(node_id, y=float(attrs["y"]), x=float(attrs["x"]))
    for u, v, data in graph.edges(data=True):
        if u == v:
            continue
        name, highway, length_m, fft, cap = extract_edge_attributes(data)
        if simple.has_edge(u, v):
            existing = simple[u][v]
            existing["capacity"] += cap
            if fft < existing["free_flow_time"]:
                existing["free_flow_time"] = fft
                existing["length_m"] = length_m
                existing["name"] = name
                existing["highway"] = highway
        else:
            simple.add_edge(
                u,
                v,
                name=name,
                highway=highway,
                length_m=length_m,
                free_flow_time=fft,
                capacity=cap,
            )
    largest_scc = max(nx.strongly_connected_components(simple), key=len)
    return simple.subgraph(largest_scc).copy()


def download_or_load_osm_graph(spec: OsmCitySpec, raw_dir: Path) -> nx.DiGraph:
    graphml_path = raw_dir / "osm" / f"{spec.name}.graphml"
    if graphml_path.exists():
        raw_graph = ox.load_graphml(graphml_path)
    else:
        graphml_path.parent.mkdir(parents=True, exist_ok=True)
        raw_graph = ox.graph_from_point(
            (spec.center_lat, spec.center_lon),
            dist=spec.radius_m,
            custom_filter=ARTERIAL_FILTER,
            simplify=True,
        )
        ox.save_graphml(raw_graph, graphml_path)
    return collapse_parallel_edges(raw_graph)


def build_road_network_from_graph(
    spec: OsmCitySpec,
    graph: nx.DiGraph,
    raw_dir: Path,
) -> RoadNetwork:
    node_list = sorted(graph.nodes())
    node_to_idx = {node_id: idx for idx, node_id in enumerate(node_list)}
    node_lat = np.array([graph.nodes[n]["y"] for n in node_list], dtype=np.float64)
    node_lon = np.array([graph.nodes[n]["x"] for n in node_list], dtype=np.float64)
    edges = sorted(graph.edges(data=True), key=lambda item: (item[0], item[1]))
    edge_u = np.array([node_to_idx[u] for u, _, _ in edges], dtype=np.int64)
    edge_v = np.array([node_to_idx[v] for _, v, _ in edges], dtype=np.int64)
    free_flow = np.array([d["free_flow_time"] for _, _, d in edges], dtype=np.float64)
    capacity = np.array([d["capacity"] for _, _, d in edges], dtype=np.float64)
    lengths = np.array([d["length_m"] for _, _, d in edges], dtype=np.float64)
    names = tuple(str(d["name"]) for _, _, d in edges)
    highways = tuple(str(d["highway"]) for _, _, d in edges)
    num_edges = len(edges)
    origins, od_matrix = build_lodes_od_matrix(spec, (node_lat, node_lon), raw_dir)
    return RoadNetwork(
        name=spec.name,
        num_nodes=len(node_list),
        edge_u=edge_u,
        edge_v=edge_v,
        free_flow_time=free_flow,
        capacity=capacity,
        bpr_alpha=np.full(num_edges, 0.15, dtype=np.float64),
        bpr_beta=np.full(num_edges, 4.0, dtype=np.float64),
        origins=origins,
        od_matrix=od_matrix,
        edge_names=names,
        edge_highways=highways,
        edge_lengths_m=lengths,
        node_lat=node_lat,
        node_lon=node_lon,
    )


def load_osm_city_network(spec: OsmCitySpec, raw_dir: Path) -> RoadNetwork:
    graph = download_or_load_osm_graph(spec, raw_dir)
    return build_road_network_from_graph(spec, graph, raw_dir)


def compute_travel_time_index(
    network: RoadNetwork,
    flows: np.ndarray,
    tstt: float,
) -> float:
    free_flow_tstt = float(np.dot(network.free_flow_time, flows))
    return tstt / max(free_flow_tstt, 1e-12)


def calibrate_rush_hour_demand(
    network: RoadNetwork,
    target_tti: float,
    solver: SolverConfig,
) -> tuple[RoadNetwork, float]:
    fast_solver = SolverConfig(
        max_iterations=120,
        relative_gap_tol=1e-3,
        step_search_iters=24,
        min_positive_flow=solver.min_positive_flow,
    )
    low = 0.05
    high = 12.0
    for _ in range(14):
        mid = 0.5 * (low + high)
        scaled = replace(network, od_matrix=network.od_matrix * mid)
        eq = solve_wardrop_equilibrium(scaled, EquilibriumOptions(solver=fast_solver))
        tti = compute_travel_time_index(scaled, eq.flows, eq.tstt)
        if tti < target_tti:
            low = mid
        else:
            high = mid
    scale = 0.5 * (low + high)
    return replace(network, od_matrix=network.od_matrix * scale), scale
