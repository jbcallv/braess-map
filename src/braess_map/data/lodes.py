from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from braess_map.models import OsmCitySpec

GAZETTEER_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/"
    "2020_Gazetteer/2020_Gaz_tracts_national.zip"
)
LODES_BASE_URL = "https://lehd.ces.census.gov/data/lodes/LODES8"
LODES_YEAR = 2021
METRO_RADIUS_DEG = 0.22


def download_binary(url: str, destination: Path) -> Path:
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=120, stream=True)
    response.raise_for_status()
    with destination.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1 << 16):
            if chunk:
                handle.write(chunk)
    return destination


def load_tract_centroids(raw_dir: Path, state_fips: str) -> pd.DataFrame:
    zip_path = download_binary(
        GAZETTEER_URL,
        raw_dir / "lodes" / "2020_Gaz_tracts_national.zip",
    )
    with zipfile.ZipFile(zip_path, "r") as archive:
        member = archive.namelist()[0]
        with archive.open(member) as handle:
            df = pd.read_csv(handle, sep="\t", dtype={"GEOID": str})
    df.columns = [c.strip() for c in df.columns]
    subset = df[df["GEOID"].str.startswith(state_fips)].copy()
    return subset[["GEOID", "INTPTLAT", "INTPTLONG"]].rename(
        columns={"GEOID": "tract", "INTPTLAT": "lat", "INTPTLONG": "lon"}
    )


def download_state_lodes(raw_dir: Path, state_abbr: str) -> Path:
    filename = f"{state_abbr}_od_main_JT00_{LODES_YEAR}.csv.gz"
    url = f"{LODES_BASE_URL}/{state_abbr}/od/{filename}"
    return download_binary(url, raw_dir / "lodes" / filename)


def partition_core_and_metro_tracts(
    tracts_df: pd.DataFrame,
    spec: OsmCitySpec,
    bbox: tuple[float, float, float, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    min_lat, max_lat, min_lon, max_lon = bbox
    in_core = (
        (tracts_df["lat"] >= min_lat)
        & (tracts_df["lat"] <= max_lat)
        & (tracts_df["lon"] >= min_lon)
        & (tracts_df["lon"] <= max_lon)
    )
    d_lat = tracts_df["lat"] - spec.center_lat
    d_lon = (tracts_df["lon"] - spec.center_lon) * np.cos(
        np.radians(spec.center_lat)
    )
    in_metro = (d_lat * d_lat + d_lon * d_lon) <= (METRO_RADIUS_DEG ** 2)
    core_df = tracts_df[in_core].reset_index(drop=True)
    ring_df = tracts_df[in_metro & (~in_core)].reset_index(drop=True)
    return core_df, ring_df


def find_cordon_gateway_indices(
    spec: OsmCitySpec,
    node_coords: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    node_lat, node_lon = node_coords
    d_lat = node_lat - spec.center_lat
    d_lon = (node_lon - spec.center_lon) * np.cos(np.radians(spec.center_lat))
    dist_sq = d_lat * d_lat + d_lon * d_lon
    cutoff = float(np.percentile(dist_sq, 82.0))
    return np.flatnonzero(dist_sq >= cutoff)


def map_tracts_with_cordon(
    tract_frames: tuple[pd.DataFrame, pd.DataFrame],
    spec: OsmCitySpec,
    node_coords: tuple[np.ndarray, np.ndarray],
) -> tuple[dict[str, int], set[str]]:
    core_df, ring_df = tract_frames
    node_lat, node_lon = node_coords
    all_tree = cKDTree(np.column_stack([node_lat, node_lon]))
    core_pts = np.column_stack(
        [core_df["lat"].to_numpy(), core_df["lon"].to_numpy()]
    )
    _, core_idx = all_tree.query(core_pts)
    mapping = {
        str(tract): int(idx) for tract, idx in zip(core_df["tract"], core_idx)
    }
    core_set = set(mapping.keys())
    if not ring_df.empty:
        gateways = find_cordon_gateway_indices(spec, node_coords)
        gw_tree = cKDTree(np.column_stack([node_lat[gateways], node_lon[gateways]]))
        ring_pts = np.column_stack(
            [ring_df["lat"].to_numpy(), ring_df["lon"].to_numpy()]
        )
        _, gw_pos = gw_tree.query(ring_pts)
        for tract, pos in zip(ring_df["tract"], gw_pos):
            mapping[str(tract)] = int(gateways[int(pos)])
    return mapping, core_set


def aggregate_cordon_lodes_flows(
    lodes_path: Path,
    tract_sets: tuple[set[str], set[str]],
) -> pd.DataFrame:
    all_tracts, core_tracts = tract_sets
    df = pd.read_csv(
        lodes_path,
        usecols=["w_geocode", "h_geocode", "S000"],
        dtype={"w_geocode": str, "h_geocode": str, "S000": np.float64},
    )
    df["h_tract"] = df["h_geocode"].str.slice(0, 11)
    df["w_tract"] = df["w_geocode"].str.slice(0, 11)
    in_metro = df["h_tract"].isin(all_tracts) & df["w_tract"].isin(all_tracts)
    touches_core = df["h_tract"].isin(core_tracts) | df["w_tract"].isin(core_tracts)
    filtered = df.loc[in_metro & touches_core, ["h_tract", "w_tract", "S000"]]
    grouped = filtered.groupby(["h_tract", "w_tract"], as_index=False)["S000"].sum()
    return grouped[grouped["h_tract"] != grouped["w_tract"]].reset_index(drop=True)


def build_lodes_od_matrix(
    spec: OsmCitySpec,
    node_coords: tuple[np.ndarray, np.ndarray],
    raw_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    node_lat, node_lon = node_coords
    bbox = (
        float(node_lat.min()),
        float(node_lat.max()),
        float(node_lon.min()),
        float(node_lon.max()),
    )
    tracts_df = load_tract_centroids(raw_dir, spec.state_fips)
    tract_frames = partition_core_and_metro_tracts(tracts_df, spec, bbox)
    tract_to_node, core_set = map_tracts_with_cordon(
        tract_frames, spec, node_coords
    )
    lodes_path = download_state_lodes(raw_dir, spec.state_abbr)
    od_df = aggregate_cordon_lodes_flows(
        lodes_path, (set(tract_to_node.keys()), core_set)
    )
    origin_map: dict[int, dict[int, float]] = {}
    for row in od_df.itertuples(index=False):
        u = tract_to_node[row.h_tract]
        v = tract_to_node[row.w_tract]
        if u == v:
            continue
        dests = origin_map.setdefault(u, {})
        dests[v] = dests.get(v, 0.0) + float(row.S000) * spec.demand_scale
    active_origins = sorted(origin_map.keys())
    od_matrix = np.zeros((len(active_origins), node_lat.shape[0]), dtype=np.float64)
    for row_idx, origin in enumerate(active_origins):
        for dest, demand in origin_map[origin].items():
            od_matrix[row_idx, dest] = demand
    return np.array(active_origins, dtype=np.int64), od_matrix
