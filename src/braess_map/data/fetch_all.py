from pathlib import Path

from braess_map.config import load_config
from braess_map.data.osm import load_osm_city_network
from braess_map.data.tntp import load_tntp_network


def fetch_all_datasets(config_path: Path) -> None:
    cfg = load_config(config_path)
    raw_dir = cfg.root_dir / "data" / "raw"
    for spec in cfg.tntp_networks:
        net = load_tntp_network(spec, raw_dir)
        print(
            f"TNTP {net.name}: nodes={net.num_nodes} edges={net.num_edges} "
            f"origins={len(net.origins)} demand={net.total_demand:.1f}"
        )
    for city in cfg.osm_cities:
        net = load_osm_city_network(city, raw_dir)
        print(
            f"OSM {net.name}: nodes={net.num_nodes} edges={net.num_edges} "
            f"origins={len(net.origins)} demand={net.total_demand:.1f}"
        )


if __name__ == "__main__":
    fetch_all_datasets(Path("config.yaml"))
