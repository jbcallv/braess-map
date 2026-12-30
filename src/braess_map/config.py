from pathlib import Path
import yaml

from braess_map.models import (
    DemandSweepConfig,
    DiscoveryConfig,
    ExperimentConfig,
    OsmCitySpec,
    SolverConfig,
    TntpSpec,
)


def parse_tntp_spec(raw: dict) -> TntpSpec:
    return TntpSpec(
        name=raw["name"],
        folder=raw["folder"],
        net_file=raw["net_file"],
        trips_file=raw["trips_file"],
        exhaustive_single=bool(raw["exhaustive_single"]),
    )


def parse_osm_city_spec(raw: dict) -> OsmCitySpec:
    return OsmCitySpec(
        name=raw["name"],
        label=raw["label"],
        state_abbr=raw["state_abbr"],
        state_fips=str(raw["state_fips"]),
        county_fips=tuple(str(c) for c in raw["county_fips"]),
        center_lat=float(raw["center_lat"]),
        center_lon=float(raw["center_lon"]),
        radius_m=int(raw["radius_m"]),
        demand_scale=float(raw["demand_scale"]),
        exhaustive_single=bool(raw.get("exhaustive_single", False)),
    )


def load_config(config_path: Path) -> ExperimentConfig:
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return ExperimentConfig(
        seed=int(raw["seed"]),
        solver=SolverConfig(**raw["solver"]),
        strict_solver=SolverConfig(**raw.get("strict_solver", raw["solver"])),
        discovery=DiscoveryConfig(**raw["discovery"]),
        demand_sweep=DemandSweepConfig(
            multipliers=tuple(float(x) for x in raw["demand_sweep"]["multipliers"]),
            bpr_betas=tuple(float(x) for x in raw["demand_sweep"]["bpr_betas"]),
        ),
        tntp_networks=tuple(parse_tntp_spec(item) for item in raw["tntp_networks"]),
        osm_cities=tuple(parse_osm_city_spec(item) for item in raw["osm_cities"]),
        root_dir=config_path.parent.resolve(),
    )
