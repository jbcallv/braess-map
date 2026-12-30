from dataclasses import dataclass, field
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class SolverConfig:
    max_iterations: int
    relative_gap_tol: float
    step_search_iters: int
    min_positive_flow: float


@dataclass(frozen=True)
class DiscoveryConfig:
    top_k_verify: int
    multi_edge_k: int
    multi_edge_beam: int
    adjoint_damping: float
    adjoint_cg_tol: float
    adjoint_cg_max_iter: int
    finite_diff_eps: float
    relax_steps: int
    relax_lr: float
    relax_penalty_scale: float
    target_tti: float = 1.40


@dataclass(frozen=True)
class DemandSweepConfig:
    multipliers: tuple[float, ...]
    bpr_betas: tuple[float, ...]


@dataclass(frozen=True)
class TntpSpec:
    name: str
    folder: str
    net_file: str
    trips_file: str
    exhaustive_single: bool


@dataclass(frozen=True)
class OsmCitySpec:
    name: str
    label: str
    state_abbr: str
    state_fips: str
    county_fips: tuple[str, ...]
    center_lat: float
    center_lon: float
    radius_m: int
    demand_scale: float
    exhaustive_single: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    solver: SolverConfig
    strict_solver: SolverConfig
    discovery: DiscoveryConfig
    demand_sweep: DemandSweepConfig
    tntp_networks: tuple[TntpSpec, ...]
    osm_cities: tuple[OsmCitySpec, ...]
    root_dir: Path


@dataclass(frozen=True)
class RoadNetwork:
    name: str
    num_nodes: int
    edge_u: np.ndarray
    edge_v: np.ndarray
    free_flow_time: np.ndarray
    capacity: np.ndarray
    bpr_alpha: np.ndarray
    bpr_beta: np.ndarray
    origins: np.ndarray
    od_matrix: np.ndarray
    edge_names: tuple[str, ...] = field(default_factory=tuple)
    edge_highways: tuple[str, ...] = field(default_factory=tuple)
    edge_lengths_m: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    node_lat: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    node_lon: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    @property
    def num_edges(self) -> int:
        return int(self.edge_u.shape[0])

    @property
    def total_demand(self) -> float:
        return float(self.od_matrix.sum())


@dataclass(frozen=True)
class EquilibriumResult:
    flows: np.ndarray
    link_times: np.ndarray
    tstt: float
    relative_gap: float
    iterations: int
    runtime_sec: float
    origin_flows: np.ndarray | None = None


@dataclass(frozen=True)
class ClosureEvaluation:
    removed_edges: tuple[int, ...]
    connected: bool
    baseline_tstt: float
    new_tstt: float
    delta_tstt: float
    pct_change: float
    relative_gap: float
    runtime_sec: float
    score: float = 0.0
