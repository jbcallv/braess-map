from pathlib import Path
import numpy as np

from braess_map.config import load_config
from braess_map.data.tntp import load_tntp_network
from braess_map.discovery.adjoint import (
    compute_laplacian_adjoint,
    compute_multi_origin_adjoint,
)
from braess_map.models import DiscoveryConfig, RoadNetwork, SolverConfig
from braess_map.solver.wardrop import (
    EquilibriumOptions,
    evaluate_edge_removal,
    solve_wardrop_equilibrium,
)


def make_classic_braess_network() -> RoadNetwork:
    return RoadNetwork(
        name="classic_braess",
        num_nodes=4,
        edge_u=np.array([0, 1, 0, 2, 1], dtype=np.int64),
        edge_v=np.array([1, 3, 2, 3, 2], dtype=np.int64),
        free_flow_time=np.array([1e-6, 1.0, 1.0, 1e-6, 0.2], dtype=np.float64),
        capacity=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        bpr_alpha=np.array([1e6, 0.0, 0.0, 1e6, 0.0], dtype=np.float64),
        bpr_beta=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        origins=np.array([0], dtype=np.int64),
        od_matrix=np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
        edge_names=("s->u", "u->t", "s->v", "v->t", "u->v"),
        edge_highways=("arterial",) * 5,
    )


def make_test_solver() -> SolverConfig:
    return SolverConfig(
        max_iterations=2000,
        relative_gap_tol=1e-7,
        step_search_iters=36,
        min_positive_flow=1e-9,
    )


def make_test_discovery() -> DiscoveryConfig:
    return DiscoveryConfig(
        top_k_verify=10,
        multi_edge_k=2,
        multi_edge_beam=4,
        adjoint_damping=1e-7,
        adjoint_cg_tol=1e-9,
        adjoint_cg_max_iter=400,
        finite_diff_eps=1e-3,
        relax_steps=10,
        relax_lr=0.2,
        relax_penalty_scale=5.0,
    )


def test_classic_braess_equilibrium_and_adjoint() -> None:
    net = make_classic_braess_network()
    solver = make_test_solver()
    disc = make_test_discovery()
    eq = solve_wardrop_equilibrium(
        net, EquilibriumOptions(solver=solver, track_origin_flows=True)
    )
    expected_flows = np.array([0.8, 0.2, 0.2, 0.8, 0.6])
    assert np.allclose(eq.flows, expected_flows, atol=1e-3)
    assert np.isclose(eq.tstt, 1.8, atol=1e-3)
    removal = evaluate_edge_removal(net, (4,), (eq, solver))
    assert removal.connected
    assert np.isclose(removal.new_tstt, 1.5, atol=1e-3)
    assert removal.delta_tstt < -0.29
    adj_lap = compute_laplacian_adjoint(net, eq, disc)
    adj_mo = compute_multi_origin_adjoint(net, eq, disc)
    expected_grad = np.array([-0.8, 0.8, 0.8, -0.8, -1.6])
    assert np.allclose(adj_lap.d_tstt_d_tau, expected_grad, atol=1e-2)
    assert np.allclose(adj_mo.d_tstt_d_tau, expected_grad, atol=1e-2)
    assert int(np.argmin(adj_mo.d_tstt_d_tau)) == 4


def test_connectivity_rejection_on_bridge() -> None:
    net = RoadNetwork(
        name="chain",
        num_nodes=3,
        edge_u=np.array([0, 1], dtype=np.int64),
        edge_v=np.array([1, 2], dtype=np.int64),
        free_flow_time=np.array([1.0, 1.0]),
        capacity=np.array([10.0, 10.0]),
        bpr_alpha=np.array([0.15, 0.15]),
        bpr_beta=np.array([4.0, 4.0]),
        origins=np.array([0], dtype=np.int64),
        od_matrix=np.array([[0.0, 0.0, 5.0]]),
        edge_names=("0->1", "1->2"),
        edge_highways=("arterial", "arterial"),
    )
    solver = make_test_solver()
    eq = solve_wardrop_equilibrium(net, EquilibriumOptions(solver=solver))
    ev = evaluate_edge_removal(net, (0,), (eq, solver))
    assert not ev.connected
    assert not np.isfinite(ev.delta_tstt)


def test_sioux_falls_equilibrium_and_finite_diff_adjoint() -> None:
    cfg = load_config(Path("config.yaml"))
    raw_dir = cfg.root_dir / "data" / "raw"
    sf_spec = cfg.tntp_networks[0]
    net = load_tntp_network(sf_spec, raw_dir)
    eq = solve_wardrop_equilibrium(
        net, EquilibriumOptions(solver=cfg.solver, track_origin_flows=True)
    )
    assert eq.relative_gap <= cfg.solver.relative_gap_tol
    assert 7.45e6 <= eq.tstt <= 7.51e6
    adj_mo = compute_multi_origin_adjoint(net, eq, cfg.discovery)
    eps = 0.05
    sample_edges = [15, 18, 25, 42, 54]
    fd_grads = []
    for e_id in sample_edges:
        tau_p = np.zeros(net.num_edges)
        tau_m = np.zeros(net.num_edges)
        tau_p[e_id] = eps
        tau_m[e_id] = -eps
        eq_p = solve_wardrop_equilibrium(
            net, EquilibriumOptions(solver=cfg.solver, extra_toll=tau_p)
        )
        eq_m = solve_wardrop_equilibrium(
            net, EquilibriumOptions(solver=cfg.solver, extra_toll=tau_m)
        )
        fd_grads.append((eq_p.tstt - eq_m.tstt) / (2.0 * eps))
    fd_arr = np.array(fd_grads)
    adj_arr = adj_mo.d_tstt_d_tau[sample_edges]
    corr = float(np.corrcoef(fd_arr, adj_arr)[0, 1])
    assert corr > 0.96
