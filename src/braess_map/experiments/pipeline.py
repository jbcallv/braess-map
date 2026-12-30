from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from braess_map.analysis.motifs import (
    extract_edge_motif_features,
    summarize_motif_enrichment,
)
from braess_map.analysis.robustness import (
    run_beta_robustness_sweep,
    run_demand_robustness_sweep,
)
from braess_map.config import load_config
from braess_map.data.osm import (
    calibrate_rush_hour_demand,
    compute_travel_time_index,
    load_osm_city_network,
)
from braess_map.data.tntp import load_tntp_network
from braess_map.experiments.benchmark import (
    BenchmarkBundle,
    is_verified_braess,
    run_single_edge_benchmark,
)
from braess_map.experiments.multi_edge import run_multi_edge_study
from braess_map.models import (
    EquilibriumResult,
    ExperimentConfig,
    RoadNetwork,
)
from braess_map.solver.wardrop import (
    EquilibriumOptions,
    evaluate_edge_removal,
    solve_wardrop_equilibrium,
)


@dataclass(frozen=True)
class LoadedStudyNetwork:
    network: RoadNetwork
    kind: str
    exhaustive_single: bool
    calibrated_scale: float


def load_all_study_networks(cfg: ExperimentConfig) -> list[LoadedStudyNetwork]:
    raw_dir = cfg.root_dir / "data" / "raw"
    loaded: list[LoadedStudyNetwork] = []
    for spec in cfg.tntp_networks:
        net = load_tntp_network(spec, raw_dir)
        loaded.append(
            LoadedStudyNetwork(net, "tntp", spec.exhaustive_single, 1.0)
        )
    for city in cfg.osm_cities:
        raw_net = load_osm_city_network(city, raw_dir)
        cal_net, scale = calibrate_rush_hour_demand(
            raw_net, cfg.discovery.target_tti, cfg.solver
        )
        loaded.append(
            LoadedStudyNetwork(cal_net, "osm", city.exhaustive_single, scale)
        )
    return loaded


def build_network_summary_row(
    item: LoadedStudyNetwork,
    eq: EquilibriumResult,
    bundle: BenchmarkBundle,
) -> dict:
    net = item.network
    active = eq.flows > 1e-6
    vc = eq.flows[active] / np.maximum(net.capacity[active], 1e-6)
    physical_count = sum(1 for h in net.edge_highways if h != "connector")
    return {
        "network": net.name,
        "kind": item.kind,
        "num_nodes": net.num_nodes,
        "num_edges": net.num_edges,
        "physical_edges": physical_count,
        "num_origins": int(net.origins.shape[0]),
        "total_demand": net.total_demand,
        "calibrated_scale": item.calibrated_scale,
        "baseline_tstt": eq.tstt,
        "tti": compute_travel_time_index(net, eq.flows, eq.tstt),
        "p50_vc": float(np.median(vc)) if vc.size > 0 else 0.0,
        "p90_vc": float(np.percentile(vc, 90.0)) if vc.size > 0 else 0.0,
        "bfw_iterations": eq.iterations,
        "relative_gap": eq.relative_gap,
        "baseline_sec": eq.runtime_sec,
        "adjoint_sec": bundle.adjoint_sec,
        "verified_braess_found": len(bundle.best_candidates),
        "best_single_pct": (
            bundle.best_candidates[0].pct_change
            if bundle.best_candidates
            else 0.0
        ),
    }


def strict_reverify_top_single(
    network: RoadNetwork,
    eq: EquilibriumResult,
    bundle_and_cfg: tuple[BenchmarkBundle, ExperimentConfig],
) -> list[dict]:
    bundle, cfg = bundle_and_cfg
    rows: list[dict] = []
    vc = eq.flows / np.maximum(network.capacity, 1e-6)
    for rank, cand in enumerate(bundle.best_candidates[:10], 1):
        eid = cand.removed_edges[0]
        strict_ev = evaluate_edge_removal(
            network, (eid,), (eq, cfg.strict_solver)
        )
        if not is_verified_braess(strict_ev, eq.relative_gap):
            continue
        u = int(network.edge_u[eid])
        v = int(network.edge_v[eid])
        has_geo = network.node_lat.size > 0
        snr = abs(strict_ev.pct_change) / max(
            max(eq.relative_gap, strict_ev.relative_gap) * 100.0, 1e-9
        )
        rows.append(
            {
                "network": network.name,
                "rank": rank,
                "edge_id": eid,
                "edge_name": network.edge_names[eid],
                "highway": network.edge_highways[eid],
                "u_lat": float(network.node_lat[u]) if has_geo else np.nan,
                "u_lon": float(network.node_lon[u]) if has_geo else np.nan,
                "v_lat": float(network.node_lat[v]) if has_geo else np.nan,
                "v_lon": float(network.node_lon[v]) if has_geo else np.nan,
                "length_m": float(network.edge_lengths_m[eid]),
                "flow": float(eq.flows[eid]),
                "vc_ratio": float(vc[eid]),
                "adjoint_grad": float(bundle.moba_grad[eid]),
                "hybrid_score": float(bundle.hybrid_scores[eid]),
                "baseline_tstt": strict_ev.baseline_tstt,
                "new_tstt": strict_ev.new_tstt,
                "delta_tstt": strict_ev.delta_tstt,
                "pct_change": strict_ev.pct_change,
                "rg_base": eq.relative_gap,
                "rg_new": strict_ev.relative_gap,
                "snr_vs_gap": snr,
            }
        )
    return rows


def collect_motif_samples(
    network: RoadNetwork,
    eq: EquilibriumResult,
    bundle: BenchmarkBundle,
) -> pd.DataFrame:
    eval_ids = np.array(
        [
            eid
            for eid, ev in bundle.exhaustive_map.items()
            if ev.connected
            and eq.flows[eid] > 1e-6
            and network.edge_highways[eid] != "connector"
        ],
        dtype=np.int64,
    )
    if eval_ids.size == 0:
        return pd.DataFrame()
    feat_df = extract_edge_motif_features(network, eq, eval_ids)
    feat_df["network"] = network.name
    feat_df["is_braess"] = [
        int(is_verified_braess(bundle.exhaustive_map[int(e)], eq.relative_gap))
        for e in eval_ids
    ]
    feat_df["delta_tstt"] = [
        float(bundle.exhaustive_map[int(e)].delta_tstt) for e in eval_ids
    ]
    feat_df["pct_change"] = [
        float(bundle.exhaustive_map[int(e)].pct_change) for e in eval_ids
    ]
    return feat_df


def evaluate_motif_classifier(
    motif_df: pd.DataFrame,
    seed: int,
) -> dict:
    cols = [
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
    clean = motif_df.dropna(subset=cols).reset_index(drop=True)
    y = clean["is_braess"].to_numpy(dtype=np.int64)
    if np.sum(y == 1) < 10 or np.sum(y == 0) < 10:
        return {"cv_roc_auc": 0.5, "n_pos": int(np.sum(y)), "n_total": int(y.size)}
    x = clean[cols].to_numpy(dtype=np.float64)
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=6, random_state=seed, class_weight="balanced"
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probs = cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1]
    clf.fit(x, y)
    importances = {
        col: float(imp) for col, imp in zip(cols, clf.feature_importances_)
    }
    return {
        "cv_roc_auc": float(roc_auc_score(y, probs)),
        "n_pos": int(np.sum(y == 1)),
        "n_total": int(y.size),
        "feature_importances": importances,
    }


def run_full_pipeline(config_path: Path) -> None:
    cfg = load_config(config_path)
    out_dir = cfg.root_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded_networks = load_all_study_networks(cfg)
    summary_rows: list[dict] = []
    method_frames: list[pd.DataFrame] = []
    single_rows: list[dict] = []
    multi_rows: list[dict] = []
    robust_rows: list[dict] = []
    motif_frames: list[pd.DataFrame] = []
    for item in loaded_networks:
        net = item.network
        print(f"[Running] {net.name} ({item.kind}, |V|={net.num_nodes}, |E|={net.num_edges})")
        eq = solve_wardrop_equilibrium(
            net,
            EquilibriumOptions(solver=cfg.strict_solver, track_origin_flows=True),
        )
        bundle = run_single_edge_benchmark(net, eq, (cfg, item.exhaustive_single))
        summary_rows.append(build_network_summary_row(item, eq, bundle))
        if not bundle.methods_df.empty:
            method_frames.append(bundle.methods_df)
        verified_rows = strict_reverify_top_single(net, eq, (bundle, cfg))
        single_rows.extend(verified_rows)
        if item.exhaustive_single or verified_rows:
            motif_frames.append(collect_motif_samples(net, eq, bundle))
        if verified_rows:
            multi_rows.extend(
                run_multi_edge_study(net, eq, (cfg, dict(bundle.exhaustive_map)))
            )
            top_edge = (int(verified_rows[0]["edge_id"]),)
            robust_rows.extend(
                run_demand_robustness_sweep(
                    net, top_edge, (cfg.demand_sweep, cfg.solver)
                )
            )
            robust_rows.extend(
                run_beta_robustness_sweep(
                    net, top_edge, (cfg.demand_sweep, cfg.solver)
                )
            )
    pd.DataFrame(summary_rows).to_csv(out_dir / "network_summary.csv", index=False)
    if method_frames:
        pd.concat(method_frames, ignore_index=True).to_csv(
            out_dir / "phase3_method_comparison.csv", index=False
        )
    pd.DataFrame(single_rows).to_csv(
        out_dir / "single_edge_discoveries.csv", index=False
    )
    pd.DataFrame(multi_rows).to_csv(
        out_dir / "multi_edge_discoveries.csv", index=False
    )
    pd.DataFrame(robust_rows).to_csv(
        out_dir / "robustness_sweeps.csv", index=False
    )
    if motif_frames:
        all_motifs = pd.concat(motif_frames, ignore_index=True)
        all_motifs.to_csv(out_dir / "motif_edge_features.csv", index=False)
        enrichment = summarize_motif_enrichment(all_motifs, "is_braess")
        enrichment.to_csv(out_dir / "motif_enrichment.csv", index=False)
        clf_stats = evaluate_motif_classifier(all_motifs, cfg.seed)
        (out_dir / "motif_classifier.json").write_text(
            json.dumps(clf_stats, indent=2), encoding="utf-8"
        )
    print(f"[Complete] All deterministic results saved to {out_dir}")
