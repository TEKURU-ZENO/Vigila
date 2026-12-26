"""Phase 15 Experiment Runner: Leakage-Proof Temporal Graph Experiments G1-G6 & Attack Reconstruction."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from backend.api.schemas.common import SourceType
from backend.api.schemas.telemetry import EventProvenance, VigiliaEvent
from backend.graph_intelligence.entity_resolution.resolver import EdgeType
from backend.graph_intelligence.gnn.models import GraphThreatTrainer
from backend.graph_intelligence.temporal_graph.snapshot import (
    audit_graph_leakage,
    build_temporal_snapshot,
    evaluate_attack_reconstruction,
)
from research.evaluation.bootstrap.resampling import (
    apply_holm_bonferroni,
    paired_bootstrap_compare,
    stratified_bootstrap_metrics,
)


def generate_multi_entity_network_telemetry(
    *,
    network_prefix: str,
    n_benign_hosts: int = 48,
    n_attack_campaigns: int = 16,
    base_time: datetime | None = None,
    seed: int = 42,
) -> tuple[list[VigiliaEvent], set[str], list[tuple[str, str, str]], list[str]]:
    """Generate controlled multi-stage intrusion & benign telemetry across users, endpoints, DNS, and processes.

    Crucially, raw events carry NO ground-truth labels or pre-baked risk scores so tabular vs GNN
    models must genuinely learn from relational structure, edge types, and temporal dynamics.
    """
    rng = np.random.default_rng(seed)
    t0 = base_time or datetime(2026, 6, 1, 8, 0, 0, tzinfo=UTC)
    events: list[VigiliaEvent] = []
    malicious_entities: set[str] = set()
    first_campaign_edges: list[tuple[str, str, str]] = []
    first_campaign_seeds: list[str] = []
    evt_counter = 0

    def _next_id() -> str:
        nonlocal evt_counter
        evt_counter += 1
        return f"evt_{network_prefix}_{evt_counter:06d}"

    benign_servers = [f"{network_prefix.lower()}-srv-{i}" for i in range(6)]
    benign_domains = [f"cdn-{i}.trusted.example" for i in range(8)]
    benign_procs = ["chrome.exe", "python.exe", "sshd", "nginx"]

    # 1. Background benign activity spread uniformly over 3 hours (0..10800s)
    for h_idx in range(n_benign_hosts):
        host = f"{network_prefix.lower()}-wkstn-{h_idx:03d}"
        user = f"{network_prefix.lower()}_user_{h_idx:03d}"
        for _ in range(int(rng.integers(3, 6))):
            ts = t0 + timedelta(seconds=float(rng.uniform(0, 10800)))
            srv = benign_servers[int(rng.integers(0, len(benign_servers)))]
            events.append(
                VigiliaEvent(
                    event_id=_next_id(),
                    timestamp=ts,
                    source_type=SourceType.NETWORK,
                    event_type="connection",
                    source_entity=host,
                    destination_entity=srv,
                    protocol="TCP",
                    features={
                        "bytes_sent": float(rng.uniform(400, 6000)),
                        "bytes_received": float(rng.uniform(1000, 12000)),
                    },
                    provenance=EventProvenance(collector="zeek", source_event_id=f"z_{evt_counter}"),
                )
            )
        # Routine auth + benign DNS + benign process
        events.append(
            VigiliaEvent(
                event_id=_next_id(),
                timestamp=t0 + timedelta(seconds=float(rng.uniform(0, 7200))),
                source_type=SourceType.IDENTITY,
                event_type="auth_success",
                source_entity=user,
                destination_entity=host,
                protocol="KERBEROS",
                features={"outcome": "success"},
                provenance=EventProvenance(collector="auditd", source_event_id=f"a_{evt_counter}"),
            )
        )
        events.append(
            VigiliaEvent(
                event_id=_next_id(),
                timestamp=t0 + timedelta(seconds=float(rng.uniform(0, 9600))),
                source_type=SourceType.DNS,
                event_type="dns_query",
                source_entity=host,
                destination_entity=benign_domains[int(rng.integers(0, len(benign_domains)))],
                protocol="UDP",
                features={"rcode_name": "NOERROR"},
                provenance=EventProvenance(collector="zeek", source_event_id=f"d_{evt_counter}"),
            )
        )
        events.append(
            VigiliaEvent(
                event_id=_next_id(),
                timestamp=t0 + timedelta(seconds=float(rng.uniform(0, 9600))),
                source_type=SourceType.ENDPOINT,
                event_type="process_start",
                source_entity=host,
                destination_entity=benign_procs[int(rng.integers(0, len(benign_procs)))],
                protocol="OS",
                features={"pid": int(rng.integers(1000, 9000))},
                provenance=EventProvenance(collector="osquery", source_event_id=f"p_{evt_counter}"),
            )
        )

    # 2. Multi-stage coordinated intrusion campaigns spread across the SAME 3-hour window as benign traffic
    # so single-node age/recency cannot serve as a trivial tabular shortcut; models must learn relational
    # multi-hop patterns (user -> host -> proc -> lateral host -> shared C2 domain) & tight burst cadence!
    c2_domains = [f"c2-beacon-{k}.mal-infra.test" for k in range(max(n_attack_campaigns // 4, 2))]
    for c_idx in range(n_attack_campaigns):
        campaign_start = t0 + timedelta(seconds=float(rng.uniform(300, 10200)))
        entry_host = f"{network_prefix.lower()}-comp-{c_idx:03d}"
        lateral_host = f"{network_prefix.lower()}-lat-{c_idx:03d}"
        comp_user = f"{network_prefix.lower()}_priv_{c_idx:03d}"
        mal_proc = f"loader_{c_idx % 4}.bin"
        c2_dom = c2_domains[c_idx % len(c2_domains)]

        # Also add 1 routine benign-like connection on entry_host hours earlier so node span overlaps benign hosts
        events.append(
            VigiliaEvent(
                event_id=_next_id(),
                timestamp=t0 + timedelta(seconds=float(rng.uniform(0, 9600))),
                source_type=SourceType.NETWORK,
                event_type="connection",
                source_entity=entry_host,
                destination_entity=benign_servers[c_idx % len(benign_servers)],
                protocol="TCP",
                features={"bytes_sent": 1200.0, "bytes_received": 3400.0},
                provenance=EventProvenance(collector="zeek", source_event_id=f"bg_{evt_counter}"),
            )
        )

        # Resolve canonical IDs matching EntityResolver conventions
        malicious_entities.update(
            {
                f"endpoint:{entry_host}",
                f"endpoint:{lateral_host}",
                f"user:{comp_user}",
                f"domain:{c2_dom}",
                f"process:{mal_proc}",
            }
        )

        # Stage 1 (t+0s): Auth pivot
        events.append(
            VigiliaEvent(
                event_id=_next_id(),
                timestamp=campaign_start,
                source_type=SourceType.IDENTITY,
                event_type="auth_failure_then_success",
                source_entity=comp_user,
                destination_entity=entry_host,
                protocol="SSH",
                features={"outcome": "failure_burst"},
                provenance=EventProvenance(collector="auditd", source_event_id=f"ma_{evt_counter}"),
            )
        )
        # Stage 2 (t+12s): Suspicious loader process on entry_host
        events.append(
            VigiliaEvent(
                event_id=_next_id(),
                timestamp=campaign_start + timedelta(seconds=12),
                source_type=SourceType.ENDPOINT,
                event_type="process_start",
                source_entity=entry_host,
                destination_entity=mal_proc,
                protocol="OS",
                features={"pid": 4444 + c_idx},
                provenance=EventProvenance(collector="osquery", source_event_id=f"mp_{evt_counter}"),
            )
        )
        # Stage 3 (t+25s): DNS resolution to shared C2 domain
        events.append(
            VigiliaEvent(
                event_id=_next_id(),
                timestamp=campaign_start + timedelta(seconds=25),
                source_type=SourceType.DNS,
                event_type="dns_query",
                source_entity=entry_host,
                destination_entity=c2_dom,
                protocol="UDP",
                features={"rcode_name": "NXDOMAIN"},
                provenance=EventProvenance(collector="zeek", source_event_id=f"md_{evt_counter}"),
            )
        )
        # Stage 4 (t+40s): Lateral movement entry_host -> lateral_host
        events.append(
            VigiliaEvent(
                event_id=_next_id(),
                timestamp=campaign_start + timedelta(seconds=40),
                source_type=SourceType.NETWORK,
                event_type="connection",
                source_entity=entry_host,
                destination_entity=lateral_host,
                protocol="TCP",
                features={"bytes_sent": 45000.0, "bytes_received": 1200.0},
                provenance=EventProvenance(collector="zeek", source_event_id=f"ml_{evt_counter}"),
            )
        )
        # Stage 5 (t+55s): Secondary C2 beacon from lateral_host
        events.append(
            VigiliaEvent(
                event_id=_next_id(),
                timestamp=campaign_start + timedelta(seconds=55),
                source_type=SourceType.DNS,
                event_type="dns_query",
                source_entity=lateral_host,
                destination_entity=c2_dom,
                protocol="UDP",
                features={"rcode_name": "NOERROR"},
                provenance=EventProvenance(collector="zeek", source_event_id=f"md2_{evt_counter}"),
            )
        )

        if c_idx == 0:
            first_campaign_seeds = [f"endpoint:{entry_host}"]
            first_campaign_edges = [
                (f"user:{comp_user}", f"endpoint:{entry_host}", EdgeType.AUTHENTICATED_TO.value),
                (f"process:{mal_proc}", f"endpoint:{entry_host}", EdgeType.EXECUTED_ON.value),
                (f"endpoint:{entry_host}", f"domain:{c2_dom}", EdgeType.RESOLVED_TO.value),
                (f"endpoint:{entry_host}", f"endpoint:{lateral_host}", EdgeType.CONNECTED_TO.value),
                (f"endpoint:{lateral_host}", f"domain:{c2_dom}", EdgeType.RESOLVED_TO.value),
            ]

    return events, malicious_entities, first_campaign_edges, first_campaign_seeds


def run_phase15_graph_validation(*, n_bootstrap: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Run Phase 15 Experiments G1-G6 with leakage audit, bootstrap 95% CIs, and attack reconstruction."""
    t0 = datetime(2026, 6, 1, 8, 0, 0, tzinfo=UTC)
    cutoff = t0 + timedelta(seconds=10800)

    # Network A (training + in-network entity-disjoint holdout)
    events_a, mal_a, gt_edges_a, seeds_a = generate_multi_entity_network_telemetry(
        network_prefix="netA", n_benign_hosts=48, n_attack_campaigns=16, base_time=t0, seed=seed
    )
    # Inject 3 synthetic future events past cutoff to verify strict rejection
    future_events = [
        VigiliaEvent(
            event_id=f"evt_future_{k}",
            timestamp=cutoff + timedelta(seconds=60 * (k + 1)),
            source_type=SourceType.NETWORK,
            event_type="connection",
            source_entity="netA-comp-000",
            destination_entity="netA-srv-0",
            protocol="TCP",
            features={"bytes_sent": 9999.0},
            provenance=EventProvenance(collector="zeek", source_event_id=f"fut_{k}"),
        )
        for k in range(3)
    ]

    # Build snapshot from shuffled stream and verify identical hash vs sorted stream
    rng = np.random.default_rng(seed)
    combined_a = events_a + future_events
    shuffled_a = list(combined_a)
    rng.shuffle(shuffled_a)

    graph_a, snap_a, data_a, node_ids_a, dropped_a = build_temporal_snapshot(
        combined_a, snapshot_id="netA_v2", event_time_cutoff=cutoff, include_timestamps=True
    )
    _, snap_a_shuf, _, _, _ = build_temporal_snapshot(
        shuffled_a, snapshot_id="netA_v2", event_time_cutoff=cutoff, include_timestamps=True
    )
    deterministic_order_invariant = snap_a.content_sha256 == snap_a_shuf.content_sha256

    y_a = np.array([1 if nid in mal_a else 0 for nid in node_ids_a], dtype=int)
    # Stratified entity-disjoint 65/35 train/test mask on Network A
    pos_idx = np.where(y_a == 1)[0]
    neg_idx = np.where(y_a == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    n_pos_tr = max(int(len(pos_idx) * 0.65), 1)
    n_neg_tr = max(int(len(neg_idx) * 0.65), 1)
    train_idx = np.concatenate([pos_idx[:n_pos_tr], neg_idx[:n_neg_tr]])
    test_idx = np.concatenate([pos_idx[n_pos_tr:], neg_idx[n_neg_tr:]])

    train_mask = np.zeros(len(node_ids_a), dtype=bool)
    test_mask = np.zeros(len(node_ids_a), dtype=bool)
    train_mask[train_idx] = True
    test_mask[test_idx] = True

    leak_audit = audit_graph_leakage(
        snap_a,
        train_node_ids={node_ids_a[i] for i in train_idx},
        test_node_ids={node_ids_a[i] for i in test_idx},
        future_events_dropped=dropped_a,
    )
    assert leak_audit.passed, leak_audit.violations

    # Network B (completely disjoint unseen enterprise network for G6 cross-network graph transfer)
    events_b, mal_b, _, _ = generate_multi_entity_network_telemetry(
        network_prefix="netB",
        n_benign_hosts=40,
        n_attack_campaigns=12,
        base_time=t0 + timedelta(days=1),
        seed=seed + 99,
    )
    _, snap_b, data_b, node_ids_b, _ = build_temporal_snapshot(
        events_b,
        snapshot_id="netB_v2",
        event_time_cutoff=t0 + timedelta(days=1, seconds=10800),
        include_timestamps=True,
    )
    y_b = np.array([1 if nid in mal_b else 0 for nid in node_ids_b], dtype=int)

    # Same tabular node features X_a for G1 tabular baselines (identical evaluation units!)
    x_tab_a = data_a.x.numpy().astype(np.float64)
    y_test_a = y_a[test_mask]

    experiments: list[dict[str, Any]] = []
    score_bank: dict[str, np.ndarray] = {}

    # --- G1: Tabular Baselines (XGBoost & MLP) on identical node features ---
    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.08,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
    )
    xgb.fit(x_tab_a[train_mask], y_a[train_mask])
    xgb_scores = xgb.predict_proba(x_tab_a[test_mask])[:, 1]
    score_bank["G1_tabular_xgboost"] = xgb_scores

    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200, random_state=seed)
    mlp.fit(x_tab_a[train_mask], y_a[train_mask])
    mlp_scores = mlp.predict_proba(x_tab_a[test_mask])[:, 1]
    score_bank["G1_tabular_mlp"] = mlp_scores

    for exp_id, model_name, sc in (
        ("G1", "G1_tabular_xgboost", xgb_scores),
        ("G1", "G1_tabular_mlp", mlp_scores),
    ):
        boot = stratified_bootstrap_metrics(y_test_a, sc, threshold=0.5, n_resamples=n_bootstrap, seed=seed)
        experiments.append(
            {
                "experiment": exp_id,
                "model": model_name,
                "n_eval_entities": int(len(y_test_a)),
                "bootstrap_95_ci": {k: v.to_dict() for k, v in boot.items()},
            }
        )

    # --- G1-G5: Graph Models & Controlled Ablations on identical evaluation units ---
    gnn_configs: list[tuple[str, str, str, bool, set[EdgeType] | None]] = [
        ("G1_G2_G3", "static_graphsage", "graphsage", False, None),
        ("G2_G3", "static_gat", "gat", False, None),
        ("G3_G4_G5", "tgn_full_temporal", "tgn", True, None),
        ("G4", "tgn_no_timestamps", "tgn", False, None),
        ("G5", "tgn_no_dns_edges", "tgn", True, {EdgeType.RESOLVED_TO}),
        ("G5", "tgn_no_auth_edges", "tgn", True, {EdgeType.AUTHENTICATED_TO}),
        ("G5", "tgn_no_endpoint_edges", "tgn", True, {EdgeType.EXECUTED_ON}),
    ]

    trained_tgn_full: GraphThreatTrainer | None = None
    for exp_id, run_name, arch, inc_ts, excl in gnn_configs:
        _, _, d_cfg, nids_cfg, _ = build_temporal_snapshot(
            combined_a,
            snapshot_id=f"netA_{run_name}",
            event_time_cutoff=cutoff,
            include_timestamps=inc_ts,
            excluded_edge_types=excl,
        )
        assert nids_cfg == node_ids_a
        trainer = GraphThreatTrainer(architecture=arch, hidden_channels=32, seed=seed)
        trainer.fit_node_classifier(d_cfg, y_a, train_mask=train_mask, epochs=60, lr=5e-3)
        assessment = trainer.score_graph(d_cfg, nids_cfg)
        all_sc = np.array([assessment.node_scores[nid] for nid in nids_cfg], dtype=np.float64)
        te_sc = all_sc[test_mask]
        score_bank[run_name] = te_sc
        if run_name == "tgn_full_temporal":
            trained_tgn_full = trainer

        boot = stratified_bootstrap_metrics(y_test_a, te_sc, threshold=0.5, n_resamples=n_bootstrap, seed=seed)
        experiments.append(
            {
                "experiment": exp_id,
                "model": run_name,
                "architecture": arch,
                "include_timestamps": inc_ts,
                "excluded_edge_types": sorted(e.value for e in (excl or set())),
                "n_eval_entities": int(len(y_test_a)),
                "bootstrap_95_ci": {k: v.to_dict() for k, v in boot.items()},
            }
        )

    # --- G6: Cross-Network Graph Transfer (Train on Network A -> Zero-Shot Evaluate on Disjoint Network B) ---
    assert trained_tgn_full is not None
    netb_assess = trained_tgn_full.score_graph(data_b, node_ids_b)
    netb_scores = np.array([netb_assess.node_scores[nid] for nid in node_ids_b], dtype=np.float64)
    g6_boot = stratified_bootstrap_metrics(y_b, netb_scores, threshold=0.5, n_resamples=n_bootstrap, seed=seed)
    g6_xgb_scores = xgb.predict_proba(data_b.x.numpy().astype(np.float64))[:, 1]
    g6_xgb_boot = stratified_bootstrap_metrics(y_b, g6_xgb_scores, threshold=0.5, n_resamples=n_bootstrap, seed=seed)

    # Paired bootstrap significance tests on Network A held-out entities (PR-AUC)
    raw_paired = [
        paired_bootstrap_compare(
            y_test_a,
            score_bank["tgn_full_temporal"],
            score_bank["G1_tabular_xgboost"],
            model_a="tgn_full_temporal",
            model_b="tabular_xgboost",
            metric_name="pr_auc",
            n_resamples=n_bootstrap,
            seed=seed,
        ),
        paired_bootstrap_compare(
            y_test_a,
            score_bank["tgn_full_temporal"],
            score_bank["static_graphsage"],
            model_a="tgn_full_temporal",
            model_b="static_graphsage",
            metric_name="pr_auc",
            n_resamples=n_bootstrap,
            seed=seed,
        ),
        paired_bootstrap_compare(
            y_test_a,
            score_bank["tgn_full_temporal"],
            score_bank["tgn_no_timestamps"],
            model_a="tgn_full_temporal",
            model_b="tgn_no_timestamps",
            metric_name="pr_auc",
            n_resamples=n_bootstrap,
            seed=seed,
        ),
        paired_bootstrap_compare(
            y_test_a,
            score_bank["tgn_full_temporal"],
            score_bank["tgn_no_dns_edges"],
            model_a="tgn_full_temporal",
            model_b="tgn_no_dns_edges",
            metric_name="pr_auc",
            n_resamples=n_bootstrap,
            seed=seed,
        ),
    ]
    corrected_paired = apply_holm_bonferroni(raw_paired, alpha=0.05)

    # Attack reconstruction evaluation on campaign 0
    gt_campaign0_entities = {u for u, _, _ in gt_edges_a} | {v for _, v, _ in gt_edges_a}
    recon_eval = evaluate_attack_reconstruction(
        graph_a,
        seed_entities=seeds_a,
        ground_truth_entities=gt_campaign0_entities,
        ground_truth_ordered_edges=gt_edges_a,
        hops=2,
    )

    return {
        "benchmark_id": "phase15_temporal_graph_validation",
        "is_synthetic": True,
        "environment_type": "synthetic_multi_entity_enterprise_graph",
        "graph_version": "2.0.0",
        "seed": seed,
        "n_bootstrap_resamples": n_bootstrap,
        "limitations": [
            "Public flow CSVs (CICIDS2017/UNSW-NB15) lack multi-entity user/process/DNS provenance; "
            "G1-G6 use a controlled synthetic multi-entity enterprise telemetry generator.",
            "Node features contain zero ground-truth labels and zero pre-baked risk scores.",
        ],
        "snapshot_a": snap_a.to_summary_dict(),
        "snapshot_b": snap_b.to_summary_dict(),
        "deterministic_shuffled_replay_verified": deterministic_order_invariant,
        "leakage_audit": leak_audit.to_dict(),
        "experiments_g1_to_g5": experiments,
        "experiment_g6_cross_network_transfer": {
            "source_network": "netA",
            "target_network": "netB_entity_disjoint",
            "n_target_entities": int(len(y_b)),
            "tgn_full_temporal_zero_shot": {k: v.to_dict() for k, v in g6_boot.items()},
            "tabular_xgboost_zero_shot": {k: v.to_dict() for k, v in g6_xgb_boot.items()},
        },
        "paired_significance_tests": [t.to_dict() for t in corrected_paired],
        "attack_reconstruction_evaluation": recon_eval,
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    report = run_phase15_graph_validation(n_bootstrap=1000, seed=42)
    out = Path("research/reports/phase15_graph_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 15 temporal graph validation report to {out}")
