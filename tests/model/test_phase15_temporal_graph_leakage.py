"""Phase 15 Tests: Leakage-Proof Temporal Graph Snapshots, Shuffled Replay Invariance & G1-G6 Validation."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from backend.api.schemas.common import SourceType
from backend.api.schemas.telemetry import EventProvenance, VigiliaEvent
from backend.graph_intelligence.temporal_graph.snapshot import (
    audit_graph_leakage,
    build_temporal_snapshot,
)
from research.experiments.phase15_graph_validation import generate_multi_entity_network_telemetry


def test_temporal_snapshot_rejects_future_edges_and_is_order_invariant() -> None:
    t0 = datetime(2026, 6, 1, 8, 0, 0, tzinfo=UTC)
    cutoff = t0 + timedelta(seconds=10800)
    events, _, _, _ = generate_multi_entity_network_telemetry(
        network_prefix="testNet", n_benign_hosts=12, n_attack_campaigns=4, base_time=t0, seed=7
    )
    future_evt = VigiliaEvent(
        event_id="evt_future_leak_1",
        timestamp=cutoff + timedelta(seconds=120),
        source_type=SourceType.NETWORK,
        event_type="connection",
        source_entity="testnet-comp-000",
        destination_entity="testnet-srv-0",
        protocol="TCP",
        features={"bytes_sent": 5000.0},
        provenance=EventProvenance(collector="zeek", source_event_id="fut_leak_1"),
    )
    all_events = [*events, future_evt]
    shuffled = list(all_events)
    np.random.default_rng(99).shuffle(shuffled)

    _, snap1, _, node_ids1, dropped1 = build_temporal_snapshot(
        all_events, snapshot_id="snap_ordered", event_time_cutoff=cutoff
    )
    _, snap2, _, node_ids2, dropped2 = build_temporal_snapshot(
        shuffled, snapshot_id="snap_shuffled", event_time_cutoff=cutoff
    )

    assert dropped1 == 1 and dropped2 == 1
    assert node_ids1 == node_ids2
    assert snap1.content_sha256 == snap2.content_sha256

    mid = len(node_ids1) // 2
    audit = audit_graph_leakage(
        snap1,
        train_node_ids=set(node_ids1[:mid]),
        test_node_ids=set(node_ids1[mid:]),
        future_events_dropped=dropped1,
    )
    assert audit.passed is True
    assert audit.future_edges_present == 0
    assert audit.train_test_entity_overlap == 0
    assert audit.forbidden_label_attributes_found == []


def test_graph_leakage_auditor_catches_entity_overlap_and_label_properties() -> None:
    t0 = datetime(2026, 6, 1, 8, 0, 0, tzinfo=UTC)
    events = [
        VigiliaEvent(
            event_id="evt_000001",
            timestamp=t0,
            source_type=SourceType.NETWORK,
            event_type="connection",
            source_entity="host-a",
            destination_entity="host-b",
            protocol="TCP",
            features={"bytes_sent": 100.0},
            provenance=EventProvenance(collector="zeek", source_event_id="z1"),
        )
    ]
    _, snap, _, node_ids, _ = build_temporal_snapshot(
        events, snapshot_id="snap_leak_test", event_time_cutoff=t0 + timedelta(seconds=60)
    )
    # Inject forbidden ground-truth attribute into node properties
    snap.node_registry[node_ids[0]]["properties"]["is_malicious"] = 1
    audit = audit_graph_leakage(
        snap,
        train_node_ids={node_ids[0]},
        test_node_ids={node_ids[0], node_ids[1]},
    )
    assert audit.passed is False
    assert audit.train_test_entity_overlap == 1
    assert len(audit.forbidden_label_attributes_found) == 1


def test_phase15_benchmark_artifact_exists_and_passes_scientific_checks() -> None:
    report_path = Path("research/reports/phase15_graph_benchmark.json")
    assert report_path.exists()
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["is_synthetic"] is True
    assert rep["deterministic_shuffled_replay_verified"] is True
    assert rep["leakage_audit"]["passed"] is True
    assert rep["attack_reconstruction_evaluation"]["unsupported_edge_rate"] == 0.0
    assert rep["attack_reconstruction_evaluation"]["temporal_ordering_accuracy"] == 1.0
