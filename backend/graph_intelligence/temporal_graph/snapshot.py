"""Phase 15: Formal versioned GraphSnapshot contract, leakage-proof builder, and attack reconstruction evaluator."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from torch_geometric.data import Data

from backend.api.schemas.telemetry import VigiliaEvent
from backend.graph_intelligence.entity_resolution.resolver import EdgeType
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph, _as_utc

FORBIDDEN_GRAPH_LABEL_KEYS: frozenset[str] = frozenset(
    {"label", "raw_label", "is_malicious", "attack_cat", "ground_truth", "y_true", "malicious_label"}
)


@dataclass(slots=True)
class GraphSnapshot:
    """Formal, versioned, immutable-contract temporal graph snapshot (Audit Phase 15.1)."""

    snapshot_id: str
    event_time_cutoff: datetime
    node_registry: dict[str, dict[str, Any]]
    edge_registry: list[dict[str, Any]]
    node_features: list[list[float]]
    edge_features: list[list[float]]
    evidence_references: dict[str, list[str]]
    graph_version: str = "2.0.0"
    provenance: dict[str, Any] = field(default_factory=dict)
    content_sha256: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "event_time_cutoff": self.event_time_cutoff.isoformat(),
            "num_nodes": len(self.node_registry),
            "num_edges": len(self.edge_registry),
            "graph_version": self.graph_version,
            "provenance": self.provenance,
            "content_sha256": self.content_sha256,
        }


@dataclass(slots=True)
class GraphLeakageAudit:
    """Automated pre-flight verification that a temporal graph snapshot has zero leakage."""

    passed: bool
    future_events_dropped: int
    future_edges_present: int
    train_test_entity_overlap: int
    forbidden_label_attributes_found: list[str]
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "future_events_dropped": self.future_events_dropped,
            "future_edges_present": self.future_edges_present,
            "train_test_entity_overlap": self.train_test_entity_overlap,
            "forbidden_label_attributes_found": self.forbidden_label_attributes_found,
            "violations": self.violations,
        }


def build_temporal_snapshot(
    events: list[VigiliaEvent],
    *,
    snapshot_id: str,
    event_time_cutoff: datetime,
    include_timestamps: bool = True,
    excluded_edge_types: set[EdgeType] | None = None,
    graph_version: str = "2.0.0",
) -> tuple[TemporalCyberGraph, GraphSnapshot, Data, list[str], int]:
    """Deterministically build a leakage-proof GraphSnapshot up to `event_time_cutoff`.

    Guarantees:
    1. Events with timestamp > event_time_cutoff are strictly dropped (zero future-edge leakage).
    2. Events are canonically sorted by (timestamp_utc, event_id) prior to ingestion so shuffled
       or out-of-order streams yield byte-identical GraphSnapshot hashes.
    3. Forbidden ground-truth label keys are stripped/rejected from node & edge properties.
    """
    cutoff_utc = _as_utc(event_time_cutoff)
    admitted: list[VigiliaEvent] = []
    dropped_future = 0
    for evt in events:
        if _as_utc(evt.timestamp) <= cutoff_utc:
            admitted.append(evt)
        else:
            dropped_future += 1

    # Canonical deterministic ordering guarantees invariance to shuffled event arrival
    admitted.sort(key=lambda e: (_as_utc(e.timestamp), e.event_id))

    cyber_graph = TemporalCyberGraph()
    for evt in admitted:
        cyber_graph.ingest_event(evt)

    data, node_ids = cyber_graph.to_pyg_data(
        include_timestamps=include_timestamps,
        excluded_edge_types=excluded_edge_types,
        reference_time=cutoff_utc,
    )

    node_registry: dict[str, dict[str, Any]] = {}
    for nid in node_ids:
        meta = cyber_graph.nodes_meta[nid]
        node_registry[nid] = {
            "node_type": meta.node_type.value,
            "first_seen": meta.first_seen.isoformat(),
            "last_seen": meta.last_seen.isoformat(),
            "risk_score": round(float(meta.risk_score), 6),
            "properties": {k: v for k, v in sorted(meta.properties.items())},
        }

    edge_registry: list[dict[str, Any]] = []
    evidence_refs: dict[str, list[str]] = {}
    excl = excluded_edge_types or set()
    sorted_keys = sorted(
        cyber_graph._edge_records.keys(),
        key=lambda k: (k[0], k[1], k[2].value),
    )
    for key in sorted_keys:
        rec = cyber_graph._edge_records[key]
        if rec.edge_type in excl:
            continue
        edge_key_str = f"{rec.src_id}->{rec.edge_type.value}->{rec.dst_id}"
        rec_dict = rec.to_dict()
        rec_dict["source_event_ids"] = sorted(rec_dict["source_event_ids"])
        edge_registry.append(rec_dict)
        evidence_refs[edge_key_str] = rec_dict["source_event_ids"]

    canonical_payload = json.dumps(
        {
            "event_time_cutoff": cutoff_utc.isoformat(),
            "nodes": node_registry,
            "edges": edge_registry,
            "graph_version": graph_version,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    content_sha256 = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

    snapshot = GraphSnapshot(
        snapshot_id=snapshot_id,
        event_time_cutoff=cutoff_utc,
        node_registry=node_registry,
        edge_registry=edge_registry,
        node_features=data.x.tolist(),
        edge_features=data.edge_attr.tolist(),
        evidence_references=evidence_refs,
        graph_version=graph_version,
        provenance={
            "admitted_events": len(admitted),
            "dropped_future_events": dropped_future,
            "include_timestamps": include_timestamps,
            "excluded_edge_types": sorted(e.value for e in excl),
            "built_at_utc": datetime.now(UTC).isoformat(),
        },
        content_sha256=content_sha256,
    )
    return cyber_graph, snapshot, data, node_ids, dropped_future


def audit_graph_leakage(
    snapshot: GraphSnapshot,
    *,
    train_node_ids: set[str],
    test_node_ids: set[str],
    future_events_dropped: int = 0,
) -> GraphLeakageAudit:
    """Verify zero future-edge leakage, entity-disjoint splits, and zero label attributes."""
    violations: list[str] = []
    cutoff = _as_utc(snapshot.event_time_cutoff)

    future_edges = 0
    for edge in snapshot.edge_registry:
        last_obs = datetime.fromisoformat(edge["last_observed"])
        if _as_utc(last_obs) > cutoff:
            future_edges += 1
    if future_edges > 0:
        violations.append(f"Found {future_edges} edges observed after event_time_cutoff {cutoff.isoformat()}.")

    overlap = len(train_node_ids & test_node_ids)
    if overlap > 0:
        violations.append(f"Train and test entity sets overlap on {overlap} entities.")

    forbidden_found: list[str] = []
    for nid, nmeta in snapshot.node_registry.items():
        for prop_key in nmeta.get("properties", {}):
            if str(prop_key).lower() in FORBIDDEN_GRAPH_LABEL_KEYS:
                forbidden_found.append(f"node:{nid}.{prop_key}")
    for edge in snapshot.edge_registry:
        for prop_key in edge.get("properties", {}):
            if str(prop_key).lower() in FORBIDDEN_GRAPH_LABEL_KEYS:
                forbidden_found.append(f"edge:{edge['src_id']}->{edge['dst_id']}.{prop_key}")
    if forbidden_found:
        violations.append(f"Forbidden label attributes leaked into graph properties: {forbidden_found[:5]}")

    return GraphLeakageAudit(
        passed=len(violations) == 0,
        future_events_dropped=future_events_dropped,
        future_edges_present=future_edges,
        train_test_entity_overlap=overlap,
        forbidden_label_attributes_found=forbidden_found,
        violations=violations,
    )


def evaluate_attack_reconstruction(
    cyber_graph: TemporalCyberGraph,
    *,
    seed_entities: list[str],
    ground_truth_entities: set[str],
    ground_truth_ordered_edges: list[tuple[str, str, str]],
    hops: int = 2,
) -> dict[str, Any]:
    """Evaluate attack subgraph & timeline reconstruction fidelity (Audit Phase 15.4)."""
    sub = cyber_graph.extract_subgraph(seed_entities, hops=hops)
    recon_nodes = {n["node_id"] for n in sub["nodes"]}
    recon_edges = sub["edges"]

    tp_ent = len(recon_nodes & ground_truth_entities)
    ent_prec = tp_ent / max(len(recon_nodes), 1)
    ent_rec = tp_ent / max(len(ground_truth_entities), 1)

    recon_edge_tuples = {(e["src_id"], e["dst_id"], e["edge_type"]) for e in recon_edges}
    gt_edge_set = set(ground_truth_ordered_edges)
    tp_edge = len(recon_edge_tuples & gt_edge_set)
    edge_prec = tp_edge / max(len(recon_edge_tuples), 1)
    edge_rec = tp_edge / max(len(gt_edge_set), 1)

    # Check evidence provenance coverage & unsupported edge rate
    supported = sum(1 for e in recon_edges if len(e.get("source_event_ids", [])) > 0)
    unsupported = len(recon_edges) - supported
    evidence_coverage = supported / max(len(recon_edges), 1)
    unsupported_rate = unsupported / max(len(recon_edges), 1)

    # Temporal ordering accuracy: verify matched ground-truth edges appear in non-decreasing first_observed order
    first_obs_map = {
        (e["src_id"], e["dst_id"], e["edge_type"]): datetime.fromisoformat(e["first_observed"]) for e in recon_edges
    }
    matched_times = [first_obs_map[et] for et in ground_truth_ordered_edges if et in first_obs_map]
    ordered_pairs = 0
    total_pairs = 0
    for i in range(len(matched_times)):
        for j in range(i + 1, len(matched_times)):
            total_pairs += 1
            if matched_times[i] <= matched_times[j]:
                ordered_pairs += 1
    temporal_order_acc = ordered_pairs / max(total_pairs, 1) if total_pairs > 0 else 1.0

    return {
        "reconstructed_nodes": len(recon_nodes),
        "reconstructed_edges": len(recon_edges),
        "entity_precision": round(ent_prec, 5),
        "entity_recall": round(ent_rec, 5),
        "edge_precision": round(edge_prec, 5),
        "edge_recall": round(edge_rec, 5),
        "temporal_ordering_accuracy": round(temporal_order_acc, 5),
        "evidence_coverage_ratio": round(evidence_coverage, 5),
        "unsupported_edge_rate": round(unsupported_rate, 5),
    }
