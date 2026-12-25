"""Phase 6 tests: EntityResolver, TemporalCyberGraph, Neo4j Cypher, PyG GraphSAGE/GAT/Hetero/TGN, Ablations."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch

from backend.api.schemas.common import SourceType
from backend.api.schemas.telemetry import EventProvenance, VigiliaEvent
from backend.graph_intelligence.entity_resolution.resolver import EdgeType, EntityResolver, NodeType
from backend.graph_intelligence.gnn.models import (
    GATNet,
    GraphThreatTrainer,
    TemporalGraphNetwork,
)
from backend.graph_intelligence.graph_analysis.ablation import run_graph_ablation_suite
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph
from backend.storage.neo4j.client import Neo4jGraphStore


def _build_demo_cyber_graph() -> tuple[TemporalCyberGraph, np.ndarray, np.ndarray, np.ndarray]:
    resolver = EntityResolver()
    resolver.register_alias("10.0.1.50", "endpoint:wkstn-compromised", NodeType.ENDPOINT)
    graph = TemporalCyberGraph(resolver=resolver)
    t0 = datetime(2026, 12, 26, 3, 0, 0, tzinfo=UTC)

    # Normal internal communications across 10 benign endpoints
    for i in range(10):
        evt = VigiliaEvent(
            event_id=f"evt_benign_{i:03d}",
            timestamp=t0 + timedelta(seconds=i * 10),
            source_type=SourceType.NETWORK,
            event_type="connection",
            source_entity=f"wkstn-{i:02d}",
            destination_entity=f"app-srv-{i % 2}",
            protocol="TCP",
            features={"bytes_sent": 1000, "bytes_received": 2500},
            provenance=EventProvenance(collector="zeek", source_event_id=f"zb_{i}"),
        )
        graph.ingest_event(evt)

    # Multi-stage intrusion cluster: compromised endpoint + brute-force user + C2 domain + suspicious process
    intrusion_events = [
        VigiliaEvent(
            event_id="evt_atk_001",
            timestamp=t0 + timedelta(seconds=200),
            source_type=SourceType.IDENTITY,
            event_type="auth_failure",
            source_entity="user_compromised",
            destination_entity="10.0.1.50",
            protocol="SSH",
            features={"outcome": "failed"},
            provenance=EventProvenance(collector="identity", source_event_id="auth_1"),
        ),
        VigiliaEvent(
            event_id="evt_atk_002",
            timestamp=t0 + timedelta(seconds=210),
            source_type=SourceType.ENDPOINT,
            event_type="process_exec",
            source_entity="10.0.1.50",
            destination_entity="suspicious_beacon.sh",
            features={"pid": 9912},
            provenance=EventProvenance(collector="osquery", source_event_id="osq_1"),
        ),
        VigiliaEvent(
            event_id="evt_atk_003",
            timestamp=t0 + timedelta(seconds=220),
            source_type=SourceType.DNS,
            event_type="dns_query",
            source_entity="10.0.1.50",
            destination_entity="c2-beacon.evil.example",
            protocol="UDP",
            features={"query": "c2-beacon.evil.example", "rcode_name": "NOERROR"},
            provenance=EventProvenance(collector="zeek", source_event_id="zdns_1"),
        ),
        VigiliaEvent(
            event_id="evt_atk_004",
            timestamp=t0 + timedelta(seconds=230),
            source_type=SourceType.NETWORK,
            event_type="connection",
            source_entity="10.0.1.50",
            destination_entity="198.51.100.99",
            protocol="TCP",
            features={"bytes_sent": 450000, "bytes_received": 200},
            provenance=EventProvenance(collector="zeek", source_event_id="zconn_1"),
        ),
    ]
    for evt in intrusion_events:
        graph.ingest_event(evt)

    graph.link_threat_intel(
        indicator_value="c2-beacon.evil.example",
        stix_id="indicator--c2-001",
        confidence=0.92,
        feed_source="stix_2_1",
        timestamp=t0 + timedelta(seconds=225),
    )

    _, node_ids = graph.to_pyg_data()
    malicious_keywords = ("compromised", "evil.example", "198.51.100.99", "beacon", "indicator--")
    y_nodes = np.array(
        [1 if any(kw in nid for kw in malicious_keywords) else 0 for nid in node_ids],
        dtype=int,
    )
    train_mask = np.ones(len(node_ids), dtype=bool)
    test_mask = np.ones(len(node_ids), dtype=bool)
    return graph, y_nodes, train_mask, test_mask


@pytest.mark.model
def test_temporal_graph_neo4j_cypher_gnn_suite_and_ablations() -> None:
    graph, y_nodes, train_mask, test_mask = _build_demo_cyber_graph()

    # Verify alias resolution and 2-hop subgraph evidence extraction
    sub = graph.extract_subgraph(["10.0.1.50"], hops=2)
    node_set = {n["node_id"] for n in sub["nodes"]}
    assert "endpoint:wkstn-compromised" in node_set
    assert "domain:c2-beacon.evil.example" in node_set
    assert "user:user_compromised" in node_set
    assert len(sub["edges"]) >= 4

    # Verify Neo4j Cypher MERGE generation retains temporal provenance fields
    sample_edge = next(iter(graph._edge_records.values()))
    cypher, params = Neo4jGraphStore.build_upsert_edge_cypher(sample_edge)
    assert "MERGE (s)-[r:" in cypher
    assert "source_event_ids" in params and len(params["source_event_ids"]) >= 1

    # Verify PyG Data export and GAT edge attention weights (Graph XAI)
    data, node_ids = graph.to_pyg_data(include_timestamps=True)
    assert data.x.size(0) == len(node_ids)
    assert data.edge_index.size(1) > 0

    gat = GATNet(in_channels=int(data.x.size(1)), hidden_channels=16)
    logits, (att_edge_idx, att_weights) = gat(data, return_attention=True)
    assert logits.shape == (len(node_ids),)
    assert att_edge_idx.size(0) == 2 and att_weights.size(0) > 0

    # Verify TemporalGraphNetwork node risk + link prediction heads
    tgn_trainer = GraphThreatTrainer(architecture="tgn", seed=42).fit_node_classifier(
        data, y_nodes, train_mask=train_mask, epochs=30
    )
    assessment = tgn_trainer.score_graph(data, node_ids, top_k=5)
    assert len(assessment.top_suspicious_entities) == 5
    assert 0.0 <= assessment.coordinated_activity_score <= 1.0

    assert isinstance(tgn_trainer.model, TemporalGraphNetwork)
    query_edges = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    with torch.no_grad():
        link_probs = tgn_trainer.model.predict_link_risk(data, query_edges)
    assert link_probs.shape == (2,)
    assert float(link_probs.min().item()) >= 0.0 and float(link_probs.max().item()) <= 1.0

    # Verify full 6-variant Graph Ablation Suite (Static vs Hetero vs Full TGN vs No-TS vs No-DNS)
    ablation_results = run_graph_ablation_suite(
        graph, y_nodes, train_mask=train_mask, test_mask=test_mask, epochs=20, seed=42
    )
    assert len(ablation_results) == 6
    labels = {r["model_name"] for r in ablation_results}
    assert "tgn_full_temporal" in labels
    assert "tgn_ablation_no_timestamps" in labels
    assert "tgn_ablation_no_dns_edges" in labels
    assert EdgeType.RESOLVED_TO.value in [e for r in ablation_results for e in r["excluded_edge_types"]]
