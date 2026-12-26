"""TemporalCyberGraph retaining timestamps, provenance event IDs, and confidence on every edge."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from backend.api.schemas.common import SourceType
from backend.api.schemas.detection import DetectionEvent
from backend.api.schemas.telemetry import VigiliaEvent
from backend.graph_intelligence.entity_resolution.resolver import (
    EdgeType,
    EntityResolver,
    GraphNode,
    NodeType,
)

NODE_TYPE_INDEX: dict[NodeType, int] = {nt: idx for idx, nt in enumerate(NodeType)}
EDGE_TYPE_INDEX: dict[EdgeType, int] = {et: idx for idx, et in enumerate(EdgeType)}


@dataclass(slots=True)
class TemporalEdgeRecord:
    """Provenance-bearing temporal relationship between two cyber entities."""

    src_id: str
    dst_id: str
    edge_type: EdgeType
    first_observed: datetime
    last_observed: datetime
    event_timestamps: list[datetime] = field(default_factory=list)
    source_event_ids: list[str] = field(default_factory=list)
    confidence: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_id": self.src_id,
            "dst_id": self.dst_id,
            "edge_type": self.edge_type.value,
            "first_observed": self.first_observed.isoformat(),
            "last_observed": self.last_observed.isoformat(),
            "event_count": len(self.event_timestamps),
            "source_event_ids": list(self.source_event_ids),
            "confidence": round(self.confidence, 4),
            "properties": self.properties,
        }


def _as_utc(ts: datetime | None) -> datetime:
    if ts is None:
        return datetime.now(UTC)
    return ts.astimezone(UTC) if ts.tzinfo is not None else ts.replace(tzinfo=UTC)


class TemporalCyberGraph:
    """In-memory NetworkX-backed Temporal Cyber Graph with PyTorch Geometric Data export."""

    def __init__(self, *, resolver: EntityResolver | None = None) -> None:
        self.resolver = resolver or EntityResolver()
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.nodes_meta: dict[str, GraphNode] = {}
        self._edge_records: dict[tuple[str, str, EdgeType], TemporalEdgeRecord] = {}

    def upsert_node(
        self,
        node_id: str,
        node_type: NodeType,
        *,
        timestamp: datetime | None = None,
        risk_score: float | None = None,
        properties: dict[str, Any] | None = None,
    ) -> GraphNode:
        ts = _as_utc(timestamp)
        node = self.nodes_meta.get(node_id)
        if node is None:
            node = GraphNode(
                node_id=node_id,
                node_type=node_type,
                first_seen=ts,
                last_seen=ts,
                risk_score=risk_score or 0.0,
                properties=dict(properties or {}),
            )
            self.nodes_meta[node_id] = node
            self.graph.add_node(node_id, node_type=node_type.value, risk_score=node.risk_score)
        else:
            node.first_seen = min(node.first_seen, ts)
            node.last_seen = max(node.last_seen, ts)
            if risk_score is not None:
                node.risk_score = max(node.risk_score, risk_score)
                self.graph.nodes[node_id]["risk_score"] = node.risk_score
            if properties:
                node.properties.update(properties)
        return node

    def add_temporal_edge(
        self,
        *,
        src_id: str,
        src_type: NodeType,
        dst_id: str,
        dst_type: NodeType,
        edge_type: EdgeType,
        timestamp: datetime,
        source_event_id: str,
        confidence: float = 1.0,
        properties: dict[str, Any] | None = None,
    ) -> TemporalEdgeRecord:
        """Create or update a timestamped, evidence-linked edge."""
        timestamp = _as_utc(timestamp)
        self.upsert_node(src_id, src_type, timestamp=timestamp)
        self.upsert_node(dst_id, dst_type, timestamp=timestamp)

        key = (src_id, dst_id, edge_type)
        rec = self._edge_records.get(key)
        if rec is None:
            rec = TemporalEdgeRecord(
                src_id=src_id,
                dst_id=dst_id,
                edge_type=edge_type,
                first_observed=timestamp,
                last_observed=timestamp,
                event_timestamps=[timestamp],
                source_event_ids=[source_event_id],
                confidence=confidence,
                properties=dict(properties or {}),
            )
            self._edge_records[key] = rec
            self.graph.add_edge(src_id, dst_id, key=edge_type.value, record=rec)
        else:
            rec.first_observed = min(rec.first_observed, timestamp)
            rec.last_observed = max(rec.last_observed, timestamp)
            rec.event_timestamps.append(timestamp)
            if source_event_id not in rec.source_event_ids:
                rec.source_event_ids.append(source_event_id)
            rec.confidence = max(rec.confidence, confidence)
            if properties:
                rec.properties.update(properties)
        return rec

    def ingest_event(self, event: VigiliaEvent) -> TemporalEdgeRecord | None:
        """Map a canonical VigiliaEvent into typed nodes and a provenance-bearing temporal edge."""
        ts = event.timestamp
        if event.source_type == SourceType.IDENTITY:
            src_id, src_type = self.resolver.resolve(event.source_entity, hint=NodeType.USER)
            dst_raw = event.destination_entity or "unknown_service"
            dst_id, dst_type = self.resolver.resolve(dst_raw, hint=NodeType.ENDPOINT)
            return self.add_temporal_edge(
                src_id=src_id,
                src_type=src_type,
                dst_id=dst_id,
                dst_type=dst_type,
                edge_type=EdgeType.AUTHENTICATED_TO,
                timestamp=ts,
                source_event_id=event.event_id,
                properties={"auth_outcome": event.features.get("outcome", event.event_type)},
            )

        if event.source_type == SourceType.DNS:
            src_id, src_type = self.resolver.resolve(event.source_entity)
            dst_raw = event.destination_entity or str(event.features.get("query") or "unknown.domain")
            dst_id, dst_type = self.resolver.resolve(dst_raw, hint=NodeType.DOMAIN)
            return self.add_temporal_edge(
                src_id=src_id,
                src_type=src_type,
                dst_id=dst_id,
                dst_type=dst_type,
                edge_type=EdgeType.RESOLVED_TO,
                timestamp=ts,
                source_event_id=event.event_id,
                properties={"rcode": event.features.get("rcode_name", "UNKNOWN")},
            )

        if event.source_type == SourceType.ENDPOINT:
            host_id, host_type = self.resolver.resolve(event.source_entity, hint=NodeType.ENDPOINT)
            proc_raw = event.destination_entity or str(event.features.get("process_name") or "unknown_proc")
            proc_id, proc_type = self.resolver.resolve(proc_raw, hint=NodeType.PROCESS)
            return self.add_temporal_edge(
                src_id=proc_id,
                src_type=proc_type,
                dst_id=host_id,
                dst_type=host_type,
                edge_type=EdgeType.EXECUTED_ON,
                timestamp=ts,
                source_event_id=event.event_id,
                properties={"pid": event.features.get("pid")},
            )

        # Default network/cloud connection
        src_id, src_type = self.resolver.resolve(event.source_entity)
        if not event.destination_entity:
            self.upsert_node(src_id, src_type, timestamp=ts)
            return None
        dst_id, dst_type = self.resolver.resolve(event.destination_entity)
        return self.add_temporal_edge(
            src_id=src_id,
            src_type=src_type,
            dst_id=dst_id,
            dst_type=dst_type,
            edge_type=EdgeType.CONNECTED_TO,
            timestamp=ts,
            source_event_id=event.event_id,
            properties={
                "protocol": event.protocol,
                "bytes_total": float(event.features.get("bytes_sent", 0) or 0)
                + float(event.features.get("bytes_received", 0) or 0),
            },
        )

    def ingest_detection(self, detection: DetectionEvent) -> str:
        """Attach a Layer 4 DetectionEvent node and link it to involved entities."""
        alert_id = f"alert:{detection.detection_id}"
        self.upsert_node(
            alert_id,
            NodeType.ALERT,
            timestamp=detection.timestamp,
            risk_score=max(detection.confidence, detection.anomaly_score),
            properties={
                "predicted_label": detection.predicted_label.value,
                "disposition": detection.disposition.value,
                "model_version": detection.model_version,
            },
        )
        for raw_ent in detection.entities:
            ent_id, ent_type = self.resolver.resolve(raw_ent)
            self.upsert_node(
                ent_id,
                ent_type,
                timestamp=detection.timestamp,
                risk_score=max(detection.anomaly_score, detection.confidence * 0.8),
            )
            self.add_temporal_edge(
                src_id=ent_id,
                src_type=ent_type,
                dst_id=alert_id,
                dst_type=NodeType.ALERT,
                edge_type=EdgeType.OBSERVED_IN,
                timestamp=detection.timestamp,
                source_event_id=detection.supporting_event_ids[0],
                confidence=detection.confidence,
            )
        return alert_id

    def link_threat_intel(
        self,
        *,
        indicator_value: str,
        stix_id: str,
        confidence: float,
        feed_source: str,
        timestamp: datetime | None = None,
    ) -> TemporalEdgeRecord:
        """Link an IP/domain entity to a ThreatIntel indicator node."""
        ts = timestamp or datetime.now(UTC)
        ent_id, ent_type = self.resolver.resolve(indicator_value)
        ti_id = f"ti:{stix_id}"
        self.upsert_node(
            ti_id,
            NodeType.THREAT_INTEL,
            timestamp=ts,
            risk_score=confidence,
            properties={"feed_source": feed_source, "indicator": indicator_value},
        )
        return self.add_temporal_edge(
            src_id=ent_id,
            src_type=ent_type,
            dst_id=ti_id,
            dst_type=NodeType.THREAT_INTEL,
            edge_type=EdgeType.ASSOCIATED_WITH,
            timestamp=ts,
            source_event_id=stix_id,
            confidence=confidence,
            properties={"feed_source": feed_source},
        )

    def extract_subgraph(
        self,
        seed_entities: list[str],
        *,
        hops: int = 2,
    ) -> dict[str, Any]:
        """Extract an undirected k-hop evidence subgraph around seed entities."""
        undirected = self.graph.to_undirected()
        resolved_seeds: set[str] = set()
        for raw in seed_entities:
            if raw in self.nodes_meta:
                resolved_seeds.add(raw)
            else:
                cid, _ = self.resolver.resolve(raw)
                if cid in self.nodes_meta:
                    resolved_seeds.add(cid)

        visited: set[str] = set(resolved_seeds)
        frontier: set[str] = set(resolved_seeds)
        for _ in range(hops):
            next_frontier: set[str] = set()
            for node_id in frontier:
                if node_id in undirected:
                    next_frontier.update(undirected.neighbors(node_id))
            next_frontier -= visited
            visited.update(next_frontier)
            frontier = next_frontier

        # Classify every returned node by evidence role (Audit Section 3: separate attack vs contextual entities)
        direct_neighbors: set[str] = set()
        for seed_id in resolved_seeds:
            if seed_id in undirected:
                direct_neighbors.update(undirected.neighbors(seed_id))
        sub_edges = [rec.to_dict() for rec in self._edge_records.values() if rec.src_id in visited and rec.dst_id in visited]
        nodes_with_evidence = {e["src_id"] for e in sub_edges if e["source_event_ids"]} | {
            e["dst_id"] for e in sub_edges if e["source_event_ids"]
        }

        def _classify_role(nid: str) -> str:
            meta = self.nodes_meta[nid]
            if nid in resolved_seeds and nid in nodes_with_evidence:
                return "CONFIRMED_EVIDENCE"
            if meta.risk_score >= 0.50 or meta.node_type in {NodeType.ALERT, NodeType.THREAT_INTEL}:
                return "ATTACK_ASSOCIATED"
            if nid in direct_neighbors and nid in nodes_with_evidence:
                return "ATTACK_ASSOCIATED"
            if nid in visited and nid in nodes_with_evidence:
                return "CONTEXTUAL_NEIGHBOR"
            return "UNRESOLVED"

        sub_nodes = [
            {
                "node_id": nid,
                "node_type": self.nodes_meta[nid].node_type.value,
                "investigation_role": _classify_role(nid),
                "risk_score": round(self.nodes_meta[nid].risk_score, 4),
                "first_seen": self.nodes_meta[nid].first_seen.isoformat(),
                "last_seen": self.nodes_meta[nid].last_seen.isoformat(),
                "properties": self.nodes_meta[nid].properties,
            }
            for nid in sorted(visited)
            if nid in self.nodes_meta
        ]
        return {"nodes": sub_nodes, "edges": sub_edges, "seed_nodes": sorted(resolved_seeds)}

    def to_pyg_data(
        self,
        *,
        include_timestamps: bool = True,
        excluded_edge_types: set[EdgeType] | None = None,
        reference_time: datetime | None = None,
    ) -> tuple[Data, list[str]]:
        """Export TemporalCyberGraph to a PyTorch Geometric Data object for GNN/TGN inference."""
        node_ids = sorted(self.nodes_meta.keys())
        if not node_ids:
            empty = Data(
                x=torch.zeros((0, len(NodeType) + 5), dtype=torch.float32),
                edge_index=torch.zeros((2, 0), dtype=torch.long),
                edge_type=torch.zeros((0,), dtype=torch.long),
                edge_attr=torch.zeros((0, 4), dtype=torch.float32),
            )
            return empty, []

        node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        ref_ts = reference_time or max(n.last_seen for n in self.nodes_meta.values())
        excl = excluded_edge_types or set()

        # Node features: one-hot NodeType (10) + [in_deg, out_deg, risk_score, log_age_sec, log_span_sec]
        n_types = len(NodeType)
        x_mat = np.zeros((len(node_ids), n_types + 5), dtype=np.float32)
        for i, nid in enumerate(node_ids):
            meta = self.nodes_meta[nid]
            x_mat[i, NODE_TYPE_INDEX[meta.node_type]] = 1.0
            x_mat[i, n_types + 0] = np.log1p(float(self.graph.in_degree(nid)))
            x_mat[i, n_types + 1] = np.log1p(float(self.graph.out_degree(nid)))
            x_mat[i, n_types + 2] = float(meta.risk_score)
            if include_timestamps:
                age = max((ref_ts - meta.last_seen).total_seconds(), 0.0)
                span = max((meta.last_seen - meta.first_seen).total_seconds(), 0.0)
                x_mat[i, n_types + 3] = np.log1p(age)
                x_mat[i, n_types + 4] = np.log1p(span)

        src_list: list[int] = []
        dst_list: list[int] = []
        etype_list: list[int] = []
        eattr_list: list[list[float]] = []

        for rec in self._edge_records.values():
            if rec.edge_type in excl:
                continue
            s_idx = node_to_idx[rec.src_id]
            d_idx = node_to_idx[rec.dst_id]
            dt_sec = max((ref_ts - rec.last_observed).total_seconds(), 0.0) if include_timestamps else 0.0
            span_sec = max((rec.last_observed - rec.first_observed).total_seconds(), 0.0) if include_timestamps else 0.0
            freq = float(np.log1p(len(rec.event_timestamps)))
            # Add forward + reverse edges for bidirectional message passing
            for u, v in ((s_idx, d_idx), (d_idx, s_idx)):
                src_list.append(u)
                dst_list.append(v)
                etype_list.append(EDGE_TYPE_INDEX[rec.edge_type])
                eattr_list.append([float(rec.confidence), freq, float(np.log1p(dt_sec)), float(np.log1p(span_sec))])

        if src_list:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
            edge_type = torch.tensor(etype_list, dtype=torch.long)
            edge_attr = torch.tensor(eattr_list, dtype=torch.float32)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_type = torch.zeros((0,), dtype=torch.long)
            edge_attr = torch.zeros((0, 4), dtype=torch.float32)

        data = Data(
            x=torch.from_numpy(x_mat),
            edge_index=edge_index,
            edge_type=edge_type,
            edge_attr=edge_attr,
        )
        return data, node_ids
