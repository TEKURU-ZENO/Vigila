"""AlertCorrelator, IncidentManager (13-field canonical Incident), and Investigation Report Generator."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from backend.api.schemas.detection import DetectionDisposition, DetectionEvent
from backend.api.schemas.telemetry import VigiliaEvent
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph
from backend.investigation.attack_mapping.mitre import MitreAttackMapper
from backend.investigation.evidence.manager import EvidenceManager
from backend.investigation.root_cause.analyzer import RootCauseAnalyzer
from backend.investigation.timeline.reconstructor import AttackTimelineReconstructor
from backend.threat_intelligence.enrichment.enricher import ThreatIntelEngine


class IncidentSeverity(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class IncidentStatus(StrEnum):
    OPEN = "OPEN"
    INVESTIGATING = "INVESTIGATING"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    CONTAINED = "CONTAINED"
    VERIFIED = "VERIFIED"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    CLOSED = "CLOSED"


@dataclass(slots=True)
class CanonicalIncident:
    """Exact 13-field canonical Incident data structure (DATA_DICTIONARY.md Section 6)."""

    incident_id: str
    severity: IncidentSeverity
    confidence: float
    affected_assets: list[str]
    related_users: list[str]
    related_alerts: list[str]
    graph_evidence: dict[str, Any]
    threat_intelligence: dict[str, Any]
    attack_timeline: list[dict[str, Any]]
    investigation_hypotheses: list[dict[str, Any]]
    counterevidence: list[str]
    recommended_actions: list[dict[str, Any]]
    resolution_status: IncidentStatus
    mitre_attack: list[dict[str, Any]]
    evidence_bundle_checksum: str
    created_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "severity": self.severity.value,
            "confidence": round(self.confidence, 4),
            "affected_assets": self.affected_assets,
            "related_users": self.related_users,
            "related_alerts": self.related_alerts,
            "graph_evidence": self.graph_evidence,
            "threat_intelligence": self.threat_intelligence,
            "attack_timeline": self.attack_timeline,
            "investigation_hypotheses": self.investigation_hypotheses,
            "counterevidence": self.counterevidence,
            "recommended_actions": self.recommended_actions,
            "resolution_status": self.resolution_status.value,
            "mitre_attack": self.mitre_attack,
            "evidence_bundle_checksum": self.evidence_bundle_checksum,
            "created_at": self.created_at.isoformat(),
        }

    def render_markdown_report(self) -> str:
        """Generate a human-readable SOC Investigation Report."""
        lines = [
            f"# VIGILIA Investigation Report — `{self.incident_id}`",
            "",
            (
                f"- **Severity:** `{self.severity.value}` | **Confidence:** `{self.confidence:.2f}` "
                f"| **Status:** `{self.resolution_status.value}`"
            ),
            f"- **Affected Assets:** {', '.join(self.affected_assets) or 'None'}",
            f"- **Related Users:** {', '.join(self.related_users) or 'None'}",
            f"- **Correlated Alerts:** {len(self.related_alerts)} ({', '.join(self.related_alerts)})",
            f"- **Evidence Checksum (SHA-256):** `{self.evidence_bundle_checksum}`",
            "",
            "## Investigation Hypotheses",
        ]
        for hyp in self.investigation_hypotheses:
            lines.append(f"- **{hyp['title']}** (conf={hyp['confidence']:.2f}): {hyp['rationale']}")
        lines.append("")
        lines.append("## Counterevidence & Limitations")
        for item in self.counterevidence or ["None identified."]:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("## Recommended Actions (Advisory — Policy Engine Validated)")
        for act in self.recommended_actions:
            lines.append(
                f"- `{act['action']}` on `{act['target']}` (approval_required={act['requires_approval']}): {act['reason']}"
            )
        return "\n".join(lines)


class IncidentManager:
    """Correlates multi-source alerts via temporal & graph proximity into canonical Incidents."""

    def __init__(
        self,
        *,
        cyber_graph: TemporalCyberGraph,
        threat_intel: ThreatIntelEngine,
        evidence_manager: EvidenceManager | None = None,
        correlation_window_seconds: int = 1800,
    ) -> None:
        self.cyber_graph = cyber_graph
        self.threat_intel = threat_intel
        self.evidence_manager = evidence_manager or EvidenceManager()
        self.correlation_window = timedelta(seconds=correlation_window_seconds)
        self.incidents: dict[str, CanonicalIncident] = {}

    def correlate_alerts(
        self,
        detections: list[DetectionEvent],
        *,
        raw_events: list[VigiliaEvent] | None = None,
    ) -> list[CanonicalIncident]:
        """Group related alerts by shared entities/graph connectivity & time window into Incidents."""
        actionable = [
            d
            for d in detections
            if d.disposition
            in {
                DetectionDisposition.SUSPICIOUS_ALERT,
                DetectionDisposition.INVESTIGATION_REQUIRED,
                DetectionDisposition.ANOMALY_OBSERVED,
            }
        ]
        if not actionable:
            return []

        # Ensure all raw events and detections are present in the TemporalCyberGraph
        for evt in raw_events or []:
            self.cyber_graph.ingest_event(evt)
        for det in actionable:
            self.cyber_graph.ingest_detection(det)

        # Build correlation clusters using shared entities OR 2-hop graph neighborhood within window
        ordered = sorted(actionable, key=lambda d: d.timestamp)
        clusters: list[list[DetectionEvent]] = []
        cluster_nodes: list[set[str]] = []

        for det in ordered:
            det_sub = self.cyber_graph.extract_subgraph(det.entities, hops=1)
            det_reach = {n["node_id"] for n in det_sub["nodes"]} | set(det.entities)

            merged = False
            for idx, group in enumerate(clusters):
                time_close = (det.timestamp - group[-1].timestamp) <= self.correlation_window
                if time_close and (det_reach & cluster_nodes[idx]):
                    group.append(det)
                    cluster_nodes[idx].update(det_reach)
                    merged = True
                    break
            if not merged:
                clusters.append([det])
                cluster_nodes.append(det_reach)

        created: list[CanonicalIncident] = []
        raw_by_id = {e.event_id: e for e in (raw_events or [])}

        for group in clusters:
            incident = self._build_incident(group, raw_by_id=raw_by_id)
            self.incidents[incident.incident_id] = incident
            created.append(incident)

        return created

    def _build_incident(
        self,
        group: list[DetectionEvent],
        *,
        raw_by_id: dict[str, VigiliaEvent],
    ) -> CanonicalIncident:
        incident_id = f"inc_{uuid.uuid4().hex[:16]}"
        seed_entities = sorted({ent for d in group for ent in d.entities})
        graph_sub = self.cyber_graph.extract_subgraph(seed_entities, hops=2)

        # Collect all entities visible in subgraph for Threat Intel enrichment
        all_node_ids = [n["node_id"] for n in graph_sub["nodes"]]
        ti_result = self.threat_intel.enrich_entities(seed_entities + all_node_ids)

        affected_assets = sorted(
            {n["node_id"] for n in graph_sub["nodes"] if n["node_type"] in {"Endpoint", "Application", "IPAddress"}}
        )
        related_users = sorted({n["node_id"] for n in graph_sub["nodes"] if n["node_type"] == "User"})

        supporting_raw = [raw_by_id[eid] for d in group for eid in d.supporting_event_ids if eid in raw_by_id]
        mitre_matches = MitreAttackMapper.map_detections(group)
        timeline = AttackTimelineReconstructor.reconstruct(detections=group, raw_events=supporting_raw)
        hypotheses, counterevidence = RootCauseAnalyzer.analyze(
            detections=group,
            threat_intel=ti_result,
            mitre_matches=mitre_matches,
            graph_evidence=graph_sub,
        )

        # Compute severity & calibrated incident confidence
        max_det_conf = max(d.confidence for d in group)
        distinct_labels = {d.predicted_label for d in group}
        ti_boost = 0.15 if ti_result.matched_iocs else 0.0
        multi_boost = 0.10 if len(distinct_labels) >= 2 else 0.0
        inc_confidence = min(0.98, max_det_conf * 0.85 + ti_boost + multi_boost)

        if len(group) >= 3 and (ti_result.matched_iocs or len(distinct_labels) >= 2):
            severity = IncidentSeverity.CRITICAL
        elif len(group) >= 2 or ti_result.matched_iocs:
            severity = IncidentSeverity.HIGH
        elif max_det_conf >= 0.70:
            severity = IncidentSeverity.MEDIUM
        else:
            severity = IncidentSeverity.LOW

        # Advisory recommendations (never auto-executed here; submitted to Layer 8 in Phase 10)
        lead_target = affected_assets[0] if affected_assets else (seed_entities[0] if seed_entities else "unknown")
        recommendations: list[dict[str, Any]] = [
            {
                "action": "INCREASE_MONITORING",
                "target": lead_target,
                "requires_approval": False,
                "reason": "Increase telemetry fidelity on correlated entities to gather confirming evidence.",
            }
        ]
        if severity in {IncidentSeverity.HIGH, IncidentSeverity.CRITICAL}:
            recommendations.append(
                {
                    "action": "RECOMMEND_RATE_LIMIT_OR_ISOLATE",
                    "target": lead_target,
                    "requires_approval": True,
                    "reason": (
                        "Multi-signal correlated high-severity incident; submit to Layer 8 Policy Engine "
                        "and human operator approval before containment."
                    ),
                }
            )
        for ioc in ti_result.matched_iocs:
            recommendations.append(
                {
                    "action": "RECOMMEND_BLOCK_IOC",
                    "target": ioc.value,
                    "requires_approval": True,
                    "reason": f"Matched external IOC ({ioc.feed_source}) corroborated by internal telemetry.",
                }
            )

        evidence_ids = [eid for d in group for eid in d.supporting_event_ids]
        bundle = self.evidence_manager.preserve(
            incident_id=incident_id,
            event_ids=evidence_ids,
            detection_ids=[d.detection_id for d in group],
            graph_snapshot=graph_sub,
        )

        return CanonicalIncident(
            incident_id=incident_id,
            severity=severity,
            confidence=inc_confidence,
            affected_assets=affected_assets,
            related_users=related_users,
            related_alerts=[d.detection_id for d in group],
            graph_evidence=graph_sub,
            threat_intelligence=ti_result.to_dict(),
            attack_timeline=[t.to_dict() for t in timeline],
            investigation_hypotheses=[h.to_dict() for h in hypotheses],
            counterevidence=counterevidence,
            recommended_actions=recommendations,
            resolution_status=IncidentStatus.INVESTIGATING,
            mitre_attack=[m.to_dict() for m in mitre_matches],
            evidence_bundle_checksum=bundle.sha256_checksum,
            created_at=datetime.now(UTC),
        )
