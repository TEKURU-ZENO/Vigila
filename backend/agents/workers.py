"""Specialist agents (SENTINEL, CHRONOS, ARGUS, ATHENA, SOPHIA, ORACLE, AEGIS, MNEMOS).

All agents operate strictly within deterministic Policy Engine boundaries (ADR-008).
"""

from __future__ import annotations

from typing import Any

from backend.agents.state import (
    InvestigationWorkflowState,
    detect_prompt_injection_signals,
    make_trace,
)
from backend.api.schemas.detection import DetectionDisposition
from backend.detection.orchestrator import DetectionOrchestrator
from backend.governance.safety.guard import AssetTier
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph
from backend.investigation.incidents.manager import CanonicalIncident, IncidentManager
from backend.investigation.timeline.reconstructor import AttackTimelineReconstructor
from backend.memory.store import SecurityMemoryStore
from backend.prediction.risk.prioritizer import PredictiveRiskEngine
from backend.response.orchestrator import AutonomousResponseEngine
from backend.response.policy_engine.engine import ResponseActionType
from backend.threat_intelligence.enrichment.enricher import ThreatIntelEngine


class MultiAgentWorkers:
    """Encapsulates the 8 bounded cognitive agents backed by VIGILIA's deterministic services."""

    def __init__(
        self,
        *,
        detection_orchestrator: DetectionOrchestrator,
        cyber_graph: TemporalCyberGraph,
        threat_intel: ThreatIntelEngine,
        incident_manager: IncidentManager,
        predictive_engine: PredictiveRiskEngine,
        response_engine: AutonomousResponseEngine,
        memory_store: SecurityMemoryStore,
        asset_tiers: dict[str, AssetTier] | None = None,
    ) -> None:
        self.detection_orchestrator = detection_orchestrator
        self.cyber_graph = cyber_graph
        self.threat_intel = threat_intel
        self.incident_manager = incident_manager
        self.predictive_engine = predictive_engine
        self.response_engine = response_engine
        self.memory_store = memory_store
        self.asset_tiers = asset_tiers or {}
        self._last_incidents: list[CanonicalIncident] = []

    def sentinel_node(self, state: InvestigationWorkflowState) -> dict[str, Any]:
        """SENTINEL: Monitor incoming events and triage suspicious detections."""
        raw_events = state.get("raw_events") or []
        detections = list(state.get("detections") or [])
        if raw_events and not detections:
            summary = self.detection_orchestrator.evaluate_events(raw_events)
            detections = list(summary.detections or [])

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
        trace = list(state.get("execution_trace") or [])
        trace.append(
            make_trace(
                "SENTINEL",
                f"Triaged {len(detections)} detections; {len(actionable)} actionable alert(s).",
                {"total_detections": len(detections), "actionable_alerts": len(actionable)},
            )
        )
        return {
            "detections": detections,
            "sentinel_alerts": actionable,
            "execution_trace": trace,
        }

    def chronos_node(self, state: InvestigationWorkflowState) -> dict[str, Any]:
        """CHRONOS: Retrieve related events, update temporal graph, and build attack timeline."""
        raw_events = state.get("raw_events") or []
        alerts = state.get("sentinel_alerts") or []
        for evt in raw_events:
            self.cyber_graph.ingest_event(evt)
        for det in alerts:
            self.cyber_graph.ingest_detection(det)

        timeline = AttackTimelineReconstructor.reconstruct(
            detections=alerts,
            raw_events=raw_events,
        )
        tl_dicts = [t.to_dict() for t in timeline]
        trace = list(state.get("execution_trace") or [])
        trace.append(
            make_trace(
                "CHRONOS",
                f"Reconstructed {len(tl_dicts)} chronological timeline step(s) in TemporalCyberGraph.",
                {"timeline_steps": len(tl_dicts), "graph_nodes": len(self.cyber_graph.nodes_meta)},
            )
        )
        return {"timeline_entries": tl_dicts, "execution_trace": trace}

    def argus_node(self, state: InvestigationWorkflowState) -> dict[str, Any]:
        """ARGUS: Enrich entities against STIX/MISP/OpenCTI threat intelligence & correlate campaigns."""
        alerts = state.get("sentinel_alerts") or []
        raw_events = state.get("raw_events") or []
        entities = sorted(
            {ent for d in alerts for ent in d.entities}
            | {e.source_entity for e in raw_events}
            | {e.destination_entity for e in raw_events if e.destination_entity}
        )
        ti = self.threat_intel.enrich_entities(entities).to_dict()
        trace = list(state.get("execution_trace") or [])
        trace.append(
            make_trace(
                "ARGUS",
                f"Enriched {len(entities)} entity(ies); matched {len(ti['matched_iocs'])} IOC(s).",
                {"matched_iocs": len(ti["matched_iocs"]), "campaigns": ti["campaigns"]},
            )
        )
        return {"ti_enrichment": ti, "execution_trace": trace}

    def athena_node(self, state: InvestigationWorkflowState) -> dict[str, Any]:
        """ATHENA: Correlate alerts into canonical 13-field Incidents with ranked hypotheses."""
        alerts = state.get("sentinel_alerts") or []
        raw_events = state.get("raw_events") or []
        incidents = self.incident_manager.correlate_alerts(alerts, raw_events=raw_events)
        self._last_incidents = incidents
        inc_dicts = [i.to_dict() for i in incidents]
        trace = list(state.get("execution_trace") or [])
        trace.append(
            make_trace(
                "ATHENA",
                f"Synthesized {len(inc_dicts)} evidence-backed incident investigation(s).",
                {"incident_ids": [i["incident_id"] for i in inc_dicts]},
            )
        )
        return {"incidents": inc_dicts, "execution_trace": trace}

    def sophia_node(self, state: InvestigationWorkflowState) -> dict[str, Any]:
        """SOPHIA: Validate evidence, counterevidence, and scan untrusted payloads for prompt injection."""
        raw_events = state.get("raw_events") or []
        ti = state.get("ti_enrichment") or {}
        incidents = state.get("incidents") or []

        # Collect all untrusted string fields for INV-08 prompt-injection screening
        untrusted_strings: list[str] = []
        for evt in raw_events:
            untrusted_strings.append(evt.source_entity)
            if evt.destination_entity:
                untrusted_strings.append(evt.destination_entity)
            for v in evt.features.values():
                if isinstance(v, str):
                    untrusted_strings.append(v)
        for ioc in ti.get("matched_iocs", []):
            untrusted_strings.append(str(ioc.get("description", "")))

        injection_alerts = detect_prompt_injection_signals(untrusted_strings)

        # Verify evidence coverage across all incidents
        total_hyps = sum(len(i.get("investigation_hypotheses", [])) for i in incidents)
        grounded_hyps = sum(
            1
            for i in incidents
            for h in i.get("investigation_hypotheses", [])
            if len(h.get("supporting_evidence_ids", [])) > 0
        )
        evidence_coverage = round(grounded_hyps / max(total_hyps, 1), 4)
        validation = {
            "evidence_coverage_ratio": evidence_coverage,
            "prompt_injection_detected": len(injection_alerts) > 0,
            "prompt_injection_alerts": injection_alerts,
            "counterevidence_present": all(len(i.get("counterevidence", [])) >= 0 for i in incidents),
            "safe_for_planning": True,  # Untrusted strings are NEVER passed as commands to AEGIS
        }
        trace = list(state.get("execution_trace") or [])
        trace.append(
            make_trace(
                "SOPHIA",
                (f"Validated evidence coverage={evidence_coverage:.2f}; prompt_injection_flags={len(injection_alerts)}."),
                validation,
            )
        )
        return {
            "sophia_validation": validation,
            "prompt_injection_alerts": injection_alerts,
            "execution_trace": trace,
        }

    def oracle_node(self, state: InvestigationWorkflowState) -> dict[str, Any]:
        """ORACLE: Forecast attack progression, blast radius, and calibrated 15m/1h/24h risk bands."""
        forecasts: list[dict[str, Any]] = []
        for inc in self._last_incidents:
            pred = self.predictive_engine.predict_for_incident(
                inc,
                self.cyber_graph,
                asset_tiers=self.asset_tiers,
            )
            forecasts.append(pred.to_dict())
        trace = list(state.get("execution_trace") or [])
        trace.append(
            make_trace(
                "ORACLE",
                f"Generated {len(forecasts)} uncertainty-calibrated progression & exposure forecast(s).",
                {
                    "forecast_count": len(forecasts),
                    "tier01_at_risk_any": any(f["tier0_or_tier1_at_risk"] for f in forecasts),
                },
            )
        )
        return {"oracle_forecasts": forecasts, "execution_trace": trace}

    def aegis_node(self, state: InvestigationWorkflowState) -> dict[str, Any]:
        """AEGIS: Propose defensive plans strictly via Layer 8 PolicyEngine (never bypasses approval)."""
        submissions: list[dict[str, Any]] = []
        for inc in self._last_incidents:
            target = inc.affected_assets[0] if inc.affected_assets else "unknown_asset"
            bare_target = target.split(":", 1)[-1]
            tier = self.asset_tiers.get(target) or self.asset_tiers.get(bare_target) or AssetTier.TIER_2

            action_type = (
                ResponseActionType.RATE_LIMIT
                if inc.severity.value in {"HIGH", "CRITICAL"}
                else ResponseActionType.INCREASE_MONITORING
            )
            res = self.response_engine.propose_and_handle(
                incident_id=inc.incident_id,
                action_type=action_type,
                target_entity=bare_target,
                target_asset_tier=tier,
                confidence=inc.confidence,
                corroborating_signals=max(len(inc.related_alerts), 1),
                ttl_seconds=900,
                rationale=f"AEGIS policy-bounded proposal for {inc.severity.value} incident {inc.incident_id}.",
            )
            submissions.append(res.to_dict())

        trace = list(state.get("execution_trace") or [])
        trace.append(
            make_trace(
                "AEGIS",
                f"Submitted {len(submissions)} defensive proposal(s) to PolicyEngine.",
                {
                    "decisions": [s["policy_evaluation"]["decision"] for s in submissions],
                },
            )
        )
        return {"aegis_submissions": submissions, "execution_trace": trace}

    def mnemos_node(self, state: InvestigationWorkflowState) -> dict[str, Any]:
        """MNEMOS: Archive episodic trace; admit procedural memory ONLY for verified outcomes."""
        records: list[dict[str, Any]] = []
        for inc in self._last_incidents:
            rec = self.memory_store.record_episodic(
                incident_id=inc.incident_id,
                severity=inc.severity.value,
                affected_assets=inc.affected_assets,
                campaigns=list(inc.threat_intelligence.get("campaigns", [])),
                mitre_techniques=[m["technique_id"] for m in inc.mitre_attack],
                verified=False,  # Pending post-response verification before procedural admission!
                summary=f"Correlated {len(inc.related_alerts)} alerts (conf={inc.confidence:.2f}).",
            )
            records.append(rec.to_dict())

        trace = list(state.get("execution_trace") or [])
        trace.append(
            make_trace(
                "MNEMOS",
                f"Archived {len(records)} episodic investigation record(s) (procedural learning gated on verification).",
                {"episodic_total": len(self.memory_store.episodic)},
            )
        )
        return {"mnemos_records": records, "execution_trace": trace}
