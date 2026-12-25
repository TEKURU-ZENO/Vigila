"""RootCauseAnalyzer producing evidence-backed hypotheses alongside explicit counterevidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.api.schemas.common import AttackCategory
from backend.api.schemas.detection import DetectionEvent
from backend.investigation.attack_mapping.mitre import MitreTechniqueMatch
from backend.threat_intelligence.enrichment.enricher import ThreatEnrichmentResult


@dataclass(slots=True)
class InvestigationHypothesis:
    """Ranked root-cause or attack-progression hypothesis with explicit evidence links."""

    hypothesis_id: str
    title: str
    probable_initial_entity: str | None
    confidence: float
    supporting_evidence_ids: list[str]
    mitre_techniques: list[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "title": self.title,
            "probable_initial_entity": self.probable_initial_entity,
            "confidence": round(self.confidence, 4),
            "supporting_evidence_ids": self.supporting_evidence_ids,
            "mitre_techniques": self.mitre_techniques,
            "rationale": self.rationale,
        }


class RootCauseAnalyzer:
    """Synthesizes ranked hypotheses and explicit counterevidence so uncertainty stays transparent."""

    @staticmethod
    def analyze(
        *,
        detections: list[DetectionEvent],
        threat_intel: ThreatEnrichmentResult,
        mitre_matches: list[MitreTechniqueMatch],
        graph_evidence: dict[str, Any],
    ) -> tuple[list[InvestigationHypothesis], list[str]]:
        if not detections:
            return [], ["No detection events available; insufficient evidence to form a hypothesis."]

        ordered = sorted(detections, key=lambda d: d.timestamp)
        initial_entity = ordered[0].entities[0] if ordered[0].entities else None
        labels = {d.predicted_label for d in ordered}
        all_ev_ids = sorted({eid for d in ordered for eid in [d.detection_id, *d.supporting_event_ids]})
        mitre_ids = [m.technique_id for m in mitre_matches]

        hypotheses: list[InvestigationHypothesis] = []
        counterevidence: list[str] = []

        avg_conf = sum(d.confidence for d in ordered) / len(ordered)
        avg_unc = sum(d.uncertainty for d in ordered) / len(ordered)
        multi_stage = len(labels - {AttackCategory.BENIGN}) >= 2

        # Primary hypothesis
        if multi_stage or threat_intel.matched_iocs:
            boost = 0.12 if threat_intel.matched_iocs else 0.0
            conf = min(0.95, avg_conf + boost)
            title = (
                f"Multi-stage intrusion progression originating near '{initial_entity}'"
                if multi_stage
                else f"Corroborated suspicious activity involving '{initial_entity}' and known IOC"
            )
            hypotheses.append(
                InvestigationHypothesis(
                    hypothesis_id="hyp_primary_01",
                    title=title,
                    probable_initial_entity=initial_entity,
                    confidence=conf,
                    supporting_evidence_ids=all_ev_ids,
                    mitre_techniques=mitre_ids,
                    rationale=(
                        f"Observed {len(ordered)} correlated alerts across "
                        f"{sorted(lbl.value for lbl in labels)}, linked through "
                        f"{len(graph_evidence.get('edges', []))} temporal graph edges and "
                        f"{len(threat_intel.matched_iocs)} threat intelligence indicator(s)."
                    ),
                )
            )
        else:
            lead_label = ordered[0].predicted_label.value
            hypotheses.append(
                InvestigationHypothesis(
                    hypothesis_id="hyp_primary_01",
                    title=f"Isolated {lead_label} anomaly involving '{initial_entity}' (investigation required)",
                    probable_initial_entity=initial_entity,
                    confidence=min(avg_conf, 0.72),
                    supporting_evidence_ids=all_ev_ids,
                    mitre_techniques=mitre_ids,
                    rationale=(
                        f"Observed {len(ordered)} single-category alert(s) without multi-stage "
                        "progression or external IOC corroboration."
                    ),
                )
            )

        # Alternative benign/operational hypothesis (always evaluated)
        hypotheses.append(
            InvestigationHypothesis(
                hypothesis_id="hyp_benign_alt",
                title="Benign administrative activity, misconfiguration, or scheduled scanner",
                probable_initial_entity=initial_entity,
                confidence=round(min(0.65, max(0.10, 1.0 - avg_conf + avg_unc * 0.3)), 4),
                supporting_evidence_ids=all_ev_ids[:3],
                rationale="Must rule out authorized vulnerability scans, deployment rollouts, or expired credentials.",
            )
        )

        # Explicit counterevidence checks
        if not threat_intel.matched_iocs:
            counterevidence.append(
                "No external STIX/MISP/OpenCTI indicator reputation matches corroborate the observed entities."
            )
        if len(ordered) < 2:
            counterevidence.append("Single-alert observation only; lacks independent multi-signal corroboration (INV-03).")
        if avg_unc >= 0.35:
            counterevidence.append(
                f"Elevated model predictive uncertainty (mean={avg_unc:.2f}); manual analyst verification required."
            )
        if AttackCategory.UNKNOWN_SUSPICIOUS in labels:
            counterevidence.append(
                "Includes UNKNOWN_SUSPICIOUS / OOD anomaly flag — anomalous behavior is not guaranteed malicious."
            )

        return hypotheses, counterevidence
