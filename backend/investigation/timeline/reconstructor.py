"""AttackTimelineReconstructor assembling chronological, provenance-linked incident sequences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.api.schemas.detection import DetectionEvent
from backend.api.schemas.telemetry import VigiliaEvent


@dataclass(frozen=True, slots=True)
class TimelineEntry:
    """Single chronological step in a reconstructed incident timeline."""

    timestamp: str
    stage: str
    summary: str
    entities: list[str]
    evidence_ids: list[str]
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "stage": self.stage,
            "summary": self.summary,
            "entities": self.entities,
            "evidence_ids": self.evidence_ids,
            "confidence": round(self.confidence, 4),
        }


class AttackTimelineReconstructor:
    """Builds chronological attack timelines uniting raw telemetry provenance and detection events."""

    @staticmethod
    def reconstruct(
        *,
        detections: list[DetectionEvent],
        raw_events: list[VigiliaEvent] | None = None,
    ) -> list[TimelineEntry]:
        items: list[tuple[str, TimelineEntry]] = []

        for evt in raw_events or []:
            ents = [evt.source_entity] + ([evt.destination_entity] if evt.destination_entity else [])
            ts_iso = evt.timestamp.isoformat()
            items.append(
                (
                    ts_iso,
                    TimelineEntry(
                        timestamp=ts_iso,
                        stage=f"TELEMETRY:{evt.source_type.value.upper()}",
                        summary=(
                            f"{evt.event_type} from {evt.source_entity} -> "
                            f"{evt.destination_entity or 'N/A'} ({evt.protocol or 'N/A'})"
                        ),
                        entities=ents,
                        evidence_ids=[evt.event_id],
                        confidence=1.0,
                    ),
                )
            )

        for det in detections:
            ts_iso = det.timestamp.isoformat()
            items.append(
                (
                    ts_iso,
                    TimelineEntry(
                        timestamp=ts_iso,
                        stage=f"DETECTION:{det.predicted_label.value}",
                        summary=(
                            f"[{det.disposition.value}] {det.predicted_label.value} via {det.module} "
                            f"(conf={det.confidence:.2f}, anom={det.anomaly_score:.2f})"
                        ),
                        entities=list(det.entities),
                        evidence_ids=[det.detection_id, *det.supporting_event_ids],
                        confidence=det.confidence,
                    ),
                )
            )

        items.sort(key=lambda pair: pair[0])
        return [entry for _, entry in items]
