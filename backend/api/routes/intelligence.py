"""Phases 4–7 Intelligence API routes: Detections, Temporal Graph, Threat Intel, and Incidents."""

from __future__ import annotations

from datetime import UTC
from typing import Any

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import get_db_session, require_permission
from backend.api.schemas.detection import DetectionEvent
from backend.api.schemas.telemetry import EventProvenance, VigiliaEvent
from backend.core.exceptions import NotFoundError
from backend.detection.orchestrator import DetectionOrchestrator
from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph
from backend.ingestion.kafka.topics import KafkaTopic
from backend.investigation.incidents.manager import IncidentManager
from backend.storage.postgres.models import EventRecordModel
from backend.threat_intelligence.enrichment.enricher import ThreatIntelEngine

router = APIRouter(tags=["intelligence"])


class EvaluateStoredEventsRequest(BaseModel):
    limit: int = Field(default=100, ge=1, le=500)


class EvaluateSummaryResponse(BaseModel):
    evaluated: int
    alerts_emitted: int
    deduplicated_alerts: int
    detections: list[DetectionEvent]


class StixIngestRequest(BaseModel):
    feed_source: str = Field(default="stix_2_1", max_length=64)
    bundle: dict[str, Any]


class MispIngestRequest(BaseModel):
    feed_source: str = Field(default="misp", max_length=64)
    event: dict[str, Any]


def _load_recent_events(db: Session, limit: int) -> list[VigiliaEvent]:
    rows = list(db.execute(select(EventRecordModel).order_by(EventRecordModel.timestamp.asc()).limit(limit)).scalars())
    return [
        VigiliaEvent(
            event_id=r.event_id,
            schema_version=r.schema_version,
            timestamp=r.timestamp.replace(tzinfo=UTC) if r.timestamp.tzinfo is None else r.timestamp,
            source_type=r.source_type,  # type: ignore[arg-type]
            event_type=r.event_type,
            source_entity=r.source_entity,
            destination_entity=r.destination_entity,
            protocol=r.protocol,
            features=r.features_json,
            provenance=EventProvenance.model_validate(r.provenance_json),
        )
        for r in rows
    ]


@router.post("/detections/evaluate", response_model=EvaluateSummaryResponse)
def evaluate_recent_events(
    payload: EvaluateStoredEventsRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_INCIDENTS)),
    db: Session = Depends(get_db_session),
) -> EvaluateSummaryResponse:
    """Evaluate persisted canonical telemetry through DetectionOrchestrator and update Temporal Graph."""
    orchestrator: DetectionOrchestrator = request.app.state.detection_orchestrator
    cyber_graph: TemporalCyberGraph = request.app.state.cyber_graph

    events = _load_recent_events(db, payload.limit)
    for evt in events:
        cyber_graph.ingest_event(evt)

    summary = orchestrator.evaluate_events(events)
    for det in summary.detections or []:
        cyber_graph.ingest_detection(det)

    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="detection.batch_evaluated",
        resource_type="detection_batch",
        resource_id=f"limit_{payload.limit}",
        details={
            "evaluated": summary.evaluated,
            "alerts_emitted": summary.alerts_emitted,
            "deduplicated": summary.deduplicated_alerts,
        },
    )
    return EvaluateSummaryResponse(
        evaluated=summary.evaluated,
        alerts_emitted=summary.alerts_emitted,
        deduplicated_alerts=summary.deduplicated_alerts,
        detections=summary.detections or [],
    )


@router.get("/detections", response_model=list[DetectionEvent])
def list_detections(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
) -> list[DetectionEvent]:
    """List recent structured DetectionEvent records."""
    orchestrator: DetectionOrchestrator = request.app.state.detection_orchestrator
    return orchestrator.recent_detections[-limit:]


@router.get("/graph/subgraph")
def get_entity_subgraph(
    request: Request,
    entity: str = Query(min_length=1),
    hops: int = Query(default=2, ge=1, le=4),
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
) -> dict[str, Any]:
    """Extract a k-hop temporal evidence subgraph around a seed entity."""
    cyber_graph: TemporalCyberGraph = request.app.state.cyber_graph
    return cyber_graph.extract_subgraph([entity], hops=hops)


@router.post("/threat-intel/stix", status_code=status.HTTP_201_CREATED)
def ingest_stix_bundle(
    payload: StixIngestRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_INCIDENTS)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Ingest STIX 2.1 threat intelligence indicators (internal/protected infrastructure filtered)."""
    ti_engine: ThreatIntelEngine = request.app.state.threat_intel
    added = ti_engine.ingest_stix_bundle(payload.bundle, feed_source=payload.feed_source)
    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="threat_intel.stix_ingested",
        resource_type="threat_intel",
        resource_id=payload.feed_source,
        details={"iocs_added": added},
    )
    return {"iocs_added": added, "total_iocs": len(ti_engine.list_all_iocs())}


@router.post("/threat-intel/misp", status_code=status.HTTP_201_CREATED)
def ingest_misp_event(
    payload: MispIngestRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_INCIDENTS)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Ingest MISP threat intelligence event attributes."""
    ti_engine: ThreatIntelEngine = request.app.state.threat_intel
    added = ti_engine.ingest_misp_event(payload.event, feed_source=payload.feed_source)
    return {"iocs_added": added, "total_iocs": len(ti_engine.list_all_iocs())}


@router.get("/threat-intel/enrich")
def enrich_indicators(
    request: Request,
    entities: list[str] = Query(min_length=1),
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
) -> dict[str, Any]:
    """Enrich entities against Threat Intelligence and correlate internal campaign exposure."""
    ti_engine: ThreatIntelEngine = request.app.state.threat_intel
    return ti_engine.enrich_entities(entities).to_dict()


@router.post("/incidents/correlate")
def correlate_incidents(
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_INCIDENTS)),
    db: Session = Depends(get_db_session),
) -> list[dict[str, Any]]:
    """Correlate recent detections and telemetry into canonical 13-field Incidents."""
    orchestrator: DetectionOrchestrator = request.app.state.detection_orchestrator
    incident_mgr: IncidentManager = request.app.state.incident_manager
    kafka_broker = request.app.state.kafka_broker

    raw_events = _load_recent_events(db, limit=500)
    incidents = incident_mgr.correlate_alerts(
        orchestrator.recent_detections,
        raw_events=raw_events,
    )
    for inc in incidents:
        kafka_broker.publish(KafkaTopic.INCIDENT_EVENTS.value, inc.incident_id, inc.to_dict())

    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="investigation.incidents_correlated",
        resource_type="incident_batch",
        resource_id=f"count_{len(incidents)}",
        details={"incident_ids": [i.incident_id for i in incidents]},
    )
    return [i.to_dict() for i in incidents]


@router.get("/incidents")
def list_incidents(
    request: Request,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
) -> list[dict[str, Any]]:
    """List correlated incidents."""
    incident_mgr: IncidentManager = request.app.state.incident_manager
    return [i.to_dict() for i in incident_mgr.incidents.values()]


@router.get("/incidents/{incident_id}")
def get_incident(
    incident_id: str,
    request: Request,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
) -> dict[str, Any]:
    """Retrieve a single 13-field canonical incident."""
    incident_mgr: IncidentManager = request.app.state.incident_manager
    inc = incident_mgr.incidents.get(incident_id)
    if inc is None:
        raise NotFoundError(f"Incident '{incident_id}' not found.")
    return inc.to_dict()


@router.get("/incidents/{incident_id}/report", response_class=PlainTextResponse)
def get_incident_markdown_report(
    incident_id: str,
    request: Request,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
) -> str:
    """Export a structured Markdown Investigation Report for an incident."""
    incident_mgr: IncidentManager = request.app.state.incident_manager
    inc = incident_mgr.incidents.get(incident_id)
    if inc is None:
        raise NotFoundError(f"Incident '{incident_id}' not found.")
    return inc.render_markdown_report()
