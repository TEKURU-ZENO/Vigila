"""Event Registry & Phase 2 Telemetry Ingestion API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import get_db_session, require_permission
from backend.api.schemas.telemetry import (
    DeadLetterEvent,
    EventProvenance,
    IngestSummaryResponse,
    RawTelemetryIngestRequest,
    VigiliaEvent,
)
from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.ingestion.kafka.pipeline import StreamingIngestionEngine
from backend.storage.postgres.models import EventRecordModel

router = APIRouter(prefix="/events", tags=["telemetry"])


def _get_ingestion_engine(request: Request) -> StreamingIngestionEngine:
    return request.app.state.ingestion_engine  # type: ignore[no-any-return]


@router.post("/ingest", response_model=IngestSummaryResponse, status_code=status.HTTP_202_ACCEPTED)
def ingest_telemetry(
    payload: RawTelemetryIngestRequest,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.INGEST_TELEMETRY)),
    db: Session = Depends(get_db_session),
    engine: StreamingIngestionEngine = Depends(_get_ingestion_engine),
) -> IngestSummaryResponse:
    """Ingest raw Zeek/Suricata/Endpoint/Identity/canonical telemetry into the Kafka pipeline."""
    outcome = engine.ingest_batch(
        collector=payload.collector,
        records=payload.records,
        sensor_id=payload.sensor_id,
        db_session=db,
    )
    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="telemetry.batch_ingested",
        resource_type="telemetry_batch",
        resource_id=payload.sensor_id,
        details={
            "collector": payload.collector,
            "accepted": outcome.accepted,
            "deduplicated": outcome.deduplicated,
            "dlq": outcome.dlq,
        },
    )
    return IngestSummaryResponse(
        accepted=outcome.accepted,
        deduplicated=outcome.deduplicated,
        dlq=outcome.dlq,
        event_ids=outcome.event_ids or [],
    )


@router.get("", response_model=list[VigiliaEvent])
def list_events(
    source_type: str | None = None,
    source_entity: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
    db: Session = Depends(get_db_session),
) -> list[VigiliaEvent]:
    """Query normalized canonical events from the Event Registry."""
    stmt = select(EventRecordModel).order_by(EventRecordModel.timestamp.desc()).limit(limit)
    if source_type:
        stmt = stmt.where(EventRecordModel.source_type == source_type)
    if source_entity:
        stmt = stmt.where(EventRecordModel.source_entity == source_entity)

    rows = list(db.execute(stmt).scalars())
    return [
        VigiliaEvent(
            event_id=row.event_id,
            schema_version=row.schema_version,
            timestamp=row.timestamp,
            source_type=row.source_type,  # type: ignore[arg-type]
            event_type=row.event_type,
            source_entity=row.source_entity,
            destination_entity=row.destination_entity,
            protocol=row.protocol,
            features=row.features_json,
            provenance=EventProvenance.model_validate(row.provenance_json),
        )
        for row in rows
    ]


@router.get("/dlq", response_model=list[DeadLetterEvent])
def list_dlq_events(
    limit: int = Query(default=100, ge=1, le=500),
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
    engine: StreamingIngestionEngine = Depends(_get_ingestion_engine),
) -> list[DeadLetterEvent]:
    """Inspect recent Dead Letter Queue records."""
    return engine.dlq_records[-limit:]
