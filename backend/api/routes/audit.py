"""Immutable Audit Service read and cryptographic verification endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import get_db_session, require_permission
from backend.api.schemas.platform import AuditLogResponse, AuditVerifyResponse
from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.storage.postgres.models import AuditLogModel

router = APIRouter(prefix="/audit", tags=["audit"])


@router.get("", response_model=list[AuditLogResponse])
def list_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    actor: str | None = None,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_AUDIT)),
    db: Session = Depends(get_db_session),
) -> list[AuditLogModel]:
    """Read-only view of immutable audit records (no UPDATE or DELETE endpoints exist)."""
    stmt = select(AuditLogModel).order_by(AuditLogModel.id.desc()).limit(limit)
    if actor:
        stmt = stmt.where(AuditLogModel.actor == actor)
    return list(db.execute(stmt).scalars())


@router.get("/verify", response_model=AuditVerifyResponse)
def verify_audit_chain(
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_AUDIT)),
    db: Session = Depends(get_db_session),
) -> AuditVerifyResponse:
    """Verify SHA-256 hash-chain integrity across all audit entries."""
    result = AuditService.verify_chain(db)
    return AuditVerifyResponse(
        valid=result.valid,
        checked_entries=result.checked_entries,
        broken_at_id=result.broken_at_id,
        reason=result.reason,
    )
