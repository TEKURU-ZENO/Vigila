"""Notification Service routes for operator alerts and acknowledgements."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import get_db_session, require_permission
from backend.api.schemas.platform import NotificationCreateRequest, NotificationResponse
from backend.core.exceptions import NotFoundError
from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.storage.postgres.models import NotificationModel

router = APIRouter(prefix="/notifications", tags=["notifications"])


@router.post("", response_model=NotificationResponse, status_code=status.HTTP_201_CREATED)
def create_notification(
    payload: NotificationCreateRequest,
    principal: AuthenticatedPrincipal = Depends(
        require_permission(Permission.MANAGE_NOTIFICATIONS)
    ),
    db: Session = Depends(get_db_session),
) -> NotificationModel:
    """Create a new operator notification."""
    notif = NotificationModel(
        notification_id=f"ntf_{uuid.uuid4().hex[:16]}",
        severity=payload.severity,
        channel=payload.channel,
        title=payload.title,
        message=payload.message,
    )
    db.add(notif)
    db.commit()
    db.refresh(notif)
    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="notification.created",
        resource_type="notification",
        resource_id=notif.notification_id,
        details={"severity": notif.severity, "channel": notif.channel},
    )
    return notif


@router.get("", response_model=list[NotificationResponse])
def list_notifications(
    unacknowledged_only: bool = False,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
    db: Session = Depends(get_db_session),
) -> list[NotificationModel]:
    """List notifications ordered newest first."""
    stmt = select(NotificationModel).order_by(NotificationModel.created_at.desc())
    if unacknowledged_only:
        stmt = stmt.where(NotificationModel.acknowledged.is_(False))
    return list(db.execute(stmt).scalars())


@router.post("/{notification_id}/ack", response_model=NotificationResponse)
def acknowledge_notification(
    notification_id: str,
    principal: AuthenticatedPrincipal = Depends(
        require_permission(Permission.MANAGE_NOTIFICATIONS)
    ),
    db: Session = Depends(get_db_session),
) -> NotificationModel:
    """Acknowledge a notification."""
    notif = db.execute(
        select(NotificationModel).where(NotificationModel.notification_id == notification_id)
    ).scalar_one_or_none()
    if notif is None:
        raise NotFoundError(f"Notification '{notification_id}' not found.")

    notif.acknowledged = True
    notif.acknowledged_by = principal.username
    db.commit()
    db.refresh(notif)
    return notif
