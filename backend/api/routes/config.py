"""Configuration Service and Global Emergency Stop control routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import (
    get_app_settings,
    get_current_principal,
    get_db_session,
    get_safety_guard,
    require_permission,
)
from backend.api.schemas.platform import (
    ConfigEntryResponse,
    ConfigUpsertRequest,
    EmergencyStopRequest,
    SafetyStatusResponse,
)
from backend.core.config import Settings
from backend.core.exceptions import AuthorizationError
from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.governance.safety.guard import SafetyGuard
from backend.storage.postgres.models import ConfigEntryModel

router = APIRouter(prefix="/config", tags=["configuration"])


@router.get("/safety", response_model=SafetyStatusResponse)
def get_safety_status(
    _principal: AuthenticatedPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_app_settings),
    safety_guard: SafetyGuard = Depends(get_safety_guard),
) -> SafetyStatusResponse:
    """Return active autonomy mode and Emergency Stop status."""
    return SafetyStatusResponse(
        autonomy_mode=settings.vigilia_autonomy_mode,
        emergency_stop_active=safety_guard.is_emergency_stop_active(),
        max_auto_actions_per_hour=settings.vigilia_max_auto_actions_per_hour,
    )


@router.post("/emergency-stop", response_model=SafetyStatusResponse)
def toggle_emergency_stop(
    payload: EmergencyStopRequest,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_app_settings),
    safety_guard: SafetyGuard = Depends(get_safety_guard),
    db: Session = Depends(get_db_session),
) -> SafetyStatusResponse:
    """Engage Emergency Stop (SOC_ANALYST+) or release it (SECURITY_ADMIN only)."""
    if payload.active:
        principal.require_permission(Permission.TRIGGER_EMERGENCY_STOP)
    elif not principal.has_permission(Permission.MANAGE_POLICIES):
        raise AuthorizationError("Only SECURITY_ADMIN may release an active Emergency Stop.")

    safety_guard.set_emergency_stop(payload.active)
    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="safety.emergency_stop_engaged"
        if payload.active
        else "safety.emergency_stop_released",
        resource_type="safety_control",
        resource_id="global_emergency_stop",
        details={"active": payload.active, "reason": payload.reason},
    )
    return SafetyStatusResponse(
        autonomy_mode=settings.vigilia_autonomy_mode,
        emergency_stop_active=safety_guard.is_emergency_stop_active(),
        max_auto_actions_per_hour=settings.vigilia_max_auto_actions_per_hour,
    )


@router.put("", response_model=ConfigEntryResponse)
def upsert_config(
    payload: ConfigUpsertRequest,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_POLICIES)),
    db: Session = Depends(get_db_session),
) -> ConfigEntryModel:
    """Create or update a versioned configuration entry (SECURITY_ADMIN only)."""
    entry = db.execute(
        select(ConfigEntryModel).where(ConfigEntryModel.key == payload.key)
    ).scalar_one_or_none()
    if entry is None:
        entry = ConfigEntryModel(
            key=payload.key,
            value_json=payload.value,
            version=1,
            updated_by=principal.username,
        )
        db.add(entry)
    else:
        entry.value_json = payload.value
        entry.version += 1
        entry.updated_by = principal.username

    db.commit()
    db.refresh(entry)
    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="config.updated",
        resource_type="config",
        resource_id=entry.key,
        details={"version": entry.version},
    )
    return entry


@router.get("", response_model=list[ConfigEntryResponse])
def list_configs(
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_AUDIT)),
    db: Session = Depends(get_db_session),
) -> list[ConfigEntryModel]:
    """List persisted platform configuration entries."""
    return list(db.execute(select(ConfigEntryModel).order_by(ConfigEntryModel.key.asc())).scalars())
