"""Model Registry routes enforcing gated human promotion (INV-07)."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import get_db_session, require_permission
from backend.api.schemas.common import ModelStage
from backend.api.schemas.platform import (
    ModelPromoteRequest,
    ModelRegisterRequest,
    ModelRegistryResponse,
)
from backend.core.exceptions import ConflictError, NotFoundError
from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.storage.postgres.models import ModelRegistryModel

router = APIRouter(prefix="/models", tags=["model_registry"])


@router.post("", response_model=ModelRegistryResponse, status_code=status.HTTP_201_CREATED)
def register_model(
    payload: ModelRegisterRequest,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.REGISTER_MODELS)),
    db: Session = Depends(get_db_session),
) -> ModelRegistryModel:
    """Register a newly evaluated candidate model (always starts in CANDIDATE stage)."""
    existing = db.execute(
        select(ModelRegistryModel).where(
            (ModelRegistryModel.model_id == payload.model_id)
            | (
                (ModelRegistryModel.name == payload.name)
                & (ModelRegistryModel.version == payload.version)
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise ConflictError(f"Model '{payload.name}:{payload.version}' is already registered.")

    model = ModelRegistryModel(
        model_id=payload.model_id,
        name=payload.name,
        version=payload.version,
        model_type=payload.model_type,
        stage=ModelStage.CANDIDATE.value,
        dataset_version=payload.dataset_version,
        mlflow_run_id=payload.mlflow_run_id,
        metrics_json=payload.metrics,
        artifact_uri=payload.artifact_uri,
        registered_by=principal.username,
    )
    db.add(model)
    db.commit()
    db.refresh(model)

    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="model.registered",
        resource_type="model",
        resource_id=model.model_id,
        details={"name": model.name, "version": model.version, "dataset": model.dataset_version},
    )
    return model


@router.post("/{model_id}/promote", response_model=ModelRegistryResponse)
def promote_model(
    model_id: str,
    payload: ModelPromoteRequest,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.PROMOTE_MODELS)),
    db: Session = Depends(get_db_session),
) -> ModelRegistryModel:
    """Promote a candidate model stage (INV-07: requires SECURITY_ADMIN approval)."""
    model = db.execute(
        select(ModelRegistryModel).where(ModelRegistryModel.model_id == model_id)
    ).scalar_one_or_none()
    if model is None:
        raise NotFoundError(f"Model '{model_id}' not found.")

    previous_stage = model.stage
    model.stage = payload.target_stage.value
    model.approved_by = principal.username
    model.promoted_at = datetime.now(UTC)
    db.commit()
    db.refresh(model)

    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="model.promoted",
        resource_type="model",
        resource_id=model.model_id,
        details={
            "from_stage": previous_stage,
            "to_stage": model.stage,
            "justification": payload.justification,
        },
    )
    return model


@router.get("", response_model=list[ModelRegistryResponse])
def list_models(
    stage: ModelStage | None = None,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
    db: Session = Depends(get_db_session),
) -> list[ModelRegistryModel]:
    """List registered models, optionally filtered by lifecycle stage."""
    stmt = select(ModelRegistryModel).order_by(ModelRegistryModel.created_at.desc())
    if stage is not None:
        stmt = stmt.where(ModelRegistryModel.stage == stage.value)
    return list(db.execute(stmt).scalars())
