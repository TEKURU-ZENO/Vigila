"""Asset Registry routes managing protected assets and criticality tiers (Tier 0–3)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import get_db_session, require_permission
from backend.api.schemas.platform import AssetCreateRequest, AssetResponse
from backend.core.exceptions import ConflictError, NotFoundError
from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.governance.safety.guard import AssetTier
from backend.storage.postgres.models import AssetModel

router = APIRouter(prefix="/assets", tags=["assets"])


@router.post("", response_model=AssetResponse, status_code=status.HTTP_201_CREATED)
def register_asset(
    payload: AssetCreateRequest,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_ASSETS)),
    db: Session = Depends(get_db_session),
) -> AssetModel:
    """Register a protected asset with its Tier 0–3 criticality classification."""
    existing = db.execute(
        select(AssetModel).where(AssetModel.asset_id == payload.asset_id)
    ).scalar_one_or_none()
    if existing is not None:
        raise ConflictError(f"Asset '{payload.asset_id}' is already registered.")

    asset = AssetModel(
        asset_id=payload.asset_id,
        hostname=payload.hostname,
        ip_address=payload.ip_address,
        asset_type=payload.asset_type,
        asset_tier=payload.asset_tier.value,
        network_segment=payload.network_segment,
        owner=payload.owner,
        metadata_json=payload.metadata,
    )
    db.add(asset)
    db.commit()
    db.refresh(asset)

    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="asset.registered",
        resource_type="asset",
        resource_id=asset.asset_id,
        details={"asset_tier": asset.asset_tier, "segment": asset.network_segment},
    )
    return asset


@router.get("", response_model=list[AssetResponse])
def list_assets(
    asset_tier: AssetTier | None = None,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_ASSETS)),
    db: Session = Depends(get_db_session),
) -> list[AssetModel]:
    """List registered assets, optionally filtered by criticality tier."""
    stmt = select(AssetModel).order_by(AssetModel.asset_id.asc())
    if asset_tier is not None:
        stmt = stmt.where(AssetModel.asset_tier == asset_tier.value)
    return list(db.execute(stmt).scalars())


@router.get("/{asset_id}", response_model=AssetResponse)
def get_asset(
    asset_id: str,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_ASSETS)),
    db: Session = Depends(get_db_session),
) -> AssetModel:
    """Retrieve a single registered asset by ID."""
    asset = db.execute(
        select(AssetModel).where(AssetModel.asset_id == asset_id)
    ).scalar_one_or_none()
    if asset is None:
        raise NotFoundError(f"Asset '{asset_id}' not found.")
    return asset
