"""Pydantic v2 schemas for Phase 1 Core Platform services."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.api.schemas.common import ModelStage
from backend.core.config import AutonomyMode
from backend.governance.permissions.rbac import Role
from backend.governance.safety.guard import AssetTier


# --- Identity & Auth ---
class LoginRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=8, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105
    role: Role
    username: str


class UserCreateRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: str = Field(min_length=5, max_length=255, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=8, max_length=128)
    role: Role


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str
    role: Role
    is_active: bool
    created_at: datetime


# --- Asset Registry ---
class AssetCreateRequest(BaseModel):
    asset_id: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    hostname: str = Field(min_length=1, max_length=255)
    ip_address: str | None = Field(default=None, max_length=64)
    asset_type: str = Field(min_length=2, max_length=64)
    asset_tier: AssetTier
    network_segment: str = Field(default="default", max_length=64)
    owner: str = Field(default="unassigned", max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AssetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    asset_id: str
    hostname: str
    ip_address: str | None
    asset_type: str
    asset_tier: AssetTier
    network_segment: str
    owner: str
    metadata_json: dict[str, Any]
    created_at: datetime
    updated_at: datetime


# --- Configuration & Safety ---
class ConfigUpsertRequest(BaseModel):
    key: str = Field(min_length=2, max_length=128, pattern=r"^[a-zA-Z0-9_.-]+$")
    value: dict[str, Any]


class ConfigEntryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    key: str
    value_json: dict[str, Any]
    version: int
    updated_by: str
    updated_at: datetime


class EmergencyStopRequest(BaseModel):
    active: bool
    reason: str = Field(min_length=3, max_length=255)


class SafetyStatusResponse(BaseModel):
    autonomy_mode: AutonomyMode
    emergency_stop_active: bool
    max_auto_actions_per_hour: int


# --- Model Registry ---
class ModelRegisterRequest(BaseModel):
    model_id: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    name: str = Field(min_length=2, max_length=128)
    version: str = Field(min_length=1, max_length=32)
    model_type: str = Field(min_length=2, max_length=64)
    dataset_version: str = Field(min_length=2, max_length=128)
    mlflow_run_id: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    artifact_uri: str = Field(min_length=3, max_length=512)


class ModelPromoteRequest(BaseModel):
    target_stage: ModelStage
    justification: str = Field(min_length=5, max_length=500)


class ModelRegistryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model_id: str
    name: str
    version: str
    model_type: str
    stage: ModelStage
    dataset_version: str
    mlflow_run_id: str | None
    metrics_json: dict[str, Any]
    artifact_uri: str
    registered_by: str
    approved_by: str | None
    created_at: datetime
    promoted_at: datetime | None


# --- Audit Service ---
class AuditLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    timestamp: datetime
    actor: str
    actor_role: str
    action: str
    resource_type: str
    resource_id: str
    outcome: str
    details_json: dict[str, Any]
    prev_hash: str
    entry_hash: str


class AuditVerifyResponse(BaseModel):
    valid: bool
    checked_entries: int
    broken_at_id: int | None = None
    reason: str | None = None


# --- Notification Service ---
class NotificationCreateRequest(BaseModel):
    severity: str = Field(pattern=r"^(LOW|MEDIUM|HIGH|CRITICAL)$")
    channel: str = Field(default="soc_ui", max_length=32)
    title: str = Field(min_length=2, max_length=255)
    message: str = Field(min_length=2, max_length=4000)


class NotificationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    notification_id: str
    severity: str
    channel: str
    title: str
    message: str
    acknowledged: bool
    acknowledged_by: str | None
    created_at: datetime
