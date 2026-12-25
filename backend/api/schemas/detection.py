"""Canonical Layer 4 DetectionEvent, Explainability, and Drift Monitoring schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from backend.api.schemas.common import AttackCategory
from backend.api.schemas.telemetry import CANONICAL_SCHEMA_VERSION


class DetectionDisposition(StrEnum):
    """Structured triage disposition emitted by Layer 4 (never direct blocking)."""

    BENIGN_LOG = "BENIGN_LOG"
    ANOMALY_OBSERVED = "ANOMALY_OBSERVED"
    INVESTIGATION_REQUIRED = "INVESTIGATION_REQUIRED"
    SUSPICIOUS_ALERT = "SUSPICIOUS_ALERT"


class FeatureContribution(BaseModel):
    """Single feature or graph attribution contributor."""

    feature: str
    contribution: float


class DetectionExplanation(BaseModel):
    """Explainability payload attached to significant detections (Layer 4.5)."""

    method: str = Field(default="SHAP_LOCAL")
    top_contributors: list[FeatureContribution] = Field(default_factory=list)
    summary: str = Field(default="")
    known_limitations: str = Field(default="Model predictions indicate statistical suspicion, not confirmed compromise.")


class DetectionEvent(BaseModel):
    """Canonical Layer 4 DetectionEvent output contract (DATA_DICTIONARY.md Section 4)."""

    detection_id: str = Field(min_length=6, max_length=64)
    schema_version: str = Field(default=CANONICAL_SCHEMA_VERSION)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    module: str = Field(min_length=2, max_length=128)
    model_version: str = Field(min_length=1, max_length=64)
    predicted_label: AttackCategory
    disposition: DetectionDisposition
    confidence: float = Field(ge=0.0, le=1.0)
    anomaly_score: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    entities: list[str] = Field(default_factory=list)
    supporting_event_ids: list[str] = Field(min_length=1)
    explanation: DetectionExplanation = Field(default_factory=DetectionExplanation)
    metadata: dict[str, Any] = Field(default_factory=dict)
