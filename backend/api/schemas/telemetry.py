"""Canonical VIGILIA Event Schema v1.0.0 and ingestion payloads (DATA_DICTIONARY.md)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from backend.api.schemas.common import SourceType

CANONICAL_SCHEMA_VERSION = "1.0.0"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_untrusted_text(value: str, *, max_len: int = 512) -> str:
    """Strip ASCII control characters and bound length for untrusted telemetry strings (INV-08)."""
    cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
    if len(cleaned) > max_len:
        return cleaned[:max_len]
    return cleaned


class EventProvenance(BaseModel):
    """Immutable telemetry provenance metadata."""

    collector: str = Field(min_length=1, max_length=64)
    sensor_id: str = Field(default="default_sensor", min_length=1, max_length=64)
    source_event_id: str = Field(min_length=1, max_length=128)
    ingest_timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dataset_source: str | None = Field(default=None, max_length=64)

    @field_validator("collector", "sensor_id", "source_event_id")
    @classmethod
    def _sanitize_fields(cls, value: str) -> str:
        return sanitize_untrusted_text(value, max_len=128)


class VigiliaEvent(BaseModel):
    """Canonical VIGILIA Event Schema (v1.0.0)."""

    event_id: str = Field(min_length=6, max_length=64)
    schema_version: str = Field(default=CANONICAL_SCHEMA_VERSION, pattern=r"^\d+\.\d+\.\d+$")
    timestamp: datetime
    source_type: SourceType
    event_type: str = Field(min_length=1, max_length=64)
    source_entity: str = Field(min_length=1, max_length=128)
    destination_entity: str | None = Field(default=None, max_length=128)
    protocol: str | None = Field(default=None, max_length=32)
    features: dict[str, Any] = Field(default_factory=dict)
    provenance: EventProvenance

    @field_validator("event_type", "source_entity")
    @classmethod
    def _sanitize_required_strings(cls, value: str) -> str:
        return sanitize_untrusted_text(value, max_len=128)

    @field_validator("destination_entity", "protocol")
    @classmethod
    def _sanitize_optional_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return sanitize_untrusted_text(value, max_len=128)

    @field_validator("features")
    @classmethod
    def _sanitize_feature_values(cls, features: dict[str, Any]) -> dict[str, Any]:
        sanitized: dict[str, Any] = {}
        for key, val in features.items():
            clean_key = sanitize_untrusted_text(str(key), max_len=64)
            if isinstance(val, str):
                sanitized[clean_key] = sanitize_untrusted_text(val, max_len=512)
            else:
                sanitized[clean_key] = val
        return sanitized


class DeadLetterEvent(BaseModel):
    """Dead Letter Queue record preserving raw invalid telemetry and failure reason."""

    dlq_id: str
    source_topic: str
    dlq_topic: str
    reason: str
    failed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    raw_payload: dict[str, Any]


class RawTelemetryIngestRequest(BaseModel):
    """Batch raw telemetry ingestion request routed through EventNormalizer + Kafka pipeline."""

    collector: str = Field(pattern=r"^(zeek|suricata|endpoint|identity|canonical)$")
    sensor_id: str = Field(default="api_sensor", max_length=64)
    records: list[dict[str, Any]] = Field(min_length=1, max_length=1000)


class IngestSummaryResponse(BaseModel):
    """Summary returned after batch ingestion."""

    accepted: int
    deduplicated: int
    dlq: int
    event_ids: list[str]
