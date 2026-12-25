"""Common enumerations and response models shared across VIGILIA APIs."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel


class SourceType(StrEnum):
    """Canonical Layer 1 telemetry source types (DATA_DICTIONARY.md)."""

    NETWORK = "network"
    ENDPOINT = "endpoint"
    IDENTITY = "identity"
    DNS = "dns"
    CLOUD = "cloud"
    THREAT_INTEL = "threat_intel"


class AttackCategory(StrEnum):
    """Canonical 10-class attack taxonomy (SYSTEM_REQUIREMENTS.md Section 5)."""

    BENIGN = "BENIGN"
    DOS = "DOS"
    DDOS = "DDOS"
    PORTSCAN = "PORTSCAN"
    BRUTEFORCE = "BRUTEFORCE"
    BOTNET = "BOTNET"
    WEB_ATTACK = "WEB_ATTACK"
    INFILTRATION = "INFILTRATION"
    LATERAL_MOVEMENT = "LATERAL_MOVEMENT"
    UNKNOWN_SUSPICIOUS = "UNKNOWN_SUSPICIOUS"


class ModelStage(StrEnum):
    """Model Registry lifecycle stages."""

    STAGING = "STAGING"
    CANDIDATE = "CANDIDATE"
    PRODUCTION = "PRODUCTION"
    ARCHIVED = "ARCHIVED"


class HealthStatus(BaseModel):
    """Health check response."""

    status: str
    service: str = "vigilia-api"
    version: str = "0.1.0"
    timestamp: datetime
    dependencies: dict[str, str] = {}
