"""EntityResolver canonicalizing IPs, hostnames, users, domains, processes, and alerts."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class NodeType(StrEnum):
    """Canonical Temporal Cyber Graph node ontology (DATA_DICTIONARY.md Section 5)."""

    USER = "User"
    ENDPOINT = "Endpoint"
    PROCESS = "Process"
    NETWORK_FLOW = "NetworkFlow"
    DOMAIN = "Domain"
    IP_ADDRESS = "IPAddress"
    APPLICATION = "Application"
    ALERT = "Alert"
    INCIDENT = "Incident"
    THREAT_INTEL = "ThreatIntel"


class EdgeType(StrEnum):
    """Canonical Temporal Cyber Graph relationship ontology."""

    CONNECTED_TO = "CONNECTED_TO"
    AUTHENTICATED_TO = "AUTHENTICATED_TO"
    EXECUTED_ON = "EXECUTED_ON"
    RESOLVED_TO = "RESOLVED_TO"
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    OBSERVED_IN = "OBSERVED_IN"


_DOMAIN_RE = re.compile(r"^(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}$")


@dataclass(slots=True)
class GraphNode:
    """Canonical entity node in the Temporal Cyber Graph."""

    node_id: str
    node_type: NodeType
    first_seen: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_seen: datetime = field(default_factory=lambda: datetime.now(UTC))
    risk_score: float = 0.0
    properties: dict[str, Any] = field(default_factory=dict)


class EntityResolver:
    """Resolves raw entity strings (IPs, hostnames, domains, users) into canonical typed node IDs."""

    def __init__(self) -> None:
        # Alias table: e.g., "10.0.1.5" -> "endpoint:workstation-01"
        self._aliases: dict[str, tuple[str, NodeType]] = {}

    def register_alias(self, alias: str, canonical_id: str, node_type: NodeType) -> None:
        """Bind a raw identifier (IP or hostname) to a canonical registered asset entity."""
        self._aliases[alias.strip().lower()] = (canonical_id, node_type)

    @staticmethod
    def is_ip(value: str) -> bool:
        try:
            ipaddress.ip_address(value.strip())
            return True
        except ValueError:
            return False

    @staticmethod
    def is_domain(value: str) -> bool:
        return bool(_DOMAIN_RE.match(value.strip()))

    def resolve(self, raw_entity: str, *, hint: NodeType | None = None) -> tuple[str, NodeType]:
        """Resolve a raw string to (canonical_node_id, NodeType)."""
        cleaned = raw_entity.strip()
        lower = cleaned.lower()
        if lower in self._aliases:
            return self._aliases[lower]

        if hint is not None:
            return f"{hint.value.lower()}:{cleaned}", hint

        if self.is_ip(cleaned):
            return f"ip:{cleaned}", NodeType.IP_ADDRESS
        if self.is_domain(cleaned):
            return f"domain:{lower}", NodeType.DOMAIN
        if cleaned.startswith(("user_", "usr_")):
            return f"user:{lower}", NodeType.USER
        if cleaned.startswith(("det_", "alert_")):
            return f"alert:{cleaned}", NodeType.ALERT
        if cleaned.startswith("inc_"):
            return f"incident:{cleaned}", NodeType.INCIDENT
        if cleaned.startswith(("ioc_", "stix_", "indicator--")):
            return f"ti:{cleaned}", NodeType.THREAT_INTEL
        return f"endpoint:{lower}", NodeType.ENDPOINT
