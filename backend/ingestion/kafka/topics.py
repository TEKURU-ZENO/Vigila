"""Canonical VIGILIA Kafka topic definitions and event routing (DATA_DICTIONARY.md)."""

from __future__ import annotations

from enum import StrEnum

from backend.api.schemas.common import SourceType
from backend.api.schemas.telemetry import VigiliaEvent


class KafkaTopic(StrEnum):
    """Canonical VIGILIA Kafka topics."""

    NETWORK_RAW = "network.raw"
    NETWORK_FLOWS = "network.flows"
    ENDPOINT_EVENTS = "endpoint.events"
    IDENTITY_EVENTS = "identity.events"
    DNS_EVENTS = "dns.events"
    SECURITY_ALERTS = "security.alerts"
    THREAT_INTEL = "threat.intel"
    INCIDENT_EVENTS = "incident.events"
    RESPONSE_EVENTS = "response.events"

    def dlq_name(self) -> str:
        """Return the paired Dead Letter Queue topic name."""
        return f"{self.value}.dlq"


def route_event_topic(event: VigiliaEvent) -> KafkaTopic:
    """Route a canonical VigiliaEvent to its target Kafka topic."""
    if event.event_type == "suricata_alert" or event.event_type.endswith("_alert"):
        return KafkaTopic.SECURITY_ALERTS
    if event.source_type == SourceType.DNS or event.event_type == "dns_query":
        return KafkaTopic.DNS_EVENTS
    if event.source_type == SourceType.ENDPOINT:
        return KafkaTopic.ENDPOINT_EVENTS
    if event.source_type == SourceType.IDENTITY:
        return KafkaTopic.IDENTITY_EVENTS
    if event.source_type == SourceType.THREAT_INTEL:
        return KafkaTopic.THREAT_INTEL
    return KafkaTopic.NETWORK_FLOWS
