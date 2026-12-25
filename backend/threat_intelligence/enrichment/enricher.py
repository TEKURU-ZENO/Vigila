"""ThreatIntelEngine: IOC indexing, allowlist safety, graph linking, and campaign correlation."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field
from typing import Any

from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph
from backend.threat_intelligence.misp.connector import parse_misp_event, parse_opencti_observables
from backend.threat_intelligence.stix.parser import NormalizedIOC, parse_stix_bundle


@dataclass(slots=True)
class ThreatEnrichmentResult:
    """Enrichment findings for a set of entities (advisory context, never standalone blocking)."""

    matched_iocs: list[NormalizedIOC] = field(default_factory=list)
    campaigns: list[str] = field(default_factory=list)
    threat_actors: list[str] = field(default_factory=list)
    related_internal_entities: list[str] = field(default_factory=list)
    reputation_score: float = 0.0
    advisory_note: str = (
        "External IOC reputation updates incident confidence but NEVER independently authorizes containment."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched_iocs": [ioc.to_dict() for ioc in self.matched_iocs],
            "campaigns": sorted(set(self.campaigns)),
            "threat_actors": sorted(set(self.threat_actors)),
            "related_internal_entities": sorted(set(self.related_internal_entities)),
            "reputation_score": round(self.reputation_score, 4),
            "advisory_note": self.advisory_note,
        }


_RFC1918_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)


class ThreatIntelEngine:
    """Central Threat Intelligence registry with internal allowlist protection and campaign correlation."""

    def __init__(
        self,
        *,
        cyber_graph: TemporalCyberGraph | None = None,
        protected_allowlist: set[str] | None = None,
    ) -> None:
        self.cyber_graph = cyber_graph
        self.protected_allowlist: set[str] = {s.lower() for s in (protected_allowlist or set())}
        self._iocs_by_value: dict[str, list[NormalizedIOC]] = {}

    def add_allowlist_entry(self, indicator: str) -> None:
        """Protect internal critical resolvers/IdPs from poisoned external TI feeds."""
        self.protected_allowlist.add(indicator.strip().lower())

    def _is_protected(self, value: str) -> bool:
        low = value.strip().lower()
        if low in self.protected_allowlist:
            return True
        try:
            ip = ipaddress.ip_address(low)
            if ip.is_loopback or ip.is_link_local:
                return True
            if isinstance(ip, ipaddress.IPv4Address):
                return any(ip in net for net in _RFC1918_NETWORKS)
            return ip.is_private
        except ValueError:
            return False

    def ingest_iocs(self, iocs: list[NormalizedIOC]) -> int:
        """Register normalized IOCs, rejecting protected internal infrastructure indicators."""
        added = 0
        for ioc in iocs:
            val = ioc.value.strip().lower()
            if self._is_protected(val):
                continue
            bucket = self._iocs_by_value.setdefault(val, [])
            if all(existing.ioc_id != ioc.ioc_id for existing in bucket):
                bucket.append(ioc)
                added += 1
                if self.cyber_graph is not None:
                    self.cyber_graph.link_threat_intel(
                        indicator_value=val,
                        stix_id=ioc.ioc_id,
                        confidence=ioc.confidence,
                        feed_source=ioc.feed_source,
                        timestamp=ioc.valid_from,
                    )
        return added

    def ingest_stix_bundle(self, bundle: dict[str, Any], *, feed_source: str = "stix_2_1") -> int:
        return self.ingest_iocs(parse_stix_bundle(bundle, feed_source=feed_source))

    def ingest_misp_event(self, misp_event: dict[str, Any], *, feed_source: str = "misp") -> int:
        return self.ingest_iocs(parse_misp_event(misp_event, feed_source=feed_source))

    def ingest_opencti(self, observables: list[dict[str, Any]], *, feed_source: str = "opencti") -> int:
        return self.ingest_iocs(parse_opencti_observables(observables, feed_source=feed_source))

    def enrich_entities(self, entities: list[str]) -> ThreatEnrichmentResult:
        """Look up indicators, correlate campaigns, and identify other internal hosts contacting them."""
        result = ThreatEnrichmentResult()
        seen_ids: set[str] = set()
        for raw in entities:
            val = raw.strip().lower()
            # Also handle canonical prefixes like "domain:evil.example" or "ip:198.51.100.7"
            bare = val.split(":", 1)[1] if ":" in val and not val.count(":") > 1 else val
            for candidate in (val, bare):
                for ioc in self._iocs_by_value.get(candidate, []):
                    if ioc.ioc_id in seen_ids:
                        continue
                    seen_ids.add(ioc.ioc_id)
                    result.matched_iocs.append(ioc)
                    if ioc.campaign:
                        result.campaigns.append(ioc.campaign)
                    if ioc.threat_actor:
                        result.threat_actors.append(ioc.threat_actor)

                    # Campaign correlation via TemporalCyberGraph: find other internal peers touching this IOC
                    if self.cyber_graph is not None:
                        sub = self.cyber_graph.extract_subgraph([candidate], hops=1)
                        for node in sub["nodes"]:
                            if node["node_type"] in {"Endpoint", "User", "IPAddress"}:
                                result.related_internal_entities.append(node["node_id"])

        if result.matched_iocs:
            result.reputation_score = max(ioc.confidence for ioc in result.matched_iocs)
        return result

    def list_all_iocs(self) -> list[NormalizedIOC]:
        return [ioc for bucket in self._iocs_by_value.values() for ioc in bucket]
