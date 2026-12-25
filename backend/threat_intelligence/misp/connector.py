"""MISP event attribute and OpenCTI observable normalizers."""

from __future__ import annotations

from typing import Any

from backend.threat_intelligence.stix.parser import NormalizedIOC


def parse_misp_event(misp_event: dict[str, Any], *, feed_source: str = "misp") -> list[NormalizedIOC]:
    """Normalize MISP Event attributes into VIGILIA NormalizedIOC objects."""
    event_body = misp_event.get("Event", misp_event)
    attributes = event_body.get("Attribute") or []
    campaign = event_body.get("info")
    type_map = {
        "ip-dst": "ip",
        "ip-src": "ip",
        "domain": "domain",
        "hostname": "domain",
        "url": "url",
        "sha256": "sha256",
    }
    out: list[NormalizedIOC] = []
    for attr in attributes:
        attr_type = str(attr.get("type") or "").lower()
        if attr_type not in type_map:
            continue
        val = str(attr.get("value") or "").strip().lower()
        if not val:
            continue
        to_ids = bool(attr.get("to_ids", True))
        out.append(
            NormalizedIOC(
                ioc_id=f"misp_{attr.get('uuid') or attr.get('id') or val}",
                indicator_type=type_map[attr_type],
                value=val,
                confidence=0.8 if to_ids else 0.45,
                feed_source=feed_source,
                campaign=str(campaign) if campaign else None,
                labels=[str(attr.get("category") or "network_activity")],
                description=str(attr.get("comment") or "")[:512],
            )
        )
    return out


def parse_opencti_observables(observables: list[dict[str, Any]], *, feed_source: str = "opencti") -> list[NormalizedIOC]:
    """Normalize OpenCTI GraphQL observable records into NormalizedIOC objects."""
    type_map = {
        "IPv4-Addr": "ip",
        "IPv6-Addr": "ip",
        "Domain-Name": "domain",
        "Url": "url",
        "StixFile": "sha256",
    }
    out: list[NormalizedIOC] = []
    for obs in observables:
        etype = str(obs.get("entity_type") or "")
        if etype not in type_map:
            continue
        val = str(obs.get("observable_value") or obs.get("value") or "").strip().lower()
        if not val:
            continue
        score = float(obs.get("x_opencti_score", 60))
        conf = score / 100.0 if score > 1.0 else score
        out.append(
            NormalizedIOC(
                ioc_id=str(obs.get("standard_id") or obs.get("id") or f"opencti_{val}"),
                indicator_type=type_map[etype],
                value=val,
                confidence=min(max(conf, 0.0), 1.0),
                feed_source=feed_source,
                campaign=obs.get("campaign"),
                threat_actor=obs.get("threat_actor"),
                labels=[str(lbl) for lbl in (obs.get("objectLabel") or [])],
                description=str(obs.get("x_opencti_description") or "")[:512],
            )
        )
    return out
