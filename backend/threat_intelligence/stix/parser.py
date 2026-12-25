"""STIX 2.1 Bundle parser and TAXII 2.1 collection adapter."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

_STIX_PATTERN_RE = re.compile(
    r"\[\s*(ipv4-addr|ipv6-addr|domain-name|url|file:hashes\.'?SHA-256'?):value\s*=\s*'([^']+)'\s*\]"
    r"|\[\s*file:hashes\.'SHA-256'\s*=\s*'([^']+)'\s*\]",
    re.IGNORECASE,
)


@dataclass(slots=True)
class NormalizedIOC:
    """Normalized Threat Intelligence indicator across STIX 2.1, MISP, and OpenCTI."""

    ioc_id: str
    indicator_type: str  # ip | domain | url | sha256
    value: str
    confidence: float  # 0.0 - 1.0
    feed_source: str
    campaign: str | None = None
    threat_actor: str | None = None
    labels: list[str] = field(default_factory=list)
    valid_from: datetime = field(default_factory=lambda: datetime.now(UTC))
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ioc_id": self.ioc_id,
            "indicator_type": self.indicator_type,
            "value": self.value,
            "confidence": round(self.confidence, 4),
            "feed_source": self.feed_source,
            "campaign": self.campaign,
            "threat_actor": self.threat_actor,
            "labels": list(self.labels),
            "valid_from": self.valid_from.isoformat(),
            "description": self.description,
        }


def _map_stix_type(raw_type: str) -> str:
    low = raw_type.lower()
    if "ipv4" in low or "ipv6" in low:
        return "ip"
    if "domain" in low:
        return "domain"
    if "url" in low:
        return "url"
    return "sha256"


def parse_stix_bundle(bundle: dict[str, Any], *, feed_source: str = "stix_2_1") -> list[NormalizedIOC]:
    """Parse a STIX 2.1 Bundle JSON dictionary into NormalizedIOC records."""
    objects = bundle.get("objects") or []
    iocs: list[NormalizedIOC] = []
    for obj in objects:
        if obj.get("type") != "indicator":
            continue
        pattern = str(obj.get("pattern") or "")
        match = _STIX_PATTERN_RE.search(pattern)
        if not match:
            continue
        if match.group(3):
            ind_type, val = "sha256", match.group(3).strip().lower()
        else:
            ind_type = _map_stix_type(match.group(1))
            val = match.group(2).strip().lower()

        raw_conf = float(obj.get("confidence", 70))
        conf = raw_conf / 100.0 if raw_conf > 1.0 else raw_conf
        valid_from_raw = obj.get("valid_from")
        valid_from = (
            datetime.fromisoformat(str(valid_from_raw).replace("Z", "+00:00")) if valid_from_raw else datetime.now(UTC)
        )
        iocs.append(
            NormalizedIOC(
                ioc_id=str(obj.get("id") or f"stix_{ind_type}_{val}"),
                indicator_type=ind_type,
                value=val,
                confidence=min(max(conf, 0.0), 1.0),
                feed_source=feed_source,
                campaign=obj.get("x_vigilia_campaign"),
                threat_actor=obj.get("x_vigilia_actor"),
                labels=[str(lbl) for lbl in (obj.get("labels") or obj.get("indicator_types") or [])],
                valid_from=valid_from,
                description=str(obj.get("description") or obj.get("name") or "")[:512],
            )
        )
    return iocs
