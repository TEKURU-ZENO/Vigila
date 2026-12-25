"""EvidenceManager preserving immutable SHA-256 checksummed incident evidence bundles."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    """Immutable forensic snapshot preserving source provenance for reproducibility."""

    bundle_id: str
    incident_id: str
    created_at: str
    event_ids: list[str]
    detection_ids: list[str]
    graph_snapshot: dict[str, Any]
    sha256_checksum: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "incident_id": self.incident_id,
            "created_at": self.created_at,
            "event_ids": self.event_ids,
            "detection_ids": self.detection_ids,
            "graph_snapshot": self.graph_snapshot,
            "sha256_checksum": self.sha256_checksum,
        }


class EvidenceManager:
    """Creates and verifies cryptographically hashed investigation evidence bundles."""

    def __init__(self) -> None:
        self._bundles: dict[str, EvidenceBundle] = {}

    def preserve(
        self,
        *,
        incident_id: str,
        event_ids: list[str],
        detection_ids: list[str],
        graph_snapshot: dict[str, Any],
    ) -> EvidenceBundle:
        created_at = datetime.now(UTC).isoformat()
        canonical = json.dumps(
            {
                "incident_id": incident_id,
                "created_at": created_at,
                "event_ids": sorted(set(event_ids)),
                "detection_ids": sorted(set(detection_ids)),
                "graph_snapshot": graph_snapshot,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        checksum = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        bundle = EvidenceBundle(
            bundle_id=f"evb_{checksum[:16]}",
            incident_id=incident_id,
            created_at=created_at,
            event_ids=sorted(set(event_ids)),
            detection_ids=sorted(set(detection_ids)),
            graph_snapshot=graph_snapshot,
            sha256_checksum=checksum,
        )
        self._bundles[incident_id] = bundle
        return bundle

    def get_bundle(self, incident_id: str) -> EvidenceBundle | None:
        return self._bundles.get(incident_id)
