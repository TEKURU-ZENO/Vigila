"""Sliding-window telemetry deduplication engine backed by RedisStateStore."""

from __future__ import annotations

import hashlib
import json

from backend.api.schemas.telemetry import VigiliaEvent
from backend.storage.redis.client import RedisStateStore


class EventDeduplicator:
    """Detects duplicate events within a configurable sliding window without dropping provenance."""

    def __init__(self, redis_store: RedisStateStore, *, window_seconds: int = 300) -> None:
        self._redis = redis_store
        self.window_seconds = window_seconds

    @staticmethod
    def fingerprint(event: VigiliaEvent) -> str:
        """Compute deterministic content/provenance fingerprint for an event."""
        payload = {
            "collector": event.provenance.collector,
            "source_event_id": event.provenance.source_event_id,
            "source_type": event.source_type.value,
            "event_type": event.event_type,
            "source_entity": event.source_entity,
            "destination_entity": event.destination_entity,
            "timestamp": event.timestamp.replace(microsecond=0).isoformat(),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def is_duplicate(self, event: VigiliaEvent) -> bool:
        """Return True if an identical event fingerprint was already seen in the window."""
        fp = self.fingerprint(event)
        key = f"vigilia:dedup:{fp}"
        inserted = self._redis.set_if_absent(key, event.event_id, ttl_seconds=self.window_seconds)
        return not inserted
