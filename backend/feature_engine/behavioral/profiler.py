"""BehavioralProfiler tracking rolling per-entity baselines and deviation z-scores."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from backend.api.schemas.telemetry import VigiliaEvent


@dataclass(slots=True)
class _WelfordStats:
    """Numerically stable online mean and variance accumulator."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def std(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(self.m2 / (self.count - 1))

    def z_score(self, value: float) -> float:
        if self.count < 5:
            return 0.0
        std = self.std
        if std < 1e-6:
            return 0.0 if abs(value - self.mean) < 1e-6 else min(abs(value - self.mean), 10.0)
        return (value - self.mean) / std


@dataclass(slots=True)
class EntityProfile:
    """Rolling behavioral baseline for a single endpoint, user, server, or service."""

    entity_id: str
    known_destinations: set[str] = field(default_factory=set)
    recent_events: deque[tuple[datetime, str | None, bool]] = field(default_factory=deque)
    bytes_stats: _WelfordStats = field(default_factory=_WelfordStats)
    fanout_stats: _WelfordStats = field(default_factory=_WelfordStats)
    total_events: int = 0
    total_auth_failures: int = 0


@dataclass(frozen=True, slots=True)
class BehavioralFeatures:
    """Behavioral deviation features computed for an incoming event relative to its baseline."""

    entity_id: str
    is_new_destination: float
    window_distinct_destinations: int
    window_event_count: int
    window_failed_auth_count: int
    bytes_z_score: float
    fanout_ratio_vs_baseline: float
    baseline_mature: bool


class BehavioralProfiler:
    """Maintains sliding-window behavioral baselines per entity (Layer 3B)."""

    def __init__(self, *, window_seconds: int = 300, min_baseline_events: int = 5) -> None:
        self.window = timedelta(seconds=window_seconds)
        self.min_baseline_events = min_baseline_events
        self._profiles: dict[str, EntityProfile] = {}

    def get_profile(self, entity_id: str) -> EntityProfile | None:
        return self._profiles.get(entity_id)

    def observe_and_score(self, event: VigiliaEvent) -> BehavioralFeatures:
        """Score event against entity's pre-event baseline, then update baseline online."""
        entity_id = event.source_entity
        profile = self._profiles.get(entity_id)
        if profile is None:
            profile = EntityProfile(entity_id=entity_id)
            self._profiles[entity_id] = profile

        ts = event.timestamp
        cutoff = ts - self.window
        while profile.recent_events and profile.recent_events[0][0] < cutoff:
            profile.recent_events.popleft()

        dst = event.destination_entity
        is_auth_fail = event.event_type == "auth_failure"
        total_bytes = float(event.features.get("bytes_sent", 0) or 0) + float(
            event.features.get("bytes_received", 0) or 0
        )

        # Score against baseline BEFORE incorporating current event (prevents self-masking)
        mature = profile.total_events >= self.min_baseline_events
        is_new_dst = (
            1.0 if (dst is not None and mature and dst not in profile.known_destinations) else 0.0
        )
        bytes_z = profile.bytes_stats.z_score(total_bytes)

        window_dests = {d for _, d, _ in profile.recent_events if d is not None}
        if dst is not None:
            window_dests.add(dst)
        window_fanout = len(window_dests)
        baseline_fanout = max(profile.fanout_stats.mean, 1.0)
        fanout_ratio = float(window_fanout) / baseline_fanout if mature else 1.0

        window_failed_auths = sum(1 for _, _, fail in profile.recent_events if fail) + (
            1 if is_auth_fail else 0
        )

        # Update sliding window always; guard mature baseline stats against burst poisoning (R5)
        is_outlier = mature and (abs(bytes_z) >= 3.0 or (is_new_dst == 1.0 and fanout_ratio >= 2.0))
        profile.recent_events.append((ts, dst, is_auth_fail))
        if not is_outlier:
            if dst is not None:
                profile.known_destinations.add(dst)
            profile.bytes_stats.update(total_bytes)
            profile.fanout_stats.update(float(window_fanout))
        profile.total_events += 1
        if is_auth_fail:
            profile.total_auth_failures += 1

        return BehavioralFeatures(
            entity_id=entity_id,
            is_new_destination=is_new_dst,
            window_distinct_destinations=window_fanout,
            window_event_count=len(profile.recent_events),
            window_failed_auth_count=window_failed_auths,
            bytes_z_score=round(bytes_z, 4),
            fanout_ratio_vs_baseline=round(fanout_ratio, 4),
            baseline_mature=mature,
        )
