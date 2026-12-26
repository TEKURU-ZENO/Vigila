"""Phase 18: Atomic per-target ExecutionLeaseManager and ExecutionMaturity separation."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any


class ExecutionMaturity(StrEnum):
    """Explicit separation of defensive execution maturity tiers (Audit Section 6.2)."""

    SIMULATED_TWIN = "SIMULATED_TWIN"
    ISOLATED_LAB = "ISOLATED_LAB"
    PRODUCTION_UNCONFIGURED = "PRODUCTION_UNCONFIGURED"


@dataclass(slots=True)
class ExecutionLease:
    """Atomic time-bounded lease preventing overlapping concurrent containment on the same target."""

    lease_id: str
    target_entity: str
    action_id: str
    acquired_at: datetime
    expires_at: datetime
    released: bool = False

    def is_active(self, now: datetime | None = None) -> bool:
        ts = now or datetime.now(UTC)
        return (not self.released) and ts < self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "target_entity": self.target_entity,
            "action_id": self.action_id,
            "acquired_at": self.acquired_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "released": self.released,
        }


class LeaseConflictError(RuntimeError):
    """Raised when an overlapping execution lease already exists for a target entity."""


class ExecutionLeaseManager:
    """Thread-safe atomic execution lease coordinator with stale-lease reconciliation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._leases: dict[str, ExecutionLease] = {}

    def reconcile_expired(self, now: datetime | None = None) -> int:
        ts = now or datetime.now(UTC)
        reconciled = 0
        with self._lock:
            expired_targets = [t for t, lease in self._leases.items() if not lease.is_active(ts)]
            for target in expired_targets:
                self._leases[target].released = True
                del self._leases[target]
                reconciled += 1
        return reconciled

    def acquire(
        self,
        *,
        target_entity: str,
        action_id: str,
        lease_seconds: int = 300,
        now: datetime | None = None,
    ) -> ExecutionLease:
        ts = now or datetime.now(UTC)
        key = target_entity.strip().lower()
        with self._lock:
            existing = self._leases.get(key)
            if existing is not None and existing.is_active(ts):
                if existing.action_id == action_id:
                    return existing
                raise LeaseConflictError(
                    f"Active execution lease '{existing.lease_id}' already held on '{target_entity}' "
                    f"by action '{existing.action_id}' until {existing.expires_at.isoformat()}."
                )
            lease = ExecutionLease(
                lease_id=f"lease_{uuid.uuid4().hex[:12]}",
                target_entity=target_entity,
                action_id=action_id,
                acquired_at=ts,
                expires_at=ts + timedelta(seconds=max(lease_seconds, 1)),
            )
            self._leases[key] = lease
            return lease

    def release(self, target_entity: str, *, action_id: str | None = None) -> bool:
        key = target_entity.strip().lower()
        with self._lock:
            lease = self._leases.get(key)
            if lease is None:
                return False
            if action_id is not None and lease.action_id != action_id:
                return False
            lease.released = True
            del self._leases[key]
            return True

    def active_lease(self, target_entity: str, *, now: datetime | None = None) -> ExecutionLease | None:
        ts = now or datetime.now(UTC)
        key = target_entity.strip().lower()
        with self._lock:
            lease = self._leases.get(key)
            if lease is not None and lease.is_active(ts):
                return lease
            return None
