"""Phase 18: Atomic per-target ExecutionLeaseManager and ExecutionMaturity separation."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any


class ExecutionMaturity(StrEnum):
    """Explicit 4-stage defensive execution maturity ladder (Audit Section 5)."""

    SIMULATED = "SIMULATED"
    ISOLATED_LAB = "ISOLATED_LAB"
    AUTHORIZED_TEST_NETWORK = "AUTHORIZED_TEST_NETWORK"
    PRODUCTION_APPROVED = "PRODUCTION_APPROVED"


@dataclass(frozen=True, slots=True)
class MaturityPromotionRecord:
    """Out-of-band human sign-off required to promote execution maturity beyond ISOLATED_LAB."""

    target_maturity: ExecutionMaturity
    security_approver: str
    operations_approver: str
    change_ticket_id: str
    approved_at: datetime
    allowed_segments: frozenset[str]

    def validate_promotion(self, *, requested_by_agent: bool = False) -> None:
        if requested_by_agent:
            raise PermissionError("Autonomous models or AI agents cannot promote execution maturity.")
        if self.target_maturity in {ExecutionMaturity.AUTHORIZED_TEST_NETWORK, ExecutionMaturity.PRODUCTION_APPROVED}:
            if not self.security_approver or not self.operations_approver or not self.change_ticket_id:
                raise PermissionError(
                    f"Promotion to {self.target_maturity.value} requires dual human sign-off and change ticket."
                )
            if self.security_approver == self.operations_approver:
                raise PermissionError("Dual-control violation: security_approver and operations_approver must differ.")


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
