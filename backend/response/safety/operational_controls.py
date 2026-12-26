"""Phase 24: Persistent Approval Replay Ledger, Scoped Adapter Boundary, Crash Recovery & In-Flight E-Stop."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.config import AutonomyMode
from backend.core.exceptions import AuthorizationError, SchemaValidationError
from backend.governance.safety.guard import SafetyGuard
from backend.response.execution.executor import (
    ExecutionReceipt,
    ExecutionStatus,
    LabExecutionAdapter,
    VerificationStatus,
)
from backend.response.planner.planner import ResponseActionPlan
from backend.response.policy_engine.engine import PolicyDecision
from backend.response.safety.leases import ExecutionLeaseManager
from backend.response.verification.verifier import IndependentVerificationEvidence


class ScopeBoundaryViolationError(AuthorizationError):
    """Raised when an execution adapter attempts to act on an asset outside its assigned scope."""


class PersistentApprovalLedger:
    """SQLite-backed durable ledger preventing approval ticket replay across full process restarts."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS consumed_approvals (
                    action_id TEXT PRIMARY KEY,
                    plan_digest TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    consumed_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_receipts (
                    action_id TEXT PRIMARY KEY,
                    target_entity TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record_consumed_approval(self, *, action_id: str, plan_digest: str, policy_version: str) -> None:
        """Atomically record a consumed approval ticket; raises on replay even after process restart."""
        now_iso = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            try:
                conn.execute(
                    "INSERT INTO consumed_approvals (action_id, plan_digest, policy_version, consumed_at) "
                    "VALUES (?, ?, ?, ?)",
                    (action_id, plan_digest, policy_version, now_iso),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise SchemaValidationError(
                    f"Durable replay protection: approval '{action_id}' was already consumed in persistent ledger."
                ) from exc

    def is_consumed(self, action_id: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM consumed_approvals WHERE action_id = ?",
                (action_id,),
            ).fetchone()
            return row is not None

    def persist_receipt(self, receipt: ExecutionReceipt) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO execution_receipts (action_id, target_entity, action_type, status, recorded_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    receipt.action_id,
                    receipt.target_entity,
                    receipt.action_type.value,
                    receipt.execution_status.value,
                    datetime.now(UTC).isoformat(),
                ),
            )
            conn.commit()

    def has_receipt(self, action_id: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM execution_receipts WHERE action_id = ?",
                (action_id,),
            ).fetchone()
            return row is not None


class ScopedExecutionAdapter:
    """Enforces strict asset/segment allowlist scope so a compromised adapter cannot touch out-of-scope assets."""

    def __init__(
        self,
        inner: LabExecutionAdapter,
        *,
        allowed_segments: set[str],
        allowed_target_prefixes: tuple[str, ...] = (),
    ) -> None:
        self.inner = inner
        self.allowed_segments = {s.lower() for s in allowed_segments}
        self.allowed_target_prefixes = tuple(p.lower() for p in allowed_target_prefixes)

    def _enforce_scope(self, plan: ResponseActionPlan) -> None:
        seg = plan.target_segment.lower()
        if seg not in self.allowed_segments:
            raise ScopeBoundaryViolationError(
                f"Adapter scope violation: segment '{plan.target_segment}' outside allowed {sorted(self.allowed_segments)}."
            )
        if self.allowed_target_prefixes and not plan.target_entity.lower().startswith(self.allowed_target_prefixes):
            raise ScopeBoundaryViolationError(
                f"Adapter scope violation: target '{plan.target_entity}' outside permitted prefixes."
            )

    def execute(
        self,
        plan: ResponseActionPlan,
        *,
        autonomy_mode: AutonomyMode,
        policy_decision: PolicyDecision,
        policy_rule_id: str,
        approved_by: str | None = None,
    ) -> ExecutionReceipt:
        self._enforce_scope(plan)
        return self.inner.execute(
            plan,
            autonomy_mode=autonomy_mode,
            policy_decision=policy_decision,
            policy_rule_id=policy_rule_id,
            approved_by=approved_by,
        )

    def revert(self, receipt: ExecutionReceipt) -> bool:
        return self.inner.revert(receipt)


@dataclass(slots=True)
class FaultTolerantExecutionResult:
    receipt: ExecutionReceipt | None
    aborted_by_emergency_stop: bool = False
    receipt_write_failed: bool = False
    reconciled_rollback: bool = False
    detail: str = ""


class FaultTolerantResponseExecutor:
    """Coordinates atomic lease, in-flight Emergency Stop check, receipt durability, and crash reconciliation."""

    def __init__(
        self,
        *,
        adapter: ScopedExecutionAdapter,
        safety_guard: SafetyGuard,
        lease_manager: ExecutionLeaseManager,
        ledger: PersistentApprovalLedger,
    ) -> None:
        self.adapter = adapter
        self.safety_guard = safety_guard
        self.lease_manager = lease_manager
        self.ledger = ledger

    def execute_with_fault_guards(
        self,
        plan: ResponseActionPlan,
        *,
        autonomy_mode: AutonomyMode,
        policy_decision: PolicyDecision,
        policy_rule_id: str,
        approved_by: str | None = None,
        mid_flight_hook: Callable[[], None] | None = None,
        fail_receipt_write: bool = False,
    ) -> FaultTolerantExecutionResult:
        """Execute with atomic lease, mid-flight Emergency Stop check, and crash-safe receipt handling."""
        self.lease_manager.acquire(
            target_entity=plan.target_entity,
            action_id=plan.action_id,
            lease_seconds=min(max(plan.ttl_seconds, 60), 300),
        )
        try:
            # Optional fault-injection hook simulating an operator engaging Emergency Stop mid-flight
            if mid_flight_hook is not None:
                mid_flight_hook()

            # Re-verify Emergency Stop right before invoking side-effect adapter!
            if self.safety_guard.is_emergency_stop_active():
                return FaultTolerantExecutionResult(
                    receipt=None,
                    aborted_by_emergency_stop=True,
                    detail="In-flight Emergency Stop engaged before adapter commit; action aborted safely.",
                )

            receipt = self.adapter.execute(
                plan,
                autonomy_mode=autonomy_mode,
                policy_decision=policy_decision,
                policy_rule_id=policy_rule_id,
                approved_by=approved_by,
            )

            # Check again immediately after adapter commit (compensating rollback if E-Stop triggered mid-call)
            if self.safety_guard.is_emergency_stop_active():
                self.adapter.revert(receipt)
                return FaultTolerantExecutionResult(
                    receipt=receipt,
                    aborted_by_emergency_stop=True,
                    reconciled_rollback=True,
                    detail="Emergency Stop engaged during execution; compensating rollback applied immediately.",
                )

            if receipt.execution_status == ExecutionStatus.FAILED:
                self.ledger.persist_receipt(receipt)
                return FaultTolerantExecutionResult(
                    receipt=receipt,
                    detail="Adapter execution failed; durable failure receipt recorded and lease released.",
                )

            if fail_receipt_write:
                # Simulate DB write failure AFTER adapter succeeded — leave orphan detectable by reconcile()
                return FaultTolerantExecutionResult(
                    receipt=receipt,
                    receipt_write_failed=True,
                    detail="Adapter succeeded but receipt persistence failed; requires crash reconciliation.",
                )

            self.ledger.persist_receipt(receipt)
            return FaultTolerantExecutionResult(receipt=receipt, detail="Executed and durably persisted.")
        finally:
            self.lease_manager.release(plan.target_entity, action_id=plan.action_id)

    def reconcile_orphaned_executions(self) -> list[str]:
        """Crash-recovery reconciler: detects active lab containments missing durable receipts & rolls back safely."""
        reconciled: list[str] = []
        for action_id, receipt in list(self.adapter.inner.receipts_by_id.items()):
            if receipt.execution_status == ExecutionStatus.EXECUTED and not self.ledger.has_receipt(action_id):
                self.adapter.revert(receipt)
                receipt.verification_result = VerificationStatus.VERIFICATION_INCONCLUSIVE
                self.ledger.persist_receipt(receipt)
                reconciled.append(action_id)
        return reconciled


def build_verification_evidence_from_telemetry(
    *,
    target_entity: str,
    sensor_sources: list[str],
    pre_window_events: list[dict[str, Any]],
    post_window_events: list[dict[str, Any]],
    expected_heartbeats: int,
    observed_heartbeats: int,
    service_probe_ok: bool = True,
) -> IndependentVerificationEvidence:
    """Derive IndependentVerificationEvidence directly from live pre/post sensor telemetry windows."""
    target_l = target_entity.strip().lower()
    pre_mal = sum(
        1
        for e in pre_window_events
        if str(e.get("source_entity", "")).lower() == target_l and bool(e.get("is_suspicious", False))
    )
    post_mal = sum(
        1
        for e in post_window_events
        if str(e.get("source_entity", "")).lower() == target_l and bool(e.get("is_suspicious", False))
    )
    coverage = min(1.0, max(0.0, observed_heartbeats / max(expected_heartbeats, 1)))
    return IndependentVerificationEvidence(
        sensor_sources=list(sensor_sources),
        pre_action_malicious_events=pre_mal,
        post_action_malicious_events=post_mal,
        telemetry_coverage_ratio=coverage,
        service_health_ok=service_probe_ok,
    )
