"""Phase 27: Single Mandatory ResponseExecutionService governing every Layer 8 defensive action."""

from __future__ import annotations

import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from backend.core.config import AutonomyMode
from backend.core.exceptions import AuthorizationError
from backend.governance.safety.guard import SafetyGuard
from backend.response.coordination.distributed_lease import DistributedLeaseManager
from backend.response.execution.executor import (
    ExecutionReceipt,
    ExecutionStatus,
    LabExecutionAdapter,
    VerificationStatus,
)
from backend.response.planner.planner import ResponseActionPlan
from backend.response.policy_engine.engine import PolicyDecision
from backend.response.runtime.execution_journal import ExecutionIntentJournal, ExecutionLifecycleState
from backend.response.safety.leases import ExecutionMaturity, MaturityPromotionRecord
from backend.response.safety.operational_controls import (
    PersistentApprovalLedger,
    ScopeBoundaryViolationError,
)


class BlockingLabExecutionAdapter(LabExecutionAdapter):
    """Test-ready lab adapter supporting real blocking in-flight execution & concurrent E-Stop interruption."""

    def __init__(self, *, block_timeout_sec: float = 2.0) -> None:
        super().__init__()
        self.block_timeout_sec = block_timeout_sec
        self.execution_started = threading.Event()
        self.allow_finish = threading.Event()
        self.allow_finish.set()  # non-blocking by default until arm_blocking_call() is invoked

    def arm_blocking_call(self) -> None:
        self.execution_started.clear()
        self.allow_finish.clear()

    def execute(
        self,
        plan: ResponseActionPlan,
        *,
        autonomy_mode: AutonomyMode,
        policy_decision: PolicyDecision,
        policy_rule_id: str,
        approved_by: str | None = None,
    ) -> ExecutionReceipt:
        self.execution_started.set()
        self.allow_finish.wait(timeout=self.block_timeout_sec)
        return super().execute(
            plan,
            autonomy_mode=autonomy_mode,
            policy_decision=policy_decision,
            policy_rule_id=policy_rule_id,
            approved_by=approved_by,
        )


class ResponseExecutionService:
    """Single mandatory execution boundary enforcing Maturity Gate, Durable Approval, Distributed Lease,
    Append-Only Intent Journal, Scope Allowlist, In-Flight Emergency Stop, and Crash Reconciliation.
    """

    def __init__(
        self,
        *,
        safety_guard: SafetyGuard,
        adapter: LabExecutionAdapter | None = None,
        runtime_db_path: Path | str | None = None,
        maturity: ExecutionMaturity = ExecutionMaturity.ISOLATED_LAB,
        allowed_segments: set[str] | None = None,
        allowed_target_prefixes: tuple[str, ...] = (),
        worker_id: str | None = None,
        coordination_db_url: str | None = None,
    ) -> None:
        self.safety_guard = safety_guard
        self.adapter = adapter or LabExecutionAdapter()
        if runtime_db_path is None:
            # Default to a unique process-scoped durable SQLite file in temp dir when no DB path configured
            tmp_dir = Path(tempfile.gettempdir()) / "vigilia_runtime"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            runtime_db_path = tmp_dir / f"runtime_{uuid.uuid4().hex[:12]}.sqlite3"
        self.runtime_db_path = Path(runtime_db_path)
        self.runtime_db_path.parent.mkdir(parents=True, exist_ok=True)

        self.maturity = maturity
        self.maturity_history: list[MaturityPromotionRecord] = []
        self.allowed_segments: set[str] | None = (
            {s.lower() for s in allowed_segments} if allowed_segments is not None else None
        )
        self.allowed_target_prefixes = tuple(p.lower() for p in allowed_target_prefixes)
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self.coordination_db_url = coordination_db_url

        if coordination_db_url:
            from backend.response.coordination.postgres_backend import (
                PostgresDistributedLeaseManager,
                PostgresExecutionIntentJournal,
                PostgresPersistentApprovalLedger,
            )

            self.approval_ledger: Any = PostgresPersistentApprovalLedger(coordination_db_url)
            self.lease_manager: Any = PostgresDistributedLeaseManager(coordination_db_url)
            self.intent_journal: Any = PostgresExecutionIntentJournal(coordination_db_url)
        else:
            self.approval_ledger = PersistentApprovalLedger(self.runtime_db_path)
            self.lease_manager = DistributedLeaseManager(self.runtime_db_path)
            self.intent_journal = ExecutionIntentJournal(self.runtime_db_path)

    def promote_maturity(self, record: MaturityPromotionRecord, *, requested_by_agent: bool = False) -> ExecutionMaturity:
        """Promote execution maturity strictly via dual human sign-off (agents/models prohibited)."""
        record.validate_promotion(requested_by_agent=requested_by_agent)
        self.maturity = record.target_maturity
        self.allowed_segments = {s.lower() for s in record.allowed_segments}
        self.maturity_history.append(record)
        return self.maturity

    def _enforce_scope_and_maturity(
        self, plan: ResponseActionPlan, *, required_maturity: ExecutionMaturity | None = None
    ) -> None:
        if required_maturity is not None:
            order = [
                ExecutionMaturity.SIMULATED,
                ExecutionMaturity.ISOLATED_LAB,
                ExecutionMaturity.AUTHORIZED_TEST_NETWORK,
                ExecutionMaturity.PRODUCTION_APPROVED,
            ]
            if order.index(self.maturity) < order.index(required_maturity):
                raise AuthorizationError(
                    f"Maturity gate blocked execution: active maturity '{self.maturity.value}' "
                    f"< required '{required_maturity.value}'."
                )
        if self.allowed_segments is not None and plan.target_segment.lower() not in self.allowed_segments:
            raise ScopeBoundaryViolationError(
                f"Scope gate denied segment '{plan.target_segment}' (allowed={sorted(self.allowed_segments)})."
            )
        if self.allowed_target_prefixes and not plan.target_entity.lower().startswith(self.allowed_target_prefixes):
            raise ScopeBoundaryViolationError(f"Scope gate denied target '{plan.target_entity}' outside permitted prefixes.")

    def execute_authorized_plan(
        self,
        plan: ResponseActionPlan,
        *,
        autonomy_mode: AutonomyMode,
        policy_decision: PolicyDecision,
        policy_rule_id: str,
        policy_version: str = "2.0.0",
        approved_by: str | None = None,
        require_durable_approval_consume: bool = False,
        required_maturity: ExecutionMaturity | None = None,
        simulate_crash_before_commit: bool = False,
    ) -> ExecutionReceipt:
        """Execute a policy-authorized plan through the complete unified durable safety lifecycle."""
        self._enforce_scope_and_maturity(plan, required_maturity=required_maturity)

        # Idempotent replay fast-path (returns original receipt without re-applying side effects)
        if plan.idempotency_key in self.adapter.receipts_by_idempotency:
            return self.adapter.execute(
                plan,
                autonomy_mode=autonomy_mode,
                policy_decision=policy_decision,
                policy_rule_id=policy_rule_id,
                approved_by=approved_by,
            )

        # 1. Persist INTENT_CREATED before any external side effect
        self.intent_journal.create_intent(
            action_id=plan.action_id,
            idempotency_key=plan.idempotency_key,
            target_entity=plan.target_entity,
            action_type=plan.action_type.value,
            maturity_level=self.maturity.value,
        )

        # 2. Consume durable single-use approval in SQLite if human-approved (blocks restart replays!)
        if require_durable_approval_consume:
            self.approval_ledger.record_consumed_approval(
                action_id=plan.action_id,
                plan_digest=plan.compute_digest(),
                policy_version=policy_version,
            )
            self.intent_journal.transition(
                plan.action_id,
                ExecutionLifecycleState.APPROVED,
                detail=f"Durably consumed approval by {approved_by}",
            )

        # 3. Acquire distributed cross-process lease with monotonic fencing token
        lease = self.lease_manager.acquire(
            target_entity=plan.target_entity,
            action_id=plan.action_id,
            worker_id=self.worker_id,
            lease_seconds=min(max(plan.ttl_seconds, 60), 300),
        )
        self.intent_journal.transition(
            plan.action_id,
            ExecutionLifecycleState.LEASED,
            fencing_token=lease.fencing_token,
            detail=f"Acquired distributed lease {lease.lease_id} (token={lease.fencing_token})",
        )

        try:
            # 4. Pre-execution Emergency Stop & fencing-token check
            self.lease_manager.validate_fencing_token(
                target_entity=plan.target_entity,
                action_id=plan.action_id,
                fencing_token=lease.fencing_token,
            )
            if self.safety_guard.is_emergency_stop_active():
                self.intent_journal.transition(
                    plan.action_id,
                    ExecutionLifecycleState.FAILED,
                    detail="Aborted pre-execution: Emergency Stop active",
                )
                raise AuthorizationError("INV-04: Emergency Stop engaged before adapter execution.")

            # Persist rollback metadata BEFORE adapter execution so a brand-new restarted worker
            # can safely revert even when in-memory adapter.receipts_by_id is completely empty!
            self.intent_journal.transition(
                plan.action_id,
                ExecutionLifecycleState.EXECUTING,
                rollback_metadata={
                    "action_type": plan.action_type.value,
                    "target_entity": plan.target_entity,
                    "target_segment": plan.target_segment,
                },
                detail=f"Invoking adapter under maturity={self.maturity.value}",
            )

            # 5. Invoke execution adapter (may block while another thread triggers Emergency Stop!)
            receipt = self.adapter.execute(
                plan,
                autonomy_mode=autonomy_mode,
                policy_decision=policy_decision,
                policy_rule_id=policy_rule_id,
                approved_by=approved_by,
            )
            receipt.maturity_level = self.maturity
            receipt.metadata["fencing_token"] = lease.fencing_token
            receipt.metadata["worker_id"] = self.worker_id

            # 6. Simulate hard crash AFTER adapter execution but BEFORE journal/receipt commit (fault-injection test)
            if simulate_crash_before_commit:
                return receipt

            # 7. Post-execution in-flight Emergency Stop check -> immediate compensating rollback!
            if self.safety_guard.is_emergency_stop_active():
                self.intent_journal.transition(
                    plan.action_id,
                    ExecutionLifecycleState.ROLLBACK_PENDING,
                    detail="In-flight Emergency Stop detected during execution; initiating compensating rollback",
                )
                self.adapter.revert(receipt)
                receipt.verification_result = VerificationStatus.VERIFICATION_INCONCLUSIVE
                self.approval_ledger.persist_receipt(receipt)
                self.intent_journal.transition(
                    plan.action_id,
                    ExecutionLifecycleState.ROLLED_BACK,
                    detail="Compensating rollback completed after in-flight Emergency Stop",
                )
                return receipt

            if receipt.execution_status == ExecutionStatus.FAILED:
                self.approval_ledger.persist_receipt(receipt)
                self.intent_journal.transition(
                    plan.action_id,
                    ExecutionLifecycleState.FAILED,
                    detail=receipt.error_detail or "Adapter execution failed",
                )
                return receipt

            # 8. Commit durable receipt & transition to VERIFICATION_PENDING
            self.approval_ledger.persist_receipt(receipt)
            self.intent_journal.transition(
                plan.action_id,
                ExecutionLifecycleState.VERIFICATION_PENDING,
                rollback_metadata={"rollback_command": receipt.rollback_command, "target": receipt.target_entity},
                detail="Adapter committed; awaiting independent telemetry verification",
            )
            return receipt
        finally:
            if not simulate_crash_before_commit:
                self.lease_manager.release(
                    plan.target_entity,
                    action_id=plan.action_id,
                    fencing_token=lease.fencing_token,
                )

    def record_verification_outcome(self, action_id: str, status: VerificationStatus, *, summary: str) -> None:
        if status == VerificationStatus.VERIFIED_EFFECTIVE:
            self.intent_journal.transition(action_id, ExecutionLifecycleState.COMPLETED, detail=summary)
        elif status == VerificationStatus.FALSE_POSITIVE_ROLLED_BACK:
            self.intent_journal.transition(action_id, ExecutionLifecycleState.ROLLED_BACK, detail=summary)
        else:
            self.intent_journal.transition(
                action_id, ExecutionLifecycleState.RECONCILIATION_REQUIRED, detail=f"{status.value}: {summary}"
            )

    def reconcile_crash_intents(self) -> list[dict[str, Any]]:
        """Restart-safe crash reconciler: reverts active side effects via receipt OR durable journal metadata."""
        reconciled: list[dict[str, Any]] = []
        for intent in self.intent_journal.list_incomplete_intents():
            aid = intent["action_id"]
            target = intent["target_entity"]
            rb_meta = intent.get("rollback_metadata") or {}
            action_type = str(rb_meta.get("action_type") or intent.get("action_type") or "")
            rb_target = str(rb_meta.get("target_entity") or target)
            receipt = self.adapter.receipts_by_id.get(aid)
            recovery_mode = "journal_release_only"
            if receipt is not None and receipt.execution_status == ExecutionStatus.EXECUTED:
                self.adapter.revert(receipt)
                receipt.verification_result = VerificationStatus.VERIFICATION_INCONCLUSIVE
                self.approval_ledger.persist_receipt(receipt)
                recovery_mode = "in_memory_receipt_revert"
            elif action_type and hasattr(self.adapter, "revert_by_metadata"):
                self.adapter.revert_by_metadata(action_type=action_type, target_entity=rb_target)
                recovery_mode = "durable_journal_metadata_revert"
            self.lease_manager.release(target, action_id=aid)
            self.intent_journal.transition(
                aid,
                ExecutionLifecycleState.ROLLED_BACK,
                detail=f"Reconciled incomplete intent after restart ({recovery_mode}); marked ROLLED_BACK",
            )
            reconciled.append(
                {
                    "action_id": aid,
                    "target_entity": target,
                    "previous_state": intent["current_state"],
                    "recovery_mode": recovery_mode,
                }
            )
        return reconciled
