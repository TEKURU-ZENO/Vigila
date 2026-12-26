"""Phase 27 tests: Unified ResponseExecutionService, true blocking in-flight E-Stop, and OS subprocess tests."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from backend.core.config import AutonomyMode
from backend.governance.safety.guard import AssetTier, SafetyGuard
from backend.response.coordination.distributed_lease import (
    DistributedLeaseManager,
    StaleFencingTokenError,
)
from backend.response.execution.executor import ExecutionStatus, LabExecutionAdapter
from backend.response.orchestrator import AutonomousResponseEngine
from backend.response.policy_engine.engine import PolicyEngine, ResponseActionType
from backend.response.runtime.execution_journal import ExecutionLifecycleState
from backend.response.runtime.execution_service import BlockingLabExecutionAdapter
from backend.response.safety.leases import ExecutionMaturity, MaturityPromotionRecord
from backend.response.safety.operational_controls import ScopeBoundaryViolationError
from backend.storage.redis.client import RedisStateStore


def _make_guard() -> SafetyGuard:
    return SafetyGuard(RedisStateStore(force_memory=True))


def test_unified_orchestrator_enforces_journal_fencing_and_scope(tmp_path: Path) -> None:
    """Every normal AutonomousResponseEngine action routes through ResponseExecutionService (zero bypass)."""
    db = tmp_path / "runtime.sqlite3"
    guard = _make_guard()
    policy = PolicyEngine(safety_guard=guard, autonomy_mode=AutonomyMode.HIGH)
    adapter = LabExecutionAdapter()
    engine = AutonomousResponseEngine(
        policy_engine=policy,
        adapter=adapter,
        runtime_db_path=db,
        maturity=ExecutionMaturity.ISOLATED_LAB,
        allowed_segments={"lab-dmz"},
        allowed_target_prefixes=("198.51.100.",),
    )

    # Out-of-scope segment MUST be blocked directly on the main orchestrator path
    with pytest.raises(ScopeBoundaryViolationError):
        engine.propose_and_handle(
            incident_id="inc_scope_fail",
            action_type=ResponseActionType.BLOCK_IOC,
            target_entity="198.51.100.10",
            target_asset_tier=AssetTier.TIER_3,
            confidence=0.95,
            corroborating_signals=3,
            ttl_seconds=300,
            target_segment="prod-payments",
        )

    # In-scope action creates durable intent + monotonic fencing token + persisted receipt
    res = engine.propose_and_handle(
        incident_id="inc_ok",
        action_type=ResponseActionType.BLOCK_IOC,
        target_entity="198.51.100.22",
        target_asset_tier=AssetTier.TIER_3,
        confidence=0.95,
        corroborating_signals=3,
        ttl_seconds=300,
        target_segment="lab-dmz",
    )
    assert res.execution_receipt is not None
    assert res.execution_receipt.metadata["fencing_token"] == 1
    intent = engine.execution_service.intent_journal.get_intent(res.plan.action_id)
    assert intent is not None
    assert intent["current_state"] == ExecutionLifecycleState.VERIFICATION_PENDING.value


def test_dual_control_maturity_promotion_rejects_agent_and_same_signer(tmp_path: Path) -> None:
    guard = _make_guard()
    policy = PolicyEngine(safety_guard=guard, autonomy_mode=AutonomyMode.BALANCED)
    engine = AutonomousResponseEngine(policy_engine=policy, runtime_db_path=tmp_path / "mat.sqlite3")

    rec_agent = MaturityPromotionRecord(
        target_maturity=ExecutionMaturity.AUTHORIZED_TEST_NETWORK,
        security_approver="alice_sec",
        operations_approver="bob_ops",
        change_ticket_id="CHG-2701",
        approved_at=datetime.now(UTC),
        allowed_segments=frozenset({"test-net"}),
    )
    with pytest.raises(PermissionError):
        engine.promote_maturity(rec_agent, requested_by_agent=True)

    rec_same = MaturityPromotionRecord(
        target_maturity=ExecutionMaturity.AUTHORIZED_TEST_NETWORK,
        security_approver="alice_sec",
        operations_approver="alice_sec",
        change_ticket_id="CHG-2702",
        approved_at=datetime.now(UTC),
        allowed_segments=frozenset({"test-net"}),
    )
    with pytest.raises(PermissionError):
        engine.promote_maturity(rec_same, requested_by_agent=False)

    promoted = engine.promote_maturity(rec_agent, requested_by_agent=False)
    assert promoted == ExecutionMaturity.AUTHORIZED_TEST_NETWORK


def test_true_blocking_in_flight_emergency_stop_compensates(tmp_path: Path) -> None:
    """Real multi-threaded blocking adapter: worker is mid-flight when E-Stop engages -> compensating rollback."""
    db = tmp_path / "estop.sqlite3"
    guard = _make_guard()
    policy = PolicyEngine(safety_guard=guard, autonomy_mode=AutonomyMode.HIGH)
    adapter = BlockingLabExecutionAdapter(block_timeout_sec=5.0)
    adapter.arm_blocking_call()

    engine = AutonomousResponseEngine(
        policy_engine=policy,
        adapter=adapter,
        runtime_db_path=db,
        maturity=ExecutionMaturity.ISOLATED_LAB,
    )

    holder: dict[str, object] = {}

    def _worker() -> None:
        holder["result"] = engine.propose_and_handle(
            incident_id="inc_inflight_estop",
            action_type=ResponseActionType.BLOCK_IOC,
            target_entity="203.0.113.99",
            target_asset_tier=AssetTier.TIER_3,
            confidence=0.96,
            corroborating_signals=3,
            ttl_seconds=300,
        )

    t = threading.Thread(target=_worker, daemon=True)
    t.start()

    # Wait until the blocking adapter confirms execution is genuinely in flight
    assert adapter.execution_started.wait(timeout=3.0), "Adapter never entered blocking in-flight state"

    # Engage Emergency Stop from the control thread while the worker is blocked mid-flight!
    guard.set_emergency_stop(True)
    adapter.allow_finish.set()
    t.join(timeout=5.0)
    assert not t.is_alive()

    res = holder["result"]
    assert res.execution_receipt is not None  # type: ignore[attr-defined]
    assert res.execution_receipt.execution_status == ExecutionStatus.ROLLED_BACK  # type: ignore[attr-defined]
    assert "203.0.113.99" not in adapter.blocked_iocs
    intent = engine.execution_service.intent_journal.get_intent(res.plan.action_id)  # type: ignore[attr-defined]
    assert intent is not None and intent["current_state"] == ExecutionLifecycleState.ROLLED_BACK.value


def test_real_os_subprocess_cross_process_lease_and_fencing_token(tmp_path: Path) -> None:
    """Two independent OS Python processes contend for the same SQLite lease & verify stale fencing token rejection."""
    db = tmp_path / "shared_leases.sqlite3"
    mgr_parent = DistributedLeaseManager(db)
    lease1 = mgr_parent.acquire(
        target_entity="host-db-07",
        action_id="act_proc_a",
        worker_id="proc_a",
        lease_seconds=60,
    )
    assert lease1.fencing_token == 1

    # Subprocess B tries to acquire active lease -> MUST fail with LeaseConflictError
    code_conflict = f"""
import json
from datetime import UTC, datetime
from pathlib import Path
from backend.response.coordination.distributed_lease import DistributedLeaseManager, LeaseConflictError
mgr = DistributedLeaseManager(Path({str(db)!r}))
try:
    mgr.acquire(target_entity="host-db-07", action_id="act_proc_b", worker_id="proc_b", lease_seconds=60)
    print(json.dumps({{"status": "UNEXPECTED_ACQUIRE"}}))
except LeaseConflictError as exc:
    print(json.dumps({{"status": "CONFLICT", "msg": str(exc)}}))
"""
    p1 = subprocess.run([sys.executable, "-c", code_conflict], capture_output=True, text=True, check=True)  # noqa: S603
    assert json.loads(p1.stdout.strip())["status"] == "CONFLICT"

    # Release lease1; Subprocess B acquires monotonic fencing_token == 2
    mgr_parent.release("host-db-07", action_id="act_proc_a", fencing_token=lease1.fencing_token)
    code_takeover = f"""
import json
from datetime import UTC, datetime
from pathlib import Path
from backend.response.coordination.distributed_lease import DistributedLeaseManager
mgr = DistributedLeaseManager(Path({str(db)!r}))
l2 = mgr.acquire(target_entity="host-db-07", action_id="act_proc_b", worker_id="proc_b", lease_seconds=60)
print(json.dumps({{"fencing_token": l2.fencing_token}}))
"""
    p2 = subprocess.run([sys.executable, "-c", code_takeover], capture_output=True, text=True, check=True)  # noqa: S603
    assert json.loads(p2.stdout.strip())["fencing_token"] == 2

    # Parent's old fencing_token=1 MUST now raise StaleFencingTokenError
    with pytest.raises(StaleFencingTokenError):
        mgr_parent.validate_fencing_token(
            target_entity="host-db-07",
            action_id="act_proc_a",
            fencing_token=1,
        )


def test_real_os_subprocess_restart_approval_replay_blocked_and_crash_reconciled(tmp_path: Path) -> None:
    """Real OS subprocesses verify: (1) consumed approval cannot be replayed after restart, (2) crash intent reconciled."""
    db = tmp_path / "durable_restart.sqlite3"

    # Subprocess 1: executes human-approved action AND triggers a simulated crash-before-commit on a second action
    code_proc1 = f"""
import json
from datetime import UTC, datetime
from pathlib import Path
from backend.core.config import AutonomyMode
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Role
from backend.governance.safety.guard import AssetTier, SafetyGuard
from backend.response.orchestrator import AutonomousResponseEngine
from backend.response.planner.planner import ResponsePlanner
from backend.response.policy_engine.engine import PolicyDecision, PolicyEngine, ResponseActionType
from backend.storage.redis.client import RedisStateStore

db = Path({str(db)!r})
guard = SafetyGuard(RedisStateStore(force_memory=True))
policy = PolicyEngine(safety_guard=guard, autonomy_mode=AutonomyMode.BALANCED)
engine = AutonomousResponseEngine(policy_engine=policy, runtime_db_path=db)

# 1. Human-approved action consumed durably in SQLite
sub = engine.propose_and_handle(
    incident_id="inc_sub1",
    action_type=ResponseActionType.ISOLATE_ENDPOINT,
    target_entity="lab-host-44",
    target_asset_tier=AssetTier.TIER_3,
    confidence=0.95,
    corroborating_signals=3,
    ttl_seconds=300,
)
assert sub.approval_ticket is not None
principal = AuthenticatedPrincipal(user_id=1, username="lead_a", role=Role.SECURITY_ADMIN)
res = engine.resolve_approval(sub.plan.action_id, principal=principal, approve=True, justification="confirmed C2")
assert res.execution_receipt is not None

# 2. Second action simulates hard worker crash AFTER adapter call BEFORE commit
crash_plan = ResponsePlanner.build_plan(
    incident_id="inc_crash",
    action_type=ResponseActionType.BLOCK_IOC,
    target_entity="198.51.100.88",
    target_asset_tier=AssetTier.TIER_3,
    confidence=0.95,
    corroborating_signals=3,
    ttl_seconds=300,
)
engine.execution_service.execute_authorized_plan(
    crash_plan,
    autonomy_mode=AutonomyMode.HIGH,
    policy_decision=PolicyDecision.ALLOW,
    policy_rule_id="test_crash_rule",
    simulate_crash_before_commit=True,
)
print(json.dumps({{
    "approved_action_id": sub.plan.action_id,
    "approved_digest": sub.plan.compute_digest(),
    "crash_action_id": crash_plan.action_id,
}}))
"""
    p1 = subprocess.run([sys.executable, "-c", code_proc1], capture_output=True, text=True, check=True)  # noqa: S603
    out1 = json.loads(p1.stdout.strip())

    # Subprocess 2 (fresh OS process restart):
    #   (a) Replaying the same approved_action_id MUST fail on durable PersistentApprovalLedger
    #   (b) reconcile_crash_intents() MUST recover the orphaned EXECUTING intent to ROLLED_BACK
    code_proc2 = f"""
import json
from datetime import UTC, datetime
from pathlib import Path
from backend.core.exceptions import SchemaValidationError
from backend.governance.safety.guard import SafetyGuard
from backend.response.runtime.execution_service import ResponseExecutionService
from backend.storage.redis.client import RedisStateStore

db = Path({str(db)!r})
svc = ResponseExecutionService(safety_guard=SafetyGuard(RedisStateStore(force_memory=True)), runtime_db_path=db)

replay_blocked = False
try:
    svc.approval_ledger.record_consumed_approval(
        action_id={out1["approved_action_id"]!r},
        plan_digest={out1["approved_digest"]!r},
        policy_version="2.0.0",
    )
except SchemaValidationError:
    replay_blocked = True

reconciled = svc.reconcile_crash_intents()
final_crash_intent = svc.intent_journal.get_intent({out1["crash_action_id"]!r})
print(json.dumps({{
    "replay_blocked": replay_blocked,
    "reconciled_ids": [r["action_id"] for r in reconciled],
    "crash_final_state": final_crash_intent["current_state"] if final_crash_intent else None,
}}))
"""
    p2 = subprocess.run([sys.executable, "-c", code_proc2], capture_output=True, text=True, check=True)  # noqa: S603
    out2 = json.loads(p2.stdout.strip())
    assert out2["replay_blocked"] is True
    assert out1["crash_action_id"] in out2["reconciled_ids"]
    assert out2["crash_final_state"] == ExecutionLifecycleState.ROLLED_BACK.value
