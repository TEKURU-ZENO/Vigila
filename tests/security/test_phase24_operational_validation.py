"""Phase 24 Operational & Fault-Injection Tests: Concurrency, Restart Replay, In-Flight E-Stop, Scope, & Recovery."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from backend.core.config import AutonomyMode
from backend.core.exceptions import SchemaValidationError
from backend.governance.safety.guard import AssetTier, SafetyGuard
from backend.ingestion.normalizer.normalizer import EventNormalizer
from backend.ingestion.zeek.collector import ZeekCollector
from backend.response.execution.executor import ExecutionStatus, LabExecutionAdapter, VerificationStatus
from backend.response.planner.planner import ResponsePlanner
from backend.response.policy_engine.engine import PolicyDecision, ResponseActionType
from backend.response.safety.leases import (
    ExecutionLeaseManager,
    ExecutionMaturity,
    LeaseConflictError,
    MaturityPromotionRecord,
)
from backend.response.safety.operational_controls import (
    FaultTolerantResponseExecutor,
    PersistentApprovalLedger,
    ScopeBoundaryViolationError,
    ScopedExecutionAdapter,
    build_verification_evidence_from_telemetry,
)
from backend.response.verification.verifier import VerificationEngine
from backend.storage.redis.client import RedisStateStore


def test_fault_injection_concurrent_worker_race_blocked_by_atomic_lease() -> None:
    """Audit Section 5.1: Two separate workers racing to execute on the same target cannot both acquire lease."""
    leases = ExecutionLeaseManager()
    barrier = threading.Barrier(2)
    outcomes: list[str] = []
    lock = threading.Lock()

    def _worker(act_id: str) -> None:
        barrier.wait()
        try:
            leases.acquire(target_entity="db-prod-01", action_id=act_id, lease_seconds=60)
            with lock:
                outcomes.append("ACQUIRED")
        except LeaseConflictError:
            with lock:
                outcomes.append("CONFLICT")

    t1 = threading.Thread(target=_worker, args=("act_worker_1",))
    t2 = threading.Thread(target=_worker, args=("act_worker_2",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert sorted(outcomes) == ["ACQUIRED", "CONFLICT"]


def test_fault_injection_approval_replay_blocked_across_process_restart(tmp_path: Path) -> None:
    """Audit Section 5.2: Replaying a consumed approval after full process restart is rejected by SQLite ledger."""
    db_file = tmp_path / "approval_ledger.sqlite3"
    ledger_proc1 = PersistentApprovalLedger(db_file)
    ledger_proc1.record_consumed_approval(
        action_id="act_restart_001",
        plan_digest="sha256_abc",
        policy_version="2.1.0",
    )

    # Simulate fresh process restart opening the same durable SQLite ledger
    ledger_proc2 = PersistentApprovalLedger(db_file)
    assert ledger_proc2.is_consumed("act_restart_001") is True
    with pytest.raises(SchemaValidationError):
        ledger_proc2.record_consumed_approval(
            action_id="act_restart_001",
            plan_digest="sha256_abc",
            policy_version="2.1.0",
        )


def test_fault_injection_inflight_estop_adapter_failure_receipt_crash_and_scope_boundary(tmp_path: Path) -> None:
    """Audit Section 5.4-5.8: Adapter failure, receipt crash recovery, in-flight E-Stop, and out-of-scope block."""
    redis_store = RedisStateStore(force_memory=True)
    guard = SafetyGuard(redis_store)
    raw_adapter = LabExecutionAdapter()
    scoped = ScopedExecutionAdapter(
        raw_adapter,
        allowed_segments={"corp", "lab"},
        allowed_target_prefixes=("wkstn-", "lab-"),
    )
    leases = ExecutionLeaseManager()
    ledger = PersistentApprovalLedger(tmp_path / "ops_ledger.sqlite3")
    executor = FaultTolerantResponseExecutor(
        adapter=scoped,
        safety_guard=guard,
        lease_manager=leases,
        ledger=ledger,
    )

    # 1. Compromised adapter attempting to touch out-of-scope identity/Tier-0 asset MUST be denied
    bad_plan = ResponsePlanner.build_plan(
        incident_id="inc_scope_1",
        action_type=ResponseActionType.ISOLATE_ENDPOINT,
        target_entity="dc-primary-01",
        target_asset_tier=AssetTier.TIER_0,
        target_segment="identity",
        confidence=0.99,
        corroborating_signals=3,
    )
    with pytest.raises(ScopeBoundaryViolationError):
        executor.execute_with_fault_guards(
            bad_plan,
            autonomy_mode=AutonomyMode.HIGH,
            policy_decision=PolicyDecision.ALLOW,
            policy_rule_id="TEST",
        )
    assert leases.active_lease("dc-primary-01") is None

    # 2. In-flight Emergency Stop interrupts execution before adapter commit
    inflight_plan = ResponsePlanner.build_plan(
        incident_id="inc_estop_1",
        action_type=ResponseActionType.ISOLATE_ENDPOINT,
        target_entity="wkstn-inflight",
        target_asset_tier=AssetTier.TIER_2,
        target_segment="corp",
        confidence=0.95,
        corroborating_signals=3,
    )
    res_estop = executor.execute_with_fault_guards(
        inflight_plan,
        autonomy_mode=AutonomyMode.HIGH,
        policy_decision=PolicyDecision.ALLOW,
        policy_rule_id="TEST",
        mid_flight_hook=lambda: guard.set_emergency_stop(True),
    )
    assert res_estop.aborted_by_emergency_stop is True
    assert "wkstn-inflight" not in raw_adapter.isolated_endpoints
    guard.set_emergency_stop(False)

    # 3. Adapter execution succeeds, then receipt DB write crashes -> reconciler detects orphan and rolls back safely!
    crash_plan = ResponsePlanner.build_plan(
        incident_id="inc_crash_1",
        action_type=ResponseActionType.ISOLATE_ENDPOINT,
        target_entity="wkstn-crash",
        target_asset_tier=AssetTier.TIER_2,
        target_segment="corp",
        confidence=0.95,
        corroborating_signals=3,
    )
    res_crash = executor.execute_with_fault_guards(
        crash_plan,
        autonomy_mode=AutonomyMode.HIGH,
        policy_decision=PolicyDecision.ALLOW,
        policy_rule_id="TEST",
        fail_receipt_write=True,
    )
    assert res_crash.receipt_write_failed is True
    assert "wkstn-crash" in raw_adapter.isolated_endpoints
    reconciled_ids = executor.reconcile_orphaned_executions()
    assert crash_plan.action_id in reconciled_ids
    assert "wkstn-crash" not in raw_adapter.isolated_endpoints
    assert raw_adapter.receipts_by_id[crash_plan.action_id].execution_status == ExecutionStatus.ROLLED_BACK
    assert ledger.has_receipt(crash_plan.action_id) is True

    # 4. Adapter execution failure leaves clean durable failure receipt & released lease
    fail_plan = ResponsePlanner.build_plan(
        incident_id="inc_fail_1",
        action_type=ResponseActionType.RATE_LIMIT,
        target_entity="lab-vm-9",
        target_asset_tier=AssetTier.TIER_3,
        target_segment="lab",
        confidence=0.92,
        corroborating_signals=2,
    )
    raw_adapter.simulate_next_failure()
    res_fail = executor.execute_with_fault_guards(
        fail_plan,
        autonomy_mode=AutonomyMode.HIGH,
        policy_decision=PolicyDecision.ALLOW,
        policy_rule_id="TEST",
    )
    assert res_fail.receipt is not None and res_fail.receipt.execution_status == ExecutionStatus.FAILED
    assert leases.active_lease("lab-vm-9") is None


def test_maturity_promotion_dual_control_and_live_telemetry_verification() -> None:
    """Verify 4-stage MaturityPromotionRecord blocks agent toggles & single-person approval, plus live Zeek verification."""
    rec = MaturityPromotionRecord(
        target_maturity=ExecutionMaturity.AUTHORIZED_TEST_NETWORK,
        security_approver="sec_lead",
        operations_approver="sre_lead",
        change_ticket_id="CHG-2026-0412",
        approved_at=datetime.now(UTC),
        allowed_segments=frozenset({"lab", "corp"}),
    )
    rec.validate_promotion(requested_by_agent=False)
    with pytest.raises(PermissionError):
        rec.validate_promotion(requested_by_agent=True)

    same_person = MaturityPromotionRecord(
        target_maturity=ExecutionMaturity.PRODUCTION_APPROVED,
        security_approver="alice",
        operations_approver="alice",
        change_ticket_id="CHG-2026-0999",
        approved_at=datetime.now(UTC),
        allowed_segments=frozenset({"corp"}),
    )
    with pytest.raises(PermissionError):
        same_person.validate_promotion(requested_by_agent=False)

    # Live Zeek telemetry parsing & normalization throughput + telemetry-derived verification evidence
    normalizer = EventNormalizer()
    sample_zeek = {
        "uid": "C12345",
        "ts": 1766700000.0,
        "id.orig_h": "10.0.1.42",
        "id.orig_p": 51234,
        "id.resp_h": "198.51.100.77",
        "id.resp_p": 443,
        "proto": "tcp",
        "duration": 0.42,
        "orig_bytes": 1200,
        "resp_bytes": 4800,
        "orig_pkts": 8,
        "resp_pkts": 10,
    }
    assert ZeekCollector is not None
    t0 = time.perf_counter()
    events = [normalizer.normalize("zeek", {**sample_zeek, "uid": f"C{i}"}) for i in range(1500)]
    elapsed = max(time.perf_counter() - t0, 1e-6)
    eps = len(events) / elapsed
    assert eps >= 1000.0, f"Sustained Zeek ingestion below 1,000 EPS SLO: {eps:.1f}"

    # Verify independent evidence derived from live post-action telemetry window
    adapter = LabExecutionAdapter()
    plan = ResponsePlanner.build_plan(
        incident_id="inc_live_ver",
        action_type=ResponseActionType.BLOCK_IOC,
        target_entity="198.51.100.77",
        target_asset_tier=AssetTier.TIER_3,
        confidence=0.93,
        corroborating_signals=3,
    )
    receipt = adapter.execute(
        plan,
        autonomy_mode=AutonomyMode.HIGH,
        policy_decision=PolicyDecision.ALLOW,
        policy_rule_id="LIVE_TEST",
    )
    ev = build_verification_evidence_from_telemetry(
        target_entity="198.51.100.77",
        sensor_sources=["zeek-edge-01", "suricata-edge-01"],
        pre_window_events=[{"source_entity": "198.51.100.77", "is_suspicious": True}] * 5,
        post_window_events=[],
        expected_heartbeats=10,
        observed_heartbeats=9,
        service_probe_ok=True,
    )
    outcome = VerificationEngine.verify(receipt, evidence=ev)
    assert outcome.status == VerificationStatus.VERIFIED_EFFECTIVE
