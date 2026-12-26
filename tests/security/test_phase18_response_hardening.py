"""Phase 18 Security Tests: Approval Digest/Expiry/Replay, Policy Drift, Leases, & VERIFICATION_INCONCLUSIVE."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from backend.core.config import AutonomyMode
from backend.core.exceptions import SchemaValidationError
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Role
from backend.governance.safety.guard import AssetTier, SafetyGuard
from backend.response.approval.manager import ApprovalManager, ApprovalStatus
from backend.response.execution.executor import LabExecutionAdapter, VerificationStatus
from backend.response.orchestrator import AutonomousResponseEngine
from backend.response.planner.planner import ResponsePlanner
from backend.response.policy_engine.engine import PolicyDecision, PolicyEngine, ResponseActionType
from backend.response.safety.leases import ExecutionLeaseManager, ExecutionMaturity, LeaseConflictError
from backend.response.verification.verifier import IndependentVerificationEvidence, VerificationEngine
from backend.storage.redis.client import RedisStateStore


def _commander() -> AuthenticatedPrincipal:
    return AuthenticatedPrincipal(user_id="ic-1", username="ic_lead", role=Role.INCIDENT_COMMANDER)


def test_approval_binding_replay_expiry_and_policy_version_drift() -> None:
    guard = SafetyGuard(RedisStateStore(force_memory=True))
    policy = PolicyEngine(safety_guard=guard, autonomy_mode=AutonomyMode.BALANCED, policy_version="2.0.0")
    engine = AutonomousResponseEngine(policy_engine=policy)

    sub = engine.propose_and_handle(
        incident_id="inc_p18_001",
        action_type=ResponseActionType.ISOLATE_ENDPOINT,
        target_entity="db-core-01",
        target_asset_tier=AssetTier.TIER_1,
        confidence=0.95,
        corroborating_signals=3,
        ttl_seconds=600,
        target_segment="data",
    )
    assert sub.approval_ticket is not None
    action_id = sub.approval_ticket.action_id
    assert sub.approval_ticket.plan_digest == sub.plan.compute_digest()
    assert sub.approval_ticket.policy_version == "2.0.0"

    # Simulate policy version drift between approval request and execution -> MUST DENY!
    policy.policy_version = "2.1.0-changed"
    drifted = engine.resolve_approval(
        action_id, principal=_commander(), approve=True, justification="Attempt after policy drift"
    )
    assert drifted.policy_evaluation.decision == PolicyDecision.DENY
    assert drifted.policy_evaluation.rule_id == "POLICY-VERSION-MISMATCH"
    assert drifted.execution_receipt is None

    # Now test clean approval + single-use replay rejection
    sub2 = engine.propose_and_handle(
        incident_id="inc_p18_002",
        action_type=ResponseActionType.RATE_LIMIT,
        target_entity="wkstn-55",
        target_asset_tier=AssetTier.TIER_2,
        confidence=0.91,
        corroborating_signals=2,
        ttl_seconds=300,
    )
    assert sub2.approval_ticket is not None
    res = engine.resolve_approval(
        sub2.approval_ticket.action_id,
        principal=_commander(),
        approve=True,
        justification="Approved containment",
    )
    assert res.execution_receipt is not None
    assert res.execution_receipt.maturity_level == ExecutionMaturity.ISOLATED_LAB
    assert sub2.approval_ticket.consumed is True
    assert sub2.approval_ticket.status == ApprovalStatus.CONSUMED

    # Replaying the consumed approval ticket MUST fail!
    with pytest.raises(SchemaValidationError):
        engine.approval_manager.verify_and_consume(
            sub2.approval_ticket.action_id,
            expected_plan_digest=sub2.plan.compute_digest(),
            current_policy_version=policy.policy_version,
        )

    # Expired approval ticket MUST fail!
    mgr = ApprovalManager()
    plan_exp = ResponsePlanner.build_plan(
        incident_id="inc_exp",
        action_type=ResponseActionType.BLOCK_IOC,
        target_entity="198.51.100.99",
        target_asset_tier=AssetTier.TIER_3,
        confidence=0.90,
        corroborating_signals=2,
    )
    t_exp = mgr.submit_for_approval(plan_exp, requires_high_tier_approver=False, policy_version="2.0.0")
    t_exp.expires_at = datetime.now(UTC) - timedelta(seconds=5)
    with pytest.raises(SchemaValidationError):
        mgr.decide(t_exp.action_id, principal=_commander(), approve=True, justification="Too late")


def test_atomic_execution_lease_conflict_and_manual_and_segment_quotas() -> None:
    leases = ExecutionLeaseManager()
    lease = leases.acquire(target_entity="host-x", action_id="act_1", lease_seconds=60)
    assert lease.is_active()
    with pytest.raises(LeaseConflictError):
        leases.acquire(target_entity="host-x", action_id="act_2", lease_seconds=60)
    assert leases.release("host-x", action_id="act_1") is True
    # Now second action can acquire cleanly
    lease2 = leases.acquire(target_entity="host-x", action_id="act_2", lease_seconds=60)
    assert lease2.action_id == "act_2"

    # Manual quota & per-segment quota enforcement (Audit Section 6.1)
    policy = PolicyEngine(
        safety_guard=SafetyGuard(RedisStateStore(force_memory=True)),
        autonomy_mode=AutonomyMode.BALANCED,
        max_manual_actions_per_hour=1,
        max_segment_actions_per_hour=2,
    )
    policy.record_manual_execution(segment="corp")
    verdict = policy.evaluate(
        action_type=ResponseActionType.ISOLATE_ENDPOINT,
        target_tier=AssetTier.TIER_2,
        confidence=0.95,
        corroborating_signals=3,
        ttl_seconds=300,
        human_approved=True,
        target_segment="corp",
    )
    assert verdict.decision == PolicyDecision.DENY
    assert verdict.rule_id == "MANUAL-RATE-LIMIT-EXCEEDED"


def test_verification_missing_telemetry_returns_inconclusive_never_resolved() -> None:
    adapter = LabExecutionAdapter()
    plan = ResponsePlanner.build_plan(
        incident_id="inc_ver_001",
        action_type=ResponseActionType.ISOLATE_ENDPOINT,
        target_entity="wkstn-99",
        target_asset_tier=AssetTier.TIER_2,
        confidence=0.92,
        corroborating_signals=3,
    )
    receipt = adapter.execute(
        plan,
        autonomy_mode=AutonomyMode.HIGH,
        policy_decision=PolicyDecision.ALLOW,
        policy_rule_id="MODE-HIGH-BOUNDED-CONTAINMENT",
    )

    # 0 malicious events observed ONLY because sensor coverage dropped to 0.10 -> MUST BE INCONCLUSIVE!
    blind_evidence = IndependentVerificationEvidence(
        sensor_sources=["zeek-sensor-1"],
        pre_action_malicious_events=12,
        post_action_malicious_events=0,
        telemetry_coverage_ratio=0.10,
        service_health_ok=True,
    )
    outcome = VerificationEngine.verify(receipt, evidence=blind_evidence)
    assert outcome.status == VerificationStatus.VERIFICATION_INCONCLUSIVE
    assert outcome.malicious_activity_stopped is False
    assert outcome.should_escalate is True

    # Collateral damage (unintended asset impacted) -> triggers rollback!
    collateral_evidence = IndependentVerificationEvidence(
        sensor_sources=["zeek-sensor-1", "osquery-agent"],
        pre_action_malicious_events=12,
        post_action_malicious_events=0,
        telemetry_coverage_ratio=0.95,
        service_health_ok=False,
        unintended_assets_affected=["billing-api-01"],
    )
    outcome2 = VerificationEngine.verify(receipt, evidence=collateral_evidence)
    assert outcome2.status == VerificationStatus.FALSE_POSITIVE_ROLLED_BACK
    assert outcome2.should_rollback is True
