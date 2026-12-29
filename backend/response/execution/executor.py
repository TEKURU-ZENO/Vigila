"""Lab Execution Adapters with idempotency enforcement, finite TTL expiry, and immutable receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from backend.core.config import AutonomyMode
from backend.response.planner.planner import ResponseActionPlan
from backend.response.policy_engine.engine import PolicyDecision, ResponseActionType
from backend.response.safety.leases import ExecutionMaturity


class ExecutionStatus(StrEnum):
    PENDING = "PENDING"
    EXECUTED = "EXECUTED"
    FAILED = "FAILED"
    ROLLED_BACK = "ROLLED_BACK"
    EXPIRED = "EXPIRED"


class VerificationStatus(StrEnum):
    PENDING = "PENDING"
    VERIFIED_EFFECTIVE = "VERIFIED_EFFECTIVE"
    VERIFICATION_INCONCLUSIVE = "VERIFICATION_INCONCLUSIVE"
    INEFFECTIVE_ESCALATED = "INEFFECTIVE_ESCALATED"
    FALSE_POSITIVE_ROLLED_BACK = "FALSE_POSITIVE_ROLLED_BACK"


@dataclass(slots=True)
class ExecutionReceipt:
    """Canonical Layer 8 Execution Receipt (DATA_DICTIONARY.md Section 7)."""

    action_id: str
    idempotency_key: str
    incident_id: str
    action_type: ResponseActionType
    target_entity: str
    target_asset_tier: str
    autonomy_mode_snapshot: AutonomyMode
    policy_decision: PolicyDecision
    policy_rule_id: str
    ttl_seconds: int
    executed_at: datetime
    expires_at: datetime
    adapter_name: str
    rollback_command: str
    execution_status: ExecutionStatus = ExecutionStatus.EXECUTED
    verification_result: VerificationStatus = VerificationStatus.PENDING
    approved_by: str | None = None
    error_detail: str | None = None
    idempotent_replay: bool = False
    maturity_level: ExecutionMaturity = ExecutionMaturity.ISOLATED_LAB
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "idempotency_key": self.idempotency_key,
            "incident_id": self.incident_id,
            "action_type": self.action_type.value,
            "target_entity": self.target_entity,
            "target_asset_tier": self.target_asset_tier,
            "autonomy_mode_snapshot": self.autonomy_mode_snapshot.value,
            "policy_decision": self.policy_decision.value,
            "policy_rule_id": self.policy_rule_id,
            "ttl_seconds": self.ttl_seconds,
            "executed_at": self.executed_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "adapter_name": self.adapter_name,
            "maturity_level": self.maturity_level.value,
            "rollback_command": self.rollback_command,
            "execution_status": self.execution_status.value,
            "verification_result": self.verification_result.value,
            "approved_by": self.approved_by,
            "error_detail": self.error_detail,
            "idempotent_replay": self.idempotent_replay,
        }


class LabExecutionAdapter:
    """Isolated lab execution state (ExecutionMaturity.ISOLATED_LAB — NOT production enforcement)."""

    maturity_level: ExecutionMaturity = ExecutionMaturity.ISOLATED_LAB

    def __init__(self) -> None:
        self.blocked_iocs: dict[str, datetime] = {}
        self.rate_limited_targets: dict[str, datetime] = {}
        self.isolated_endpoints: dict[str, datetime] = {}
        self.boosted_monitoring: set[str] = set()
        self.receipts_by_id: dict[str, ExecutionReceipt] = {}
        self.receipts_by_idempotency: dict[str, ExecutionReceipt] = {}
        self._fail_next_action: bool = False

    def simulate_next_failure(self) -> None:
        """Test helper to exercise partial execution failure handling."""
        self._fail_next_action = True

    def execute(
        self,
        plan: ResponseActionPlan,
        *,
        autonomy_mode: AutonomyMode,
        policy_decision: PolicyDecision,
        policy_rule_id: str,
        approved_by: str | None = None,
    ) -> ExecutionReceipt:
        """Execute an authorized action idempotently and return its ExecutionReceipt."""
        # Idempotency check: replaying same key returns original receipt without re-applying
        existing = self.receipts_by_idempotency.get(plan.idempotency_key)
        if existing is not None:
            replay = ExecutionReceipt(
                action_id=existing.action_id,
                idempotency_key=existing.idempotency_key,
                incident_id=existing.incident_id,
                action_type=existing.action_type,
                target_entity=existing.target_entity,
                target_asset_tier=existing.target_asset_tier,
                autonomy_mode_snapshot=existing.autonomy_mode_snapshot,
                policy_decision=existing.policy_decision,
                policy_rule_id=existing.policy_rule_id,
                ttl_seconds=existing.ttl_seconds,
                executed_at=existing.executed_at,
                expires_at=existing.expires_at,
                adapter_name=existing.adapter_name,
                rollback_command=existing.rollback_command,
                execution_status=existing.execution_status,
                verification_result=existing.verification_result,
                approved_by=existing.approved_by,
                idempotent_replay=True,
            )
            return replay

        now = datetime.now(UTC)
        expires = now + timedelta(seconds=max(plan.ttl_seconds, 60))
        adapter_map = {
            ResponseActionType.BLOCK_IOC: ("lab_firewall_adapter", f"firewall.unblock('{plan.target_entity}')"),
            ResponseActionType.RATE_LIMIT: ("lab_ratelimit_adapter", f"ratelimit.remove('{plan.target_entity}')"),
            ResponseActionType.ISOLATE_ENDPOINT: ("lab_edr_isolation_adapter", f"edr.unisolate('{plan.target_entity}')"),
            ResponseActionType.INCREASE_MONITORING: ("lab_telemetry_adapter", f"telemetry.reset('{plan.target_entity}')"),
            ResponseActionType.ESCALATE: ("soc_escalation_adapter", "noop"),
        }
        adapter_name, rollback_cmd = adapter_map[plan.action_type]

        if self._fail_next_action:
            self._fail_next_action = False
            receipt = ExecutionReceipt(
                action_id=plan.action_id,
                idempotency_key=plan.idempotency_key,
                incident_id=plan.incident_id,
                action_type=plan.action_type,
                target_entity=plan.target_entity,
                target_asset_tier=plan.target_asset_tier.value,
                autonomy_mode_snapshot=autonomy_mode,
                policy_decision=policy_decision,
                policy_rule_id=policy_rule_id,
                ttl_seconds=plan.ttl_seconds,
                executed_at=now,
                expires_at=expires,
                adapter_name=adapter_name,
                rollback_command=rollback_cmd,
                execution_status=ExecutionStatus.FAILED,
                verification_result=VerificationStatus.INEFFECTIVE_ESCALATED,
                approved_by=approved_by,
                error_detail="Simulated adapter execution timeout (partial failure).",
            )
            self.receipts_by_id[receipt.action_id] = receipt
            return receipt

        if plan.action_type == ResponseActionType.BLOCK_IOC:
            self.blocked_iocs[plan.target_entity] = expires
        elif plan.action_type == ResponseActionType.RATE_LIMIT:
            self.rate_limited_targets[plan.target_entity] = expires
        elif plan.action_type == ResponseActionType.ISOLATE_ENDPOINT:
            self.isolated_endpoints[plan.target_entity] = expires
        elif plan.action_type == ResponseActionType.INCREASE_MONITORING:
            self.boosted_monitoring.add(plan.target_entity)

        receipt = ExecutionReceipt(
            action_id=plan.action_id,
            idempotency_key=plan.idempotency_key,
            incident_id=plan.incident_id,
            action_type=plan.action_type,
            target_entity=plan.target_entity,
            target_asset_tier=plan.target_asset_tier.value,
            autonomy_mode_snapshot=autonomy_mode,
            policy_decision=policy_decision,
            policy_rule_id=policy_rule_id,
            ttl_seconds=plan.ttl_seconds,
            executed_at=now,
            expires_at=expires,
            adapter_name=adapter_name,
            rollback_command=rollback_cmd,
            execution_status=ExecutionStatus.EXECUTED,
            verification_result=VerificationStatus.PENDING,
            approved_by=approved_by,
        )
        self.receipts_by_id[receipt.action_id] = receipt
        self.receipts_by_idempotency[receipt.idempotency_key] = receipt
        return receipt

    def revert(self, receipt: ExecutionReceipt) -> bool:
        """Apply inverse adapter action to cleanly restore service connectivity."""
        target = receipt.target_entity
        if receipt.action_type == ResponseActionType.BLOCK_IOC:
            self.blocked_iocs.pop(target, None)
        elif receipt.action_type == ResponseActionType.RATE_LIMIT:
            self.rate_limited_targets.pop(target, None)
        elif receipt.action_type == ResponseActionType.ISOLATE_ENDPOINT:
            self.isolated_endpoints.pop(target, None)
        elif receipt.action_type == ResponseActionType.INCREASE_MONITORING:
            self.boosted_monitoring.discard(target)
        receipt.execution_status = ExecutionStatus.ROLLED_BACK
        return True

    def revert_by_metadata(self, *, action_type: str, target_entity: str) -> bool:
        """Restart-safe inverse action reconstructed purely from durable intent-journal metadata."""
        if action_type == ResponseActionType.BLOCK_IOC.value:
            self.blocked_iocs.pop(target_entity, None)
        elif action_type == ResponseActionType.RATE_LIMIT.value:
            self.rate_limited_targets.pop(target_entity, None)
        elif action_type == ResponseActionType.ISOLATE_ENDPOINT.value:
            self.isolated_endpoints.pop(target_entity, None)
        elif action_type == ResponseActionType.INCREASE_MONITORING.value:
            self.boosted_monitoring.discard(target_entity)
        return True
