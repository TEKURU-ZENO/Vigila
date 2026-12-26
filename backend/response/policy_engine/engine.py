"""Phase 10: Deterministic PolicyEngine enforcing MINIMUM/BALANCED/HIGH/CUSTOM modes, INV-01..05, and rate limits."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from backend.core.config import AutonomyMode
from backend.governance.safety.guard import AssetTier, SafetyGuard


class ResponseActionType(StrEnum):
    """Canonical Layer 8 defensive actions."""

    INCREASE_MONITORING = "INCREASE_MONITORING"
    RATE_LIMIT = "RATE_LIMIT"
    BLOCK_IOC = "BLOCK_IOC"
    ISOLATE_ENDPOINT = "ISOLATE_ENDPOINT"
    ESCALATE = "ESCALATE"


LOW_RISK_ACTIONS: frozenset[ResponseActionType] = frozenset(
    {ResponseActionType.INCREASE_MONITORING, ResponseActionType.ESCALATE}
)

CONTAINMENT_ACTIONS: frozenset[ResponseActionType] = frozenset(
    {
        ResponseActionType.RATE_LIMIT,
        ResponseActionType.BLOCK_IOC,
        ResponseActionType.ISOLATE_ENDPOINT,
    }
)


class PolicyDecision(StrEnum):
    ALLOW = "ALLOW"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    DENY = "DENY"


@dataclass(slots=True)
class CustomPolicyRule:
    """User-defined CUSTOM autonomy rule specifying per-action & per-tier permissions."""

    rule_id: str
    action_type: ResponseActionType
    allowed_tiers: set[AssetTier]
    min_confidence: float = 0.80
    min_signals: int = 2
    max_ttl_seconds: int = 1800
    require_approval: bool = False


@dataclass(frozen=True, slots=True)
class PolicyEvaluationResult:
    """Deterministic policy verdict with auditable rule provenance."""

    decision: PolicyDecision
    rule_id: str
    reason: str
    autonomy_mode: AutonomyMode
    requires_high_tier_approver: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "autonomy_mode": self.autonomy_mode.value,
            "requires_high_tier_approver": self.requires_high_tier_approver,
        }


@dataclass
class PolicyEngine:
    """Deterministic Policy Enforcement Engine governing all Layer 8 defensive actions."""

    safety_guard: SafetyGuard
    autonomy_mode: AutonomyMode = AutonomyMode.MINIMUM
    max_auto_actions_per_hour: int = 10
    confidence_floor: float = 0.78
    custom_rules: list[CustomPolicyRule] = field(default_factory=list)
    _action_timestamps: deque[datetime] = field(default_factory=deque)

    def _prune_rate_window(self, now: datetime) -> None:
        cutoff = now - timedelta(hours=1)
        while self._action_timestamps and self._action_timestamps[0] < cutoff:
            self._action_timestamps.popleft()

    def record_automated_execution(self, now: datetime | None = None) -> None:
        ts = now or datetime.now(UTC)
        self._prune_rate_window(ts)
        self._action_timestamps.append(ts)

    def evaluate(
        self,
        *,
        action_type: ResponseActionType,
        target_tier: AssetTier,
        confidence: float,
        corroborating_signals: int,
        ttl_seconds: int,
        human_approved: bool = False,
    ) -> PolicyEvaluationResult:
        """Deterministically decide ALLOW, REQUIRE_APPROVAL, or DENY for a proposed response action."""
        now = datetime.now(UTC)
        self._prune_rate_window(now)

        # INV-04: Global Emergency Stop (fail-closed)
        if self.safety_guard.is_emergency_stop_active():
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                rule_id="INV-04-EMERGENCY-STOP",
                reason="Global Emergency Stop is active (or safety state unreachable).",
                autonomy_mode=self.autonomy_mode,
            )

        # INV-05: Containment actions MUST have a finite bounded TTL
        if action_type in CONTAINMENT_ACTIONS and (ttl_seconds <= 0 or ttl_seconds > 86400):
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                rule_id="INV-05-FINITE-TTL",
                reason="Containment actions require a finite TTL between 1s and 86400s.",
                autonomy_mode=self.autonomy_mode,
            )

        is_high_tier = target_tier in {AssetTier.TIER_0, AssetTier.TIER_1}

        # INV-02: Tier 0 and Tier 1 NEVER auto-contained without explicit human approval
        if action_type in CONTAINMENT_ACTIONS and is_high_tier and not human_approved:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="INV-02-TIER01-GATE",
                reason=f"Containment on {target_tier.value} assets mandates explicit human approval.",
                autonomy_mode=self.autonomy_mode,
                requires_high_tier_approver=True,
            )

        # If already explicitly human-approved, permit execution (still audited & TTL-bounded)
        if human_approved:
            return PolicyEvaluationResult(
                decision=PolicyDecision.ALLOW,
                rule_id="HUMAN-APPROVED",
                reason="Explicitly authorized by RBAC-verified human approver.",
                autonomy_mode=self.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
            )

        # Rate-limit check for automated actions
        if len(self._action_timestamps) >= self.max_auto_actions_per_hour:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="RATE-LIMIT-EXCEEDED",
                reason=f"Hourly automated action limit ({self.max_auto_actions_per_hour}/hr) reached; escalating.",
                autonomy_mode=self.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
            )

        # Mode 1: MINIMUM (Advisory) — human executes/approves everything
        if self.autonomy_mode == AutonomyMode.MINIMUM:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="MODE-MINIMUM-ADVISORY",
                reason="MINIMUM (Advisory) mode requires human approval for all response actions.",
                autonomy_mode=self.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
            )

        # Low-risk actions auto-allowed under BALANCED / HIGH
        if action_type in LOW_RISK_ACTIONS and self.autonomy_mode in {
            AutonomyMode.BALANCED,
            AutonomyMode.HIGH,
        }:
            return PolicyEvaluationResult(
                decision=PolicyDecision.ALLOW,
                rule_id=f"MODE-{self.autonomy_mode.value}-LOW-RISK",
                reason="Low-risk telemetry/escalation action authorized automatically.",
                autonomy_mode=self.autonomy_mode,
            )

        # Mode 2: BALANCED — containment always requires human approval
        if self.autonomy_mode == AutonomyMode.BALANCED:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="MODE-BALANCED-CONTAINMENT-GATE",
                reason="BALANCED mode requires human approval before containment.",
                autonomy_mode=self.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
            )

        # INV-03: No single-signal automated containment
        if action_type in CONTAINMENT_ACTIONS and corroborating_signals < 2:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="INV-03-MULTI-SIGNAL",
                reason="Automated containment requires >= 2 corroborating signals; escalating.",
                autonomy_mode=self.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
            )

        # Mode 3: HIGH — policy-bounded Tier 2/3 containment above confidence floor
        if self.autonomy_mode == AutonomyMode.HIGH:
            if confidence >= self.confidence_floor and target_tier in {AssetTier.TIER_2, AssetTier.TIER_3}:
                return PolicyEvaluationResult(
                    decision=PolicyDecision.ALLOW,
                    rule_id="MODE-HIGH-BOUNDED-CONTAINMENT",
                    reason=(
                        f"Authorized bounded containment on {target_tier.value} "
                        f"(conf={confidence:.2f}, signals={corroborating_signals})."
                    ),
                    autonomy_mode=self.autonomy_mode,
                )
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="MODE-HIGH-CONFIDENCE-ESCALATION",
                reason=f"Confidence ({confidence:.2f}) below floor ({self.confidence_floor:.2f}); escalating.",
                autonomy_mode=self.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
            )

        # Mode 4: CUSTOM — match explicit user-defined policy rules
        for rule in self.custom_rules:
            if rule.action_type == action_type and target_tier in rule.allowed_tiers:
                if (
                    not rule.require_approval
                    and confidence >= rule.min_confidence
                    and corroborating_signals >= rule.min_signals
                    and ttl_seconds <= rule.max_ttl_seconds
                ):
                    return PolicyEvaluationResult(
                        decision=PolicyDecision.ALLOW,
                        rule_id=rule.rule_id,
                        reason=f"Matched custom policy rule '{rule.rule_id}'.",
                        autonomy_mode=self.autonomy_mode,
                    )
                return PolicyEvaluationResult(
                    decision=PolicyDecision.REQUIRE_APPROVAL,
                    rule_id=rule.rule_id,
                    reason=f"Custom rule '{rule.rule_id}' requires approval or threshold not met.",
                    autonomy_mode=self.autonomy_mode,
                    requires_high_tier_approver=is_high_tier,
                )

        return PolicyEvaluationResult(
            decision=PolicyDecision.REQUIRE_APPROVAL,
            rule_id="MODE-CUSTOM-DEFAULT-ESCALATE",
            reason="No matching auto-allow custom rule; defaulting safely to human approval.",
            autonomy_mode=self.autonomy_mode,
            requires_high_tier_approver=is_high_tier,
        )
