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
class PolicySnapshot:
    """Immutable policy configuration snapshot bound to evaluations and approvals (Audit Section 6.1)."""

    policy_version: str
    autonomy_mode: AutonomyMode
    max_auto_actions_per_hour: int
    max_manual_actions_per_hour: int
    max_segment_actions_per_hour: int
    confidence_floor: float


@dataclass(frozen=True, slots=True)
class PolicyEvaluationResult:
    """Deterministic policy verdict with auditable rule & policy-version provenance."""

    decision: PolicyDecision
    rule_id: str
    reason: str
    autonomy_mode: AutonomyMode
    requires_high_tier_approver: bool = False
    policy_version: str = "2.0.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "autonomy_mode": self.autonomy_mode.value,
            "requires_high_tier_approver": self.requires_high_tier_approver,
            "policy_version": self.policy_version,
        }


@dataclass
class PolicyEngine:
    """Deterministic Policy Enforcement Engine governing all Layer 8 defensive actions."""

    safety_guard: SafetyGuard
    autonomy_mode: AutonomyMode = AutonomyMode.MINIMUM
    policy_version: str = "2.0.0"
    max_auto_actions_per_hour: int = 10
    max_manual_actions_per_hour: int = 30
    max_segment_actions_per_hour: int = 8
    confidence_floor: float = 0.78
    custom_rules: list[CustomPolicyRule] = field(default_factory=list)
    quota_store: Any | None = None
    _action_timestamps: deque[datetime] = field(default_factory=deque)
    _manual_action_timestamps: deque[datetime] = field(default_factory=deque)
    _segment_timestamps: dict[str, deque[datetime]] = field(default_factory=dict)

    def _quota_counts(self, *, now: datetime, segment: str) -> dict[str, int]:
        if self.quota_store is not None:
            return self.quota_store.counts(now=now, segment=segment)
        return {
            "auto": len(self._action_timestamps),
            "manual": len(self._manual_action_timestamps),
            "segment": len(self._segment_timestamps.get(segment, ())),
        }

    def snapshot(self) -> PolicySnapshot:
        """Return an immutable snapshot of the active policy configuration."""
        return PolicySnapshot(
            policy_version=self.policy_version,
            autonomy_mode=self.autonomy_mode,
            max_auto_actions_per_hour=self.max_auto_actions_per_hour,
            max_manual_actions_per_hour=self.max_manual_actions_per_hour,
            max_segment_actions_per_hour=self.max_segment_actions_per_hour,
            confidence_floor=self.confidence_floor,
        )

    def _prune_rate_window(self, now: datetime) -> None:
        cutoff = now - timedelta(hours=1)
        while self._action_timestamps and self._action_timestamps[0] < cutoff:
            self._action_timestamps.popleft()
        while self._manual_action_timestamps and self._manual_action_timestamps[0] < cutoff:
            self._manual_action_timestamps.popleft()
        for q in self._segment_timestamps.values():
            while q and q[0] < cutoff:
                q.popleft()

    def record_automated_execution(self, now: datetime | None = None, *, segment: str = "default") -> None:
        ts = now or datetime.now(UTC)
        self._prune_rate_window(ts)
        self._action_timestamps.append(ts)
        self._segment_timestamps.setdefault(segment, deque()).append(ts)
        if self.quota_store is not None:
            self.quota_store.record(kind="auto", segment=segment, now=ts)

    def record_manual_execution(self, now: datetime | None = None, *, segment: str = "default") -> None:
        ts = now or datetime.now(UTC)
        self._prune_rate_window(ts)
        self._manual_action_timestamps.append(ts)
        self._segment_timestamps.setdefault(segment, deque()).append(ts)
        if self.quota_store is not None:
            self.quota_store.record(kind="manual", segment=segment, now=ts)

    def evaluate(
        self,
        *,
        action_type: ResponseActionType,
        target_tier: AssetTier,
        confidence: float,
        corroborating_signals: int,
        ttl_seconds: int,
        human_approved: bool = False,
        target_segment: str = "default",
        expected_policy_version: str | None = None,
    ) -> PolicyEvaluationResult:
        """Deterministically decide ALLOW, REQUIRE_APPROVAL, or DENY over an immutable PolicySnapshot."""
        snap = self.snapshot()
        now = datetime.now(UTC)
        self._prune_rate_window(now)

        if expected_policy_version is not None and expected_policy_version != snap.policy_version:
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                rule_id="POLICY-VERSION-MISMATCH",
                reason=(
                    f"Approval bound to policy_version '{expected_policy_version}', "
                    f"but active policy_version is '{snap.policy_version}'; re-approval required."
                ),
                autonomy_mode=snap.autonomy_mode,
                policy_version=snap.policy_version,
            )

        # INV-04: Global Emergency Stop (fail-closed)
        if self.safety_guard.is_emergency_stop_active():
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                rule_id="INV-04-EMERGENCY-STOP",
                reason="Global Emergency Stop is active (or safety state unreachable).",
                autonomy_mode=snap.autonomy_mode,
                policy_version=snap.policy_version,
            )

        # INV-05: Containment actions MUST have a finite bounded TTL
        if action_type in CONTAINMENT_ACTIONS and (ttl_seconds <= 0 or ttl_seconds > 86400):
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY,
                rule_id="INV-05-FINITE-TTL",
                reason="Containment actions require a finite TTL between 1s and 86400s.",
                autonomy_mode=snap.autonomy_mode,
                policy_version=snap.policy_version,
            )

        is_high_tier = target_tier in {AssetTier.TIER_0, AssetTier.TIER_1}

        # Per-segment blast-radius cap applies to containment actions
        qcounts = self._quota_counts(now=now, segment=target_segment)
        seg_count = qcounts["segment"]
        if action_type in CONTAINMENT_ACTIONS and seg_count >= snap.max_segment_actions_per_hour:
            return PolicyEvaluationResult(
                decision=PolicyDecision.DENY if human_approved else PolicyDecision.REQUIRE_APPROVAL,
                rule_id="SEGMENT-RATE-LIMIT-EXCEEDED",
                reason=(
                    f"Segment '{target_segment}' hourly containment cap ({snap.max_segment_actions_per_hour}/hr) reached."
                ),
                autonomy_mode=snap.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
                policy_version=snap.policy_version,
            )

        # INV-02: Tier 0 and Tier 1 NEVER auto-contained without explicit human approval
        if action_type in CONTAINMENT_ACTIONS and is_high_tier and not human_approved:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="INV-02-TIER01-GATE",
                reason=f"Containment on {target_tier.value} assets mandates explicit human approval.",
                autonomy_mode=snap.autonomy_mode,
                requires_high_tier_approver=True,
                policy_version=snap.policy_version,
            )

        # Explicitly human-approved branch still enforces dedicated manual quota (Audit Section 6.1)
        if human_approved:
            if qcounts["manual"] >= snap.max_manual_actions_per_hour:
                return PolicyEvaluationResult(
                    decision=PolicyDecision.DENY,
                    rule_id="MANUAL-RATE-LIMIT-EXCEEDED",
                    reason=(f"Hourly manually-approved action quota ({snap.max_manual_actions_per_hour}/hr) reached."),
                    autonomy_mode=snap.autonomy_mode,
                    requires_high_tier_approver=is_high_tier,
                    policy_version=snap.policy_version,
                )
            return PolicyEvaluationResult(
                decision=PolicyDecision.ALLOW,
                rule_id="HUMAN-APPROVED",
                reason="Explicitly authorized by RBAC-verified human approver.",
                autonomy_mode=snap.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
                policy_version=snap.policy_version,
            )

        # Rate-limit check for automated actions
        if qcounts["auto"] >= snap.max_auto_actions_per_hour:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="RATE-LIMIT-EXCEEDED",
                reason=f"Hourly automated action limit ({snap.max_auto_actions_per_hour}/hr) reached; escalating.",
                autonomy_mode=snap.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
                policy_version=snap.policy_version,
            )

        # Mode 1: MINIMUM (Advisory) — human executes/approves everything
        if snap.autonomy_mode == AutonomyMode.MINIMUM:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="MODE-MINIMUM-ADVISORY",
                reason="MINIMUM (Advisory) mode requires human approval for all response actions.",
                autonomy_mode=snap.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
                policy_version=snap.policy_version,
            )

        # Low-risk actions auto-allowed under BALANCED / HIGH
        if action_type in LOW_RISK_ACTIONS and snap.autonomy_mode in {
            AutonomyMode.BALANCED,
            AutonomyMode.HIGH,
        }:
            return PolicyEvaluationResult(
                decision=PolicyDecision.ALLOW,
                rule_id=f"MODE-{snap.autonomy_mode.value}-LOW-RISK",
                reason="Low-risk telemetry/escalation action authorized automatically.",
                autonomy_mode=snap.autonomy_mode,
                policy_version=snap.policy_version,
            )

        # Mode 2: BALANCED — containment always requires human approval
        if snap.autonomy_mode == AutonomyMode.BALANCED:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="MODE-BALANCED-CONTAINMENT-GATE",
                reason="BALANCED mode requires human approval before containment.",
                autonomy_mode=snap.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
                policy_version=snap.policy_version,
            )

        # INV-03: No single-signal automated containment
        if action_type in CONTAINMENT_ACTIONS and corroborating_signals < 2:
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="INV-03-MULTI-SIGNAL",
                reason="Automated containment requires >= 2 corroborating signals; escalating.",
                autonomy_mode=snap.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
                policy_version=snap.policy_version,
            )

        # Mode 3: HIGH — policy-bounded Tier 2/3 containment above confidence floor
        if snap.autonomy_mode == AutonomyMode.HIGH:
            if confidence >= snap.confidence_floor and target_tier in {AssetTier.TIER_2, AssetTier.TIER_3}:
                return PolicyEvaluationResult(
                    decision=PolicyDecision.ALLOW,
                    rule_id="MODE-HIGH-BOUNDED-CONTAINMENT",
                    reason=(
                        f"Authorized bounded containment on {target_tier.value} "
                        f"(conf={confidence:.2f}, signals={corroborating_signals})."
                    ),
                    autonomy_mode=snap.autonomy_mode,
                    policy_version=snap.policy_version,
                )
            return PolicyEvaluationResult(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id="MODE-HIGH-CONFIDENCE-ESCALATION",
                reason=f"Confidence ({confidence:.2f}) below floor ({snap.confidence_floor:.2f}); escalating.",
                autonomy_mode=snap.autonomy_mode,
                requires_high_tier_approver=is_high_tier,
                policy_version=snap.policy_version,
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
                        autonomy_mode=snap.autonomy_mode,
                        policy_version=snap.policy_version,
                    )
                return PolicyEvaluationResult(
                    decision=PolicyDecision.REQUIRE_APPROVAL,
                    rule_id=rule.rule_id,
                    reason=f"Custom rule '{rule.rule_id}' requires approval or threshold not met.",
                    autonomy_mode=snap.autonomy_mode,
                    requires_high_tier_approver=is_high_tier,
                    policy_version=snap.policy_version,
                )

        return PolicyEvaluationResult(
            decision=PolicyDecision.REQUIRE_APPROVAL,
            rule_id="MODE-CUSTOM-DEFAULT-ESCALATE",
            reason="No matching auto-allow custom rule; defaulting safely to human approval.",
            autonomy_mode=snap.autonomy_mode,
            requires_high_tier_approver=is_high_tier,
            policy_version=snap.policy_version,
        )
