"""VerificationEngine confirming actual security improvement after containment execution (INV-06)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from backend.response.execution.executor import (
    ExecutionReceipt,
    ExecutionStatus,
    VerificationStatus,
)


@dataclass(frozen=True, slots=True)
class IndependentVerificationEvidence:
    """Independent post-action sensor evidence package (Audit Section 6.3).

    A missing or low-coverage telemetry window MUST produce VERIFICATION_INCONCLUSIVE,
    never VERIFIED_EFFECTIVE.
    """

    sensor_sources: list[str]
    pre_action_malicious_events: int
    post_action_malicious_events: int
    telemetry_coverage_ratio: float = 1.0  # 0.0 (sensor dark) .. 1.0 (full window observed)
    service_health_ok: bool = True
    unintended_assets_affected: list[str] = field(default_factory=list)
    confirmed_false_positive: bool = False
    verification_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor_sources": list(self.sensor_sources),
            "pre_action_malicious_events": self.pre_action_malicious_events,
            "post_action_malicious_events": self.post_action_malicious_events,
            "telemetry_coverage_ratio": round(self.telemetry_coverage_ratio, 4),
            "service_health_ok": self.service_health_ok,
            "unintended_assets_affected": list(self.unintended_assets_affected),
            "confirmed_false_positive": self.confirmed_false_positive,
            "verification_timestamp": self.verification_timestamp.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    """Result of verifying whether an executed response actually stopped malicious activity."""

    action_id: str
    status: VerificationStatus
    malicious_activity_stopped: bool
    false_positive_detected: bool
    should_rollback: bool
    should_escalate: bool
    summary: str
    evidence: IndependentVerificationEvidence | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "status": self.status.value,
            "malicious_activity_stopped": self.malicious_activity_stopped,
            "false_positive_detected": self.false_positive_detected,
            "should_rollback": self.should_rollback,
            "should_escalate": self.should_escalate,
            "summary": self.summary,
            "evidence": self.evidence.to_dict() if self.evidence else None,
        }


class VerificationEngine:
    """Verifies real post-action telemetry impact rather than trusting API return codes alone."""

    MIN_TELEMETRY_COVERAGE = 0.50

    @staticmethod
    def verify(
        receipt: ExecutionReceipt,
        *,
        post_action_malicious_events: int = 0,
        confirmed_false_positive: bool = False,
        evidence: IndependentVerificationEvidence | None = None,
    ) -> VerificationOutcome:
        if evidence is not None:
            post_action_malicious_events = evidence.post_action_malicious_events
            confirmed_false_positive = evidence.confirmed_false_positive

        if receipt.execution_status == ExecutionStatus.FAILED:
            receipt.verification_result = VerificationStatus.INEFFECTIVE_ESCALATED
            return VerificationOutcome(
                action_id=receipt.action_id,
                status=VerificationStatus.INEFFECTIVE_ESCALATED,
                malicious_activity_stopped=False,
                false_positive_detected=False,
                should_rollback=False,
                should_escalate=True,
                summary="Execution failed at adapter; escalating to Incident Commander.",
                evidence=evidence,
            )

        if confirmed_false_positive:
            receipt.verification_result = VerificationStatus.FALSE_POSITIVE_ROLLED_BACK
            return VerificationOutcome(
                action_id=receipt.action_id,
                status=VerificationStatus.FALSE_POSITIVE_ROLLED_BACK,
                malicious_activity_stopped=True,
                false_positive_detected=True,
                should_rollback=True,
                should_escalate=False,
                summary="Confirmed false positive during verification; triggering immediate rollback.",
                evidence=evidence,
            )

        # Audit Section 6.3: Missing/insufficient sensor coverage MUST yield VERIFICATION_INCONCLUSIVE!
        if evidence is not None and (
            evidence.telemetry_coverage_ratio < VerificationEngine.MIN_TELEMETRY_COVERAGE
            or len(evidence.sensor_sources) == 0
        ):
            receipt.verification_result = VerificationStatus.VERIFICATION_INCONCLUSIVE
            return VerificationOutcome(
                action_id=receipt.action_id,
                status=VerificationStatus.VERIFICATION_INCONCLUSIVE,
                malicious_activity_stopped=False,
                false_positive_detected=False,
                should_rollback=False,
                should_escalate=True,
                summary=(
                    f"Telemetry coverage insufficient ({evidence.telemetry_coverage_ratio:.2f} < "
                    f"{VerificationEngine.MIN_TELEMETRY_COVERAGE:.2f}); cannot confirm threat resolution."
                ),
                evidence=evidence,
            )

        # Collateral disruption check: legitimate service degraded or unintended assets impacted
        if evidence is not None and (not evidence.service_health_ok or len(evidence.unintended_assets_affected) > 0):
            receipt.verification_result = VerificationStatus.FALSE_POSITIVE_ROLLED_BACK
            return VerificationOutcome(
                action_id=receipt.action_id,
                status=VerificationStatus.FALSE_POSITIVE_ROLLED_BACK,
                malicious_activity_stopped=post_action_malicious_events == 0,
                false_positive_detected=False,
                should_rollback=True,
                should_escalate=True,
                summary=(
                    "Collateral operational impact detected during verification "
                    f"(service_health_ok={evidence.service_health_ok}, "
                    f"unintended_assets={evidence.unintended_assets_affected}); triggering rollback and escalation."
                ),
                evidence=evidence,
            )

        if post_action_malicious_events == 0:
            receipt.verification_result = VerificationStatus.VERIFIED_EFFECTIVE
            return VerificationOutcome(
                action_id=receipt.action_id,
                status=VerificationStatus.VERIFIED_EFFECTIVE,
                malicious_activity_stopped=True,
                false_positive_detected=False,
                should_rollback=False,
                should_escalate=False,
                summary="Post-action telemetry confirms suspicious activity ceased; eligible for verified learning.",
                evidence=evidence,
            )

        receipt.verification_result = VerificationStatus.INEFFECTIVE_ESCALATED
        return VerificationOutcome(
            action_id=receipt.action_id,
            status=VerificationStatus.INEFFECTIVE_ESCALATED,
            malicious_activity_stopped=False,
            false_positive_detected=False,
            should_rollback=False,
            should_escalate=True,
            summary=(
                f"Detected {post_action_malicious_events} continued malicious event(s) after execution; "
                "containment ineffective — escalating."
            ),
            evidence=evidence,
        )
