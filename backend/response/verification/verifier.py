"""VerificationEngine confirming actual security improvement after containment execution (INV-06)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.response.execution.executor import (
    ExecutionReceipt,
    ExecutionStatus,
    VerificationStatus,
)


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "status": self.status.value,
            "malicious_activity_stopped": self.malicious_activity_stopped,
            "false_positive_detected": self.false_positive_detected,
            "should_rollback": self.should_rollback,
            "should_escalate": self.should_escalate,
            "summary": self.summary,
        }


class VerificationEngine:
    """Verifies real post-action telemetry impact rather than trusting API return codes alone."""

    @staticmethod
    def verify(
        receipt: ExecutionReceipt,
        *,
        post_action_malicious_events: int,
        confirmed_false_positive: bool = False,
    ) -> VerificationOutcome:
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
        )
