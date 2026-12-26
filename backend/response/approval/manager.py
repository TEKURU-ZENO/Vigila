"""ApprovalManager enforcing RBAC-gated human approvals for high-impact and supervised actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from backend.core.exceptions import AuthorizationError, NotFoundError, SchemaValidationError
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.governance.safety.guard import AssetTier
from backend.response.planner.planner import ResponseActionPlan


class ApprovalStatus(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    CONSUMED = "CONSUMED"


@dataclass(slots=True)
class ApprovalTicket:
    """Cryptographically digest-bound, expiring, single-use human authorization record."""

    action_id: str
    plan: ResponseActionPlan
    requires_high_tier_approver: bool
    plan_digest: str = ""
    policy_version: str = "2.0.0"
    expires_at: datetime = field(default_factory=lambda: datetime.now(UTC) + timedelta(minutes=15))
    status: ApprovalStatus = ApprovalStatus.PENDING
    consumed: bool = False
    decided_by: str | None = None
    decided_role: str | None = None
    decided_at: datetime | None = None
    justification: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "plan": self.plan.to_dict(),
            "requires_high_tier_approver": self.requires_high_tier_approver,
            "plan_digest": self.plan_digest,
            "policy_version": self.policy_version,
            "expires_at": self.expires_at.isoformat(),
            "status": self.status.value,
            "consumed": self.consumed,
            "decided_by": self.decided_by,
            "decided_role": self.decided_role,
            "decided_at": self.decided_at.isoformat() if self.decided_at else None,
            "justification": self.justification,
        }


class ApprovalManager:
    """Manages HITL approval tickets with RBAC, digest binding, expiry, and replay prevention."""

    def __init__(self) -> None:
        self._tickets: dict[str, ApprovalTicket] = {}

    def submit_for_approval(
        self,
        plan: ResponseActionPlan,
        *,
        requires_high_tier_approver: bool,
        policy_version: str = "2.0.0",
        approval_ttl_seconds: int = 900,
    ) -> ApprovalTicket:
        now = datetime.now(UTC)
        digest = plan.plan_digest or plan.compute_digest()
        plan.plan_digest = digest
        ticket = ApprovalTicket(
            action_id=plan.action_id,
            plan=plan,
            requires_high_tier_approver=requires_high_tier_approver
            or plan.target_asset_tier in {AssetTier.TIER_0, AssetTier.TIER_1},
            plan_digest=digest,
            policy_version=policy_version,
            expires_at=min(plan.expires_at, now + timedelta(seconds=max(approval_ttl_seconds, 1))),
        )
        self._tickets[plan.action_id] = ticket
        return ticket

    def decide(
        self,
        action_id: str,
        *,
        principal: AuthenticatedPrincipal,
        approve: bool,
        justification: str,
        now: datetime | None = None,
    ) -> ApprovalTicket:
        ticket = self._tickets.get(action_id)
        if ticket is None:
            raise NotFoundError(f"Approval ticket '{action_id}' not found.")

        ts = now or datetime.now(UTC)
        if ticket.consumed or ticket.status != ApprovalStatus.PENDING:
            raise SchemaValidationError(
                f"Approval ticket '{action_id}' cannot be re-decided "
                f"(status={ticket.status.value}, consumed={ticket.consumed})."
            )
        if ts > ticket.expires_at:
            ticket.status = ApprovalStatus.EXPIRED
            raise SchemaValidationError(f"Approval ticket '{action_id}' expired at {ticket.expires_at.isoformat()}.")

        required_perm = (
            Permission.APPROVE_CONTAINMENT_HIGH if ticket.requires_high_tier_approver else Permission.APPROVE_CONTAINMENT_LOW
        )
        if not principal.has_permission(required_perm):
            raise AuthorizationError(
                f"Role '{principal.role.value}' lacks '{required_perm.value}' to approve action on "
                f"{ticket.plan.target_asset_tier.value}."
            )

        ticket.status = ApprovalStatus.APPROVED if approve else ApprovalStatus.REJECTED
        ticket.decided_by = principal.username
        ticket.decided_role = principal.role.value
        ticket.decided_at = ts
        ticket.justification = justification
        return ticket

    def verify_and_consume(
        self,
        action_id: str,
        *,
        expected_plan_digest: str,
        current_policy_version: str,
        now: datetime | None = None,
    ) -> ApprovalTicket:
        """Separate approval verification boundary preventing replay, expiry, tamper, and policy drift."""
        ticket = self._tickets.get(action_id)
        if ticket is None:
            raise NotFoundError(f"Approval ticket '{action_id}' not found.")
        ts = now or datetime.now(UTC)
        if ticket.consumed:
            raise SchemaValidationError(f"Approval replay rejected: ticket '{action_id}' was already consumed.")
        if ticket.status != ApprovalStatus.APPROVED:
            raise SchemaValidationError(f"Approval ticket '{action_id}' is not APPROVED (status={ticket.status.value}).")
        if ts > ticket.expires_at:
            ticket.status = ApprovalStatus.EXPIRED
            raise SchemaValidationError(f"Approval ticket '{action_id}' expired before execution.")
        if ticket.plan_digest != expected_plan_digest or ticket.plan.compute_digest() != expected_plan_digest:
            raise SchemaValidationError(f"Plan digest mismatch on ticket '{action_id}'; possible plan tampering.")
        if ticket.policy_version != current_policy_version:
            raise SchemaValidationError(
                f"Policy version drift: ticket bound to '{ticket.policy_version}', active is '{current_policy_version}'."
            )
        ticket.consumed = True
        ticket.status = ApprovalStatus.CONSUMED
        return ticket

    def list_pending(self) -> list[ApprovalTicket]:
        return [t for t in self._tickets.values() if t.status == ApprovalStatus.PENDING]

    def get_ticket(self, action_id: str) -> ApprovalTicket | None:
        return self._tickets.get(action_id)
