"""ApprovalManager enforcing RBAC-gated human approvals for high-impact and supervised actions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from backend.core.exceptions import AuthorizationError, NotFoundError
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.governance.safety.guard import AssetTier
from backend.response.planner.planner import ResponseActionPlan


class ApprovalStatus(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass(slots=True)
class ApprovalTicket:
    """Pending or resolved human authorization record."""

    action_id: str
    plan: ResponseActionPlan
    requires_high_tier_approver: bool
    status: ApprovalStatus = ApprovalStatus.PENDING
    decided_by: str | None = None
    decided_role: str | None = None
    decided_at: datetime | None = None
    justification: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "plan": self.plan.to_dict(),
            "requires_high_tier_approver": self.requires_high_tier_approver,
            "status": self.status.value,
            "decided_by": self.decided_by,
            "decided_role": self.decided_role,
            "decided_at": self.decided_at.isoformat() if self.decided_at else None,
            "justification": self.justification,
        }


class ApprovalManager:
    """Manages HITL approval tickets with RBAC permission verification."""

    def __init__(self) -> None:
        self._tickets: dict[str, ApprovalTicket] = {}

    def submit_for_approval(
        self,
        plan: ResponseActionPlan,
        *,
        requires_high_tier_approver: bool,
    ) -> ApprovalTicket:
        ticket = ApprovalTicket(
            action_id=plan.action_id,
            plan=plan,
            requires_high_tier_approver=requires_high_tier_approver
            or plan.target_asset_tier in {AssetTier.TIER_0, AssetTier.TIER_1},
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
    ) -> ApprovalTicket:
        ticket = self._tickets.get(action_id)
        if ticket is None:
            raise NotFoundError(f"Approval ticket '{action_id}' not found.")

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
        ticket.decided_at = datetime.now(UTC)
        ticket.justification = justification
        return ticket

    def list_pending(self) -> list[ApprovalTicket]:
        return [t for t in self._tickets.values() if t.status == ApprovalStatus.PENDING]

    def get_ticket(self, action_id: str) -> ApprovalTicket | None:
        return self._tickets.get(action_id)
