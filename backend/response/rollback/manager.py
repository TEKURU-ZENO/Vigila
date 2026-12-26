"""RollbackManager restoring service state on false positives, manual rollback, or TTL expiry."""

from __future__ import annotations

from datetime import UTC, datetime

from backend.core.exceptions import NotFoundError
from backend.response.execution.executor import (
    ExecutionReceipt,
    ExecutionStatus,
    LabExecutionAdapter,
)


class RollbackManager:
    """Executes reversible inverse actions and sweeps expired TTL containments."""

    def __init__(self, adapter: LabExecutionAdapter) -> None:
        self.adapter = adapter

    def rollback_action(self, action_id: str, *, reason: str) -> ExecutionReceipt:
        receipt = self.adapter.receipts_by_id.get(action_id)
        if receipt is None:
            raise NotFoundError(f"Execution receipt '{action_id}' not found.")
        self.adapter.revert(receipt)
        receipt.metadata["rollback_reason"] = reason
        receipt.metadata["rolled_back_at"] = datetime.now(UTC).isoformat()
        return receipt

    def expire_due_actions(self, *, now: datetime | None = None) -> list[str]:
        """Automatically revert and mark EXPIRED any containment past its finite TTL."""
        ts = now or datetime.now(UTC)
        expired_ids: list[str] = []
        for receipt in self.adapter.receipts_by_id.values():
            if receipt.execution_status == ExecutionStatus.EXECUTED and ts >= receipt.expires_at:
                self.adapter.revert(receipt)
                receipt.execution_status = ExecutionStatus.EXPIRED
                expired_ids.append(receipt.action_id)
        return expired_ids
