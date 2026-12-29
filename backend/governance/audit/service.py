"""Append-only, cryptographically hash-chained Audit Service."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.metrics import AUDIT_ENTRIES_TOTAL
from backend.storage.postgres.models import AuditLogModel

GENESIS_HASH = "0" * 64
_AUDIT_CHAIN_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class AuditChainVerification:
    """Result of verifying the cryptographic integrity of the audit log."""

    valid: bool
    checked_entries: int
    broken_at_id: int | None = None
    reason: str | None = None


def _compute_entry_hash(
    *,
    prev_hash: str,
    timestamp_iso: str,
    actor: str,
    actor_role: str,
    action: str,
    resource_type: str,
    resource_id: str,
    outcome: str,
    details: dict[str, Any],
) -> str:
    canonical = json.dumps(
        {
            "prev_hash": prev_hash,
            "timestamp": timestamp_iso,
            "actor": actor,
            "actor_role": actor_role,
            "action": action,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "outcome": outcome,
            "details": details,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AuditService:
    """Append-only audit trail with SHA-256 tamper-evident hash chaining."""

    @staticmethod
    def record(
        session: Session,
        *,
        actor: str,
        actor_role: str,
        action: str,
        resource_type: str,
        resource_id: str,
        outcome: str = "SUCCESS",
        details: dict[str, Any] | None = None,
    ) -> AuditLogModel:
        """Append a new immutable entry chained to the latest audit hash (thread- & Postgres-row-lock safe)."""
        payload_details = details or {}
        with _AUDIT_CHAIN_LOCK:
            stmt = select(AuditLogModel).order_by(AuditLogModel.id.desc()).limit(1)
            bind = session.get_bind()
            if bind is not None and bind.dialect.name == "postgresql":
                stmt = stmt.with_for_update()
            latest = session.execute(stmt).scalar_one_or_none()
            prev_hash = latest.entry_hash if latest is not None else GENESIS_HASH

            ts = datetime.now(UTC).replace(microsecond=0)
            ts_iso = ts.isoformat()
            entry_hash = _compute_entry_hash(
                prev_hash=prev_hash,
                timestamp_iso=ts_iso,
                actor=actor,
                actor_role=actor_role,
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                outcome=outcome,
                details=payload_details,
            )

            entry = AuditLogModel(
                timestamp=ts,
                actor=actor,
                actor_role=actor_role,
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                outcome=outcome,
                details_json=payload_details,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
            )
            session.add(entry)
            session.commit()
            session.refresh(entry)
        AUDIT_ENTRIES_TOTAL.labels(action=action).inc()
        return entry

    @staticmethod
    def verify_chain(session: Session) -> AuditChainVerification:
        """Verify every audit record's SHA-256 hash chain from genesis to tip."""
        entries = list(session.execute(select(AuditLogModel).order_by(AuditLogModel.id.asc())).scalars())
        expected_prev = GENESIS_HASH
        for entry in entries:
            if entry.prev_hash != expected_prev:
                return AuditChainVerification(
                    valid=False,
                    checked_entries=len(entries),
                    broken_at_id=entry.id,
                    reason="prev_hash mismatch",
                )
            ts = entry.timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            recomputed = _compute_entry_hash(
                prev_hash=entry.prev_hash,
                timestamp_iso=ts.isoformat(),
                actor=entry.actor,
                actor_role=entry.actor_role,
                action=entry.action,
                resource_type=entry.resource_type,
                resource_id=entry.resource_id,
                outcome=entry.outcome,
                details=entry.details_json,
            )
            if recomputed != entry.entry_hash:
                return AuditChainVerification(
                    valid=False,
                    checked_entries=len(entries),
                    broken_at_id=entry.id,
                    reason="entry_hash tamper detected",
                )
            expected_prev = entry.entry_hash

        return AuditChainVerification(valid=True, checked_entries=len(entries))
