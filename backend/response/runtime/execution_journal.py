"""Phase 27: Durable Append-Only Execution Intent Journal surviving OS process crashes."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any


class ExecutionLifecycleState(StrEnum):
    """Canonical durable state transitions for every Layer 8 defensive action (Phase 27)."""

    INTENT_CREATED = "INTENT_CREATED"
    APPROVED = "APPROVED"
    LEASED = "LEASED"
    EXECUTING = "EXECUTING"
    VERIFICATION_PENDING = "VERIFICATION_PENDING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ROLLBACK_PENDING = "ROLLBACK_PENDING"
    ROLLED_BACK = "ROLLED_BACK"
    RECONCILIATION_REQUIRED = "RECONCILIATION_REQUIRED"


class ExecutionIntentJournal:
    """SQLite-backed append-only intent & state transition journal surviving full OS process crashes."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_intents (
                    action_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL,
                    target_entity TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    maturity_level TEXT NOT NULL,
                    fencing_token INTEGER NOT NULL DEFAULT 0,
                    current_state TEXT NOT NULL,
                    rollback_metadata TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_transitions (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    action_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def create_intent(
        self,
        *,
        action_id: str,
        idempotency_key: str,
        target_entity: str,
        action_type: str,
        maturity_level: str,
        fencing_token: int = 0,
        detail: str = "Intent persisted before execution",
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO execution_intents
                    (action_id, idempotency_key, target_entity, action_type, maturity_level,
                     fencing_token, current_state, rollback_metadata, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, '{}', ?)
                """,
                (
                    action_id,
                    idempotency_key,
                    target_entity,
                    action_type,
                    maturity_level,
                    fencing_token,
                    ExecutionLifecycleState.INTENT_CREATED.value,
                    now_iso,
                ),
            )
            conn.execute(
                "INSERT INTO execution_transitions (action_id, state, detail, recorded_at) VALUES (?, ?, ?, ?)",
                (action_id, ExecutionLifecycleState.INTENT_CREATED.value, detail, now_iso),
            )
            conn.commit()

    def transition(
        self,
        action_id: str,
        state: ExecutionLifecycleState,
        *,
        detail: str = "",
        fencing_token: int | None = None,
        rollback_metadata: dict[str, Any] | None = None,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            if fencing_token is not None:
                conn.execute(
                    "UPDATE execution_intents SET current_state = ?, fencing_token = ?, updated_at = ? WHERE action_id = ?",
                    (state.value, fencing_token, now_iso, action_id),
                )
            elif rollback_metadata is not None:
                conn.execute(
                    "UPDATE execution_intents SET current_state = ?, rollback_metadata = ?, updated_at = ? "
                    "WHERE action_id = ?",
                    (state.value, json.dumps(rollback_metadata), now_iso, action_id),
                )
            else:
                conn.execute(
                    "UPDATE execution_intents SET current_state = ?, updated_at = ? WHERE action_id = ?",
                    (state.value, now_iso, action_id),
                )
            conn.execute(
                "INSERT INTO execution_transitions (action_id, state, detail, recorded_at) VALUES (?, ?, ?, ?)",
                (action_id, state.value, detail, now_iso),
            )
            conn.commit()

    def get_intent(self, action_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT action_id, idempotency_key, target_entity, action_type, maturity_level, "
                "fencing_token, current_state, rollback_metadata, updated_at "
                "FROM execution_intents WHERE action_id = ?",
                (action_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "action_id": row[0],
                "idempotency_key": row[1],
                "target_entity": row[2],
                "action_type": row[3],
                "maturity_level": row[4],
                "fencing_token": int(row[5]),
                "current_state": row[6],
                "rollback_metadata": json.loads(row[7]),
                "updated_at": row[8],
            }

    def list_incomplete_intents(self) -> list[dict[str, Any]]:
        """Return intents left in EXECUTING / LEASED / RECONCILIATION_REQUIRED after a process crash."""
        incomplete = (
            ExecutionLifecycleState.LEASED.value,
            ExecutionLifecycleState.EXECUTING.value,
            ExecutionLifecycleState.ROLLBACK_PENDING.value,
            ExecutionLifecycleState.RECONCILIATION_REQUIRED.value,
        )
        placeholders = ",".join("?" for _ in incomplete)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT action_id, idempotency_key, target_entity, action_type, maturity_level, "  # noqa: S608
                f"fencing_token, current_state, rollback_metadata, updated_at "
                f"FROM execution_intents WHERE current_state IN ({placeholders})",
                incomplete,
            ).fetchall()
            return [
                {
                    "action_id": r[0],
                    "idempotency_key": r[1],
                    "target_entity": r[2],
                    "action_type": r[3],
                    "maturity_level": r[4],
                    "fencing_token": int(r[5]),
                    "current_state": r[6],
                    "rollback_metadata": json.loads(r[7]),
                    "updated_at": r[8],
                }
                for r in rows
            ]

    def history(self, action_id: str) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT state, detail, recorded_at FROM execution_transitions WHERE action_id = ? ORDER BY seq ASC",
                (action_id,),
            ).fetchall()
            return [{"state": r[0], "detail": r[1], "recorded_at": r[2]} for r in rows]
