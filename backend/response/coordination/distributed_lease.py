"""Phase 27: Multi-Process Transactional Distributed Lease Manager with Monotonic Fencing Tokens.

Uses SQLite BEGIN IMMEDIATE transactions (portable across local multi-process tests and mirrors
PostgreSQL SERIALIZABLE/UNIQUE-constraint lease semantics) so separate OS processes competing
for the same target entity achieve strict mutual exclusion and stale-worker fencing rejection.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.response.safety.leases import LeaseConflictError


class StaleFencingTokenError(RuntimeError):
    """Raised when a stale worker attempts to commit an operation with an outdated fencing token."""


@dataclass(frozen=True, slots=True)
class DistributedLease:
    """Authoritative cross-process lease carrying a monotonic fencing token."""

    lease_id: str
    target_entity: str
    action_id: str
    worker_id: str
    fencing_token: int
    acquired_at: datetime
    expires_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "target_entity": self.target_entity,
            "action_id": self.action_id,
            "worker_id": self.worker_id,
            "fencing_token": self.fencing_token,
            "acquired_at": self.acquired_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
        }


class DistributedLeaseManager:
    """Cross-process transactional lease manager with monotonic fencing tokens & TTL expiry."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS distributed_leases (
                    target_entity TEXT PRIMARY KEY,
                    lease_id TEXT NOT NULL,
                    action_id TEXT NOT NULL,
                    worker_id TEXT NOT NULL,
                    fencing_token INTEGER NOT NULL,
                    acquired_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fencing_counter (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_token INTEGER NOT NULL
                )
                """
            )
            conn.execute("INSERT OR IGNORE INTO fencing_counter (id, last_token) VALUES (1, 0);")
            conn.execute("COMMIT;")

    def acquire(
        self,
        *,
        target_entity: str,
        action_id: str,
        worker_id: str = "worker-default",
        lease_seconds: int = 300,
        now: datetime | None = None,
    ) -> DistributedLease:
        """Atomically acquire a distributed lease across OS processes with a new monotonic fencing token."""
        ts = now or datetime.now(UTC)
        exp = ts + timedelta(seconds=max(lease_seconds, 1))
        key = target_entity.strip().lower()
        lease_id = f"dlease_{uuid.uuid4().hex[:12]}"

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT lease_id, action_id, worker_id, fencing_token, acquired_at, expires_at "
                "FROM distributed_leases WHERE target_entity = ?",
                (key,),
            ).fetchone()
            if row is not None:
                existing_exp = datetime.fromisoformat(row[5])
                if ts < existing_exp:
                    if row[1] == action_id:
                        conn.execute("COMMIT;")
                        return DistributedLease(
                            lease_id=row[0],
                            target_entity=key,
                            action_id=row[1],
                            worker_id=row[2],
                            fencing_token=int(row[3]),
                            acquired_at=datetime.fromisoformat(row[4]),
                            expires_at=existing_exp,
                        )
                    conn.execute("ROLLBACK;")
                    raise LeaseConflictError(
                        f"Distributed lease conflict on '{key}': held by action '{row[1]}' (token={row[3]}) "
                        f"until {existing_exp.isoformat()}."
                    )
                # Expired lease -> evict atomically before issuing higher fencing token
                conn.execute("DELETE FROM distributed_leases WHERE target_entity = ?", (key,))

            conn.execute("UPDATE fencing_counter SET last_token = last_token + 1 WHERE id = 1;")
            token = int(conn.execute("SELECT last_token FROM fencing_counter WHERE id = 1;").fetchone()[0])
            conn.execute(
                """
                INSERT INTO distributed_leases
                    (target_entity, lease_id, action_id, worker_id, fencing_token, acquired_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (key, lease_id, action_id, worker_id, token, ts.isoformat(), exp.isoformat()),
            )
            conn.execute("COMMIT;")
            return DistributedLease(
                lease_id=lease_id,
                target_entity=key,
                action_id=action_id,
                worker_id=worker_id,
                fencing_token=token,
                acquired_at=ts,
                expires_at=exp,
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def validate_fencing_token(self, *, target_entity: str, action_id: str, fencing_token: int) -> None:
        """Reject stale workers whose fencing token no longer matches the authoritative lease."""
        key = target_entity.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT action_id, fencing_token, expires_at FROM distributed_leases WHERE target_entity = ?",
                (key,),
            ).fetchone()
            if row is None:
                raise StaleFencingTokenError(f"No active lease for '{key}'; fencing token {fencing_token} invalid.")
            if row[0] != action_id or int(row[1]) != fencing_token:
                raise StaleFencingTokenError(
                    f"Stale fencing token {fencing_token} for '{key}' (active token={row[1]}, action={row[0]})."
                )
            if datetime.now(UTC) >= datetime.fromisoformat(row[2]):
                raise StaleFencingTokenError(f"Lease for '{key}' expired before fencing validation.")

    def release(self, target_entity: str, *, action_id: str | None = None, fencing_token: int | None = None) -> bool:
        key = target_entity.strip().lower()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT action_id, fencing_token FROM distributed_leases WHERE target_entity = ?",
                (key,),
            ).fetchone()
            if row is None:
                conn.execute("COMMIT;")
                return False
            if action_id is not None and row[0] != action_id:
                conn.execute("COMMIT;")
                return False
            if fencing_token is not None and int(row[1]) != fencing_token:
                conn.execute("COMMIT;")
                return False
            conn.execute("DELETE FROM distributed_leases WHERE target_entity = ?", (key,))
            conn.execute("COMMIT;")
            return True
        finally:
            conn.close()

    def active_lease(self, target_entity: str, *, now: datetime | None = None) -> DistributedLease | None:
        ts = now or datetime.now(UTC)
        key = target_entity.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT lease_id, action_id, worker_id, fencing_token, acquired_at, expires_at "
                "FROM distributed_leases WHERE target_entity = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            exp = datetime.fromisoformat(row[5])
            if ts >= exp:
                return None
            return DistributedLease(
                lease_id=row[0],
                target_entity=key,
                action_id=row[1],
                worker_id=row[2],
                fencing_token=int(row[3]),
                acquired_at=datetime.fromisoformat(row[4]),
                expires_at=exp,
            )
