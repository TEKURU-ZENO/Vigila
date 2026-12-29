"""PostgreSQL-ready SQLAlchemy 2.x Distributed Lease & Intent Journal Backends (Phase 31 Closure).

Provides production multi-node Kubernetes parity with the SQLite WAL `DistributedLeaseManager`
and `ExecutionIntentJournal` contracts:
  - Uses `SELECT ... FOR UPDATE` row locking on PostgreSQL (graceful fallback on SQLite dialects).
  - Enforces strict `UNIQUE(target_entity)` primary-key mutual exclusion.
  - Issues strictly monotonic `fencing_token` values via a locked counter row (`fencing_counter`).
  - Persists append-only execution state transitions surviving pod restarts and failovers.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Boolean, DateTime, Integer, String, Text, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from backend.core.exceptions import SchemaValidationError
from backend.response.coordination.distributed_lease import DistributedLease, StaleFencingTokenError
from backend.response.runtime.execution_journal import ExecutionLifecycleState
from backend.response.safety.leases import LeaseConflictError


class CoordinationBase(DeclarativeBase):
    """Dedicated SQLAlchemy metadata for response coordination tables."""


class DistributedLeaseModel(CoordinationBase):
    __tablename__ = "vigilia_distributed_leases"

    target_entity: Mapped[str] = mapped_column(String(255), primary_key=True)
    lease_id: Mapped[str] = mapped_column(String(64), nullable=False)
    action_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    worker_id: Mapped[str] = mapped_column(String(128), nullable=False)
    fencing_token: Mapped[int] = mapped_column(Integer, nullable=False)
    acquired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class FencingCounterModel(CoordinationBase):
    __tablename__ = "vigilia_fencing_counter"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    last_token: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class ExecutionIntentModel(CoordinationBase):
    __tablename__ = "vigilia_execution_intents"

    action_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    target_entity: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    maturity_level: Mapped[str] = mapped_column(String(64), nullable=False)
    fencing_token: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    current_state: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    rollback_metadata: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ExecutionTransitionModel(CoordinationBase):
    __tablename__ = "vigilia_execution_transitions"

    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    action_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    state: Mapped[str] = mapped_column(String(64), nullable=False)
    detail: Mapped[str] = mapped_column(Text, nullable=False, default="")
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


def _create_coordination_engine(database_url: str) -> Engine:
    kwargs: dict[str, Any] = {"future": True, "pool_pre_ping": True}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 15.0}
    else:
        kwargs["isolation_level"] = "SERIALIZABLE"
    return create_engine(database_url, **kwargs)


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


class PostgresDistributedLeaseManager:
    """SQLAlchemy transactional lease manager supporting PostgreSQL SERIALIZABLE & SQLite fallback."""

    def __init__(self, database_url: str | None = None, *, engine: Engine | None = None) -> None:
        if engine is None:
            if not database_url:
                raise ValueError("Provide either database_url or engine.")
            engine = _create_coordination_engine(database_url)
        self.engine = engine
        self._is_postgres = self.engine.dialect.name == "postgresql"
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self._init_schema()

    def _init_schema(self) -> None:
        CoordinationBase.metadata.create_all(self.engine)
        with self._session_factory() as session:
            existing = session.get(FencingCounterModel, 1)
            if existing is None:
                session.add(FencingCounterModel(id=1, last_token=0))
                session.commit()

    def acquire(
        self,
        *,
        target_entity: str,
        action_id: str,
        worker_id: str = "worker-default",
        lease_seconds: int = 300,
        now: datetime | None = None,
    ) -> DistributedLease:
        ts = _as_utc(now or datetime.now(UTC))
        exp = ts + timedelta(seconds=max(lease_seconds, 1))
        key = target_entity.strip().lower()
        lease_id = f"dlease_{uuid.uuid4().hex[:12]}"

        with self._session_factory() as session:
            stmt = select(DistributedLeaseModel).where(DistributedLeaseModel.target_entity == key)
            if self._is_postgres:
                stmt = stmt.with_for_update()
            existing = session.execute(stmt).scalar_one_or_none()

            if existing is not None:
                existing_exp = _as_utc(existing.expires_at)
                if ts < existing_exp:
                    if existing.action_id == action_id:
                        return DistributedLease(
                            lease_id=existing.lease_id,
                            target_entity=key,
                            action_id=existing.action_id,
                            worker_id=existing.worker_id,
                            fencing_token=int(existing.fencing_token),
                            acquired_at=_as_utc(existing.acquired_at),
                            expires_at=existing_exp,
                        )
                    raise LeaseConflictError(
                        f"Distributed lease conflict on '{key}': held by action '{existing.action_id}' "
                        f"(token={existing.fencing_token}) until {existing_exp.isoformat()}."
                    )
                session.delete(existing)
                session.flush()

            cnt_stmt = select(FencingCounterModel).where(FencingCounterModel.id == 1)
            if self._is_postgres:
                cnt_stmt = cnt_stmt.with_for_update()
            counter = session.execute(cnt_stmt).scalar_one()
            counter.last_token = int(counter.last_token) + 1
            token = int(counter.last_token)

            row = DistributedLeaseModel(
                target_entity=key,
                lease_id=lease_id,
                action_id=action_id,
                worker_id=worker_id,
                fencing_token=token,
                acquired_at=ts,
                expires_at=exp,
            )
            session.add(row)
            session.commit()
            return DistributedLease(
                lease_id=lease_id,
                target_entity=key,
                action_id=action_id,
                worker_id=worker_id,
                fencing_token=token,
                acquired_at=ts,
                expires_at=exp,
            )

    def validate_fencing_token(self, *, target_entity: str, action_id: str, fencing_token: int) -> None:
        key = target_entity.strip().lower()
        with self._session_factory() as session:
            existing = session.get(DistributedLeaseModel, key)
            if existing is None:
                raise StaleFencingTokenError(
                    f"No active lease for '{key}'; fencing token {fencing_token} is invalid/expired."
                )
            if existing.action_id != action_id or int(existing.fencing_token) != int(fencing_token):
                raise StaleFencingTokenError(
                    f"Stale fencing token {fencing_token} for '{key}' (action '{action_id}'); "
                    f"active holder is '{existing.action_id}' with token {existing.fencing_token}."
                )

    def release(
        self,
        target_entity: str,
        *,
        action_id: str,
        fencing_token: int | None = None,
    ) -> bool:
        key = target_entity.strip().lower()
        with self._session_factory() as session:
            existing = session.get(DistributedLeaseModel, key)
            if existing is None or existing.action_id != action_id:
                return False
            if fencing_token is not None and int(existing.fencing_token) != int(fencing_token):
                return False
            session.delete(existing)
            session.commit()
            return True


class PostgresExecutionIntentJournal:
    """SQLAlchemy append-only execution intent journal mirroring `ExecutionIntentJournal`."""

    TERMINAL_STATES = frozenset(
        {
            ExecutionLifecycleState.COMPLETED.value,
            ExecutionLifecycleState.FAILED.value,
            ExecutionLifecycleState.ROLLED_BACK.value,
        }
    )

    def __init__(self, database_url: str | None = None, *, engine: Engine | None = None) -> None:
        if engine is None:
            if not database_url:
                raise ValueError("Provide either database_url or engine.")
            engine = _create_coordination_engine(database_url)
        self.engine = engine
        self._session_factory: sessionmaker[Session] = sessionmaker(bind=self.engine, expire_on_commit=False)
        CoordinationBase.metadata.create_all(self.engine)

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
        now = datetime.now(UTC)
        with self._session_factory() as session:
            intent = ExecutionIntentModel(
                action_id=action_id,
                idempotency_key=idempotency_key,
                target_entity=target_entity,
                action_type=action_type,
                maturity_level=maturity_level,
                fencing_token=fencing_token,
                current_state=ExecutionLifecycleState.INTENT_CREATED.value,
                rollback_metadata="{}",
                updated_at=now,
            )
            session.merge(intent)
            session.add(
                ExecutionTransitionModel(
                    action_id=action_id,
                    state=ExecutionLifecycleState.INTENT_CREATED.value,
                    detail=detail,
                    recorded_at=now,
                )
            )
            session.commit()

    def transition(
        self,
        action_id: str,
        state: ExecutionLifecycleState,
        *,
        detail: str = "",
        fencing_token: int | None = None,
        rollback_metadata: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(UTC)
        with self._session_factory() as session:
            intent = session.get(ExecutionIntentModel, action_id)
            if intent is not None:
                intent.current_state = state.value
                intent.updated_at = now
                if fencing_token is not None:
                    intent.fencing_token = int(fencing_token)
                if rollback_metadata is not None:
                    intent.rollback_metadata = json.dumps(rollback_metadata)
            session.add(
                ExecutionTransitionModel(
                    action_id=action_id,
                    state=state.value,
                    detail=detail,
                    recorded_at=now,
                )
            )
            session.commit()

    def get_intent(self, action_id: str) -> dict[str, Any] | None:
        with self._session_factory() as session:
            intent = session.get(ExecutionIntentModel, action_id)
            if intent is None:
                return None
            tx_rows = (
                session.execute(
                    select(ExecutionTransitionModel)
                    .where(ExecutionTransitionModel.action_id == action_id)
                    .order_by(ExecutionTransitionModel.seq.asc())
                )
                .scalars()
                .all()
            )
            return {
                "action_id": intent.action_id,
                "idempotency_key": intent.idempotency_key,
                "target_entity": intent.target_entity,
                "action_type": intent.action_type,
                "maturity_level": intent.maturity_level,
                "fencing_token": int(intent.fencing_token),
                "current_state": intent.current_state,
                "rollback_metadata": json.loads(intent.rollback_metadata or "{}"),
                "updated_at": _as_utc(intent.updated_at).isoformat(),
                "transitions": [
                    {
                        "state": tx.state,
                        "detail": tx.detail,
                        "recorded_at": _as_utc(tx.recorded_at).isoformat(),
                    }
                    for tx in tx_rows
                ],
            }

    def list_incomplete_intents(self) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            rows = (
                session.execute(
                    select(ExecutionIntentModel).where(
                        ExecutionIntentModel.current_state.notin_(sorted(self.TERMINAL_STATES))
                    )
                )
                .scalars()
                .all()
            )
            return [
                {
                    "action_id": r.action_id,
                    "action_type": r.action_type,
                    "target_entity": r.target_entity,
                    "current_state": r.current_state,
                    "fencing_token": int(r.fencing_token),
                    "rollback_metadata": json.loads(r.rollback_metadata or "{}"),
                }
                for r in rows
            ]


# ---------------------------------------------------------------------------
# Phase 32 Defensive Durability: Shared Multi-Pod Approval Ledger, Tickets & Quotas
# ---------------------------------------------------------------------------


class ConsumedApprovalModel(CoordinationBase):
    __tablename__ = "vigilia_consumed_approvals"

    action_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    plan_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    policy_version: Mapped[str] = mapped_column(String(32), nullable=False)
    consumed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class DurableReceiptModel(CoordinationBase):
    __tablename__ = "vigilia_execution_receipts"

    action_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    target_entity: Mapped[str] = mapped_column(String(255), nullable=False)
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(64), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ApprovalTicketModel(CoordinationBase):
    __tablename__ = "vigilia_approval_tickets"

    action_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    consumed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class PolicyQuotaEventModel(CoordinationBase):
    __tablename__ = "vigilia_policy_quota_events"

    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(16), nullable=False, index=True)  # "auto" | "manual"
    segment: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)


class PostgresPersistentApprovalLedger:
    """Multi-pod durable approval replay ledger & receipt store backed by PostgreSQL/SQLAlchemy."""

    def __init__(self, database_url: str | None = None, *, engine: Engine | None = None) -> None:
        if engine is None:
            if not database_url:
                raise ValueError("Provide either database_url or engine.")
            engine = _create_coordination_engine(database_url)
        self.engine = engine
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        CoordinationBase.metadata.create_all(self.engine)

    def record_consumed_approval(self, *, action_id: str, plan_digest: str, policy_version: str) -> None:
        now = datetime.now(UTC)
        with self._session_factory() as session:
            try:
                session.add(
                    ConsumedApprovalModel(
                        action_id=action_id,
                        plan_digest=plan_digest,
                        policy_version=policy_version,
                        consumed_at=now,
                    )
                )
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise SchemaValidationError(
                    f"Durable replay protection: approval '{action_id}' was already consumed in shared ledger."
                ) from exc

    def is_consumed(self, action_id: str) -> bool:
        with self._session_factory() as session:
            return session.get(ConsumedApprovalModel, action_id) is not None

    def persist_receipt(self, receipt: Any) -> None:
        now = datetime.now(UTC)
        with self._session_factory() as session:
            session.merge(
                DurableReceiptModel(
                    action_id=receipt.action_id,
                    target_entity=receipt.target_entity,
                    action_type=receipt.action_type.value,
                    status=receipt.execution_status.value,
                    recorded_at=now,
                )
            )
            session.commit()


class PostgresApprovalTicketStore:
    """Durable HITL approval ticket persistence surviving API restarts across multi-pod deployments."""

    def __init__(self, database_url: str | None = None, *, engine: Engine | None = None) -> None:
        if engine is None:
            if not database_url:
                raise ValueError("Provide either database_url or engine.")
            engine = _create_coordination_engine(database_url)
        self.engine = engine
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        CoordinationBase.metadata.create_all(self.engine)

    def save(self, ticket: Any) -> None:
        now = datetime.now(UTC)
        with self._session_factory() as session:
            session.merge(
                ApprovalTicketModel(
                    action_id=ticket.action_id,
                    status=ticket.status.value,
                    consumed=bool(ticket.consumed),
                    payload_json=json.dumps(ticket.to_dict()),
                    updated_at=now,
                )
            )
            session.commit()

    def load_raw(self, action_id: str) -> dict[str, Any] | None:
        with self._session_factory() as session:
            row = session.get(ApprovalTicketModel, action_id)
            return json.loads(row.payload_json) if row is not None else None

    def list_raw(self, *, status: str | None = None) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            stmt = select(ApprovalTicketModel)
            if status is not None:
                stmt = stmt.where(ApprovalTicketModel.status == status)
            return [json.loads(r.payload_json) for r in session.execute(stmt).scalars().all()]


class PostgresPolicyQuotaStore:
    """Durable sliding-window hourly action quota tracker surviving worker restarts."""

    def __init__(self, database_url: str | None = None, *, engine: Engine | None = None) -> None:
        if engine is None:
            if not database_url:
                raise ValueError("Provide either database_url or engine.")
            engine = _create_coordination_engine(database_url)
        self.engine = engine
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        CoordinationBase.metadata.create_all(self.engine)

    def record(self, *, kind: str, segment: str = "default", now: datetime | None = None) -> None:
        ts = _as_utc(now or datetime.now(UTC))
        with self._session_factory() as session:
            session.add(PolicyQuotaEventModel(kind=kind, segment=segment, recorded_at=ts))
            session.commit()

    def counts(self, *, now: datetime | None = None, segment: str = "default") -> dict[str, int]:
        cutoff = _as_utc(now or datetime.now(UTC)) - timedelta(hours=1)
        with self._session_factory() as session:
            rows = (
                session.execute(select(PolicyQuotaEventModel).where(PolicyQuotaEventModel.recorded_at >= cutoff))
                .scalars()
                .all()
            )
            return {
                "auto": sum(1 for r in rows if r.kind == "auto"),
                "manual": sum(1 for r in rows if r.kind == "manual"),
                "segment": sum(1 for r in rows if r.segment == segment),
            }
