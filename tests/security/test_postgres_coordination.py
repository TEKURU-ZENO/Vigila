"""Tests for PostgreSQL-ready SQLAlchemy DistributedLeaseManager and ExecutionIntentJournal."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from backend.response.coordination.distributed_lease import StaleFencingTokenError
from backend.response.coordination.postgres_backend import (
    PostgresDistributedLeaseManager,
    PostgresExecutionIntentJournal,
)
from backend.response.runtime.execution_journal import ExecutionLifecycleState
from backend.response.safety.leases import LeaseConflictError


def _coord_url(tmp_path: Path) -> str:
    # Uses live PostgreSQL service container in CI when VIGILIA_COORDINATION_DB_URL is set,
    # otherwise falls back seamlessly to a local SQLite database via SQLAlchemy.
    return os.environ.get("VIGILIA_COORDINATION_DB_URL") or f"sqlite:///{(tmp_path / 'coord.sqlite3').as_posix()}"


def test_postgres_lease_mutual_exclusion_expiry_and_fencing(tmp_path: Path) -> None:
    url = _coord_url(tmp_path)
    mgr = PostgresDistributedLeaseManager(url)
    target = "pg-test-db-01"
    now = datetime.now(UTC)

    l1 = mgr.acquire(target_entity=target, action_id="act_pg_1", worker_id="pod_a", lease_seconds=30, now=now)
    assert l1.fencing_token >= 1

    # Second worker MUST fail while lease is active
    with pytest.raises(LeaseConflictError):
        mgr.acquire(
            target_entity=target,
            action_id="act_pg_2",
            worker_id="pod_b",
            lease_seconds=30,
            now=now + timedelta(seconds=5),
        )

    # After expiry, second worker acquires a strictly higher monotonic fencing token
    l2 = mgr.acquire(
        target_entity=target,
        action_id="act_pg_2",
        worker_id="pod_b",
        lease_seconds=30,
        now=now + timedelta(seconds=60),
    )
    assert l2.fencing_token > l1.fencing_token

    # Old fencing token MUST be rejected as stale
    with pytest.raises(StaleFencingTokenError):
        mgr.validate_fencing_token(target_entity=target, action_id="act_pg_1", fencing_token=l1.fencing_token)

    mgr.validate_fencing_token(target_entity=target, action_id="act_pg_2", fencing_token=l2.fencing_token)
    assert mgr.release(target, action_id="act_pg_2", fencing_token=l2.fencing_token) is True


def test_postgres_execution_intent_journal_append_only_lifecycle(tmp_path: Path) -> None:
    url = _coord_url(tmp_path)
    journal = PostgresExecutionIntentJournal(url)
    aid = "act_pg_journal_01"

    journal.create_intent(
        action_id=aid,
        idempotency_key="idem_pg_01",
        target_entity="lab-host-99",
        action_type="BLOCK_IOC",
        maturity_level="ISOLATED_LAB",
    )
    journal.transition(aid, ExecutionLifecycleState.LEASED, fencing_token=7, detail="Lease acquired")
    journal.transition(aid, ExecutionLifecycleState.EXECUTING, detail="Invoking adapter")

    incomplete = [r["action_id"] for r in journal.list_incomplete_intents()]
    assert aid in incomplete

    journal.transition(aid, ExecutionLifecycleState.ROLLED_BACK, detail="Clean rollback")
    record = journal.get_intent(aid)
    assert record is not None
    assert record["current_state"] == ExecutionLifecycleState.ROLLED_BACK.value
    assert record["fencing_token"] == 7
    assert [t["state"] for t in record["transitions"]] == [
        "INTENT_CREATED",
        "LEASED",
        "EXECUTING",
        "ROLLED_BACK",
    ]
    assert aid not in [r["action_id"] for r in journal.list_incomplete_intents()]


def test_autonomous_response_engine_with_sqlalchemy_coordination_url(tmp_path: Path) -> None:
    """Verify unified AutonomousResponseEngine routes cleanly through PostgreSQL-ready SQLAlchemy backend."""
    from backend.core.config import AutonomyMode
    from backend.governance.safety.guard import AssetTier, SafetyGuard
    from backend.response.orchestrator import AutonomousResponseEngine
    from backend.response.policy_engine.engine import PolicyEngine, ResponseActionType
    from backend.storage.redis.client import RedisStateStore

    url = _coord_url(tmp_path)
    guard = SafetyGuard(RedisStateStore(force_memory=True))
    policy = PolicyEngine(safety_guard=guard, autonomy_mode=AutonomyMode.HIGH)
    engine = AutonomousResponseEngine(
        policy_engine=policy,
        runtime_db_path=tmp_path / "approval.sqlite3",
        coordination_db_url=url,
    )
    res = engine.propose_and_handle(
        incident_id="inc_pg_e2e",
        action_type=ResponseActionType.BLOCK_IOC,
        target_entity="203.0.113.77",
        target_asset_tier=AssetTier.TIER_3,
        confidence=0.95,
        corroborating_signals=3,
        ttl_seconds=300,
    )
    assert res.execution_receipt is not None
    assert res.execution_receipt.metadata["fencing_token"] >= 1
    intent = engine.execution_service.intent_journal.get_intent(res.plan.action_id)
    assert intent is not None
    assert intent["current_state"] == ExecutionLifecycleState.VERIFICATION_PENDING.value
