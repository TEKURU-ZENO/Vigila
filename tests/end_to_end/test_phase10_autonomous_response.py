"""Phase 10 & Release 3 End-to-End Tests: 10-Step Autonomous Response Lifecycle, Policy Modes, Rollback, TTL, Prediction."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from backend.governance.permissions.rbac import Role
from backend.ingestion.kafka.topics import KafkaTopic
from backend.response.execution.executor import ExecutionStatus, VerificationStatus


@pytest.mark.e2e
def test_phase10_autonomous_response_lifecycle_and_safety_boundaries(
    client: TestClient, role_headers: dict[Role, dict[str, str]]
) -> None:
    admin = role_headers[Role.SECURITY_ADMIN]
    commander = role_headers[Role.INCIDENT_COMMANDER]
    analyst = role_headers[Role.SOC_ANALYST]

    # 1. Under factory-default MINIMUM mode, even low-risk/Tier 3 actions require approval
    r_min = client.post(
        "/api/v1/response/propose",
        headers=analyst,
        json={
            "incident_id": "inc_demo_001",
            "action_type": "RATE_LIMIT",
            "target_entity": "lab-vm-01",
            "target_asset_tier": "TIER_3",
            "confidence": 0.92,
            "corroborating_signals": 3,
            "ttl_seconds": 600,
        },
    )
    assert r_min.status_code == 202, r_min.text
    assert r_min.json()["policy_evaluation"]["decision"] == "REQUIRE_APPROVAL"
    assert r_min.json()["execution_receipt"] is None

    # 2. Only SECURITY_ADMIN may switch autonomy mode to HIGH
    assert (
        client.put(
            "/api/v1/response/policy/mode",
            headers=analyst,
            json={"autonomy_mode": "HIGH", "reason": "Unauthorized attempt"},
        ).status_code
        == 403
    )
    mode_ok = client.put(
        "/api/v1/response/policy/mode",
        headers=admin,
        json={"autonomy_mode": "HIGH", "reason": "Authorized lab autonomy validation"},
    )
    assert mode_ok.status_code == 200
    assert mode_ok.json()["autonomy_mode"] == "HIGH"

    # 3. Under HIGH mode, Tier 3 multi-signal containment executes automatically & idempotently
    r_high = client.post(
        "/api/v1/response/propose",
        headers=analyst,
        json={
            "incident_id": "inc_demo_002",
            "action_type": "ISOLATE_ENDPOINT",
            "target_entity": "lab-vm-02",
            "target_asset_tier": "TIER_3",
            "confidence": 0.90,
            "corroborating_signals": 3,
            "ttl_seconds": 600,
            "idempotency_key": "idem_lab_vm_02_isolate",
        },
    )
    assert r_high.status_code == 202
    assert r_high.json()["policy_evaluation"]["decision"] == "ALLOW"
    receipt = r_high.json()["execution_receipt"]
    assert receipt is not None
    assert receipt["execution_status"] == ExecutionStatus.EXECUTED.value
    assert "lab-vm-02" in client.app.state.response_engine.adapter.isolated_endpoints

    # Replay same idempotency_key -> returns identical action_id with idempotent_replay=True
    r_replay = client.post(
        "/api/v1/response/propose",
        headers=analyst,
        json={
            "incident_id": "inc_demo_002",
            "action_type": "ISOLATE_ENDPOINT",
            "target_entity": "lab-vm-02",
            "target_asset_tier": "TIER_3",
            "confidence": 0.90,
            "corroborating_signals": 3,
            "ttl_seconds": 600,
            "idempotency_key": "idem_lab_vm_02_isolate",
        },
    )
    assert r_replay.status_code == 202
    assert r_replay.json()["execution_receipt"]["idempotent_replay"] is True
    assert r_replay.json()["execution_receipt"]["action_id"] == receipt["action_id"]

    # 4. Verification detects FALSE POSITIVE -> triggers automatic rollback & restores endpoint!
    v_fp = client.post(
        f"/api/v1/response/actions/{receipt['action_id']}/verify",
        headers=analyst,
        json={"post_action_malicious_events": 0, "confirmed_false_positive": True},
    )
    assert v_fp.status_code == 200
    assert v_fp.json()["verification"]["status"] == VerificationStatus.FALSE_POSITIVE_ROLLED_BACK.value
    assert v_fp.json()["receipt"]["execution_status"] == ExecutionStatus.ROLLED_BACK.value
    assert "lab-vm-02" not in client.app.state.response_engine.adapter.isolated_endpoints

    # 5. INV-02: Even under HIGH mode, Tier 0 (dc-01) isolation MUST REQUIRE_APPROVAL (high-tier approver)
    r_t0 = client.post(
        "/api/v1/response/propose",
        headers=analyst,
        json={
            "incident_id": "inc_demo_003",
            "action_type": "ISOLATE_ENDPOINT",
            "target_entity": "dc-01",
            "target_asset_tier": "TIER_0",
            "confidence": 0.99,
            "corroborating_signals": 5,
            "ttl_seconds": 300,
        },
    )
    assert r_t0.status_code == 202
    assert r_t0.json()["policy_evaluation"]["decision"] == "REQUIRE_APPROVAL"
    assert r_t0.json()["policy_evaluation"]["rule_id"] == "INV-02-TIER01-GATE"
    t0_action_id = r_t0.json()["plan"]["action_id"]

    # SOC_ANALYST cannot approve Tier 0 containment (403)
    assert (
        client.post(
            f"/api/v1/response/approvals/{t0_action_id}",
            headers=analyst,
            json={"approve": True, "justification": "Analyst attempt on Tier 0"},
        ).status_code
        == 403
    )

    # INCIDENT_COMMANDER approves Tier 0 containment -> executes -> verifies effective!
    t0_approved = client.post(
        f"/api/v1/response/approvals/{t0_action_id}",
        headers=commander,
        json={"approve": True, "justification": "Confirmed active AD credential dump on dc-01"},
    )
    assert t0_approved.status_code == 200
    assert t0_approved.json()["execution_receipt"]["approved_by"] == "user_incident_commander"

    v_ok = client.post(
        f"/api/v1/response/actions/{t0_action_id}/verify",
        headers=commander,
        json={"post_action_malicious_events": 0, "confirmed_false_positive": False},
    )
    assert v_ok.status_code == 200
    assert v_ok.json()["verification"]["status"] == VerificationStatus.VERIFIED_EFFECTIVE.value

    # 6. TTL expiry sweeper automatically reverts expired containment
    expired = client.app.state.response_engine.rollback_manager.expire_due_actions(
        now=datetime.now(UTC) + timedelta(hours=2)
    )
    assert t0_action_id in expired
    assert "dc-01" not in client.app.state.response_engine.adapter.isolated_endpoints

    # 7. INV-04: Global Emergency Stop immediately DENIES new response actions
    estop = client.post(
        "/api/v1/config/emergency-stop",
        headers=analyst,
        json={"active": True, "reason": "Emergency halt test"},
    )
    assert estop.status_code == 200
    r_blocked = client.post(
        "/api/v1/response/propose",
        headers=analyst,
        json={
            "incident_id": "inc_demo_004",
            "action_type": "BLOCK_IOC",
            "target_entity": "198.51.100.88",
            "target_asset_tier": "TIER_3",
            "confidence": 0.95,
            "corroborating_signals": 4,
            "ttl_seconds": 300,
        },
    )
    assert r_blocked.status_code == 202
    assert r_blocked.json()["policy_evaluation"]["decision"] == "DENY"
    assert r_blocked.json()["policy_evaluation"]["rule_id"] == "INV-04-EMERGENCY-STOP"
    assert client.app.state.kafka_broker.topic_count(KafkaTopic.RESPONSE_EVENTS.value) >= 5
