"""Phase 1 unit & platform tests: Health, Metrics, Auth, Assets, Config, Models, Audit, Notifications."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import Role
from backend.storage.postgres.models import AuditLogModel


@pytest.mark.unit
def test_health_and_prometheus_metrics(client: TestClient) -> None:
    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "alive"
    assert "X-Request-ID" in live.headers

    ready = client.get("/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["dependencies"]["database"] == "ok"

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "vigilia_http_requests_total" in metrics.text


@pytest.mark.unit
def test_asset_registry_and_tier_filtering(
    client: TestClient, role_headers: dict[Role, dict[str, str]]
) -> None:
    admin_hdr = role_headers[Role.SECURITY_ADMIN]
    viewer_hdr = role_headers[Role.VIEWER]

    r1 = client.post(
        "/api/v1/assets",
        headers=admin_hdr,
        json={
            "asset_id": "dc-01",
            "hostname": "dc01.corp.local",
            "ip_address": "10.0.0.10",
            "asset_type": "domain_controller",
            "asset_tier": "TIER_0",
            "network_segment": "identity-core",
            "owner": "iam-team",
        },
    )
    assert r1.status_code == 201
    assert r1.json()["asset_tier"] == "TIER_0"

    r2 = client.post(
        "/api/v1/assets",
        headers=admin_hdr,
        json={
            "asset_id": "lab-vm-01",
            "hostname": "lab01.vigilia.local",
            "ip_address": "10.99.0.5",
            "asset_type": "sandbox_vm",
            "asset_tier": "TIER_3",
        },
    )
    assert r2.status_code == 201

    tier0_list = client.get("/api/v1/assets?asset_tier=TIER_0", headers=viewer_hdr)
    assert tier0_list.status_code == 200
    assert [a["asset_id"] for a in tier0_list.json()] == ["dc-01"]


@pytest.mark.unit
def test_config_versioning_and_notifications(
    client: TestClient, role_headers: dict[Role, dict[str, str]]
) -> None:
    admin_hdr = role_headers[Role.SECURITY_ADMIN]
    analyst_hdr = role_headers[Role.SOC_ANALYST]

    c1 = client.put(
        "/api/v1/config",
        headers=admin_hdr,
        json={"key": "detection.fpr_budget", "value": {"target": 0.01}},
    )
    assert c1.status_code == 200
    assert c1.json()["version"] == 1

    c2 = client.put(
        "/api/v1/config",
        headers=admin_hdr,
        json={"key": "detection.fpr_budget", "value": {"target": 0.005}},
    )
    assert c2.status_code == 200
    assert c2.json()["version"] == 2

    ntf = client.post(
        "/api/v1/notifications",
        headers=analyst_hdr,
        json={
            "severity": "HIGH",
            "title": "Suspicious lateral scan",
            "message": "Endpoint A scanned 12 internal hosts",
        },
    )
    assert ntf.status_code == 201
    ntf_id = ntf.json()["notification_id"]

    ack = client.post(f"/api/v1/notifications/{ntf_id}/ack", headers=analyst_hdr)
    assert ack.status_code == 200
    assert ack.json()["acknowledged"] is True


@pytest.mark.unit
def test_model_registry_lifecycle_and_audit_chain_tamper_detection(
    client: TestClient, role_headers: dict[Role, dict[str, str]]
) -> None:
    ml_hdr = role_headers[Role.ML_ENGINEER]
    admin_hdr = role_headers[Role.SECURITY_ADMIN]

    reg = client.post(
        "/api/v1/models",
        headers=ml_hdr,
        json={
            "model_id": "xgb_cicids_v1",
            "name": "attack_classifier_xgb",
            "version": "1.0.0",
            "model_type": "xgboost",
            "dataset_version": "cicids2017_temporal_v1",
            "metrics": {"pr_auc": 0.94, "fpr": 0.008},
            "artifact_uri": "mlruns/1/model",
        },
    )
    assert reg.status_code == 201
    assert reg.json()["stage"] == "CANDIDATE"

    # INV-07: ML_ENGINEER cannot self-promote to PRODUCTION
    denied = client.post(
        "/api/v1/models/xgb_cicids_v1/promote",
        headers=ml_hdr,
        json={"target_stage": "PRODUCTION", "justification": "Attempting self-promotion"},
    )
    assert denied.status_code == 403

    # SECURITY_ADMIN approves promotion
    promoted = client.post(
        "/api/v1/models/xgb_cicids_v1/promote",
        headers=admin_hdr,
        json={"target_stage": "PRODUCTION", "justification": "Passed Phase 4 PR-AUC & FPR gates"},
    )
    assert promoted.status_code == 200
    assert promoted.json()["stage"] == "PRODUCTION"
    assert promoted.json()["approved_by"] == "admin"

    # Verify cryptographic audit chain is intact
    verify_ok = client.get("/api/v1/audit/verify", headers=admin_hdr)
    assert verify_ok.status_code == 200
    assert verify_ok.json()["valid"] is True
    assert verify_ok.json()["checked_entries"] >= 4

    # Simulate direct DB tampering and confirm AuditService catches it immediately
    with client.app.state.db.session_factory() as session:
        first_row = session.execute(
            select(AuditLogModel).order_by(AuditLogModel.id.asc()).limit(1)
        ).scalar_one()
        first_row.outcome = "TAMPERED"
        session.commit()
        tamper_check = AuditService.verify_chain(session)
        assert tamper_check.valid is False
        assert tamper_check.broken_at_id == first_row.id
