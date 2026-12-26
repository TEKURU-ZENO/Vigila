"""Phase 11 & Phase 12 Full-Ecosystem E2E Test: 8-Agent LangGraph Workflow, Command Center & WebSocket."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.governance.permissions.rbac import Role


@pytest.mark.e2e
def test_phase11_12_full_8_agent_ecosystem_command_center_and_websocket(
    client: TestClient, role_headers: dict[Role, dict[str, str]]
) -> None:
    analyst = role_headers[Role.SOC_ANALYST]
    admin = role_headers[Role.SECURITY_ADMIN]

    # 1. Seed STIX IOC + multi-source suspicious telemetry
    client.post(
        "/api/v1/threat-intel/stix",
        headers=analyst,
        json={
            "feed_source": "stix_release4",
            "bundle": {
                "type": "bundle",
                "objects": [
                    {
                        "type": "indicator",
                        "id": "indicator--r4-c2",
                        "pattern": "[domain-name:value = 'q8z9x7w6v5u4.beacon.example']",
                        "confidence": 92,
                        "x_vigilia_campaign": "Ascendant Test Campaign",
                    }
                ],
            },
        },
    )
    client.post(
        "/api/v1/events/ingest",
        headers=analyst,
        json={
            "collector": "zeek",
            "sensor_id": "zeek_r4",
            "records": [
                {
                    "ts": "2026-12-26T07:00:00Z",
                    "uid": "Cr4_dns_1",
                    "id.orig_h": "wkstn-finance-01",
                    "id.orig_p": 51111,
                    "id.resp_h": "10.0.0.53",
                    "id.resp_p": 53,
                    "proto": "udp",
                    "query": "q8z9x7w6v5u4.beacon.example",
                    "qtype_name": "A",
                    "rcode_name": "NOERROR",
                }
            ],
        },
    )
    client.post(
        "/api/v1/events/ingest",
        headers=analyst,
        json={
            "collector": "identity",
            "sensor_id": "idp_r4",
            "records": [
                {
                    "timestamp": "2026-12-26T07:00:10Z",
                    "username": "user_alice",
                    "target_host": "wkstn-finance-01",
                    "outcome": "failed",
                    "auth_method": "ssh_password",
                    "auth_event_id": "auth_r4_1",
                }
            ],
        },
    )

    # 2. Execute full 8-agent LangGraph StateGraph workflow
    wf_resp = client.post(
        "/api/v1/agents/investigate",
        headers=analyst,
        json={"limit": 50},
    )
    assert wf_resp.status_code == 200, wf_resp.text
    wf = wf_resp.json()

    agents_executed = [step["agent"] for step in wf["execution_trace"]]
    assert agents_executed == [
        "SENTINEL",
        "CHRONOS",
        "ARGUS",
        "ATHENA",
        "SOPHIA",
        "ORACLE",
        "AEGIS",
        "MNEMOS",
    ]
    assert len(wf["incidents"]) == 1
    assert len(wf["oracle_forecasts"]) == 1
    assert len(wf["aegis_submissions"]) == 1
    # Under factory-default MINIMUM mode, AEGIS proposal MUST require human approval
    assert wf["aegis_submissions"][0]["policy_evaluation"]["decision"] == "REQUIRE_APPROVAL"
    assert wf["sophia_validation"]["evidence_coverage_ratio"] == 1.0

    # 3. Verify Command Center Unified Overview payload
    ov_resp = client.get("/api/v1/command-center/overview", headers=analyst)
    assert ov_resp.status_code == 200
    ov = ov_resp.json()
    assert ov["autonomy_mode"] == "MINIMUM"
    assert ov["metrics"]["active_incidents"] == 1
    assert ov["metrics"]["pending_approvals"] >= 1
    assert ov["metrics"]["episodic_memories"] >= 1

    # 4. Verify live WebSocket telemetry stream
    with client.websocket_connect("/api/v1/ws/telemetry") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "vigilia.snapshot"
        assert snap["incidents_count"] == 1
        ws.send_text("ping")
        pong = ws.receive_json()
        assert pong["type"] == "pong"

    # 5. Verify full cryptographic audit chain integrity across the entire ecosystem run
    audit_verify = client.get("/api/v1/audit/verify", headers=admin)
    assert audit_verify.status_code == 200
    assert audit_verify.json()["valid"] is True
