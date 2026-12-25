"""Phase 7 & Release 2 End-to-End Scenario Test (Blueprint Section 2 multi-event incident correlation)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.governance.permissions.rbac import Role
from backend.ingestion.kafka.topics import KafkaTopic


@pytest.mark.e2e
def test_release2_end_to_end_correlates_multi_source_events_into_13_field_incident(
    client: TestClient, role_headers: dict[Role, dict[str, str]]
) -> None:
    analyst = role_headers[Role.SOC_ANALYST]

    # 1. Ingest STIX 2.1 Threat Intelligence (including one private IP that MUST be rejected by allowlist!)
    stix_resp = client.post(
        "/api/v1/threat-intel/stix",
        headers=analyst,
        json={
            "feed_source": "otx_stix_feed",
            "bundle": {
                "type": "bundle",
                "id": "bundle--demo-001",
                "objects": [
                    {
                        "type": "indicator",
                        "id": "indicator--evil-domain-01",
                        "pattern": "[domain-name:value = 'xj9q2z8k4m7p.c2.example']",
                        "confidence": 90,
                        "x_vigilia_campaign": "Operation Nocturne",
                        "x_vigilia_actor": "APT-Sim-01",
                        "labels": ["c2", "botnet"],
                    },
                    {
                        "type": "indicator",
                        "id": "indicator--poisoned-internal-ip",
                        "pattern": "[ipv4-addr:value = '10.0.0.10']",
                        "confidence": 99,
                    },
                ],
            },
        },
    )
    assert stix_resp.status_code == 201, stix_resp.text
    # Only the external domain is admitted; private IP 10.0.0.10 is blocked by internal allowlist protection!
    assert stix_resp.json()["iocs_added"] == 1

    # 2. Ingest MISP event attribute for the C2 external IP
    misp_resp = client.post(
        "/api/v1/threat-intel/misp",
        headers=analyst,
        json={
            "feed_source": "misp_community",
            "event": {
                "Event": {
                    "info": "Operation Nocturne",
                    "Attribute": [{"uuid": "misp-1", "type": "ip-dst", "value": "198.51.100.77", "to_ids": True}],
                }
            },
        },
    )
    assert misp_resp.status_code == 201
    assert misp_resp.json()["iocs_added"] == 1

    # 3. Ingest Blueprint Section 2 scenario telemetry for endpoint_A:
    #    (a) Unusual high-rate outbound network connection
    #    (b) High-entropy unfamiliar external DNS query matching STIX IOC
    #    (c) Unexpected authentication failures targeting endpoint_A
    r_net = client.post(
        "/api/v1/events/ingest",
        headers=analyst,
        json={
            "collector": "zeek",
            "sensor_id": "zeek_core",
            "records": [
                {
                    "ts": "2026-12-26T04:00:00Z",
                    "uid": "Cflow_scn_1",
                    "id.orig_h": "endpoint_A",
                    "id.orig_p": 51000,
                    "id.resp_h": "198.51.100.77",
                    "id.resp_p": 443,
                    "proto": "tcp",
                    "duration": 0.05,
                    "orig_bytes": 250000,
                    "resp_bytes": 400,
                    "orig_pkts": 200,
                    "resp_pkts": 4,
                    "conn_state": "SF",
                },
                {
                    "ts": "2026-12-26T04:00:15Z",
                    "uid": "Cdns_scn_2",
                    "id.orig_h": "endpoint_A",
                    "id.orig_p": 53001,
                    "id.resp_h": "10.0.0.53",
                    "id.resp_p": 53,
                    "proto": "udp",
                    "query": "xj9q2z8k4m7p.c2.example",
                    "qtype_name": "A",
                    "rcode_name": "NOERROR",
                },
            ],
        },
    )
    assert r_net.status_code == 202
    assert r_net.json()["accepted"] == 2

    r_auth = client.post(
        "/api/v1/events/ingest",
        headers=analyst,
        json={
            "collector": "identity",
            "sensor_id": "idp_core",
            "records": [
                {
                    "timestamp": "2026-12-26T04:00:30Z",
                    "username": "user_jdoe",
                    "target_host": "endpoint_A",
                    "outcome": "failed",
                    "auth_method": "ssh_password",
                    "auth_event_id": "auth_scn_3",
                }
            ],
        },
    )
    assert r_auth.status_code == 202
    assert r_auth.json()["accepted"] == 1

    # 4. Run Detection Orchestrator over stored events -> emits structured alerts & updates Temporal Graph
    eval_resp = client.post(
        "/api/v1/detections/evaluate",
        headers=analyst,
        json={"limit": 50},
    )
    assert eval_resp.status_code == 200, eval_resp.text
    eval_body = eval_resp.json()
    assert eval_body["evaluated"] == 3
    assert eval_body["alerts_emitted"] >= 2

    # 5. Inspect 2-hop Temporal Cyber Graph subgraph around endpoint_A
    sub_resp = client.get("/api/v1/graph/subgraph?entity=endpoint_A&hops=2", headers=analyst)
    assert sub_resp.status_code == 200
    sub_nodes = {n["node_id"] for n in sub_resp.json()["nodes"]}
    assert "endpoint:endpoint_a" in sub_nodes
    assert "domain:xj9q2z8k4m7p.c2.example" in sub_nodes
    assert "user:user_jdoe" in sub_nodes

    # 6. Correlate alerts into a single coherent 13-field Canonical Incident
    corr_resp = client.post("/api/v1/incidents/correlate", headers=analyst)
    assert corr_resp.status_code == 200, corr_resp.text
    incidents = corr_resp.json()
    assert len(incidents) == 1

    inc = incidents[0]
    required_13_fields = {
        "incident_id",
        "severity",
        "confidence",
        "affected_assets",
        "related_users",
        "related_alerts",
        "graph_evidence",
        "threat_intelligence",
        "attack_timeline",
        "investigation_hypotheses",
        "counterevidence",
        "recommended_actions",
        "resolution_status",
    }
    assert required_13_fields.issubset(set(inc.keys()))
    assert inc["severity"] in {"HIGH", "CRITICAL"}
    assert len(inc["related_alerts"]) >= 2
    assert "Operation Nocturne" in inc["threat_intelligence"]["campaigns"]
    assert len(inc["attack_timeline"]) >= 4
    assert len(inc["investigation_hypotheses"]) >= 2
    assert len(inc["mitre_attack"]) >= 1
    assert len(inc["evidence_bundle_checksum"]) == 64
    assert client.app.state.kafka_broker.topic_count(KafkaTopic.INCIDENT_EVENTS.value) == 1

    # 7. Export Markdown Investigation Report
    report_resp = client.get(f"/api/v1/incidents/{inc['incident_id']}/report", headers=analyst)
    assert report_resp.status_code == 200
    assert "VIGILIA Investigation Report" in report_resp.text
    assert "Counterevidence & Limitations" in report_resp.text
