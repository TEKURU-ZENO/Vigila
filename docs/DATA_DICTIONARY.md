# VIGILIA — Data Dictionary, Canonical Schemas & Data Governance Policy

**Document ID:** VIG-DATA-001  
**Schema Version:** `1.0.0`  
**Status:** Phase 0 Baseline (Contract for Phases 1–10)

---

## 1. Data Governance & Provenance Policy

Every record entering or produced by VIGILIA MUST obey four governance rules:

1. **Immutable Provenance:** Raw telemetry identifiers (`collector`, `source_event_id`, `ingest_timestamp`) MUST never be overwritten during normalization, enrichment, or correlation. Every downstream alert, graph edge, incident, and response receipt must trace back to originating `event_id`s.
2. **Schema Versioning:** Every Kafka payload and API schema includes an explicit semantic `schema_version` (`MAJOR.MINOR.PATCH`). Breaking changes increment `MAJOR` and require dual-read migration support.
3. **Time Synchronization:** All timestamps MUST be UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SS.ffffffZ`). All sensors and platform hosts must synchronize clocks via NTP/Chrony.
4. **Privacy & Data Minimization:** Continuous ingestion captures flow metadata and security audit events rather than full packet payloads. Research dataset exports MUST strip or keyed-hash sensitive user identifiers and internal hostnames before leaving authorized boundaries.

### Retention Tiers

| Store | Data Class | Default Retention | Immutability |
| :--- | :--- | :--- | :--- |
| **Kafka** | Event streaming buffer | 7 days (configurable per topic) | Append-only log |
| **Elasticsearch** | Normalized telemetry & raw search index | 30 days hot / 90 days warm | Write-once per `event_id` |
| **Neo4j** | Temporal Cyber Graph entities & edges | 90 days active window + archived incident subgraphs | Historical edge timestamps preserved |
| **PostgreSQL (Incidents & Evidence)** | Correlated incidents, evidence bundles, verified labels | 365 days | Versioned with audit history |
| **PostgreSQL (Audit Log)** | Auth, policy changes, approvals, response receipts | >= 365 days (append-only) | **Strictly immutable (no UPDATE/DELETE)** |
| **DVC / MLflow** | Versioned datasets, splits, model weights, metrics | Indefinite (research lineage) | Content-addressed hashes |

---

## 2. Kafka Topic Registry (Layer 2)

| Topic Name | Producer(s) | Primary Consumer(s) | Partition Key | DLQ Topic |
| :--- | :--- | :--- | :--- | :--- |
| `network.raw` | Zeek, Suricata, dataset replay | Event Normalizer | `sensor_id` | `network.raw.dlq` |
| `network.flows` | Event Normalizer | Feature Engine, Graph Builder, ES Archiver | `source_entity` | `network.flows.dlq` |
| `endpoint.events` | osquery, auditd, Fluent Bit | Event Normalizer / Feature & Graph Engines | `source_entity` | `endpoint.events.dlq` |
| `identity.events` | Auth / IAM collectors | Event Normalizer / Behavioral & Graph Engines | `source_entity` | `identity.events.dlq` |
| `dns.events` | Zeek DNS / DNS Monitor | Feature Engine, TI Enricher, Graph Builder | `source_entity` | `dns.events.dlq` |
| `security.alerts` | AI Detection Engine, Suricata | Alert Correlator, Incident Manager, SOC UI | `source_entity` | `security.alerts.dlq` |
| `threat.intel` | STIX/TAXII, MISP, OpenCTI | Threat Intel Engine, Graph Builder | `indicator_id` | `threat.intel.dlq` |
| `incident.events` | Cognitive Investigation Engine | Predictive Engine, Response Planner, SOC UI | `incident_id` | `incident.events.dlq` |
| `response.events` | Autonomous Response Engine | Verification Engine, Audit Logger, SOC UI | `incident_id` | `response.events.dlq` |

---

## 3. Canonical VIGILIA Event Schema (`v1.0.0`)

All heterogeneous Layer 1 telemetry is normalized into this structure before entering Layer 3+:

```json
{
  "event_id": "evt_01JXYZ9A8B7C6D5E4F3G2H1J0K",
  "schema_version": "1.0.0",
  "timestamp": "2026-12-26T00:00:00.000000Z",
  "source_type": "network",
  "event_type": "connection",
  "source_entity": "endpoint_A",
  "destination_entity": "server_B",
  "protocol": "TCP",
  "features": {
    "duration_sec": 1.42,
    "bytes_sent": 4096,
    "bytes_received": 12800,
    "packets_sent": 14,
    "packets_received": 18,
    "src_port": 51432,
    "dst_port": 443,
    "conn_state": "SF"
  },
  "provenance": {
    "collector": "zeek",
    "sensor_id": "sensor_lab_01",
    "source_event_id": "C9a8b7c6d5e4f3g2h1",
    "ingest_timestamp": "2026-12-26T00:00:00.120000Z",
    "dataset_source": null
  }
}
```

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `event_id` | `string` (ULID/UUIDv7) | Yes | Globally unique, time-sortable VIGILIA event identifier |
| `schema_version` | `string` (SemVer) | Yes | Canonical schema version (`1.0.0`) |
| `timestamp` | `datetime` (UTC) | Yes | Event observation timestamp at source sensor |
| `source_type` | `enum` | Yes | `network` \| `endpoint` \| `identity` \| `dns` \| `cloud` \| `threat_intel` |
| `event_type` | `string` | Yes | Normalized action type (`connection`, `dns_query`, `auth_failure`, `process_exec`, etc.) |
| `source_entity` | `string` | Yes | Canonicalized source entity reference (endpoint/user/IP ID) |
| `destination_entity` | `string \| null` | No | Canonicalized destination entity reference (server/IP/domain/process) |
| `protocol` | `string \| null` | No | Network/application protocol (`TCP`, `UDP`, `DNS`, `HTTP`, `TLS`, `SSH`, etc.) |
| `features` | `object` | Yes | Structured, typed numeric/categorical attributes (never raw unvalidated blobs) |
| `provenance` | `object` | Yes | Immutable collector identity, original event ID, ingest time, and optional dataset tag |

---

## 4. Detection Event Schema (Layer 4 Output Contract)

Detection modules produce structured `DetectionEvent` records—never direct execution actions:

```json
{
  "detection_id": "det_01JXYZ9M1N2P3Q4R5S6T7U8V9W",
  "schema_version": "1.0.0",
  "timestamp": "2026-12-26T00:00:01.050000Z",
  "module": "attack_classifier_xgboost",
  "model_version": "xgb-cicids2017-v1.2.0",
  "predicted_label": "BRUTEFORCE",
  "disposition": "INVESTIGATION_REQUIRED",
  "confidence": 0.78,
  "anomaly_score": 0.84,
  "uncertainty": 0.22,
  "entities": ["endpoint_A", "user_jdoe", "server_ssh_01"],
  "supporting_event_ids": ["evt_01JXYZ9A8B7C6D5E4F3G2H1J0K"],
  "explanation": {
    "method": "SHAP",
    "top_contributors": [
      {"feature": "failed_auth_rate_5m", "contribution": 0.41},
      {"feature": "distinct_dst_ports_1m", "contribution": 0.19}
    ],
    "summary": "Elevated failed authentication velocity relative to 7-day entity baseline.",
    "known_limitations": "Trained on CICIDS2017; verify against scheduled maintenance or credential rotation."
  }
}
```

Valid `disposition` values: `BENIGN_LOG`, `ANOMALY_OBSERVED`, `INVESTIGATION_REQUIRED`, `SUSPICIOUS_ALERT`.

---

## 5. Temporal Cyber Graph Ontology (Layers 3 & 6)

### Node Types
| Label | Key Properties |
| :--- | :--- |
| `User` | `entity_id`, `username_hash`, `privilege_level`, `first_seen`, `last_seen`, `risk_score` |
| `Endpoint` | `entity_id`, `hostname`, `asset_tier` (`TIER_0`..`TIER_3`), `os_family`, `segment`, `first_seen`, `last_seen` |
| `Process` | `entity_id`, `process_name`, `executable_hash`, `parent_pid`, `first_seen`, `last_seen` |
| `NetworkFlow` | `flow_id`, `protocol`, `dst_port`, `bytes_total`, `duration_sec`, `timestamp` |
| `Domain` | `entity_id`, `fqdn`, `entropy`, `first_seen`, `last_seen`, `reputation_score` |
| `IPAddress` | `entity_id`, `ip`, `is_internal`, `asn`, `geo_country`, `reputation_score` |
| `Application` | `entity_id`, `service_name`, `asset_tier`, `owner_team` |
| `Alert` | `detection_id`, `predicted_label`, `confidence`, `timestamp`, `model_version` |
| `Incident` | `incident_id`, `severity`, `status`, `created_at`, `updated_at` |
| `ThreatIntel` | `stix_id`, `indicator_type`, `source_feed`, `confidence`, `valid_from`, `valid_until` |

### Edge Types & Mandatory Temporal/Evidence Properties
| Edge Type | Typical Source $\rightarrow$ Target | Mandatory Properties |
| :--- | :--- | :--- |
| `CONNECTED_TO` | `Endpoint` $\rightarrow$ `Endpoint` / `IPAddress` / `Application` | `first_observed`, `last_observed`, `event_timestamps[]`, `source_event_ids[]`, `confidence` |
| `AUTHENTICATED_TO` | `User` $\rightarrow$ `Endpoint` / `Application` | `first_observed`, `last_observed`, `auth_outcome`, `source_event_ids[]`, `confidence` |
| `EXECUTED_ON` | `Process` $\rightarrow$ `Endpoint` | `first_observed`, `last_observed`, `user_id`, `source_event_ids[]`, `confidence` |
| `RESOLVED_TO` | `Domain` $\rightarrow$ `IPAddress` | `first_observed`, `last_observed`, `record_type`, `source_event_ids[]`, `confidence` |
| `ASSOCIATED_WITH` | `IPAddress` / `Domain` / `Process` $\rightarrow$ `ThreatIntel` | `first_observed`, `last_observed`, `feed_source`, `source_event_ids[]`, `confidence` |
| `OBSERVED_IN` | `Alert` / `Endpoint` / `User` $\rightarrow$ `Incident` | `first_observed`, `last_observed`, `role`, `source_event_ids[]`, `confidence` |

---

## 6. Canonical Incident Record Schema (Layer 5)

Every correlated security incident MUST maintain the following 13 structured sections:

```text
Incident
├── incident_id               (ULID)
├── severity                  (LOW | MEDIUM | HIGH | CRITICAL)
├── confidence                (0.0 - 1.0 calibrated score + uncertainty)
├── affected_assets           (list of asset IDs with Tier 0-3 classification)
├── related_users             (list of canonical user entity IDs)
├── related_alerts            (list of detection_id references)
├── graph_evidence            (subgraph node/edge IDs & Cypher snapshot reference)
├── threat_intelligence       (matched STIX/MISP/OpenCTI indicators & source weights)
├── attack_timeline           (chronological ordered events with provenance event_ids)
├── investigation_hypotheses  (ranked hypotheses + MITRE ATT&CK reference tags)
├── counterevidence           (benign explanations, missing signals, conflicting indicators)
├── recommended_actions       (typed defensive proposals with risk/disruption estimates)
└── resolution_status         (OPEN | INVESTIGATING | PENDING_APPROVAL | CONTAINED | VERIFIED | FALSE_POSITIVE | CLOSED)
```

---

## 7. Response Action & Execution Receipt Schema (Layer 8)

Every defensive action passing through Layer 8 MUST persist:
- `action_id` (ULID) & `idempotency_key` (unique per incident + action + target)
- `incident_id`, `action_type` (`INCREASE_MONITORING`, `RATE_LIMIT`, `BLOCK_IOC`, `ISOLATE_ENDPOINT`, `ESCALATE`)
- `target_entity` + `target_asset_tier` (`TIER_0`..`TIER_3`)
- `autonomy_mode_snapshot` (`MINIMUM` | `BALANCED` | `HIGH` | `CUSTOM`)
- `policy_decision` (`ALLOW` | `REQUIRE_APPROVAL` | `DENY`) + `policy_rule_id`
- `approval_record` (`approver_id`, `approver_role`, `approved_at`, `justification`) when required
- `ttl_seconds` & `expires_at` (mandatory finite expiry for automated containment)
- `rollback_plan` (adapter + inverse command + status)
- `execution_status` (`PENDING` | `EXECUTED` | `FAILED` | `ROLLED_BACK` | `EXPIRED`)
- `verification_result` (`PENDING` | `VERIFIED_EFFECTIVE` | `INEFFECTIVE_ESCALATED` | `FALSE_POSITIVE_ROLLED_BACK`)
