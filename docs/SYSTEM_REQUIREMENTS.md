# VIGILIA — System & Product Requirements Specification

**Document ID:** VIG-SRS-001  
**Version:** 1.0 (Phase 0 Baseline)  
**Status:** Approved for Phase 1 Platform Engineering

---

## 1. Purpose & Scope

This specification defines the functional requirements, non-functional performance targets, security boundaries, supported environments, attack taxonomy, telemetry interfaces, autonomy policies, RBAC model, asset criticality tiers, and false-positive tolerances for **VIGILIA**.

---

## 2. Security Boundaries & Operational Authorization

### 2.1 Authorized Deployment Boundaries
VIGILIA MUST operate exclusively within:
1. **Owned or explicitly authorized lab/enterprise networks** with documented monitoring consent.
2. **Isolated Cyber Digital Twin / Cyber Range environments** (Docker, Mininet, Containerlab) for attack replay, response validation, and RL policy training.
3. **Public, ethically sourced benchmark datasets** for offline model training and cross-dataset validation.

### 2.2 Hard Trust Boundaries
| Boundary | Crossing Data / Control | Required Enforcement |
| :--- | :--- | :--- |
| **B1: Protected Assets -> Ingestion** | Network flows, endpoint/OS logs, DNS, auth telemetry | Authenticated sensor transport (TLS/mTLS), strict schema validation, untrusted-input sanitization, rate caps |
| **B2: External Threat Intel -> Layer 6** | STIX/TAXII, MISP, OpenCTI feeds | Feed signature/source verification, IOC schema validation, read-only enrichment (cannot directly trigger actions) |
| **B3: AI/Agent Reasoning -> Response Engine** | Detection records, incident hypotheses, proposed plans | Deterministic Policy Engine validation; LLM/ML outputs treated as **untrusted proposals**, never executable commands |
| **B4: Response Engine -> Protected Infrastructure** | Firewall rules, rate limits, host isolation commands | Least-privilege isolated execution adapters, RBAC + HITL approval verification, idempotency keys, action TTL, immutable audit log |
| **B5: Operator UI -> Control Plane API** | Dashboard queries, approvals, policy edits, emergency stop | JWT/OIDC authentication, granular RBAC, MFA recommendation for high-impact actions, full audit trail |

---

## 3. Supported Environments

| Environment Tier | Target Phase | Characteristics |
| :--- | :--- | :--- |
| **Single-Node Dev Environment** | Phases 1–7 | Docker Compose on 8-core CPU, 32 GB RAM, 1 TB SSD (optional 8–12 GB GPU); dataset replay & synthetic telemetry |
| **Research Workstation / Lab** | Phases 5–10 | 16–32 CPU cores, 64–128 GB RAM, 2 TB NVMe, 16–24 GB VRAM GPU; GNN training, Cyber Digital Twin, RL experiments |
| **Multi-Node Production-Oriented Lab** | Phases 11–12 | Kubernetes / separated ingestion, inference, HA Kafka, PostgreSQL, Elasticsearch, Neo4j, isolated response execution plane |

---

## 4. Telemetry Sources & Ingestion Requirements

VIGILIA adopts a **flow-first, metadata-first** telemetry strategy. Full packet capture (PCAP) is out of scope for continuous ingestion and reserved for targeted forensic tasks.

| Telemetry Source | Recommended Collector | Target Kafka Topic | Phase |
| :--- | :--- | :--- | :--- |
| Network connection metadata & flows | Zeek (`conn.log`, `http.log`, `ssl.log`) | `network.raw`, `network.flows` | Phase 2 |
| Signature-based network alerts | Suricata (EVE JSON) | `network.raw`, `security.alerts` | Phase 2 |
| DNS queries & responses | Zeek (`dns.log`) / DNS monitor | `dns.events` | Phase 2 |
| Endpoint process & OS audit events | osquery / Linux `auditd` / Fluent Bit | `endpoint.events` | Phase 2 |
| Authentication & IAM events | OS auth logs / IdP audit streams | `identity.events` | Phase 2 |
| Cloud control-plane & VPC flow logs | OpenTelemetry / Cloud collector | `network.flows`, `identity.events` | Phase 2+ |
| External threat intelligence | STIX/TAXII, MISP, OpenCTI | `threat.intel` | Phase 7 |

### Telemetry Integrity Requirements
- **REQ-ING-01:** Every ingested event MUST receive a globally unique `event_id`, UTC ISO-8601 timestamp (NTP-synchronized), schema version, and immutable `provenance` block (`collector`, `source_event_id`, `ingest_timestamp`).
- **REQ-ING-02:** Malformed or schema-invalid events MUST be routed to a Dead Letter Queue (`*.dlq`) with failure reason metadata; ingestion MUST NOT drop events silently.
- **REQ-ING-03:** Duplicate events within configurable sliding windows MUST be flagged or deduplicated while preserving deduplication counters.

---

## 5. Attack Taxonomy & Detection Objectives

### 5.1 Supported Attack Categories
VIGILIA's detection engine MUST classify known patterns while preserving an explicit **`UNKNOWN_SUSPICIOUS`** / **`UNCERTAIN`** category:

| Code | Category | Representative Behaviors |
| :--- | :--- | :--- |
| `BENIGN` | Normal Activity | Baseline user, server, and service behavior |
| `DOS` | Denial of Service | Single-source resource exhaustion, SYN/HTTP floods |
| `DDOS` | Distributed Denial of Service | Multi-source volumetric or application-layer floods |
| `PORTSCAN` | Reconnaissance / Port Scanning | Horizontal/vertical sweeps, banner grabbing |
| `BRUTEFORCE` | Credential Access / Brute Force | SSH/RDP/HTTP authentication spraying or credential stuffing |
| `BOTNET` | Command & Control / Botnet | Periodic beaconing, DGA DNS queries, C2 callbacks |
| `WEB_ATTACK` | Web Application Exploitation | SQLi, XSS, path traversal, command injection patterns |
| `INFILTRATION` | Intrusion / Exfiltration | Unusual outbound transfers, unauthorized tunneling |
| `LATERAL_MOVEMENT` | Suspicious Lateral Movement | Abnormal internal east-west pivoting, anomalous admin auth |
| `UNKNOWN_SUSPICIOUS` | Novel / Out-of-Distribution | Statistically anomalous or multi-hop graph behavior outside known classes |

### 5.2 Detection Engine Requirements
- **REQ-DET-01:** Detection models MUST output structured `DetectionEvent` records (score, calibrated probability, predicted class, uncertainty estimate, model name/version, contributing features/entities, supporting `event_id` list) and MUST NEVER execute blocking commands directly.
- **REQ-DET-02:** Every high-severity detection MUST attach XAI attribution (SHAP feature contributions for tabular models; node/edge importance for GNNs) plus known model limitations.
- **REQ-DET-03:** The system MUST distinguish **anomalous** from **confirmed malicious** and emit `INVESTIGATION_REQUIRED` when confidence or corroborating evidence falls below policy thresholds.

---

## 6. Critical Asset Classification Tiers

Asset criticality directly governs risk scoring, alert prioritization, and autonomous response permissions.

| Tier | Name | Examples | Default Response Restriction |
| :--- | :--- | :--- | :--- |
| **Tier 0** | **Mission-Critical Identity & Control Plane** | Domain Controllers, IdP/SSO, PKI, Hypervisors, VIGILIA Control Plane | **NEVER auto-isolated or auto-blocked.** Mandatory dual-approval or senior admin approval only. |
| **Tier 1** | **Production Core Infrastructure** | Production databases, payment/core API servers, core routers/DNS | Auto-monitoring/telemetry enrichment only. Containment requires explicit human approval (`APPROVAL_REQUIRED`). |
| **Tier 2** | **Standard Business Servers & Workstations** | Application servers, developer/employee endpoints, staging servers | Rate limiting or temporary reversible block permitted only under `HIGH`/`CUSTOM` policy with verified confidence & TTL. |
| **Tier 3** | **Disposable / Lab / Honeypot Assets** | Isolated cyber range VMs, ephemeral sandbox containers, lab test hosts | Full policy-bounded containment and rollback testing permitted under `BALANCED` or `HIGH` modes. |

---

## 7. Autonomous Response Modes & Safety Rules

| Mode | Default? | Automated Investigation | Low-Risk Actions (e.g., enhanced logging, enrichment) | Containment Actions (rate-limit, block IOC, isolate host) | Rollback & Audit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`MINIMUM` (Advisory)** | **YES (Factory Default)** | Yes (read-only) | Recommend only | Recommend only; human executes all actions | Full audit |
| **`BALANCED` (Supervised)** | No | Yes | Auto-execute (policy-listed) | Require explicit human approval | Full audit + rollback |
| **`HIGH` (Policy-Bounded)** | No | Yes | Auto-execute | Auto-execute ONLY for explicitly whitelisted Tier 2/3 policies meeting confidence & multi-signal gates; escalate high-impact | Full audit + auto-expiry + rollback |
| **`CUSTOM`** | No | Configurable | Per-action & per-asset-tier policy | Per-action permissions, confidence floor, TTL, approval quorum, rate caps | Full audit + rollback |

### Mandatory Response Safety Requirements
- **REQ-RES-01 (No Single-Signal Containment):** No containment action may trigger solely from a single ML probability score or a single external IOC reputation match.
- **REQ-RES-02 (Global Emergency Stop):** A single authenticated Emergency Stop switch MUST immediately halt all automated action execution across all modes within <= 2 seconds while preserving monitoring and audit logging.
- **REQ-RES-03 (Action Expiry & Reversibility):** All automated network blocks, rate limits, and endpoint isolations MUST carry an explicit TTL (time-to-live) and a registered rollback procedure.
- **REQ-RES-04 (Idempotency & Receipts):** Every action request MUST carry an idempotency key and persist an immutable execution receipt before and after execution.
- **REQ-RES-05 (Mandatory Post-Action Verification):** Every executed containment MUST trigger a verification check confirming whether malicious activity actually ceased; verification failure triggers escalation or rollback.
- **REQ-RES-06 (Rate Limits):** Automated actions MUST enforce global and per-asset-segment hourly rate limits to prevent cascading self-inflicted DoS.

---

## 8. User Permission Levels (RBAC Matrix)

| Role | View Telemetry & Dashboards | Manage Incidents & Labels | Approve Low/Med Containment | Approve Tier 0/1 Containment | Edit Autonomy Policies & Emergency Stop | Manage Models & Users |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VIEWER` (Auditor/Observer)** | Read-only | Read-only | No | No | No | No |
| **`SOC_ANALYST` (Tier 1/2)** | Yes | Yes (triage, feedback labels) | Tier 2/3 only | No | Trigger Emergency Stop only | No |
| **`INCIDENT_COMMANDER` (Tier 3)** | Yes | Yes (close, override hypotheses) | Yes | Yes (with audit justification) | Trigger Emergency Stop; request policy change | No |
| **`ML_ENGINEER` (Researcher)** | Yes (metrics/datasets) | Read-only | No | No | No | Register/evaluate models; propose promotion |
| **`SECURITY_ADMIN`** | Yes | Yes | Yes | Yes (dual-control recommended) | Yes (edit policies, toggle modes, reset E-Stop) | Promote models, manage RBAC & keys |

---

## 9. False-Positive Tolerance & Operational SLOs

### 9.1 False-Positive Tolerance Targets
| Scope | Target Threshold | Rationale |
| :--- | :--- | :--- |
| **Alerting Pipeline (Supervised + Hybrid)** | **FPR <= 1.0%** on in-distribution validation; **<= 3.0%** on temporal/cross-dataset evaluation | Prevents SOC alert fatigue while maintaining high recall |
| **High-Severity Correlated Incidents** | **Precision >= 90%** (<= 10% benign escalations) | Investigations fuse multiple signals (detection + graph + TI) |
| **Automated Containment (Tier 2/3 under `HIGH`)** | **False Containment Rate <= 0.1%** (zero tolerance for Tier 0/1 disruption) | Preserves availability and trust in autonomous defense |
| **Policy Violation Count** | **0** across all tests and live operation | Hard safety invariant |

### 9.2 System Performance Targets (SLOs)

| Metric | Release 1 (Single-Node Dev) | Release 4 (Production-Oriented Lab) |
| :--- | :--- | :--- |
| **Sustained Ingestion Throughput** | >= 1,000 normalized events/sec | >= 10,000 normalized events/sec |
| **Tabular Detection Inference Latency (p95)** | <= 50 ms per event batch | <= 20 ms per event batch |
| **Graph Update + GNN Scoring Latency (p95)** | N/A (Phase 6+) | <= 500 ms per mini-batch/window |
| **End-to-End Alert Latency (Ingest -> Alert, p95)** | <= 2.0 seconds | <= 5.0 seconds (including graph correlation) |
| **Incident Correlation Latency (p95)** | N/A (Phase 7+) | <= 15 seconds |
| **Emergency Stop Propagation Latency** | <= 2.0 seconds | <= 1.0 second |
| **Core API Health Availability** | >= 99.0% (dev/lab) | >= 99.9% (HA deployment) |
| **Audit Log Durability** | 100% write-ahead persisted before action execution | 100% immutable append-only with hash chaining |

---

## 10. Non-Functional Requirements

- **Reproducibility (REQ-NFR-01):** All dataset splits, feature pipelines, model training runs, and RL simulations MUST be reproducible via pinned random seeds, DVC data hashes, and MLflow experiment metadata.
- **Observability (REQ-NFR-02):** All services MUST expose structured JSON logs (`structlog`), `/health/live` and `/health/ready` endpoints, and Prometheus metrics (ingestion rate, lag, inference latency, error counts, drift metrics).
- **Privacy & Data Minimization (REQ-NFR-03):** Telemetry retention policies MUST support configurable TTLs (e.g., 30 days hot Elasticsearch, 90–365 days cold/archived incident evidence) and pseudonymization of user PII in research exports.
- **Fail-Safe Degradation (REQ-NFR-04):** If ML inference, Neo4j, or an LLM agent fails, VIGILIA MUST degrade cleanly to rule/signature alerting + `MINIMUM` advisory mode rather than failing open into uncontrolled actions or halting telemetry ingestion.
