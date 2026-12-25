# VIGILIA — Master Blueprint

**Full Name:** VIGILIA — *Vigilant Intelligence for Graph-Based Intrusion Learning, Investigation, and Action*  
**Domain:** Cybersecurity × Artificial Intelligence × Graph Intelligence × Reinforcement Learning × Autonomous Systems  
**Classification:** Advanced MSc / PhD Research & Production-Oriented Security Engineering  
**Document Status:** Phase 0 Baseline (Frozen Vision v1.0)

---

## 1. Frozen Vision & Philosophy

> **Vision Statement:** VIGILIA is an AI-native autonomous cyber defense intelligence platform that combines real-time telemetry, deep learning, temporal graph intelligence, threat investigation, predictive analytics, reinforcement learning, and policy-controlled autonomous response to continuously protect digital infrastructure.

> **Core Philosophy:** *Observe everything. Understand the threat. Defend intelligently. Learn continuously.*

Conventional intrusion detection systems follow a reactive linear pipeline:

$$\text{Monitor} \rightarrow \text{Detect} \rightarrow \text{Alert}$$

VIGILIA replaces this with a closed, evidence-driven cognitive defense loop:

$$\text{Observe} \rightarrow \text{Understand} \rightarrow \text{Correlate} \rightarrow \text{Investigate} \rightarrow \text{Predict} \rightarrow \text{Decide} \rightarrow \text{Defend} \rightarrow \text{Verify} \rightarrow \text{Learn}$$

### Non-Negotiable Design Principles

1. **Intelligence before autonomy:** Never allow an unverified prediction, single anomaly score, or external reputation match to trigger an unrestricted defensive action.
2. **Evidence before decisions:** Every threat assessment, correlation, hypothesis, and containment recommendation must cite immutable supporting event IDs, model versions, confidence scores, and counterevidence.
3. **Verification before learning:** Every executed response must be verified for actual defensive improvement (not merely API HTTP 200 status) before its outcome enters training datasets or procedural memory.

Crucially, VIGILIA must recognize epistemic uncertainty: when evidence is insufficient, it outputs **`INVESTIGATION_REQUIRED`** or **`UNCERTAIN`** rather than forcing every anomaly into a malicious label.

---

## 2. Ten Core Capabilities

| # | Capability | Objective | Primary Layers |
| :--- | :--- | :--- | :--- |
| C1 | **Continuous Monitoring** | Observe network, endpoint, DNS, identity, and cloud activity via flow-first telemetry | Layers 1–2 |
| C2 | **Anomaly Detection** | Discover statistical and behavioral deviations from entity baselines | Layers 3–4 |
| C3 | **Attack Classification** | Identify known attack categories with calibrated uncertainty and an explicit `UNKNOWN` class | Layer 4 |
| C4 | **Unknown-Threat Discovery** | Surface out-of-distribution (OOD) and novel behavioral clusters without overclaiming zero-day certainty | Layer 4 |
| C5 | **Graph Intelligence** | Model temporal relationships across users, devices, processes, flows, domains, and IPs | Layers 3, 6 |
| C6 | **Threat Intelligence** | Correlate internal observations with STIX/TAXII, MISP, OpenCTI, and historical IOC context | Layer 6 |
| C7 | **Attack Investigation** | Correlate alerts into evidence-backed incidents, timelines, root-cause hypotheses, and ATT&CK mappings | Layer 5 |
| C8 | **Predictive Defense** | Estimate attack progression, asset exposure, and operational impact with calibrated uncertainty | Layer 7 |
| C9 | **Autonomous Response** | Execute policy-bounded, reversible defensive actions with human approval gates and rollback | Layer 8 |
| C10 | **Continuous Learning** | Improve models via offline, analyst-verified datasets, shadow evaluation, and gated promotion | Cross-Cutting |

---

## 3. Nine-Layer Cognitive Defense Architecture + Cross-Cutting Governance

```mermaid
flowchart TB
    L9["Layer 9: Security Command Interface<br/>SOC Dashboard · Threat Graph Explorer · Incident Investigation · Approvals"]
    L8["Layer 8: Autonomous Response Engine<br/>Policy Engine · Risk Evaluator · Approval Manager · Execution · Verification · Rollback"]
    L7["Layer 7: Predictive Defense & RL<br/>Attack Progression Forecasting · Exposure Analysis · Safe RL Policy Agent"]
    L6["Layer 6: Threat Intelligence Engine<br/>STIX/TAXII · MISP · OpenCTI · IOC Enrichment · Campaign Correlation"]
    L5["Layer 5: Cognitive Investigation Engine<br/>Alert Correlator · Incident Manager · Attack Timeline · Root Cause · MITRE Mapper"]
    L4["Layer 4: AI Detection Engine<br/>Anomaly · Classification · OOD Discovery · Temporal GNN · XAI (SHAP/Graph)"]
    L3["Layer 3: Feature & Graph Engine<br/>Feature Extraction · Behavioral Profiling · Entity Resolution · Temporal Cyber Graph"]
    L2["Layer 2: Data Ingestion & Streaming<br/>Kafka · Schema Validator · Event Normalizer · Deduplication · DLQ"]
    L1["Layer 1: Protected Environment<br/>Zeek · Suricata · Endpoint Audit · DNS · Identity · Cloud Telemetry"]
    GOV["Cross-Cutting Governance Layer<br/>RBAC · Least Privilege · Immutable Audit · Safety & Emergency Stop · Model Drift · Privacy · HITL"]

    L1 --> L2 --> L3 --> L4 --> L5 --> L7 --> L8 --> L9
    L6 <--> L5
    L6 <--> L3
    L8 -. "Verification Telemetry" .-> L1
    L8 -. "Verified Outcomes (Offline Gated)" .-> L4
    GOV -. "Enforces Boundaries & Audit" .-> L2
    GOV -. "Enforces Boundaries & Audit" .-> L4
    GOV -. "Enforces Boundaries & Audit" .-> L8
    GOV -. "Enforces Boundaries & Audit" .-> L9
```

### Layer Summaries

- **Layer 1 — Protected Environment:** Authorized sensors collecting flow records and security metadata first (Zeek, Suricata, osquery/auditd, DNS, identity, cloud logs). Full PCAP is reserved strictly for controlled forensic capture.
- **Layer 2 — Data Ingestion & Streaming:** Apache Kafka event backbone with versioned schemas, event normalization into the canonical VIGILIA Event Schema, provenance retention, deduplication, retry policies, and Dead Letter Queues (DLQ).
- **Layer 3 — Feature Engineering & Temporal Graph Engine:** Windowed behavioral features, entity baselines (users, endpoints, servers, segments, services), entity resolution, and temporal graph construction (PyTorch Geometric, Neo4j, NetworkX, Redis) retaining timestamps, provenance, and edge confidence.
- **Layer 4 — AI Detection Engine:** Five decoupled detection modules producing structured detection records (never direct blocking commands):
  - *4.1 Network Anomaly Detection:* Isolation Forest, Autoencoder, VAE, LSTM/GRU, Temporal Transformer.
  - *4.2 Attack Classification:* Random Forest, XGBoost, LightGBM, 1D CNN, sequence classifiers with explicit `UNKNOWN/UNCERTAIN` class.
  - *4.3 Unknown-Threat Discovery:* Deep anomaly scoring, HDBSCAN clustering, density estimation, OOD scoring.
  - *4.4 Graph Neural Network Detection:* GraphSAGE, GAT, Heterogeneous GNNs, Temporal Graph Networks (TGN).
  - *4.5 Explainable AI (XAI):* SHAP attributions for tabular models, graph attribution for GNNs, confidence calibration, and declared limitations.
- **Layer 5 — Cognitive Investigation Engine:** Transforms isolated detections into correlated incidents with attack timelines, root-cause hypotheses, counterevidence, preserved evidence bundles, and MITRE ATT&CK behavioral references (used as reference taxonomy, never standalone proof).
- **Layer 6 — Threat Intelligence Engine:** Ingests STIX 2.1 / TAXII 2.1, MISP, and OpenCTI feeds to enrich IPs, domains, hashes, and campaigns. External IOC reputation updates incident confidence but never independently authorizes destructive containment.
- **Layer 7 — Predictive Defense & Reinforcement Learning:** Forecasts attack progression and critical asset exposure with uncertainty intervals. Hosts the RL defense policy agent trained strictly inside an isolated **Cyber Digital Twin** (Mininet / Containerlab / Docker + Gymnasium + Stable-Baselines3) optimizing security containment against false-positive and operational disruption costs.
- **Layer 8 — Autonomous Response Engine:** Policy-enforced defensive lifecycle (`Detection -> Investigation -> Risk Assessment -> Response Planning -> Policy Validation -> Approval -> Authorized Execution -> Verification -> Rollback/Escalation -> Closure`) supporting four configurable autonomy modes (`MINIMUM`, `BALANCED`, `HIGH`, `CUSTOM`), idempotent execution receipts, action expiry, rate limiting, rollback, and emergency stop.
- **Layer 9 — Security Command Interface:** Next.js + React + TypeScript + Tailwind + React Flow + D3.js command center spanning Security Overview, Threat Graph Explorer, Incident Investigation Workspace, AI Intelligence/Model Center, Response Command Center, and System Health.
- **Cross-Cutting Governance:** Enforces authentication, RBAC, immutable append-only audit logging, secrets isolation, model governance (drift detection, approval-gated promotion, rollback), data retention/privacy, and human-in-the-loop (HITL) controls.

---

## 4. Multi-Agent Cognitive Ecosystem (Post-Stabilization Architecture)

VIGILIA intentionally keeps high-throughput telemetry ingestion, ML/GNN inference, and policy enforcement deterministic and service-driven. Multi-agent orchestration (via **LangGraph + Pydantic + FastAPI + Kafka + PostgreSQL + Redis**) is introduced only after Layers 1–7 stabilize, scoped specifically to reasoning, investigation, and coordination tasks.

| Agent | Role & Scope | Output Contract |
| :--- | :--- | :--- |
| **VIGILIA Orchestrator** | Task routing, state graph coordination, execution tracing | Traceable workflow state |
| **SENTINEL** | Monitoring orchestration, anomaly triage, post-response verification | Structured alert & verification reports |
| **CHRONOS** | Temporal event retrieval and chronological attack reconstruction | Evidence-linked timeline |
| **ARGUS** | Threat intelligence enrichment and cross-entity campaign correlation | Enriched IOC & infrastructure graph |
| **ATHENA** | Incident investigation, hypothesis synthesis, root-cause reasoning | Ranked hypotheses with evidence |
| **SOPHIA** | Adversarial self-check, counterevidence validation, XAI synthesis | Confidence & evidence validation report |
| **ORACLE** | Attack progression forecasting, blast-radius & operational risk estimation | Calibrated risk forecast |
| **AEGIS** | Policy-compliant defensive plan generation and adapter invocation | Action plan submitted to Policy Engine |
| **MNEMOS** | Episodic, semantic, and procedural incident memory curation | Verified knowledge records |

Every agent operates strictly inside Policy & Safety Engine boundaries and cannot bypass RBAC, approval gates, or audit logging.

---

## 5. Phased Stack & Four-Release Execution Strategy

To avoid premature distributed complexity, VIGILIA follows **vertical integration first, intelligence expansion second, autonomy last**.

### Release 1 — VIGILIA CORE (Phases 0–4)
- **Active Stack:** Python (`uv`), FastAPI, PostgreSQL, Redis, Elasticsearch, Apache Kafka, Zeek, Suricata, PyTorch, Scikit-Learn, XGBoost, LightGBM, Prometheus, Grafana, MLflow, DVC, Docker Compose.
- **Outcome:** Reproducible telemetry ingestion, validated datasets, baseline anomaly & attack detection, traceable alerts.

### Release 2 — VIGILIA INTELLIGENCE (Phases 5–7)
- **Additions:** Temporal sequence models (LSTM/GRU/Transformer), OOD discovery, SHAP XAI, Neo4j, PyTorch Geometric, NetworkX, STIX/TAXII/MISP/OpenCTI connectors, Cognitive Investigation Engine.
- **Outcome:** Temporal graph threat reasoning, threat intelligence enrichment, and multi-alert incident reconstruction.

### Release 3 — VIGILIA AUTONOMY (Phases 8–10)
- **Additions:** Predictive progression models, Cyber Digital Twin (Mininet/Containerlab/Gymnasium/SB3), Autonomous Response Engine with policy engine, approvals, verification, and rollback. (Optional Apache Flink for high-volume stateful streaming.)
- **Outcome:** Safe RL defense research in simulation and policy-bounded autonomous containment in authorized labs.

### Release 4 — VIGILIA ASCENDANT (Phases 11–12)
- **Additions:** Full Next.js Security Command Center, multi-agent LangGraph investigation workflows, comprehensive integration/security/adversarial testing, Kubernetes manifests, and reproducible research benchmark release.

---

## 6. Continuous Learning Governance

VIGILIA **never** performs unsupervised online auto-retraining from raw alerts. Model improvement follows a strict 10-stage offline loop:

1. Capture observations with immutable provenance.
2. Preserve raw and normalized evidence bundles.
3. Record verified investigation and response outcomes.
4. Collect analyst-verified labels (including false-positive corrections).
5. Assemble versioned candidate datasets (DVC + integrity hashes).
6. Train candidate models offline with deterministic seeds (MLflow).
7. Evaluate against historical, temporal, cross-dataset, and unseen-attack test suites.
8. Compare against the incumbent production model across all safety & precision/recall gates.
9. Require explicit human sign-off for model promotion.
10. Deploy via shadow/canary mode with live drift monitoring and instant rollback.

---

## 7. Primary Research Identity

VIGILIA centers on five research problems (**R1–R5**, detailed in [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md)), prioritizing two primary publication-grade contributions:
1. **Temporal Graph-Based Multi-Stage Attack Understanding (R2)**
2. **Constrained, Safe Reinforcement Learning for Autonomous Cyber Defense (R3)**

Supported by cross-network generalizability (R1), evidence-grounded explainability (R4), and poisoning-resilient continual adaptation (R5).
