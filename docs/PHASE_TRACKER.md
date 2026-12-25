# VIGILIA — Phase 0 to Phase 12 Development Tracker

**Methodology:** Vertical integration first, intelligence expansion second, autonomy last.  
**Current Active Phase:** Phases 0–3 Complete $\rightarrow$ Ready for Phase 4 (Baseline Detection Intelligence).

---

## Release Overview

| Release | Name | Phases | Target Focus | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Release 1** | **VIGILIA CORE** | Phases 0–4 | Foundation, Core Platform, Telemetry, Datasets, Baseline Detection | **In Progress (Phases 0–3 Complete)** |
| **Release 2** | **VIGILIA INTELLIGENCE** | Phases 5–7 | Advanced/Temporal/OOD Detection, Temporal GNNs, TI & Investigation | Pending |
| **Release 3** | **VIGILIA AUTONOMY** | Phases 8–10 | Predictive Forecasting, Cyber Digital Twin & Safe RL, Controlled Response | Pending |
| **Release 4** | **VIGILIA ASCENDANT** | Phases 11–12 | Security Command Center, Multi-Agent Workflows, Validation & Release | Pending |

---

## Release 1 — VIGILIA CORE (Phases 0–4)

### Phase 0 — Research Foundation and System Specification
**Status:** `COMPLETE (Ready for Sign-Off)`  
**Objective:** Establish exactly what VIGILIA protects, detects, investigates, and defends against, alongside binding research hypotheses, threat model, and evaluation standards.

- [x] Initialize Git repository, `pyproject.toml` (`uv` standardized), `.gitignore`, `.env.example`, `README.md`
- [x] Author [MASTER_BLUEPRINT.md](MASTER_BLUEPRINT.md) (vision, 9-layer + governance architecture, multi-agent plan, 3 principles)
- [x] Author [SYSTEM_REQUIREMENTS.md](SYSTEM_REQUIREMENTS.md) (security boundaries, environments, attack taxonomy, telemetry, autonomy modes, RBAC, asset tiers, FP tolerances, SLOs)
- [x] Author [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md) (R1–R5 formal hypotheses, TGN & Safe RL primary contributions, methodology)
- [x] Author [THREAT_MODEL.md](THREAT_MODEL.md) (STRIDE, MITRE ATLAS, adversarial ML, prompt injection, safety invariants INV-01–INV-08)
- [x] Author [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) (ADR-001 through ADR-010)
- [x] Author [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) (6 datasets & limitations, anti-leakage splits, 5 evaluation dimensions, baselines, ablations)
- [x] Author [DATA_DICTIONARY.md](DATA_DICTIONARY.md) (canonical event/detection/graph/incident/response schemas, Kafka topics, data governance)
- [x] Author [PHASE_TRACKER.md](PHASE_TRACKER.md) (Phase 0–12 acceptance criteria & exit conditions)

**Exit Condition:** Architecture, threat model, data contracts, and evaluation criteria are documented and approved.

---

### Phase 1 — Infrastructure and Core Platform
**Status:** `COMPLETE (Verified)`  
**Objective:** Stand up the operational platform backbone, databases, auth/RBAC, observability, and core registries.
- [x] FastAPI application with `/api/v1` versioning, Pydantic v2 schemas, centralized error handling, structured JSON logging (`structlog`)
- [x] JWT authentication & RBAC enforcement (`VIEWER`, `SOC_ANALYST`, `INCIDENT_COMMANDER`, `ML_ENGINEER`, `SECURITY_ADMIN`)
- [x] Docker Compose stack: PostgreSQL, Redis, Elasticsearch, Apache Kafka (KRaft), Prometheus, Grafana
- [x] Core services & persistence: Identity Service, Configuration Service, Asset Registry (with Tier 0–3 tags), Event Registry, Model Registry, Immutable Audit Service (SHA-256 hash-chained), Notification Service
- [x] `/health/live`, `/health/ready`, Prometheus `/metrics`, backup/restore scripts, CI lint/test baseline
- **Exit Condition:** Deployed platform where all services communicate cleanly, persist state, enforce RBAC, write immutable audit logs, and expose live health/Prometheus metrics.

---

### Phase 2 — Telemetry and Data Ingestion
**Status:** `COMPLETE (Verified)`  
**Objective:** Enable authorized telemetry collection, Kafka streaming, validation, deduplication, and normalization.
- [x] Network Collector adapters (Zeek JSON/TSV flow & DNS logs, Suricata EVE JSON alerts/flows/DNS)
- [x] Endpoint & Identity Collector adapters (osquery/auditd/auth event ingestion)
- [x] Kafka Producer/Consumer framework (`InMemoryKafkaBroker` + `ConfluentKafkaBroker`), topic provisioning, schema validation (`v1.0.0`), sliding-window deduplication engine, retry with backoff & DLQ handling
- [x] Canonical Event Normalizer preserving immutable `provenance` and sanitizing untrusted strings (INV-08)
- **Exit Condition:** Live or replayed telemetry flows end-to-end from collectors through Kafka into normalized topics and Elasticsearch/Event Registry with zero silent drops and working DLQ routing.

---

### Phase 3 — Feature Engineering and Dataset Pipeline
**Status:** `COMPLETE (Verified)`  
**Objective:** Build a leak-free, versioned, reproducible data preparation and behavioral feature pipeline.
- [x] Dataset loaders & validators for CICIDS2017, UNSW-NB15, CSE-CIC-IDS2018 (plus synthetic dataset generator for CI/local testing)
- [x] Canonical feature normalization, missing/Inf handling, duplicate removal, identifier-leakage stripping
- [x] Automated anti-leakage verification suite (chronological splits with embargo gaps, scenario holdout, cross-dataset, and LOAO split managers)
- [x] Behavioral baseline profiler (per-endpoint/user/server rolling windows with outlier-poisoning protection)
- [x] Parquet FeatureStore with SHA-256 artifact manifests, train-only serializable PreprocessingPipeline, and documented dataset limitations
- **Exit Condition:** Every modeling pipeline loads reproducible, leakage-audited, provenance-verified datasets and streaming feature vectors.

---

### Phase 4 — Baseline Detection Intelligence
**Status:** `NEXT`  
**Objective:** Deliver the first end-to-end working ML detection pipeline producing traceable, evaluated alerts.
- [ ] Module 4A (Anomaly Detection): Isolation Forest, One-Class SVM baseline, PyTorch Autoencoder, anomaly scoring & threshold calibration
- [ ] Module 4B (Attack Classification): Random Forest, XGBoost, LightGBM, MLP/1D-CNN classifier, multi-class with `UNKNOWN_SUSPICIOUS`, probability calibration (ECE/Brier)
- [ ] Module 4C (Detection Orchestrator): Stream scoring, structured `DetectionEvent` emission, deduplication, alert persistence, MLflow model version tracking
- [ ] Full evaluation report (PR-AUC, Macro-F1, FPR@budget, detection delay, throughput, cross-time & cross-dataset baselines)
- **Exit Condition:** Working IDS pipeline detects known and anomalous activity on streaming/replayed telemetry and produces reproducible, calibrated, provenance-linked alerts meeting FPR targets.

---

## Release 2 — VIGILIA INTELLIGENCE (Phases 5–7)

### Phase 5 — Advanced AI Detection
**Status:** `PENDING`  
**Objective:** Add temporal sequence learning, unknown-threat (OOD) discovery, explainability, and drift monitoring.
- [ ] Temporal models (LSTM/GRU, Temporal Transformer) over windowed entity event sequences
- [ ] Deep anomaly & OOD discovery (VAE, HDBSCAN clustering, OOD scoring, LOAO unseen-attack evaluation)
- [ ] SHAP attribution engine + uncertainty-aware `INVESTIGATION_REQUIRED` abstention band
- [ ] Model drift monitor (PSI/KS/embedding drift), retraining criteria, and rollback workflow
- [ ] Hybrid vs. single-paradigm ablation report
- **Exit Condition:** Hybrid detector outperforms single-paradigm baselines on temporal and LOAO unseen-threat benchmarks while emitting calibrated uncertainty and verified XAI attributions.

---

### Phase 6 — Graph Intelligence Engine *(Primary Research Milestone — R2)*
**Status:** `PENDING`  
**Objective:** Construct temporal cyber graphs and deploy GNN-based relational threat reasoning.
- [ ] Entity resolution & incremental Temporal Graph Builder (timestamped provenance-bearing edges)
- [ ] Neo4j schema, indexing, Cypher investigation queries, and Neo4j $\leftrightarrow$ PyTorch Geometric subgraph adapter
- [ ] GNN suite: Static GraphSAGE, GAT, Heterogeneous GNN, and Temporal Graph Network (TGN)
- [ ] Graph tasks: suspicious entity scoring, malicious link prediction, coordinated activity detection
- [ ] Research benchmark & ablation study (Tabular vs. Static GNN vs. Temporal GNN; cost/latency profiling)
- **Exit Condition:** VIGILIA links disparate security events across entity relationships and demonstrates statistically verified gains on multi-stage / coordinated intrusion detection.

---

### Phase 7 — Threat Intelligence and Cognitive Investigation
**Status:** `PENDING`  
**Objective:** Correlate alerts and enrich indicators into complete, evidence-backed security investigations.
- [ ] STIX 2.1 / TAXII 2.1, MISP, and OpenCTI ingestion and IOC reputation enrichment
- [ ] Alert Correlator, Incident Manager (13-field canonical incident record), Attack Timeline Reconstructor
- [ ] Root Cause Hypothesis generator with explicit Counterevidence tracking & MITRE ATT&CK reference mapping
- [ ] Evidence preservation bundler and structured Investigation Report generator
- **Exit Condition:** Related multi-source alerts automatically correlate into coherent, evidence-backed incident investigations with timelines, hypotheses, counterevidence, and TI context.

---

## Release 3 — VIGILIA AUTONOMY (Phases 8–10)

### Phase 8 — Predictive Cyber Intelligence
**Status:** `PENDING`  
**Objective:** Estimate likely attack progression, critical asset exposure, and operational impact with uncertainty.
- [ ] Temporal incident sequence builder & progression forecasting models
- [ ] Graph-based asset exposure & blast-radius analyzer (weighted by Tier 0–3 criticality)
- [ ] Uncertainty-calibrated forecast intervals evaluated against observed progression outcomes
- **Exit Condition:** Predictive engine produces calibrated exposure and progression estimates with explicit uncertainty bounds rather than overconfident point predictions.

---

### Phase 9 — Cyber Digital Twin and RL Research *(Primary Research Milestone — R3)*
**Status:** `PENDING`  
**Objective:** Build an isolated Cyber Digital Twin and train safe, constrained RL defensive policies.
- [ ] Seeded isolated Digital Twin (Docker / Mininet / Containerlab) modeling topology, endpoints, services, benign traffic, and authorized multi-stage attack scenarios
- [ ] `Gymnasium` Constrained MDP interface with calibrated reward $R = \alpha S - \beta D - \gamma F - \delta C$ and deterministic Policy Shield
- [ ] Progressive RL benchmark: Rule-Based Baseline $\rightarrow$ Contextual Bandits $\rightarrow$ DQN $\rightarrow$ PPO $\rightarrow$ Constrained Safe RL
- [ ] Evaluation across seen & unseen topologies, Pareto disruption sweeps, and multi-seed statistical significance
- **Exit Condition:** Constrained RL policy demonstrably outperforms rule-based defense in simulation with zero hard-policy violations and bounded operational disruption.

---

### Phase 10 — Autonomous Response Engine
**Status:** `PENDING`  
**Objective:** Implement policy-enforced defensive planning, human approval gates, isolated execution, verification, and rollback.
- [ ] Response Planner, deterministic Policy Enforcement Engine (`MINIMUM`, `BALANCED`, `HIGH`, `CUSTOM`), Risk Evaluator
- [ ] Human Approval Manager, Rate Limiter, Emergency Stop (<= 2s fail-closed), Action Expiry (TTL)
- [ ] Lab-scoped Execution Adapters (firewall/rate-limit/isolation) with idempotency keys & execution receipts
- [ ] Mandatory Post-Action Verification Engine & automated Rollback Manager
- [ ] Fault, false-positive, and partial-execution recovery test suite
- **Exit Condition:** Full 10-step response lifecycle operates safely in the authorized lab with 0 policy violations, verified containment feedback, working rollback, and verified Emergency Stop.

---

## Release 4 — VIGILIA ASCENDANT (Phases 11–12)

### Phase 11 — Security Command Center & Multi-Agent Workflows
**Status:** `PENDING`  
**Objective:** Deliver the Next.js SOC Command Interface and stabilized multi-agent investigation ecosystem.
- [ ] Next.js + TypeScript + Tailwind + React Flow + D3.js + WebSockets frontend
- [ ] Six command views: Security Overview, Threat Graph Explorer, Incident Investigation Center, Response Command Center, AI/Model Center, System Health & Audit Center
- [ ] Stabilized LangGraph multi-agent reasoning workflow (SENTINEL, CHRONOS, ARGUS, ATHENA, SOPHIA, ORACLE, AEGIS, MNEMOS) with full execution traces inside Policy Engine boundaries
- **Exit Condition:** Operators can monitor, explore temporal graphs, investigate evidence, review XAI/drift metrics, approve/rollback actions, and trigger Emergency Stop from one unified UI.

---

### Phase 12 — Integration, Validation and Research Release
**Status:** `PENDING`  
**Objective:** Prove end-to-end engineering reliability, security hardening, and full scientific reproducibility.
- [ ] End-to-end integration, load, throughput, latency, and crash-recovery tests
- [ ] Security & red-team test suite (RBAC, Policy Shield fuzzing, prompt-injection harness, poisoning & evasion evaluation, audit integrity)
- [ ] Final multi-seed benchmark & ablation reports covering R1–R5
- [ ] Kubernetes manifests, deployment/operations handbook, reproducible experiment scripts, and versioned v1.0 release
- **Exit Condition:** All five evaluation axes (Detection, Graph, Investigation, Autonomous Defense, Engineering) pass documented targets with reproducible artifacts and transparent limitations.
