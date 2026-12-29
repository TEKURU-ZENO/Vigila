# VIGILIA — Phase 0 to Phase 31 Development, External Validation & Revalidation Tracker

**Methodology:** Vertical integration first, intelligence expansion second, autonomy last, external scientific validation & reproducibility throughout.  
**Current Active Phase:** **ALL PHASES (0–31) COMPLETE — Release v3.1.0 (`VIGILIA PHASE 31 REVALIDATION`) Delivered & Verified.**

---

## Release Overview

| Release | Name | Phases | Target Focus | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Release 1** | **VIGILIA CORE** | Phases 0–4 | Foundation, Core Platform, Telemetry, Datasets, Baseline Detection | **COMPLETE (Verified)** |
| **Release 2** | **VIGILIA INTELLIGENCE** | Phases 5–7 | Advanced/Temporal/OOD Detection, Temporal GNNs, TI & Investigation | **COMPLETE (Verified)** |
| **Release 3** | **VIGILIA AUTONOMY** | Phases 8–10 | Predictive Forecasting, Cyber Digital Twin & Safe RL, Controlled Response | **COMPLETE (Verified)** |
| **Release 4** | **VIGILIA ASCENDANT** | Phases 11–12 | Security Command Center, Multi-Agent Workflows, Validation & Release (`v1.0.0`) | **COMPLETE (Verified)** |
| **Release 5** | **VIGILIA MATURATION** | Phases 13–20 | Audit Remediation: Provenance, CIs, UDA, Leakage-Proof TGN, Safe RL 2.0, Response 2.0, 3-Pipeline CI (`v2.0.0`) | **COMPLETE (Verified)** |
| **Release 6** | **VIGILIA EXTERNAL VALIDATION** | Phases 21–24 | Full-Scale Disjoint Datasets, Real `TON_IoT` Zeek Graph + G7–G11, Independent CAGE Range + Recurrent Safe PPO, Fault Injection & Runbooks (`v2.1.0`) | **COMPLETE (Verified)** |
| **Release 7** | **VIGILIA RESEARCH RELEASE** | Phases 25–30 | Locked CI (`uv.lock`), Prospective UTC Temporal Graph, Unified Response Runtime + OS-Subprocess Tests, Literature Matrix & 1.12M Full-Capture 15-Comparator Benchmark, NASim-Spec Range & E2E Streaming Validation, v3.0.0 Provenance & Replication Guide | **COMPLETE (Verified)** |
| **Release 8** | **VIGILIA PHASE 31 REVALIDATION** | Phase 31 | Frozen v3.0.0 baseline, Corrected `P01`/`P03`/`P05`/`P06` & Excluded `P02`, Full-Row `1,124,023`-Flow `XeNIDS` (`8` LODO + `12` single-source), `DI-NIDS`, `5-UDA`, 12 Directed Pairs, Calibration & Dedup Ablations, Class-Balanced `RecurrentSafePPO`, PostgreSQL Coordination Backend, Hardened CI (`v3.1.0`) | **COMPLETE (Verified)** |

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
**Status:** `COMPLETE (Verified)`  
**Objective:** Deliver the first end-to-end working ML detection pipeline producing traceable, evaluated alerts.
- [x] Module 4A (Anomaly Detection): Isolation Forest, One-Class SVM baseline, PyTorch Autoencoder, anomaly scoring & validation-only FPR threshold calibration
- [x] Module 4B (Attack Classification): Random Forest, XGBoost, LightGBM/HGB, PyTorch MLP classifier, multi-class with `UNKNOWN_SUSPICIOUS` abstention, temperature-scaling probability calibration (ECE/Brier)
- [x] Module 4C (Detection Orchestrator): Stream scoring, structured `DetectionEvent` emission, Redis alert deduplication, Kafka `security.alerts` publishing, ES indexing, `/api/v1/detections` API
- [x] Full evaluation harness (`DetectionEvaluator` + `scripts/training/run_release1_2_benchmarks.py` reporting PR-AUC, Macro-F1, FPR/FNR, ECE, Brier, latency p50/p95, throughput, and cross-dataset transfer)
- **Exit Condition:** Working IDS pipeline detects known and anomalous activity on streaming/replayed telemetry and produces reproducible, calibrated, provenance-linked alerts.

---

## Release 2 — VIGILIA INTELLIGENCE (Phases 5–7)

### Phase 5 — Advanced AI Detection
**Status:** `COMPLETE (Verified)`  
**Objective:** Add temporal sequence learning, unknown-threat (OOD) discovery, explainability, and drift monitoring.
- [x] Temporal models (PyTorch LSTM, GRU, Temporal Transformer) over chronological sliding event sequences
- [x] Deep anomaly & OOD discovery (PyTorch VAE, HDBSCAN unknown-pattern clustering, Mahalanobis+VAE OOD scoring, LOAO unseen-attack evaluation)
- [x] Local SHAP-compatible feature attribution engine with automated Deletion/Insertion Faithfulness evaluation + uncertainty-aware `INVESTIGATION_REQUIRED` abstention
- [x] Model drift monitor (`PSI` + `KS` statistical tests, prediction entropy shift, retraining/rollback triggers)
- **Exit Condition:** Hybrid detector identifies known malicious patterns and OOD deviations with calibrated uncertainty, faithfulness-verified explanations, and automated drift detection.

---

### Phase 6 — Graph Intelligence Engine *(Primary Research Milestone — R2)*
**Status:** `COMPLETE (Verified)`  
**Objective:** Construct temporal cyber graphs and deploy GNN-based relational threat reasoning.
- [x] Entity resolution (`EntityResolver` with alias binding & 10-node ontology) & incremental `TemporalCyberGraph` retaining timestamps, provenance `source_event_ids`, and edge confidence
- [x] `Neo4jGraphStore` with Cypher schema constraints/indexes, parameterized temporal MERGE queries, and PyTorch Geometric `Data` export adapter
- [x] PyTorch Geometric GNN suite: `GraphSAGENet`, `GATNet` (with interpretable edge attention weights), `HeterogeneousGNN`, and `TemporalGraphNetwork` (TGN with continuous-time encoding, GRU node memory, node risk + link prediction heads)
- [x] Automated 6-variant Graph Ablation Suite (Static GraphSAGE vs GAT vs HeteroGNN vs Full TGN vs No-Timestamps vs No-DNS-Edges + latency profiling)
- **Exit Condition:** VIGILIA links disparate security events across entity relationships and produces graph-supported threat assessments and ablations.

---

### Phase 7 — Threat Intelligence and Cognitive Investigation
**Status:** `COMPLETE (Verified)`  
**Objective:** Correlate alerts and enrich indicators into complete, evidence-backed security investigations.
- [x] STIX 2.1 bundle parser, MISP event & OpenCTI observable normalizers, `ThreatIntelEngine` with RFC 1918/internal allowlist protection, graph linking, and campaign correlation
- [x] `MitreAttackMapper` (behavioral reference taxonomy, never standalone proof)
- [x] `AttackTimelineReconstructor`, `RootCauseAnalyzer` (ranked hypotheses + explicit counterevidence), and SHA-256 checksummed `EvidenceManager`
- [x] `IncidentManager` correlating multi-source alerts into the exact 13-field canonical Incident schema + Markdown Investigation Report generator + `/api/v1/threat-intel/*` & `/api/v1/incidents/*` APIs
- **Exit Condition:** Related multi-source alerts automatically correlate into coherent, evidence-backed 13-field incident investigations with timelines, hypotheses, counterevidence, and TI context.

---

## Release 3 — VIGILIA AUTONOMY (Phases 8–10)

### Phase 8 — Predictive Cyber Intelligence
**Status:** `COMPLETE (Verified)`  
**Objective:** Estimate likely attack progression, critical asset exposure, and operational impact with uncertainty.
- [x] `AttackProgressionForecaster`: Bayesian Dirichlet-Markov sequence forecasting with 90% Monte Carlo credible intervals, epistemic uncertainty, and Brier calibration evaluation
- [x] `AssetExposureAnalyzer`: Graph-based blast-radius reachability over `TemporalCyberGraph` weighted by Tier 0–3 asset criticality with hop-scaled uncertainty bands
- [x] `PredictiveRiskEngine`: Calibrated `15m`/`1h`/`24h` risk horizons, Tier 0/1 at-risk escalation, and `/api/v1/prediction/incidents/{id}` API
- **Exit Condition:** Predictive engine produces calibrated exposure and progression estimates with explicit uncertainty bounds rather than overconfident point predictions.

---

### Phase 9 — Cyber Digital Twin and RL Research *(Primary Research Milestone — R3)*
**Status:** `COMPLETE (Verified)`  
**Objective:** Build an isolated Cyber Digital Twin and train safe, constrained RL defensive policies.
- [x] Seeded isolated `CyberDigitalTwin` modeling seen (`enterprise_standard`) and unseen (`enterprise_unseen`) topologies, Tier 0–3 assets, benign traffic loads, and 4 authorized scenarios (`lateral_ransomware`, `c2_exfiltration`, `credential_pivot`, `false_positive_storm`)
- [x] Gymnasium-compatible Constrained MDP (`CyberDefenseEnv`) with 8 discrete actions, calibrated reward $R = \alpha S - \beta D - \gamma F - \delta C$, disruption/FP cost channels, and deterministic Layer 8 Policy Shield (`0` Tier 0/1 policy violations)
- [x] Progressive 6-policy benchmark (`NoDefense`, `RuleBased`, `ContextualBandit LinUCB`, `DQN`, `PPO`, `ConstrainedSafePPO` with Lagrangian dual multipliers) evaluated across seen & unseen topologies (`scripts/training/run_phase9_rl_benchmark.py`)
- **Exit Condition:** Constrained RL policies operate across seen and unseen simulated topologies with zero hard-policy violations and tracked disruption/containment trade-offs.

---

### Phase 10 — Autonomous Response Engine
**Status:** `COMPLETE (Verified)`  
**Objective:** Implement policy-enforced defensive planning, human approval gates, isolated execution, verification, and rollback.
- [x] `PolicyEngine` enforcing `MINIMUM`, `BALANCED`, `HIGH`, and `CUSTOM` modes, `INV-02` Tier 0/1 approval gate, `INV-03` multi-signal corroboration, `INV-04` Emergency Stop, `INV-05` finite TTL, and hourly rate limits
- [x] `ResponsePlanner` + `RiskEvaluator` + RBAC-gated `ApprovalManager` (`APPROVE_CONTAINMENT_LOW` vs `APPROVE_CONTAINMENT_HIGH`)
- [x] Isolated `LabExecutionAdapter` with idempotency key deduplication, TTL action expiry, simulated partial-failure handling, and immutable `ExecutionReceipt`s
- [x] Mandatory `VerificationEngine` (auto-rollback on false positive, escalation on continued threat) + `RollbackManager` + TTL expiry sweeper + `/api/v1/response/*` APIs
- **Exit Condition:** Full 10-step response lifecycle operates safely in the authorized lab with 0 policy violations, verified containment feedback, working rollback, and verified Emergency Stop.

---

## Release 4 — VIGILIA ASCENDANT (Phases 11–12)

### Phase 11 — Security Command Center & Multi-Agent Workflows
**Status:** `COMPLETE (Verified)`  
**Objective:** Deliver the Next.js SOC Command Interface and stabilized multi-agent investigation ecosystem.
- [x] Next.js 15 + React 19 + TypeScript + Tailwind CSS + Zustand frontend (`frontend/`) with live/demo API client
- [x] Six command views: Security Overview, Threat Graph Explorer, Incident Investigation & 8-Agent Center, Response Command Center (HITL approvals + Emergency Stop), AI/Model Center, System Health & Audit Center
- [x] Stabilized LangGraph 8-agent cognitive workflow (`SENTINEL`, `CHRONOS`, `ARGUS`, `ATHENA`, `SOPHIA`, `ORACLE`, `AEGIS`, `MNEMOS`) with full execution traces inside Policy Engine boundaries + Episodic/Semantic/Procedural verification-gated memory + live WebSocket stream (`/api/v1/ws/telemetry`)
- **Exit Condition:** Operators can monitor, explore temporal graphs, investigate evidence, review benchmarks, approve/rollback actions, and trigger Emergency Stop from one unified UI.

---

### Phase 12 — Integration, Validation and Research Release
**Status:** `COMPLETE (Verified)`  
**Objective:** Prove end-to-end engineering reliability, security hardening, and full scientific reproducibility.
- [x] End-to-end 8-agent ecosystem, WebSocket, ingestion throughput SLO (>= 1,000 EPS), and crash/fail-closed recovery tests
- [x] Security & red-team test suite: RBAC negative controls, Policy Shield, indirect prompt-injection defense (`SOPHIA` + `INV-08`), adversarial evasion perturbation check, `MNEMOS` poisoning resistance, and SHA-256 audit tamper detection
- [x] Reproducible benchmark artifacts (`research/reports/release1_2_benchmark.json`, `research/reports/phase9_rl_benchmark.json`) and [VIGILIA_RESEARCH_TECHNICAL_REPORT.md](../research/reports/VIGILIA_RESEARCH_TECHNICAL_REPORT.md)
- [x] Restricted-Pod-Security Kubernetes manifests (`infrastructure/k8s/vigilia-api.yaml`), GitHub Actions CI, [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md), and versioned v1.0.0 release
- **Exit Condition:** All five evaluation axes (Detection, Graph, Investigation, Autonomous Defense, Engineering) pass documented targets with reproducible artifacts and transparent limitations.

---

## Release 5 — VIGILIA MATURATION (Phases 13–20 — Senior Engineering & Cybersecurity Audit Remediation)

### Phase 13 — Scientific Integrity & Benchmark Remediation
**Status:** `COMPLETE (Verified)`
- [x] Honest row-based dataset scale tiers (`MEDIUM_SUBSET`, `SMALL_SUBSET`), upstream source fractions, landing URLs, licenses, and SHA-256 checksums in `research/datasets/real/real_datasets_manifest.json`
- [x] Deduplication audit (`dedup_mode`: `exact_feature_dedup` vs `raw_preserve_repeats`, exact `dedup_key_columns`, `class_distribution_before` vs after, `label_shift_detected`) in `DatasetLoader` & `DataValidator`
- [x] Shared statistical evaluation engine (`research/evaluation/`): stratified & grouped/block bootstrap 95% CIs, paired bootstrap comparisons, Holm-Bonferroni multiple-testing correction, validation-only frozen operating points, and diagnostic-only score-orientation audit (`ROC-AUC < 0.5`)
- [x] Unified `DetectionModelContract` and separated `PredictionRecord` (`backend/detection/contract.py`)
- [x] Mandatory `"is_synthetic": true` provenance headers added to all RL benchmark artifacts

### Phase 14 — Cross-Network Generalization Research
**Status:** `COMPLETE (Verified)`
- [x] Canonical feature compatibility ontology (`DIRECTLY_COMPATIBLE`, `TRANSFORMABLE`, `DATASET_SPECIFIC`, `UNAVAILABLE`) in `backend/detection/domain_adaptation/ontology.py`
- [x] Strict regime separation (`ZERO_SHOT_DOMAIN_GENERALIZATION` vs `UNSUPERVISED_DOMAIN_ADAPTATION` with zero target labels): `CORALAligner` and PyTorch `DANNDetector` (GRL)
- [x] Reproducible 2,000-resample Phase 14 benchmark (`research/reports/phase14_cross_domain_benchmark.json`) preserving both statistically significant UDA gains and remaining operational FPR/calibration failures

### Phase 15 — Temporal Graph Research Validation
**Status:** `COMPLETE (Verified)`
- [x] Formal versioned `GraphSnapshot` contract (`backend/graph_intelligence/temporal_graph/snapshot.py`) enforcing `event_time_cutoff` future-edge rejection, deterministic order-invariant replay, zero label-in-attribute checks, and entity-disjoint holdouts
- [x] Experiments G1–G6 (`research/reports/phase15_graph_benchmark.json`): Tabular (`XGBoost`, `MLP`) vs `GraphSAGE` vs `GAT` vs `TGN`, timestamp & edge-type ablations, cross-network zero-shot graph transfer, paired Holm-Bonferroni significance (`+0.1404 PR-AUC`, `adj_p=0.008`), and attack reconstruction fidelity (`0%` unsupported-edge rate)

### Phases 16–17 — Cyber Digital Twin 2.0 & Safe RL 2.0
**Status:** `COMPLETE (Verified)`
- [x] Level 2 Stochastic Enterprise Digital Twin (`backend/simulation/stochastic_twin/env_v2.py`): 4 diverse 12–16 asset topologies (2 seen, 2 unseen), 6 stochastic scenarios (including sensor outages & slow stealth), observation noise, delayed detection, and benign traffic bursts
- [x] 4-component architecture (`EnvironmentStateEstimator -> DefensePolicy -> IndependentSafetyShield -> DeterministicExecutionController`) enforcing `0` hard-policy violations across 1,260 unseen episodes
- [x] Multi-seed Safe RL 2.0 benchmark (`research/reports/phase17_safe_rl_v2_benchmark.json`, 3 train seeds × 5 eval seeds, 7 policies, CVaR-95, Pareto front, checkpoint SHA-256s, `"is_synthetic": true`) transparently reporting that `RuleBased` beats short-horizon RL under partial observability

### Phase 18 — Autonomous Response 2.0 Hardening
**Status:** `COMPLETE (Verified)`
- [x] Immutable `PolicySnapshot` with `policy_version` drift rejection, dedicated manual & per-segment hourly quotas
- [x] Cryptographic `plan_digest` binding, ticket expiry (`ApprovalStatus.EXPIRED`), and single-use replay rejection (`ApprovalStatus.CONSUMED`)
- [x] Thread-safe atomic `ExecutionLeaseManager` (`backend/response/safety/leases.py`) + explicit `ExecutionMaturity.ISOLATED_LAB` receipt labeling
- [x] `IndependentVerificationEvidence` enforcing `VerificationStatus.VERIFICATION_INCONCLUSIVE` whenever telemetry coverage `< 50%` and rollback on collateral service disruption

### Phase 19 — Frontend Production Build & 3-Pipeline CI/CD
**Status:** `COMPLETE (Verified)`
- [x] Command Center v2.0 UI: unmistakable `DEMO MODE` vs `LIVE API` badge, epistemic uncertainty/limitations banner, `ISOLATED_LAB` maturity label, locked `frontend/package-lock.json`, verified `npm run typecheck` and `npm run build`
- [x] Three-pipeline GitHub Actions release architecture: `ci-engineering.yml` (PR gate + `npm ci` + Next build + secret & dataset SHA checks), `ci-research-benchmarks.yml` (provenance & `is_synthetic` schema validation), `ci-release-validation.yml` (security/E2E suite, reproducibility manifest SHA-256 verification, SBOM upload)

### Phase 20 — Independent Research Validation & Release v2.0.0
**Status:** `COMPLETE (Verified)`
- [x] Authored [MODEL_CARDS.md](MODEL_CARDS.md), [DATA_CARDS.md](DATA_CARDS.md), updated [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md) (epistemic status matrix), and revised [VIGILIA_RESEARCH_TECHNICAL_REPORT.md](../research/reports/VIGILIA_RESEARCH_TECHNICAL_REPORT.md) with strict `[DEMONSTRATED]` / `[IMPLEMENTED]` / `[PROPOSED]` claim separation
- [x] Generated `research/REPRODUCIBILITY_MANIFEST.json` with SHA-256 hashes of all datasets, benchmarks, and reports
- [x] Full verification suite (`ruff`, `pytest`, Next.js production build, YAML schema checks) passed and tagged `v2.0.0`

---

## Release 6 — VIGILIA EXTERNAL VALIDATION (Phases 21–24 — v2.1.0 Audit Programme)

### Phase 21 — Independent Full-Scale Dataset Validation
**Status:** `COMPLETE (Verified)`
- [x] Expanded real raw coverage (`214,394` real flows: `60k` CICIDS2017, `60k` UNSW-NB15, `60k` TON_IoT, `100%` NSL-KDD `34,394` rows) preserving raw repeated flows (`dedup_mode="raw_preserve_repeats"`)
- [x] Strictly non-transductive disjoint session-block adaptation/test splits recorded in `research/reports/phase21_data_partition_manifest.json` (`adapt_test_overlap_rows = 0`)
- [x] Added two new generalization/adaptation baselines (`Domain-Jitter DG` [zero-shot] & `SubspaceAlignmentAdapter` [disjoint UDA]) alongside Source-Only, CORAL, and DANN across a 6-pair multi-source transfer matrix (`research/reports/phase21_full_scale_benchmark.json`)
- [x] Block-bootstrap 95% CIs + Phipson-Smyth finite-sample p-value floor (`> 0`, never literal `0.0`)

### Phase 22 — Real-World Graph Intelligence & Shortcut Audits (G7–G11)
**Status:** `COMPLETE (Verified)`
- [x] Track A (`G7`–`G11`): Temporal scrambling (`G8`: `-0.631 F1` confirming temporal reliance), entity UUID permutation (`G9`: `identifier_shortcut_detected = false`), feature confounder ablation (`G10`), and independent Peer-Mesh generator (`G11`: `TGN F1=0.795` vs `XGBoost F1=0.521`)
- [x] Track B (`is_synthetic: false`): Real-world multi-host + DNS + service temporal graph built from `25,000` real `TON_IoT` Zeek flows (`2,274` entities, `3,522` edges; `TGN ROC-AUC=0.997, F1=0.974, ECE=0.014`)
- [x] Upgraded `TemporalCyberGraph.extract_subgraph` with explicit `investigation_role` labels (`CONFIRMED_EVIDENCE`, `ATTACK_ASSOCIATED`, `CONTEXTUAL_NEIGHBOR`, `UNRESOLVED`)

### Phase 23 — Independent Cyber Range Evaluation & Improved Recurrent Safe RL
**Status:** `COMPLETE (Verified)`
- [x] Built independent CAGE-inspired Cyber Range (`backend/simulation/independent_range/range_env.py`) with 4-stage Red-Team FSM, decoys, service restoration, and 2 unseen topologies (`cage_unseen_bank_16`, `cage_unseen_hospital_15`)
- [x] Passed all 6/6 formal `FrozenSafetyShield` independence checks (`backend/simulation/independent_range/shield_audit.py`) with `0` policy violations
- [x] Implemented upgraded **`RecurrentSafePPOAgent` (GRU-GAE + safe warm-start + Lagrangian bounds)** cutting Level 2 Twin damage by `55%` and false containments by `56%` vs stateless `ConstrainedSafePPO`, alongside multi-seed evaluation in `research/reports/phase23_independent_range_benchmark.json`

### Phase 24 — Operational Deployment, Fault-Injection & Release Hardening
**Status:** `COMPLETE (Verified)`
- [x] 4-stage dual-control `ExecutionMaturity` ladder (`SIMULATED`, `ISOLATED_LAB`, `AUTHORIZED_TEST_NETWORK`, `PRODUCTION_APPROVED`)
- [x] All 8 fault-injection tests passing (`tests/security/test_phase24_operational_validation.py`): concurrent worker race, cross-restart SQLite approval replay, policy drift, adapter failure, receipt crash reconciliation, in-flight Emergency Stop abort, scoped adapter boundary, and sustained `>= 1,000 EPS` Zeek telemetry verification
- [x] Authored [OPERATIONAL_RUNBOOKS.md](OPERATIONAL_RUNBOOKS.md), fixed `tests/end_to_end` + CycloneDX SBOMs + frontend build in `ci-release-validation.yml`, updated `README.md` with explicit limitations, verified full suite, and tagged **`v2.1.0`**

---

## Release 7 — VIGILIA RESEARCH RELEASE (Phases 25–30 — Lead-Grade Reproducibility & External Validation)

### Phase 25 — Reproducible CI & Release Integrity
**Status:** `COMPLETE (Verified)`
- [x] Pinned `fastapi>=0.115.0,<0.137.0`, `starlette>=0.40.0,<1.11.0`, `httpx>=0.27.0,<1.0.0` (resolving the `starlette 1.11.2 / httpx2` CI failure) and committed cross-platform `uv.lock` (`147` packages)
- [x] Switched all 3 GitHub Actions workflows (`ci-engineering.yml`, `ci-research-benchmarks.yml`, `ci-release-validation.yml`) to `uv sync --locked`
- [x] Built automated validation & supply-chain scripts: `research/validation/validate_manifest.py`, `research/validation/validate_benchmarks.py`, `scripts/generate_sbom.py` (CycloneDX 1.5 JSON), and `scripts/verify_release.py` (`research/RELEASE_PROVENANCE.json`)

### Phase 26 — Genuine Prospective Temporal Graph Evaluation
**Status:** `COMPLETE (Verified)`
- [x] Strict authentic UTC timestamp parser & quality auditor (`research/experiments/phase26_temporal/ingest_timestamps.py`) refusing silent row-index timestamp fabrication on raw CSVs lacking `ts`
- [x] Strictly prospective `t <= T_cutoff` graph/feature construction with independent `t > T_cutoff` future-horizon labels (`0` future edges leaked across train & test audits)
- [x] 9-comparator prospective benchmark (`research/reports/phase26/temporal_benchmark.json`, `is_synthetic: true`) transparently reporting that `RandomForest` (`ROC=0.909`) and `Static GAT` (`F1=0.597`) lead under small-sample prospective horizons while `TGN` (`ROC=0.814, F1=0.463`) outperforms `TGN-shuffled` (`F1=0.374`)

### Phase 27 — Unified Autonomous Response Runtime
**Status:** `COMPLETE (Verified)`
- [x] Implemented transactional cross-process `DistributedLeaseManager` with monotonic `fencing_token` & `StaleFencingTokenError` (`backend/response/coordination/distributed_lease.py`)
- [x] Implemented append-only SQLite `ExecutionIntentJournal` (`backend/response/runtime/execution_journal.py`), `BlockingLabExecutionAdapter`, and mandatory `ResponseExecutionService` (`backend/response/runtime/execution_service.py`) wired directly into `AutonomousResponseEngine` with zero bypass paths
- [x] Verified via real multi-threaded blocking in-flight Emergency Stop compensating rollback AND independent OS `subprocess.run` cross-process lease conflict, stale fencing rejection, restart approval replay blocking, and crash intent reconciliation (`tests/security/test_phase27_unified_runtime_subprocess.py`)

### Phase 28 — Literature Positioning & Full-Capture 15-Comparator Matrix
**Status:** `COMPLETE (Verified)`
- [x] Authored structured 6-paper literature matrix (`research/literature/ids_generalization_matrix.csv`, `research/literature/RELATED_WORK.md`) with strict `REPORTED_BY_AUTHORS` / `NOT_REPORTED` evidence tags
- [x] Audited **1,124,023 real cached flows** in `6.58s` (`206.6 MB` peak RAM) with full 64-character per-capture-file SHA-256 digests (`research/reports/phase28/full_capture_report.json`)
- [x] Executed 15-comparator × 4-direction matrix across `137,212` disjoint real test flows (`B=1,000`, Holm-Bonferroni, full 64-char partition hashes, `BalAcc`, `MCC`, `ECE`, zero-positive warnings) in `research/reports/phase28/{transfer_matrix,statistical_report}.json`

### Phase 29 — External NASim-Spec Cyber Range & E2E Streaming Validation
**Status:** `COMPLETE (Verified)`
- [x] Built independently specified NASim-compatible POMDP cyber range (`backend/simulation/external_range/nasim_spec.py`) across 3 topologies (`nasim_tiny_5`, `nasim_small_honeypot_10`, `nasim_medium_multi_site_16`) with `0` hard shield violations across 480 evaluated episodes and paired Holm-Bonferroni tests vs `RuleBased`
- [x] Executed genuine end-to-end streaming Zeek TSV + Suricata EVE → Kafka/Dedup/DLQ → Elasticsearch → Unified `ResponseExecutionService` → Independent Telemetry Verification → Rollback benchmark (`6,748.5 EPS`, `p99=0.959ms`) in `research/reports/phase29/operational_and_range_report.json`

### Phase 30 — Research Release v3.0.0 & External Replication Package
**Status:** `COMPLETE (Verified)`
- [x] Authored [REPLICATION_GUIDE.md](REPLICATION_GUIDE.md), updated [VIGILIA_RESEARCH_TECHNICAL_REPORT.md](../research/reports/VIGILIA_RESEARCH_TECHNICAL_REPORT.md), [MODEL_CARDS.md](MODEL_CARDS.md), [DATA_CARDS.md](DATA_CARDS.md), and [README.md](../README.md)
- [x] Regenerated canonical `research/REPRODUCIBILITY_MANIFEST.json` (100% full 64-char SHA-256 digests) and `research/RELEASE_PROVENANCE.json`
- [x] Verified full `ruff`, `pytest`, `validate_manifest`, `validate_benchmarks`, `verify_release`, CycloneDX SBOM, and Next.js production build; tagged and pushed **`v3.0.0`**

---

## Release 8 — VIGILIA PHASE 31 REVALIDATION (Phase 31 — Full-Row 1.12M Closure & `v3.1.0`)
**Status:** `COMPLETE (Verified)` — see [PHASE_31_PENDING_CLOSURE.md](PHASE_31_PENDING_CLOSURE.md)
- [x] Froze untouched `v3.0.0` baseline (`v3_0_0_baseline_freeze.json`); corrected `P01`, excluded unverified `P02` (`10.52710/anuval.2952`), verified `P03`/`P05`/`P06` bibliographic metadata
- [x] Built programmatic `1,124,023`-flow full-row accounting engine (`0` dropped rows, `0` adapt/test overlap, `4.096×` v3.0.0 scale) and prediction `.npz` archive manifest (`100` files, `25.38 MiB`)
- [x] Executed `XeNIDS` (`8` LODO + `12` single-source × `{RF, ET, DT, MLP}`), `DI-NIDS`, canonical `5-UDA`, unified 18-comparator matrix, all **12 directed cross-dataset pairs**, validation-only `Temperature`/`Platt` calibration, and `raw` vs `exact_duplicate_removed` ablations
- [x] Recomputed all `B = 1,000` full-population row-stratified + session-block bootstrap CIs (`3.4×–160.3×` CI inflation; `0/36` paired Holm-Bonferroni `adj_p < 0.05`) strictly from saved `.npz` predictions
- [x] Fixed `RecurrentSafePPO` NOOP collapse on external NASim range (`+6.58..+8.82` reward, `0.0` damage, `0` shield violations across 3 seeds × 3 topologies)
- [x] Added PostgreSQL `SERIALIZABLE` SQLAlchemy `PostgresDistributedLeaseManager` + `PostgresExecutionIntentJournal` wired into `AutonomousResponseEngine` and CI (`postgres:16-alpine`)
- [x] Hardened all 3 CI workflows (`gitleaks`, `pip-audit`, `npm audit`, Trivy, `SHA256SUMS.txt`, provenance attestations, Phase 31 validators); synced docs & tagged **`v3.1.0`**
