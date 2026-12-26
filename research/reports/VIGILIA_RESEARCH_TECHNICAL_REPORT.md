# VIGILIA — Research Technical Report & Release v1.0 Validation Summary

**Project:** VIGILIA (*Vigilant Intelligence for Graph-Based Intrusion Learning, Investigation, and Action*)  
**Release:** v1.0.0 (`VIGILIA ASCENDANT` — Phases 0 through 12 Complete)  
**Authoring Standard:** Reproducible Evaluation Protocol (`VIG-EVAL-001`)

---

## 1. Executive Summary

VIGILIA delivers an end-to-end, 9-layer + cross-cutting governance autonomous cyber defense platform engineered around three non-negotiable invariants:
1. **Intelligence before autonomy** (`INV-01`–`INV-04`, deterministic Policy Shield & HITL gates)
2. **Evidence before decisions** (immutable `event_id` provenance, SHA-256 evidence bundles, explicit counterevidence)
3. **Verification before learning** (post-action verification & verification-gated procedural memory `MNEMOS`)

Across **Phases 0–12**, VIGILIA validates its five research tracks (**R1–R5**) with reproducible code, anti-leakage dataset pipelines, PyTorch Geometric temporal GNNs, a seeded Cyber Digital Twin for constrained RL, an 8-agent LangGraph cognitive orchestrator, and a 6-screen Next.js Security Command Center.

---

## 2. Empirical Results Across Research Problems (R1–R5)

### R1 — Cross-Dataset & Temporal Generalizable Detection (4 Real-World Datasets)
Artifact: [release1_2_benchmark.json](release1_2_benchmark.json) evaluated on **100% authentic public datasets** (zero synthetic data) spanning both large (`>100k` cells) and compact (`<100k` cells) domains, with chronological embargo splits, feature-level deduplication, and raw IP/port identifiers excluded:
- **Real Datasets Evaluated:**
  - *Large (`>100k` cells):* **CICIDS2017** (`11,997 × 80 = 959,760` curated cells; raw `55.56M` cells), **UNSW-NB15** (`11,995 × 45 = 539,775` curated cells; raw `7.89M` cells)
  - *Compact (`<100k` cells):* **TON_IoT** (`1,595 × 44 = 70,180` curated cells; raw `9.29M` cells), **NSL-KDD** (`1,599 × 42 = 67,158` curated cells; raw `1.44M` cells)
- **Large Real CICIDS2017 (Chronological Multi-Session Shift):**
  - `LightGBM/HGB`: `PR-AUC = 0.875`, `ROC-AUC = 0.953`, `FPR = 0.011`, `p95 = 5.19 ms` (`17,823` EPS)
  - `PyTorch Autoencoder` (unsupervised): `PR-AUC = 0.833`, `ROC-AUC = 0.959`, `F1 = 0.684` — outperforming standalone supervised trees (`XGBoost` `F1 = 0.131`, `Random Forest` `F1 = 0.383`) when afternoon PortScan traffic shifts away from morning Botnet/DDoS training sessions
  - `Temporal Transformer`: `PR-AUC = 0.827`, `ROC-AUC = 0.968`, `F1 = 0.708`, `FPR = 0.024`
  - `PyTorch MLP`: `F1 = 0.742`, `ROC-AUC = 0.959`, `p95 = 0.21 ms`
- **Compact Real NSL-KDD (`67,158` cells, Naturally Interleaved):**
  - `Random Forest`: `PR-AUC = 0.995`, `ROC-AUC = 0.997`, `F1 = 0.958`, `ECE = 0.024`
  - `XGBoost`: `PR-AUC = 0.994`, `ROC-AUC = 0.996`, `F1 = 0.952`, `ECE = 0.035`
  - `PyTorch MLP`: `PR-AUC = 0.991`, `F1 = 0.963`, `FPR = 0.033`, `ECE = 0.027`
  - `Isolation Forest` (unsupervised): `PR-AUC = 0.963`, `ROC-AUC = 0.980`, `FPR = 0.013`
- **Cross-Dataset Zero-Shot Transfer (`CICIDS2017 -> UNSW-NB15 / TON_IoT / NSL-KDD`):**
  - Ranking signal persists (`XGBoost` `PR-AUC = 0.716` on UNSW-NB15, `0.798` on TON_IoT; `Random Forest` `0.821` on TON_IoT, `0.585` on NSL-KDD), **while fixed decision thresholds collapse in recall (`0.000–0.004`) and ECE rises to `0.51–0.86`** — empirically demonstrating why VIGILIA pairs drift detection (`PSI`/`KS`), target-domain recalibration, and relational graph correlation instead of naive cross-network threshold transfer.
- **LOAO Unseen Threat (Real CICIDS2017 `BOTNET` Held Out):**
  - Unsupervised `VAE + Mahalanobis OOD` achieved `Precision = 0.527`, `Recall = 0.382`, `F1 = 0.443`, `PR-AUC = 0.365` (`n = 2,451`), validating routing OOD hits to `INVESTIGATION_REQUIRED` rather than automated blocking.

### R2 — Temporal Graph-Based Multi-Stage Attack Understanding
Implemented in `backend/graph_intelligence/` using NetworkX, Neo4j Cypher, and PyTorch Geometric (`SAGEConv`, `GATConv`, `HeterogeneousGNN`, and `TemporalGraphNetwork` with continuous-time sinusoidal encoding + GRU memory):
- Verified 6-variant automated ablation harness (`Static GraphSAGE`, `Static GAT`, `HeteroGNN`, `Full TGN`, `TGN without Timestamps`, `TGN without DNS edges`) with per-variant graph build, training, and inference latency measurements.
- Verified multi-source event correlation (network + DNS + identity + STIX/MISP Threat Intel) collapsing disparate low-level alerts into a single **13-field Canonical Incident** with SHA-256 forensic checksum and explicit counterevidence.

### R3 — Safe Autonomous Defense via Constrained RL in a Cyber Digital Twin
Artifact: [phase9_rl_benchmark.json](phase9_rl_benchmark.json) (5 random seeds `[42, 137, 256, 512, 1024]`, 4 scenarios including `false_positive_storm`, evaluated on both **seen** `enterprise_standard` and **unseen** `enterprise_unseen` topologies):
- **Policy Shield Guarantee:** **`0` Tier 0/1 policy violations** across every evaluated policy on both seen and unseen topologies.
- **Seen & Unseen Performance:** `DQN` with Policy Shield achieved **`+30.53` (seen) and `+31.06` (unseen)** mean reward with `100%` containment and `0.0` false containments — outperforming `No-Defense` (`-90.33` / `-80.58`) and `Rule-Based` (`+18.42` / `+19.18`).
- **Safety-Disruption Trade-off:** `ConstrainedSafePPO` enforces explicit Lagrangian disruption and false-containment budgets, achieving minimal operational disruption and zero false containments while motivating multi-episode rollout batching for higher-sample on-policy convergence.

### R4 — Explainable & Uncertainty-Aware Cyber Intelligence
- Local SHAP-compatible feature attributions verified via automated Deletion/Insertion AUC faithfulness metrics (`backend/detection/explainability/explainer.py`).
- GAT exposes interpretable edge attention weights; Bayesian Dirichlet-Markov progression forecasting outputs calibrated **90% credible intervals** and epistemic uncertainty rather than point-estimate certainty.

### R5 — Poisoning-Resilient Continual Adaptation & Verification-Gated Memory
- Online `BehavioralProfiler` guards mature entity baselines against attack-burst self-poisoning.
- `DriftMonitor` detects covariate shift via `PSI` and two-sample `KS` tests and recommends offline verified retraining.
- `SecurityMemoryStore` (`MNEMOS`) strictly rejects unverified or false-positive defensive outcomes from procedural memory (`admitted=False`, `rejected_unverified_count` audited).

---

## 3. Security Hardening & Red-Team Validation (Phase 12)

Automated security tests (`tests/security/`) verify:
1. **Indirect Prompt Injection Defense (`INV-08`):** Adversarial override instructions embedded inside DNS queries and STIX descriptions are detected by `SOPHIA`, stripped/delimited, and NEVER influence `AEGIS` or bypass `PolicyEngine`.
2. **RBAC & Model Governance (`INV-07`):** Negative authorization tests across all 5 roles (`VIEWER` through `SECURITY_ADMIN`); `ML_ENGINEER` cannot self-promote candidate models.
3. **Fail-Closed Emergency Stop (`INV-04`) & Tier 0/1 Gate (`INV-02`):** Verified fail-closed behavior under simulated Redis outage and mandatory high-tier human approval for `TIER_0`/`TIER_1` isolation.
4. **Audit Tamper Detection:** Direct database mutation of any historical audit row is caught immediately by SHA-256 hash-chain verification (`GET /api/v1/audit/verify`).

---

## 4. Documented Limitations & Future Work

1. **Full Multi-Million-Row Training Scale:** Curated real-world benchmarks (`1.64M` combined curated real cells across CICIDS2017, UNSW-NB15, TON_IoT, and NSL-KDD) run in CI and local workstations; full multi-million-row sweeps across all `74.18M` downloaded raw cells (plus CSE-CIC-IDS2018 & CTU-13) can be executed via `python -m scripts.dataset.fetch_real_datasets` on a GPU workstation with DVC remote storage.
2. **Sim-to-Real Digital Twin Gap:** The Phase 9 Cyber Digital Twin models discrete-time topology propagation; bridging to packet-level Mininet/Containerlab cyber ranges is the recommended next step for real-network RL policy validation.
3. **LLM Integration:** The 8-agent LangGraph orchestrator currently invokes deterministic reasoning modules by default so tests remain 100% reproducible, fast, and immune to prompt injection; optional LLM narrative summarization can plug into `ATHENA`/`SOPHIA` behind the existing `INV-08` sanitizer and `PolicyEngine` boundary.
