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

### R1 — Cross-Dataset & Temporal Generalizable Detection
Artifact: [release1_2_benchmark.json](release1_2_benchmark.json) (chronological split with 45s embargo, zero cross-split duplicates, raw IP/port identifiers excluded):
- **In-Distribution Temporal:** `Random Forest` and `LightGBM/HGB` achieved `PR-AUC = 1.000`, `F1 = 0.982`, `FPR = 0.017`, `ECE = 0.044–0.057`; `XGBoost` achieved `PR-AUC = 1.000` at **`2.09 ms` p95 latency (`29,061` events/sec)**.
- **Cross-Dataset Zero-Shot (`CICIDS2017 -> UNSW-NB15` canonical intersection):** Tree ensembles maintained strong transfer (`PR-AUC = 0.991`, `FPR = 0.016–0.043`), whereas `PyTorch MLP` suffered severe calibration & domain shift (`FPR = 0.864`, `ECE = 0.590`).
- **LOAO Unseen Threat (`BOTNET` held out):** Unsupervised `VAE + Mahalanobis OOD` achieved `PR-AUC = 0.286` alone, confirming empirically that standalone OOD scores must route to `INVESTIGATION_REQUIRED` + graph/TI correlation rather than autonomous blocking.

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

1. **Public Dataset Scale Validation:** Current CI benchmarks use seeded synthetic generators matching exact CICIDS2017/UNSW-NB15/CSE-CIC-IDS2018 schemas; full multi-million-row runs on raw public CSVs (plus TON_IoT & CTU-13) should be executed on a research workstation with DVC storage configured.
2. **Sim-to-Real Digital Twin Gap:** The Phase 9 Cyber Digital Twin models discrete-time topology propagation; bridging to packet-level Mininet/Containerlab cyber ranges is the recommended next step for real-network RL policy validation.
3. **LLM Integration:** The 8-agent LangGraph orchestrator currently invokes deterministic reasoning modules by default so tests remain 100% reproducible, fast, and immune to prompt injection; optional LLM narrative summarization can plug into `ATHENA`/`SOPHIA` behind the existing `INV-08` sanitizer and `PolicyEngine` boundary.
