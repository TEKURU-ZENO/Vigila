# VIGILIA

**Autonomous Cyber Defense Intelligence**  
*Vigilant Intelligence for Graph-Based Intrusion Learning, Investigation, and Action*

> **Observe everything. Understand the threat. Defend intelligently. Learn continuously.**

VIGILIA (`v3.0.0`) is a modular, AI-native cyber defense intelligence platform and reproducible research ecosystem spanning **Phases 0–30** across three independently evaluated pillars:

1. **CYBER INTELLIGENCE** — Full-capture audited real-world intrusion detection (`1,124,023` raw flows across `CICIDS2017`, `UNSW-NB15`, `TON_IoT`, and `NSL-KDD`), literature-aligned 15-comparator cross-domain evaluation (`LogReg`, `DT`, `RF`, `LinearSVM`, `HGB`, `XGBoost`, `MLP`, `Transformer-IDS`, `IsolationForest`, `Domain-Jitter DG`, `CORAL`, `Subspace Alignment`, `MMD-RBF`, `DANN`, and `Target Oracle`), prospective UTC temporal graph neural networks (`TGN`, `GraphSAGE`, `GAT`), STIX/MISP/OpenCTI enrichment, and evidence-grounded cognitive investigation.
2. **ADAPTIVE DEFENSE** — Level 1 & Level 2 stochastic enterprise digital twins, an independent CAGE-inspired cyber range, an independently specified **NASim-compatible POMDP cyber range** (`nasim_tiny_5`, `nasim_small_honeypot_10`, `nasim_medium_multi_site_16`), 6-invariant audited `FrozenSafetyShield` (`0` hard policy violations), and progressive safe RL (`LinUCB`, `DQN`, `PPO`, `ConstrainedSafePPO`, and `RecurrentSafePPO` GRU-GAE).
3. **UNIFIED AUTONOMOUS OPERATIONS** — Single mandatory `ResponseExecutionService` wired into `AutonomousResponseEngine` with zero bypass paths: immutable PolicyEngine (`MINIMUM`/`BALANCED`/`HIGH`/`CUSTOM`), SHA-256 plan-digest single-use approvals backed by durable SQLite restart-replay protection, cross-process `DistributedLeaseManager` with monotonic fencing tokens, append-only SQLite `ExecutionIntentJournal`, real blocking in-flight Emergency Stop (`INV-04`) compensating rollback, scoped adapters, `VERIFICATION_INCONCLUSIVE` telemetry semantics, and dual-control 4-stage `ExecutionMaturity` promotion.

```text
Observe -> Understand -> Correlate -> Investigate -> Predict -> Decide -> Defend -> Verify -> Learn
```

---

## Core Design Principles

1. **Intelligence before autonomy**: Never allow an unverified prediction to become an unrestricted defensive action.
2. **Evidence before decisions**: Every security assessment, correlation, and defensive recommendation must be traceable to immutable source telemetry and provenance.
3. **Verification before learning**: Every executed response must be verified for real defensive impact before its outcome is admitted into training or procedural memory.

---

## Scientific Honesty & Known Limitations (Read Before Deploying)

VIGILIA v3.0.0 prioritizes reproducible empirical honesty over inflated security claims:

- **Cross-Dataset Intrusion Detection Generalization Collapses & Classical UDA Does NOT Reliably Solve It:** Across **137,212 disjoint real test flows** (`15` comparators × `4` canonical transfer directions, `B = 1,000` bootstrap resamples, Holm-Bonferroni corrected, full 64-character SHA-256 partition hashes), the harmonized feature intersection is highly separable *within* each target domain (`Target Oracle ROC = 0.969–1.000`, `ECE = 0.004–0.033`), yet **zero of 14 non-oracle comparators achieve operationally safe `FPR <= 1%` AND usable recall (`>= 50%`) AND calibrated confidence (`ECE <= 0.10`) on any transfer direction**. Classical UDA (`CORAL`, `Subspace Alignment`, `MMD`, `DANN`) exhibits statistically significant **negative transfer** on `CICIDS → UNSW` and `CICIDS → TON_IoT` (`adj_p = 0.032`) while recovering ranking on `UNSW → CICIDS` (`CORAL +0.189`) and `CICIDS → NSL-KDD` (`Subspace Alignment +0.145`) at still-unacceptable `15.6%–23.3%` FPR. Cross-domain ML scores are therefore strictly advisory triage signals, never standalone blocking triggers.
- **Temporal Graph Honesty (Prospective vs. Retrospective):** Cached public CSV exports (`TON_IoT_train_test_network.csv`, `CICIDS2017`, `UNSW-NB15` training set) omit raw wall-clock `ts` columns. VIGILIA v3.0.0 strictly refuses silent row-index timestamp fabrication (`parse_and_audit_timestamps`) and evaluates forward-in-time `t <= T_cutoff` prospective prediction on an explicitly labeled `is_synthetic: true` UTC corpus (`0` future edges leaked). Under this prospective horizon, `RandomForest` (`ROC=0.909`) and `Static GAT` (`F1=0.597`) lead overall while `TGN` (`ROC=0.814`, `F1=0.463`) outperforms `TGN-shuffled` (`F1=0.374`) — showing genuine but modest temporal benefit rather than claiming TGN dominance.
- **RL Remains Strictly Advisory & Shield-Bounded:** Across VIGILIA's Level 2 Twin, CAGE-inspired range, and external NASim-spec topologies (`is_synthetic: true`, `0` hard DC violations across all evaluated episodes), paired Holm-Bonferroni bootstrap tests (`B = 1,000`) show deterministic `RuleBased` playbooks significantly beat RL on `nasim_tiny_5` (`adj_p = 0.018`) and match `Stateless Safe PPO`/`Shielded DQN` within overlapping CIs on larger topologies (`adj_p = 1.0`). RL outputs remain advisory behind deterministic playbooks and `FrozenSafetyShield`.
- **Execution Maturity Defaults to `ISOLATED_LAB`:** Production enforcement adapters are excluded from default builds; promoting to `AUTHORIZED_TEST_NETWORK` or `PRODUCTION_APPROVED` requires dual human sign-off (`MaturityPromotionRecord`), never an AI agent toggle.

---

## Architecture Overview

| Layer | Name | Core Responsibility |
| :--- | :--- | :--- |
| **9** | Security Command Interface | Next.js 15 SOC Command Center (6 views, LIVE vs DEMO banner, HITL approvals, E-Stop) |
| **8** | Unified Response Control Plane | Single mandatory `ResponseExecutionService`: PolicyEngine, SQLite approval ledger, cross-process fencing leases, append-only intent journal, blocking in-flight E-Stop, crash reconciliation |
| **7** | Predictive & Adaptive Defense | Bayesian progression forecasting, exposure analysis, Digital Twins, CAGE & NASim-spec ranges, `FrozenSafetyShield`, Safe RL |
| **6** | Cyber Intelligence | STIX 2.1 / MISP / OpenCTI enrichment, IOC reputation, campaign correlation |
| **5** | Cognitive Investigation | Alert correlation, attack timelines, hypotheses + counterevidence, MITRE ATT&CK, LangGraph 8-agent workflow |
| **4** | AI Detection Engine | Anomaly detection, 15-comparator tabular/Transformer/UDA/DG evaluation, OOD discovery, TGN/GNNs, XAI |
| **3** | Feature & Graph Engine | Canonical extraction, leakage-proof `GraphSnapshot`, prospective UTC cutoff builder, entity resolution, role-classified subgraphs |
| **2** | Data Ingestion & Streaming | Zeek/Suricata/Endpoint/Identity collectors, Kafka topics, schema validation, Redis dedup, DLQ (`6,748.5 EPS` E2E validated) |
| **1** | Protected Environment | Authorized networks, servers, endpoints, DNS, identity telemetry |
| **X** | Cross-Cutting Governance | 5-role RBAC, SHA-256 hash-chained audit logs, drift monitoring, safety invariants `INV-01`–`INV-08` |

---

## Release History (Phases 0–30)

- **Release 1 — VIGILIA CORE (Phases 0–4):** Foundation specs, FastAPI platform, Kafka/Zeek/Suricata telemetry, leak-free dataset pipeline, baseline anomaly + supervised detection.
- **Release 2 — VIGILIA INTELLIGENCE (Phases 5–7):** Temporal/OOD/XAI detection, PyTorch Geometric GNN/TGN engine, STIX/MISP/OpenCTI enrichment, cognitive investigation.
- **Release 3 — VIGILIA AUTONOMY (Phases 8–10):** Predictive forecasting, Level 1 Digital Twin & RL baselines, policy-bounded autonomous response with rollback & verification.
- **Release 4 — VIGILIA ASCENDANT (`v1.0.0`, Phases 11–12):** Next.js 15 Command Center, LangGraph 8-agent workflow, K8s manifests, red-team & E2E verification.
- **Release 5 — VIGILIA MATURATION (`v2.0.0`, Phases 13–20):** Real-world dataset provenance, bootstrap CIs, CORAL/DANN UDA, leakage-proof `GraphSnapshot`, Level 2 Stochastic Twin, Response 2.0 hardening, 3-pipeline CI/CD, Model & Data Cards.
- **Release 6 — VIGILIA EXTERNAL VALIDATION (`v2.1.0`, Phases 21–24):** Expanded real cross-domain transfer matrix, real-world `TON_IoT` Zeek graph + G7–G11 shortcut audits, independent CAGE cyber range + 6-check `FrozenSafetyShield` audit + `RecurrentSafePPO (GRU-GAE)`, operational fault-injection tests & runbooks.
- **Release 7 — VIGILIA RESEARCH RELEASE (`v3.0.0`, Phases 25–30):**
  - **Phase 25:** Committed `uv.lock` (`starlette==1.10.0`, fixing CI `httpx2` failure), locked `uv sync --locked` CI pipelines, manifest/benchmark schema validators, CycloneDX 1.5 SBOM generator, and `research/RELEASE_PROVENANCE.json`.
  - **Phase 26:** Strict authentic UTC timestamp parser rejecting missing-timestamp fabrication + prospective `t <= T_cutoff` temporal graph benchmark (`0` leaked future edges, 9 comparators).
  - **Phase 27:** Unified `ResponseExecutionService` wired into `AutonomousResponseEngine` with cross-process SQLite `DistributedLeaseManager` + monotonic fencing tokens, append-only `ExecutionIntentJournal`, real blocking in-flight Emergency Stop compensating rollback, and independent OS `subprocess` crash/replay/lease tests.
  - **Phase 28:** Structured 6-paper literature matrix ([RELATED_WORK.md](research/literature/RELATED_WORK.md)), chunked **1,124,023-flow** full-capture audit (`6.58s`, `206.6 MB` peak RAM, 64-char SHA-256s), and 15-comparator transfer matrix (`B = 1,000`, Holm-Bonferroni, zero-positive warnings).
  - **Phase 29:** Independently specified NASim-spec POMDP cyber range (`3` topologies, paired Holm-Bonferroni tests vs `RuleBased`, `0` shield violations) + genuine end-to-end streaming Zeek/Suricata → Kafka/Dedup/DLQ → ES → Unified Response → Telemetry Verification validation (`6,748.5 EPS`, `p99 = 0.959 ms`).
  - **Phase 30:** Publication-grade v3.0.0 technical report, [REPLICATION_GUIDE.md](docs/REPLICATION_GUIDE.md), updated Model & Data Cards, full 64-character `REPRODUCIBILITY_MANIFEST.json`, and signed provenance record.

---

## Key Documentation & Reproducibility Artifacts

- **Clean-Clone Replication Guide:** [docs/REPLICATION_GUIDE.md](docs/REPLICATION_GUIDE.md)
- **Technical Report (v3.0.0):** [research/reports/VIGILIA_RESEARCH_TECHNICAL_REPORT.md](research/reports/VIGILIA_RESEARCH_TECHNICAL_REPORT.md)
- **Literature Positioning Matrix:** [research/literature/RELATED_WORK.md](research/literature/RELATED_WORK.md) · [research/literature/ids_generalization_matrix.csv](research/literature/ids_generalization_matrix.csv)
- **Canonical Checksums & Provenance:** [research/REPRODUCIBILITY_MANIFEST.json](research/REPRODUCIBILITY_MANIFEST.json) · [research/RELEASE_PROVENANCE.json](research/RELEASE_PROVENANCE.json)
- **Model & Data Transparency Cards:** [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md) · [docs/DATA_CARDS.md](docs/DATA_CARDS.md)
- **Operational Runbooks & Trackers:** [docs/OPERATIONAL_RUNBOOKS.md](docs/OPERATIONAL_RUNBOOKS.md) · [docs/PHASE_TRACKER.md](docs/PHASE_TRACKER.md) · [docs/PHASE_25_30_ISSUE_TRACKER.md](docs/PHASE_25_30_ISSUE_TRACKER.md)
- **Foundation Specs:** [MASTER_BLUEPRINT.md](docs/MASTER_BLUEPRINT.md) · [RESEARCH_PROPOSAL.md](docs/RESEARCH_PROPOSAL.md) · [THREAT_MODEL.md](docs/THREAT_MODEL.md) · [EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) · [DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)

---

## Clean-Clone Verification Commands

```bash
# Locked deterministic dependency install
uv sync --locked --all-extras
npm --prefix frontend ci

# Full backend lint, tests (including OS subprocess & operational suites), manifest & release verification
uv run ruff check backend tests scripts research
uv run pytest -v
uv run python -m research.validation.validate_manifest
uv run python -m research.validation.validate_benchmarks
uv run python -m scripts.verify_release

# Frontend TypeScript check & Next.js production build
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

---

## Ethical & Authorized Use

VIGILIA is strictly engineered for **defensive cybersecurity research, telemetry monitoring, threat investigation, and authorized lab/enterprise defense**. All autonomous containment mechanisms default to `MINIMUM` (advisory) mode and `ISOLATED_LAB` execution maturity, enforce hard safety invariants (`INV-01`–`INV-08`), and preserve full human-in-the-loop authority.
