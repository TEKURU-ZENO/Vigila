# VIGILIA

**Autonomous Cyber Defense Intelligence**  
*Vigilant Intelligence for Graph-Based Intrusion Learning, Investigation, and Action*

> **Observe everything. Understand the threat. Defend intelligently. Learn continuously.**

VIGILIA (`v3.1.0`) is a modular, AI-native cyber defense intelligence platform and reproducible research ecosystem spanning **Phases 0–31** across three independently evaluated pillars:

1. **CYBER INTELLIGENCE** — Full-row `1,124,023`-flow cross-domain revalidation across `CICIDS2017`, `UNSW-NB15`, `TON_IoT`, and `NSL-KDD` (zero row subsampling, zero dropped rows), verified prior-work replications (**XeNIDS** 8 LODO + 12 single-source contexts, **DI-NIDS**, **5-UDA** canonical & unified), all 12 directed cross-dataset pairs, validation-only calibration & duplicate-sensitivity ablations, prospective UTC temporal graph neural networks (`TGN`, `GraphSAGE`, `GAT`), STIX/MISP/OpenCTI enrichment, and evidence-grounded cognitive investigation.
2. **ADAPTIVE DEFENSE** — Level 1 & Level 2 stochastic enterprise digital twins, an independent CAGE-inspired cyber range, an independently specified **NASim-compatible POMDP cyber range** (`nasim_tiny_5`, `nasim_small_honeypot_10`, `nasim_medium_multi_site_16`), 6-invariant audited `FrozenSafetyShield` (`0` hard policy violations), and progressive safe RL (`LinUCB`, `DQN`, `PPO`, `ConstrainedSafePPO`, and class-balanced **`RecurrentSafePPO` GRU-GAE**).
3. **UNIFIED AUTONOMOUS OPERATIONS** — Single mandatory `ResponseExecutionService` wired into `AutonomousResponseEngine` with zero bypass paths: immutable PolicyEngine (`MINIMUM`/`BALANCED`/`HIGH`/`CUSTOM`), SHA-256 plan-digest single-use approvals backed by durable SQLite restart-replay protection, cross-process `DistributedLeaseManager` + **PostgreSQL `SERIALIZABLE` SQLAlchemy coordination backend** with monotonic fencing tokens, append-only `ExecutionIntentJournal`, real blocking in-flight Emergency Stop (`INV-04`) compensating rollback, scoped adapters, `VERIFICATION_INCONCLUSIVE` telemetry semantics, and dual-control 4-stage `ExecutionMaturity` promotion.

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

VIGILIA v3.1.0 prioritizes reproducible empirical honesty over inflated security claims:

- **Cross-Dataset Generalization Collapses Across All `1,124,023` Real Flows (`v3.1.0` Phase 31):** Across **562,023 disjoint held-out test flows per comparator** (`100` core `.npz`-backed experiments across `XeNIDS`, `5-UDA`, and the unified 18-comparator matrix + `12`-direction closure extension), in-domain target separability is near-perfect (`Target Oracle ROC = 0.968–1.000`, `ECE = 0.001–0.038`), yet **zero non-oracle comparators achieve operationally safe `FPR <= 1%`, usable recall, and calibrated confidence across any transfer direction** (`HGB Recall@1%FPR = 0.000–0.074`). Under **paired session-block bootstrap with Holm-Bonferroni correction across 36 comparisons (`B = 1,000`, `p_floor = 0.000999`)**, **`0 / 36` achieve `adj_p < 0.05`** (`min adj_p = 0.0719`), with `block / stratified` CI width inflation of **`3.4x – 160.3x`** on correlated flow captures. Validation-only `Temperature` and `Platt` calibration **do not** repair shifted-domain `ECE` (`0.318–0.796`), and removing exact duplicates induces large direction-dependent swings (`UNSW → CICIDS +0.188`, `CICIDS → UNSW -0.059`).
- **Corrected Literature Attribution (Phase 31):** `P01` (Cantone et al., 2024) dataset tags corrected (removed erroneous `UNSW-NB15`); `P02` (`10.52710/anuval.2952`) excluded as `EXCLUDED_UNVERIFIED_DOI`; `P03`, `P05`, `P06` bibliographic metadata verified; `XeNIDS` (`DOI 10.1109/TNSM.2022.3157344`) and `DI-NIDS` (`arXiv:2210.08252`) explicitly labeled `SCHEMA_ADAPTED_REPLICATION`.
- **Temporal Graph Honesty (Prospective vs. Retrospective):** Cached public CSV exports (`TON_IoT_train_test_network.csv`, `CICIDS2017`, `UNSW-NB15` training set) omit raw wall-clock `ts` columns. VIGILIA strictly refuses silent row-index timestamp fabrication and evaluates forward-in-time `t <= T_cutoff` prospective prediction on an explicitly labeled `is_synthetic: true` UTC corpus (`0` future edges leaked).
- **RL Remains Strictly Advisory & Shield-Bounded:** Across VIGILIA's Level 2 Twin, CAGE-inspired range, and external NASim-spec topologies (`is_synthetic: true`, `0` hard DC violations), class-balanced 3-seed **`RecurrentSafePPO (GRU-GAE)`** recovers from NOOP collapse to **`+6.58..+8.82`** reward with **`0.0` damage** and **`0.017–0.10` FP**, matching `RuleBased` on medium/small topologies (`adj_p = 1.0`). RL outputs remain strictly advisory behind deterministic playbooks and `FrozenSafetyShield`.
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

## Release History (Phases 0–31)

- **Release 1–6 (Phases 0–24, `v1.0.0`–`v2.1.0`):** Core platform, streaming ingestion, baseline/advanced ML, TGN/GNNs, threat intel, digital twins, safe RL, Next.js Command Center, fault injection & runbooks.
- **Release 7 — VIGILIA RESEARCH RELEASE (`v3.0.0`, Phases 25–30):** Locked `uv.lock` CI, prospective UTC temporal graph, unified `ResponseExecutionService` + OS-subprocess tests, literature matrix & 1.12M capture audit, NASim-spec range, E2E streaming validation (`6,748.5 EPS`).
- **Release 8 — VIGILIA PHASE 31 REVALIDATION (`v3.1.0`, Phase 31 Closure):**
  - Frozen `v3.0.0` baseline preserved untouched; **100% of all `1,124,023` real flows** evaluated across `XeNIDS` (`8` LODO + `12` single-source × `{RF, ET, DT, MLP}`), `DI-NIDS`, canonical `5-UDA`, unified 18-comparator matrix (`100` prediction `.npz` files indexed with full 64-char SHA-256s), and all **12 directed cross-dataset pairs**.
  - Added validation-only `Temperature`/`Platt` calibration & `raw` vs `exact_duplicate_removed` sensitivity ablations, **PostgreSQL `SERIALIZABLE` distributed lease & intent journal backend**, class-balanced 3-seed `RecurrentSafePPO` on NASim, and CI supply-chain hardening (`gitleaks`, `pip-audit`, `npm audit`, Trivy, `SHA256SUMS.txt`, provenance attestations, PostgreSQL 16 service container).
  - See [docs/PHASE_31_PENDING_CLOSURE.md](docs/PHASE_31_PENDING_CLOSURE.md) for the exact record of completed items vs. external/human-only dependencies.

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
