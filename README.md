# VIGILIA

**Autonomous Cyber Defense Intelligence**  
*Vigilant Intelligence for Graph-Based Intrusion Learning, Investigation, and Action*

> **Observe everything. Understand the threat. Defend intelligently. Learn continuously.**

VIGILIA (`v2.1.0`) is a modular, AI-native cyber defense intelligence platform and research ecosystem spanning **Phases 0–24** across three independently evaluated pillars:

1. **CYBER INTELLIGENCE** — Real-data intrusion detection, cross-network domain adaptation (`CORAL`, `Subspace Alignment`, `DANN`, `Domain-Jitter DG`), real-world Zeek & synthetic temporal graph neural networks (`TGN`, `GraphSAGE`, `GAT`), STIX/MISP/OpenCTI enrichment, and evidence-grounded cognitive incident investigation.
2. **ADAPTIVE DEFENSE** — Level 1 & Level 2 stochastic enterprise digital twins, an independent CAGE-inspired cyber range, formally audited `FrozenSafetyShield`, and progressive safe RL (`LinUCB`, `DQN`, `PPO`, `ConstrainedSafePPO`, and **`RecurrentSafePPO` GRU-GAE**).
3. **AUTONOMOUS OPERATIONS** — Policy-bounded defensive planning (`MINIMUM`/`BALANCED`/`HIGH`/`CUSTOM`), SHA-256 plan-digest single-use approvals with persistent SQLite restart-replay protection, atomic execution leases, in-flight Emergency Stop (`INV-04`), scoped adapters, `VERIFICATION_INCONCLUSIVE` telemetry semantics, and dual-control 4-stage execution maturity promotion.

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

VIGILIA intentionally surfaces its measured empirical limitations rather than overclaiming production autonomy:

- **Cross-Network Detection Is NOT Operationally Solved:** On full-scale disjoint real-world transfers (`214,394` raw flows across `CICIDS2017`, `UNSW-NB15`, `TON_IoT`, and `NSL-KDD` with `raw_preserve_repeats`), unsupervised adaptation (`CORAL`, `DANN`, `Subspace Alignment`) and `Domain-Jitter DG` yield large ranking gains on specific pairs (e.g., `UNSW -> CICIDS2017`: `CORAL` lifts `ROC-AUC` from `0.226` → `0.699`; `CICIDS -> TON_IoT`: `DANN` reaches `ROC-AUC = 0.701`), **but operational target FPR (`13%–63%`) and calibration error (`ECE = 0.28–0.78`) remain far too high for unmonitored automated blocking.**
- **RL Remains Advisory & Shield-Bounded (Not Production-Certified):** Across both our Level 2 Stochastic Twin and independent CAGE-inspired cyber range (`is_synthetic: true`), `FrozenSafetyShield` enforces **`0` hard-policy violations**, `DQN` beats `RuleBased` on the CAGE range (`+31.98` vs `+29.87` reward), and our upgraded **`RecurrentSafePPO (GRU-GAE)`** cuts Level 2 Twin damage by **55%** (`23.84` → `10.83`) and false containments by **56%** (`2.38` → `1.04`) vs stateless `ConstrainedSafePPO`. However, **strong deterministic playbooks still achieve lower false-containment variance under benign alert storms**, and zero simulator violations do **not** certify production autonomy without Phase 24 dual-control sign-off.
- **Execution Maturity Defaults to `ISOLATED_LAB`:** Production enforcement adapters are intentionally excluded from default builds; promoting to `AUTHORIZED_TEST_NETWORK` or `PRODUCTION_APPROVED` requires dual human sign-off (`MaturityPromotionRecord`), never an AI agent toggle.

---

## Architecture Overview

| Layer | Name | Core Responsibility |
| :--- | :--- | :--- |
| **9** | Security Command Interface | Next.js 15 SOC Command Center (6 views, LIVE vs DEMO banner, HITL approvals, E-Stop) |
| **8** | Autonomous Response | Immutable PolicyEngine, digest-bound single-use approvals, atomic leases, in-flight E-Stop, rollback |
| **7** | Predictive Defense | Bayesian progression forecasting, exposure analysis, Cyber Digital Twins, Independent Range & Safe RL |
| **6** | Cyber Intelligence | STIX 2.1 / MISP / OpenCTI enrichment, IOC reputation, campaign correlation |
| **5** | Cognitive Investigation | Alert correlation, attack timelines, hypotheses + counterevidence, MITRE ATT&CK, LangGraph 8-agent workflow |
| **4** | AI Detection Engine | Anomaly detection, tabular & temporal sequence classifiers, OOD discovery, UDA/DG, TGN/GNNs, XAI |
| **3** | Feature & Graph Engine | Canonical extraction, leakage-proof `GraphSnapshot`, entity resolution, role-classified subgraphs |
| **2** | Data Ingestion & Streaming | Zeek/Suricata/Endpoint/Identity collectors, Kafka topics, schema validation, dedup, DLQ |
| **1** | Protected Environment | Authorized networks, servers, endpoints, DNS, identity telemetry |
| **X** | Cross-Cutting Governance | 5-role RBAC, SHA-256 hash-chained audit logs, drift monitoring, safety invariants `INV-01`–`INV-08` |

---

## Release History (Phases 0–24)

- **Release 1 — VIGILIA CORE (Phases 0–4):** Foundation specs, FastAPI platform, Kafka/Zeek/Suricata telemetry, leak-free dataset pipeline, baseline anomaly + supervised detection.
- **Release 2 — VIGILIA INTELLIGENCE (Phases 5–7):** Temporal/OOD/XAI detection, PyTorch Geometric GNN/TGN engine, STIX/MISP/OpenCTI enrichment, cognitive investigation.
- **Release 3 — VIGILIA AUTONOMY (Phases 8–10):** Predictive forecasting, Level 1 Digital Twin & RL baselines, policy-bounded autonomous response with rollback & verification.
- **Release 4 — VIGILIA ASCENDANT (`v1.0.0`, Phases 11–12):** Next.js 15 Command Center, LangGraph 8-agent workflow, K8s manifests, red-team & E2E verification.
- **Release 5 — VIGILIA MATURATION (`v2.0.0`, Phases 13–20):** Real-world dataset provenance, bootstrap CIs, CORAL/DANN UDA, leakage-proof `GraphSnapshot`, Level 2 Stochastic Twin, Response 2.0 hardening, 3-pipeline CI/CD, Model & Data Cards.
- **Release 6 — VIGILIA EXTERNAL VALIDATION (`v2.1.0`, Phases 21–24):** Full-scale raw cross-domain transfer matrix + `phase21_data_partition_manifest.json`, real-world `TON_IoT` Zeek security graph + G7–G11 shortcut/scrambling/independent-generator audits, independent CAGE cyber range + formal 6-check `FrozenSafetyShield` audit + **`RecurrentSafePPO (GRU-GAE)`**, and 8 operational fault-injection validations + [OPERATIONAL_RUNBOOKS.md](docs/OPERATIONAL_RUNBOOKS.md).

---

## Key Documentation & Reproducibility Artifacts

- **Technical Report (v2.1.0):** [research/reports/VIGILIA_RESEARCH_TECHNICAL_REPORT.md](research/reports/VIGILIA_RESEARCH_TECHNICAL_REPORT.md)
- **Canonical Reproducibility Checksums:** [research/REPRODUCIBILITY_MANIFEST.json](research/REPRODUCIBILITY_MANIFEST.json)
- **Model & Data Transparency Cards:** [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md) · [docs/DATA_CARDS.md](docs/DATA_CARDS.md)
- **Operational Runbooks & Tracker:** [docs/OPERATIONAL_RUNBOOKS.md](docs/OPERATIONAL_RUNBOOKS.md) · [docs/PHASE_TRACKER.md](docs/PHASE_TRACKER.md)
- **Foundation Specs:** [MASTER_BLUEPRINT.md](docs/MASTER_BLUEPRINT.md) · [RESEARCH_PROPOSAL.md](docs/RESEARCH_PROPOSAL.md) · [THREAT_MODEL.md](docs/THREAT_MODEL.md) · [EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) · [DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)

---

## Local Verification Commands

```bash
# Backend lint & full verification test suite (Unit, Integration, Model, Simulation, Security, E2E)
python -m ruff check backend tests scripts research
python -m pytest -v

# Frontend locked install, TypeScript check & Next.js production build
npm --prefix frontend ci
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

---

## Ethical & Operational Boundary

VIGILIA is engineered strictly for defensive cybersecurity research and authorized infrastructure protection. All telemetry collection, adversarial evaluation, and autonomous containment testing must be conducted exclusively on owned or explicitly authorized networks, isolated cyber ranges/digital twins, and public benchmark datasets.
