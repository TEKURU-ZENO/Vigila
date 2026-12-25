# VIGILIA — Architecture Decision Records (ADRs)

**Document ID:** VIG-ADR-LOG  
**Status:** Active (Phase 0 Foundational Decisions Locked)

This document records binding architectural decisions made during Phase 0 so that engineering and research tradeoffs remain explicit, auditable, and revisitable only through formal superseding ADRs.

---

## ADR-001: Modular Monorepo & `uv` + `pyproject.toml` Standardization

- **Status:** Accepted
- **Context:** VIGILIA spans backend APIs, streaming pipelines, ML/GNN/RL research, infrastructure configs, and a Next.js command interface. Prematurely splitting into 15 independent repositories creates schema drift, integration friction, and reproducibility headaches for a single developer or small research team.
- **Decision:** Adopt a **modular monorepo** (`backend/`, `frontend/`, `research/`, `infrastructure/`, `tests/`, `scripts/`, `docs/`) managed on the Python side by **`uv`** and a single root `pyproject.toml` using phase-scoped optional dependency groups (`platform`, `streaming`, `ml`, `graph`, `rl`). Directories are created only as their corresponding phases begin.
- **Consequences:**
  - (+) Shared canonical schemas (`pydantic`), unified linting (`ruff`), strict typing (`mypy`), and single-command reproducibility.
  - (+) Fast deterministic lockfiles via `uv` and clean Python version pinning (Python 3.12 recommended for PyTorch/PyG phases).
  - (-) Requires disciplined internal module boundaries so services can later be deployed independently in Kubernetes (Phase 12).

---

## ADR-002: Vertical Integration First — Lean Release 1 Stack

- **Status:** Accepted
- **Context:** The complete 9-layer VIGILIA stack includes Kafka, Flink, Neo4j, PyTorch Geometric, Elasticsearch, PostgreSQL, Redis, MISP/OpenCTI, Mininet/Containerlab, and LangGraph. Deploying all of them in Phase 1 invites severe operational drag before a single alert flows end to end.
- **Decision:** Follow **vertical integration first, intelligence expansion second, autonomy last**:
  - **Release 1 (Phases 0–4):** Python, FastAPI, PostgreSQL, Redis, Elasticsearch, Kafka, Zeek, Suricata, PyTorch, Scikit-Learn/XGBoost/LightGBM, Prometheus/Grafana, MLflow, DVC, Docker Compose.
  - **Release 2 (Phases 5–7):** Add Neo4j, PyTorch Geometric, NetworkX, SHAP, STIX/TAXII/MISP/OpenCTI, Investigation Engine.
  - **Release 3 (Phases 8–10):** Add Digital Twin (Mininet/Containerlab/Gymnasium/SB3), Response Engine, and Apache Flink only if stateful streaming throughput exceeds Python consumer capacity.
  - **Release 4 (Phases 11–12):** Full Next.js Command Center, LangGraph multi-agent workflows, Kubernetes deployment.
- **Consequences:**
  - (+) Delivers a working, evaluated IDS platform in Release 1 on a single development machine.
  - (-) Interfaces (e.g., storage repositories, event schemas) must remain cleanly abstracted so Neo4j/Flink/Next.js plug in without rewriting core logic.

---

## ADR-003: Flow-First, Metadata-First Telemetry Strategy

- **Status:** Accepted
- **Context:** Full continuous packet capture (PCAP) creates massive storage overhead, privacy exposure, and high processing latency while adding little value for routine flow, behavioral, and graph correlation.
- **Decision:** Standardize Layer 1 telemetry on **network flow records and rich protocol metadata** (Zeek connection/DNS/TLS/HTTP logs, Suricata EVE alerts, osquery/auditd endpoint events, IAM logs). Full PCAP is excluded from continuous ingestion and reserved strictly for targeted, authorized forensic capture.
- **Consequences:**
  - (+) Orders-of-magnitude lower storage/compute cost and cleaner alignment with public flow datasets (CICIDS, UNSW-NB15, CTU-13).
  - (-) Payload-level inspection relies on Suricata signatures and Zeek protocol analyzers rather than raw deep packet inspection inside ML models.

---

## ADR-004: Apache Kafka Event Backbone with Canonical Schema & DLQ

- **Status:** Accepted
- **Context:** Telemetry originates from heterogeneous collectors (Zeek, Suricata, osquery, dataset replay) and feeds multiple independent downstream consumers (Feature Engine, Graph Builder, Detection Engine, Elasticsearch archiver).
- **Decision:** Use **Apache Kafka** with dedicated versioned topics (`network.raw`, `network.flows`, `endpoint.events`, `identity.events`, `dns.events`, `security.alerts`, `threat.intel`, `incident.events`, `response.events`), a **canonical VIGILIA Event Schema** with preserved `provenance`, deduplication, and Dead Letter Queues (`*.dlq`) for invalid payloads.
- **Consequences:**
  - (+) Decouples producers and consumers, enables deterministic replay for research experiments, and preserves complete audit lineage.
  - (-) Adds Kafka operational overhead in Docker Compose (mitigated by KRaft single-broker dev mode without ZooKeeper).

---

## ADR-005: Anti-Leakage Dataset Governance & No Blind Dataset Merging

- **Status:** Accepted
- **Context:** Public intrusion datasets (CICIDS2017, CSE-CIC-IDS2018, UNSW-NB15, CIC-DDoS2019, TON_IoT, CTU-13) have incompatible feature semantics, collector artifacts, and session correlation. Random splitting or blind concatenation invalidates scientific claims.
- **Decision:** Prohibit random row-wise splitting and blind multi-dataset concatenation. Enforce chronological/scenario splits, leakage pre-flight checks, canonical feature mapping for cross-dataset tests, and **DVC** dataset versioning.
- **Consequences:**
  - (+) Reported metrics reflect true generalization (R1) and stand up to MSc/PhD peer review.
  - (-) Headline numbers will be lower and more realistic than inflated random-split benchmarks—which is an intentional scientific strength.

---

## ADR-006: Decoupled Detection Outputs (Never Direct Blocking)

- **Status:** Accepted
- **Context:** Allowing ML classifiers or anomaly detectors to issue direct firewall/isolation calls violates safety principles and makes false positives catastrophic.
- **Decision:** Layer 4 detection modules emit strictly typed, evidence-linked **`DetectionEvent`** objects (with calibrated confidence, uncertainty, XAI attributions, model version, and `event_id` provenance). Only Layer 8 (Autonomous Response Engine) may execute containment, strictly after Investigation (Layer 5), Policy Validation, and Approval checks.
- **Consequences:**
  - (+) Enforces *Intelligence before autonomy* and *Evidence before decisions*.
  - (+) Enables independent shadow testing of new models with zero operational risk.

---

## ADR-007: Dual-Representation Temporal Graph Architecture

- **Status:** Accepted
- **Context:** Graph databases (Neo4j) excel at persistent entity resolution, Cypher investigation queries, and SOC visualization, whereas PyTorch Geometric (PyG) excels at GPU-accelerated mini-batch GNN / TGN tensor training and inference.
- **Decision:** Use **Neo4j** as the persistent, queryable Temporal Cyber Graph store (retaining timestamps, provenance `event_id`s, and confidence on every edge) paired with **PyTorch Geometric** (and **NetworkX** for lightweight prototyping/graph analytics) for temporal GNN training and windowed inference, backed by **Redis** for low-latency hot-entity state.
- **Consequences:**
  - (+) Clean separation between interactive SOC graph exploration (Layer 9 / Layer 5) and high-throughput GNN inference (Layer 4.4 / Layer 6).
  - (-) Requires an explicit Neo4j $\leftrightarrow$ PyG subgraph extraction adapter and schema sync contract (designed in Phase 6).

---

## ADR-008: Deterministic Core Services vs. Scoped Multi-Agent Orchestration

- **Status:** Accepted
- **Context:** Wrapping every security component in LLM agents introduces unacceptable latency, non-determinism, cost, and prompt-injection attack surface into high-throughput detection and safety enforcement.
- **Decision:** Keep telemetry ingestion, feature extraction, ML/GNN inference, Policy Engine enforcement, and action execution **100% deterministic/model-driven services**. Introduce the multi-agent ecosystem (SENTINEL, CHRONOS, ARGUS, ATHENA, SOPHIA, ORACLE, AEGIS, MNEMOS via **LangGraph + Pydantic**) strictly after Layers 1–7 stabilize, scoped exclusively to multi-step investigation, hypothesis synthesis, counterevidence checking, and response planning.
- **Consequences:**
  - (+) Predictable sub-second detection latency and zero LLM involvement in safety invariants.
  - (+) Agents add value where synthesis and cross-source reasoning are genuinely needed, with full execution traces.

---

## ADR-009: Isolated Cyber Digital Twin & Policy-Shielded Safe RL

- **Status:** Accepted
- **Context:** Training reinforcement learning defense policies directly on live networks is unsafe and unethical. Unconstrained RL policies also risk learning disruptive containment habits.
- **Decision:** Train and evaluate all RL defense agents strictly inside an isolated **Cyber Digital Twin** (Docker / Mininet / Containerlab + `Gymnasium` + `Stable-Baselines3` / PyTorch) using seeded scenarios and a **Constrained MDP** augmented by a deterministic **Layer 8 Policy Shield**. In any live/lab deployment, RL outputs enter Layer 8 strictly as advisory/policy-validated recommendations.
- **Consequences:**
  - (+) Guarantees zero risk to real infrastructure during research exploration (R3) and guarantees 0 hard-policy violations.
  - (-) Introduces a sim-to-real fidelity gap that must be explicitly measured and documented in Phase 9 and Phase 12.

---

## ADR-010: Verification-Gated Continual Learning & Factory-Default `MINIMUM` Mode

- **Status:** Accepted
- **Context:** Automated self-retraining on unverified alerts causes feedback loops, drift amplification, and poisoning susceptibility (R5). Defaulting to autonomous blocking creates immediate operational danger.
- **Decision:**
  1. Factory default autonomy mode is **`MINIMUM` (Advisory)** across all deployments.
  2. Continuous learning follows an **offline, verification-gated loop**: verified response outcomes + analyst-validated labels $\rightarrow$ DVC candidate dataset $\rightarrow$ offline benchmark & regression gate $\rightarrow$ human approval $\rightarrow$ canary deployment with rollback.
- **Consequences:**
  - (+) Enforces *Verification before learning* and prevents silent model corruption.
  - (-) Adaptation latency depends on analyst verification cadence (mitigated by prioritized uncertainty sampling in the SOC Investigation workspace).
