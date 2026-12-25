# VIGILIA

**Autonomous Cyber Defense Intelligence**  
*Vigilant Intelligence for Graph-Based Intrusion Learning, Investigation, and Action*

> **Observe everything. Understand the threat. Defend intelligently. Learn continuously.**

VIGILIA is a modular, AI-native cyber defense intelligence platform and research ecosystem combining real-time security telemetry, multi-model intrusion detection, temporal graph neural networks, cognitive incident investigation, predictive risk forecasting, cyber digital-twin reinforcement learning, and policy-bounded autonomous response.

Unlike conventional security tools built around `Monitor -> Detect -> Alert`, VIGILIA implements a closed, evidence-grounded defensive lifecycle:

```text
Observe -> Understand -> Correlate -> Investigate -> Predict -> Decide -> Defend -> Verify -> Learn
```

---

## Core Design Principles

1. **Intelligence before autonomy**: Never allow an unverified prediction to become an unrestricted defensive action.
2. **Evidence before decisions**: Every security assessment, correlation, and defensive recommendation must be traceable to immutable source telemetry and provenance.
3. **Verification before learning**: Every executed response must be verified for real defensive impact before its outcome is admitted into training or procedural memory.

---

## Architecture Overview

VIGILIA is structured into **nine functional layers** plus a **cross-cutting governance layer**:

| Layer | Name | Core Responsibility |
| :--- | :--- | :--- |
| **9** | Security Command Interface | SOC dashboard, threat graph explorer, incident workspace, human approvals |
| **8** | Autonomous Response | Policy engine, risk evaluator, approval gates, execution, verification, rollback |
| **7** | Predictive Defense | Attack progression forecasting, exposure analysis, safe RL defense policies |
| **6** | Cyber Intelligence | STIX/TAXII/MISP/OpenCTI enrichment, IOC reputation, campaign correlation |
| **5** | Cognitive Investigation | Alert correlation, attack timelines, root-cause hypotheses, MITRE ATT&CK mapping |
| **4** | AI Detection Engine | Anomaly detection, supervised classification, OOD discovery, temporal GNNs, XAI |
| **3** | Feature & Graph Engine | Feature extraction, entity resolution, behavioral baselining, temporal graphs |
| **2** | Data Ingestion & Streaming | Kafka topics, schema validation, normalization, deduplication, DLQ |
| **1** | Protected Environment | Flow-first network sensors (Zeek/Suricata), endpoint telemetry, DNS, identity, cloud |
| **X** | Cross-Cutting Governance | RBAC, least-privilege execution, immutable audit logs, model drift & safety invariants |

---

## Release Roadmap

VIGILIA is developed across **13 verifiable phases (Phase 0 – Phase 12)** grouped into four releases:

- **Release 1 — VIGILIA CORE (Phases 0–4)**: Research foundation, core platform infrastructure, telemetry ingestion, reproducible feature/dataset pipeline, and baseline anomaly + supervised detection.
- **Release 2 — VIGILIA INTELLIGENCE (Phases 5–7)**: Temporal/OOD/XAI detection, temporal cyber graphs and GNNs, threat intelligence enrichment, and cognitive incident investigation.
- **Release 3 — VIGILIA AUTONOMY (Phases 8–10)**: Predictive threat forecasting, isolated cyber digital twin & constrained RL defense training, and policy-bounded autonomous response with verification and rollback.
- **Release 4 — VIGILIA ASCENDANT (Phases 11–12)**: Full Security Command Center UI, end-to-end integration/security/adversarial testing, reproducible research benchmarks, and versioned release.

See [PHASE_TRACKER.md](docs/PHASE_TRACKER.md) for current progress and exit criteria.

---

## Phase 0 Foundation Documentation

All architectural, research, security, and evaluation specifications live in `docs/`:

- [MASTER_BLUEPRINT.md](docs/MASTER_BLUEPRINT.md) — Canonical vision, 9-layer + governance architecture, multi-agent roadmap, and release plan
- [SYSTEM_REQUIREMENTS.md](docs/SYSTEM_REQUIREMENTS.md) — Security boundaries, supported environments, attack taxonomy, telemetry sources, autonomy modes, RBAC, asset tiers, and SLOs
- [RESEARCH_PROPOSAL.md](docs/RESEARCH_PROPOSAL.md) — Research questions R1–R5, formal hypotheses, temporal GNN & safe RL core contributions, and experimental methodology
- [THREAT_MODEL.md](docs/THREAT_MODEL.md) — STRIDE and MITRE ATLAS threat model, adversarial ML / poisoning / prompt-injection risks, and safety invariants
- [ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) — Architecture Decision Records (ADRs) locking foundational engineering and research choices
- [EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) — Dataset governance, anti-leakage splitting, 5-axis evaluation metrics, baseline comparisons, and ablation protocol
- [DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) — Canonical VIGILIA event schema, Kafka topic registry, temporal graph ontology, incident schema, and data governance policy
- [PHASE_TRACKER.md](docs/PHASE_TRACKER.md) — Phase 0–12 milestone checklist, deliverables, and verifiable exit conditions

---

## Development Environment

VIGILIA standardizes on **Python**, **[uv](https://docs.astral.sh/uv/)**, **`pyproject.toml`**, and **Docker Compose**.

> **Runtime note:** Python **3.12** is recommended for ML/DL and PyTorch Geometric compatibility across Phases 3–9 (`uv python pin 3.12`). Core platform tooling supports Python >= 3.11.

```bash
# Sync development environment (once uv is installed)
uv sync --dev

# Run linters and type checks (Phase 1+)
uv run ruff check .
uv run mypy backend
uv run pytest
```

---

## Ethical & Operational Boundary

VIGILIA is engineered strictly for defensive cybersecurity research and authorized infrastructure protection. All telemetry collection, adversarial evaluation, and autonomous containment testing must be conducted exclusively on owned or explicitly authorized networks, isolated cyber ranges/digital twins, and public benchmark datasets.
