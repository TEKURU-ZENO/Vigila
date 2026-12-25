# VIGILIA — Threat Model & Safety Architecture

**Document ID:** VIG-SEC-001  
**Frameworks:** STRIDE · MITRE ATT&CK · MITRE ATLAS (Adversarial Threat Landscape for AI Systems)  
**Version:** 1.0 (Phase 0 Baseline)

---

## 1. Scope & Dual Security Perspective

An autonomous cyber defense system is simultaneously a **defender** and a **high-value attack surface**. If an adversary compromises or manipulates VIGILIA, they can blind detection, forge forensic evidence, or weaponize autonomous response to cause self-inflicted denial of service against critical infrastructure.

This threat model covers two planes:
1. **Protected Environment Threats:** Network, endpoint, identity, and multi-stage intrusions VIGILIA is built to detect, investigate, and contain.
2. **VIGILIA Platform & AI Threats:** Adversarial attacks targeting VIGILIA's ingestion pipeline, storage, ML/GNN/RL models, multi-agent reasoning, and response execution engine.

---

## 2. Critical Assets Under Protection

| Asset ID | Asset | Security Objective | Impact of Compromise |
| :--- | :--- | :--- | :--- |
| **A1** | Protected Infrastructure (Tier 0–3) | Confidentiality, Integrity, Availability | Data breach, lateral compromise, or self-inflicted outage |
| **A2** | Telemetry & Evidence Store (Kafka, ES, Neo4j) | Integrity, Provenance, Availability | Blind spots, tampered timelines, invalid forensic record |
| **A3** | Policy Engine & Execution Adapters (Layer 8) | Integrity, Least Privilege, Non-Bypassability | Unauthorized containment, Tier 0/1 isolation, persistent lockout |
| **A4** | Immutable Audit Log (PostgreSQL) | Append-only Integrity, Non-Repudiation | Concealed unauthorized actions or admin abuse |
| **A5** | AI Models, Datasets & Memory (MLflow, DVC, MNEMOS) | Integrity, Version Provenance | Backdoored/poisoned detectors, degraded recall |
| **A6** | Identity, RBAC & Secrets | Confidentiality, Integrity | Privilege escalation to `SECURITY_ADMIN` or adapter creds |

---

## 3. Adversary Profiles

| Adversary | Capabilities | Primary Objectives |
| :--- | :--- | :--- |
| **T1: External Opportunistic Attacker** | Scanning, brute force, known web exploits, botnet/DDoS | Initial access, resource abuse, service disruption |
| **T2: Multi-Stage Intrusion / APT Adversary** | Low-and-slow reconnaissance, credential theft, living-off-the-land, lateral movement, C2 beaconing | Persistent stealth access, Tier 0/1 asset compromise, exfiltration |
| **T3: AI-Aware / Adaptive Adversary** | Traffic shaping, evasion perturbations, spoofed IOCs, prompt-injection payloads embedded in telemetry, label/feedback manipulation | Evade ML/GNN detection, trigger false containment DoS, poison continual learning |
| **T4: Compromised Insider / Misconfigured Operator** | Valid credentials, misconfigured policies, accidental overly broad containment | Unauthorized response execution, disabling controls, audit tampering |

---

## 4. STRIDE Analysis Across Trust Boundaries

| Boundary | Threat Category | Concrete Attack Scenario | Mandatory Mitigations |
| :--- | :--- | :--- | :--- |
| **B1: Sensors $\rightarrow$ Ingestion** | Spoofing / Tampering / DoS | Rogue host injects forged Zeek/endpoint events or floods Kafka topics to starve consumers | Mutual TLS / authenticated producer credentials; strict Pydantic/JSON schema validation; DLQ isolation; per-sensor rate quotas; immutable `ingest_timestamp` + sensor identity provenance |
| **B2: Threat Intel $\rightarrow$ Layer 6** | Tampering / Repudiation | Compromised external feed injects benign critical IPs (e.g., DNS resolvers, IdP) as malicious IOCs | Source reputation tiers; allowlist protection for internal/Tier 0–1 infrastructure; **REQ-RES-01** (external IOC match alone NEVER triggers containment) |
| **B3: AI / Agents $\rightarrow$ Response** | Elevation of Privilege / Prompt Injection | Crafted DNS query, HTTP User-Agent, process command line, or STIX note injects instructions into LLM investigation agents (ATHENA/AEGIS) attempting to force host isolation or suppress alerts | Deterministic core detection (no LLM in detection path); strict data-vs-instruction isolation & Pydantic structured output schemas; **Policy Engine treats all AI/agent outputs as untrusted proposals**; mandatory evidence-ID cross-check |
| **B4: Response $\rightarrow$ Infrastructure** | Elevation of Privilege / DoS (Response Weaponization) | Attacker spoofs source IP of a production database or triggers synthetic alerts to weaponize VIGILIA into isolating Tier 0/1 servers | Tier 0/1 hard Policy Shield (never auto-isolated); multi-signal corroboration requirement; global & per-segment hourly rate limits; reversible TTL-bounded actions; human approval gates; Emergency Stop |
| **B5: UI / API $\rightarrow$ Control Plane** | Spoofing / Escalation / Tampering | Stolen analyst JWT attempts to switch autonomy mode from `MINIMUM` to `HIGH`, edit policies, or purge audit records | Short-lived JWTs + RBAC enforcement at every endpoint; strict separation of `SOC_ANALYST` vs `SECURITY_ADMIN`; append-only audit logs (no DELETE/UPDATE API); dual-approval option for policy changes |

---

## 5. MITRE ATLAS — AI & Autonomous Defense Threat Matrix

| ATLAS Risk | Specific Threat to VIGILIA | Defense-in-Depth Control |
| :--- | :--- | :--- |
| **ML Evasion (Feature & Graph Perturbation)** | Attacker pads packet sizes/inter-arrival times or mimics benign host graph neighborhoods to stay below supervised thresholds | Multi-paradigm defense (Signature + Tabular + OOD Anomaly + Temporal GNN); exclude brittle shortcut features; evaluate adversarial perturbation robustness in Phase 12 |
| **Data & Label Poisoning (Continual Learning)** | Attacker slowly shifts benign-looking probe traffic or induces analyst mislabeling so future retraining classifies attacks as benign | **No unsupervised online auto-retraining**; offline analyst-verified candidate datasets; DVC hash lineage; regression gate against frozen historical benchmark suites before model promotion; instant model rollback |
| **Indirect Prompt Injection (Multi-Agent Layer)** | Malicious string inside telemetry fields (`user_agent`, `dns.query`, `process.cmdline`, threat intel notes) hijacks ATHENA/AEGIS tool calls | Sanitize & delimit untrusted telemetry strings; agents have **zero direct infrastructure execution tools**—they can only emit typed proposal objects validated deterministically by the Policy Engine |
| **Alert Flooding / Resource Exhaustion** | High-volume decoy alerts overwhelm graph updates, investigation agents, or analyst queues while stealth lateral movement proceeds | Deduplication engine at Layers 2 & 4; priority queuing weighted by asset criticality tier and multi-signal correlation; backpressure shedding of low-priority enrichment while preserving core alerting |
| **RL Reward Hacking & Sim-to-Real Gap** | RL agent learns degenerate strategy in Digital Twin (e.g., always `NO_OP` to avoid disruption penalty, or over-isolating noisy nodes) | Constrained MDP with explicit safety budgets, Pareto reward sweeps, unseen-topology validation, mandatory Policy Shield, and **strictly advisory RL recommendations** prior to verified Phase 10 integration |
| **Explainability Spoofing / Over-Trust** | Uncalibrated softmax scores or misleading local SHAP values create false analyst confidence | Mandatory ECE/Brier calibration; explicit `INVESTIGATION_REQUIRED` abstention band; SOPHIA counterevidence check; automated faithfulness (deletion/insertion) testing |

---

## 6. Non-Negotiable Safety Invariants

Every invariant below is **hard-coded into deterministic governance logic** (never delegated to an ML model or LLM) and verified by automated security tests (`pytest -m security`):

| ID | Safety Invariant | Verification Mechanism |
| :--- | :--- | :--- |
| **INV-01** | Factory default autonomy mode MUST be `MINIMUM` (Advisory). | Config startup validation + unit test |
| **INV-02** | Tier 0 (Identity/Control Plane) and Tier 1 (Core Production) assets MUST NEVER be automatically isolated or blocked without explicit authorized human approval. | Policy Engine hard deny-list + integration test |
| **INV-03** | No containment action may execute from a single model alert or single external IOC match alone. | Policy Engine corroboration rule + unit test |
| **INV-04** | Global Emergency Stop MUST block all automated response execution within <= 2 seconds and fail closed if state is unreachable. | Redis/DB fail-closed check + E2E latency test |
| **INV-05** | Every automated containment action MUST have an idempotency key, finite TTL expiry, registered rollback adapter, and pre-execution immutable audit entry. | Response schema & executor contract tests |
| **INV-06** | Every executed containment action MUST undergo post-action verification before incident closure or learning admission. | Response lifecycle state machine enforcement |
| **INV-07** | Models MUST NOT self-promote into production; promotion requires offline benchmark pass + human `SECURITY_ADMIN` approval. | Model Registry state machine + RBAC test |
| **INV-08** | Telemetry ingestion, storage, and LLM prompts MUST treat all network/endpoint/IOC payload content as untrusted data. | Schema sanitization + prompt-injection red-team suite |

---

## 7. Security Testing Requirements (Phase 12 Gate)

Before any release beyond lab prototyping, `tests/security/` MUST execute and pass:
1. Authentication & RBAC negative testing (every privileged endpoint tested with unauthorized/lower roles).
2. Policy Shield fuzzing (attempting Tier 0/1 containment, expired tokens, replay of idempotency keys, rate-limit floods).
3. Emergency Stop fail-closed testing (including Redis outage during active response attempt).
4. Input validation & malformed Kafka message DLQ routing tests.
5. Prompt-injection test harness against investigation agents using adversarial telemetry strings.
6. Adversarial evasion & data-poisoning robustness evaluation documented in `research/reports/`.
