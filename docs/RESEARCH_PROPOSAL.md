# VIGILIA — Research Proposal & Methodology

**Document ID:** VIG-RES-001  
**Classification:** Advanced MSc / PhD Research Program  
**Version:** 1.0 (Phase 0 Baseline)

---

## 1. Research Vision & Core Positioning

Most academic intrusion detection systems optimize classification accuracy on single, randomly split benchmark datasets and emit isolated flow-level alerts without relational context, uncertainty calibration, or safe containment reasoning. Conversely, autonomous defense prototypes frequently evaluate reinforcement learning agents in overly abstract toy environments detached from realistic security telemetry, graph evidence, or strict operational safety constraints.

**VIGILIA** bridges these two gaps by uniting **multi-stage temporal graph threat understanding** with **policy-bounded, constrained reinforcement learning for defensive action** inside a reproducible, end-to-end cyber defense engineering platform.

### Primary vs. Supporting Research Contributions

To maintain publication-grade depth and experimental rigor, VIGILIA designates **two primary research contributions** supported by **three enabling research tracks**:

| Track | Priority | Research Problem |
| :--- | :--- | :--- |
| **R2** | **Primary Contribution 1** | Temporal graph-based multi-stage attack understanding & incident reconstruction |
| **R3** | **Primary Contribution 2** | Constrained safe reinforcement learning for cyber defense in a cyber digital twin |
| **R1** | Supporting Track | Cross-network and cross-dataset generalizable intrusion detection |
| **R4** | Supporting Track | Evidence-grounded explainability and calibrated epistemic uncertainty |
| **R5** | Supporting Track | Continual adaptation under concept drift without catastrophic forgetting or poisoning |

> **Novelty Discipline:** Every research direction above is treated as an **open hypothesis to test**, not a pre-claimed novelty. Before submitting any publication or claiming state-of-the-art improvement, VIGILIA requires a structured literature review and controlled empirical comparison against strong open-source baselines under identical anti-leakage evaluation protocols.

---

## 2. Research Problems & Falsifiable Hypotheses (R1–R5)

### R1 — Generalizable Threat Detection
**Question:** *Can hybrid behavioral and flow-invariant detection models generalize across distinct networks, devices, time windows, and traffic distributions without memorizing dataset-specific artifacts (e.g., IP addresses, port shortcuts, or collector quirks)?*

- **$H_{1,0}$ (Null):** Models trained on standardized behavioral features achieve no statistically significant improvement in cross-dataset PR-AUC or FPR over standard tabular classifiers trained on raw dataset-specific features.
- **$H_{1,1}$ (Alternative):** Removing environment-identifying shortcuts, normalizing flow telemetry into canonical behavioral representations, and combining supervised classification with OOD/anomaly scoring significantly improves cross-dataset PR-AUC and reduces false-positive inflation on unseen networks (e.g., CICIDS2017 $\rightarrow$ UNSW-NB15 / CSE-CIC-IDS2018).
- **Methodology:**
  - Feature invariance audits (ablate IP/port/TTL/capture-artifact leakage features).
  - Evaluate four shift regimes: in-distribution temporal, cross-time, cross-dataset, and leave-one-attack-out (LOAO).
  - Measure hybrid fusion (supervised + anomaly + temporal sequence) vs. single-paradigm detectors.

---

### R2 — Temporal Graph-Based Attack Understanding *(Primary Contribution 1)*
**Question:** *Can heterogeneous Temporal Graph Neural Networks (TGNs) identify latent relationships across heterogeneous, weakly anomalous events and reconstruct multi-stage intrusion chains more accurately than tabular or static-graph approaches?*

- **$H_{2,0}$ (Null):** Temporal graph modeling yields no statistically significant gain in multi-stage attack detection, coordinated activity identification, or incident correlation accuracy compared to tabular classifiers and static GNN baselines (GraphSAGE/GAT on time-collapsed graphs).
- **$H_{2,1}$ (Alternative):** Heterogeneous temporal graphs encoding typed entities (`User`, `Endpoint`, `Process`, `NetworkFlow`, `Domain`, `IP`, `Alert`, `ThreatIntel`) and timestamped provenance-bearing edges enable TGNs to significantly improve recall and PR-AUC on low-and-slow, lateral-movement, and coordinated multi-stage attacks while reducing alert fragmentation into coherent incident graphs.
- **Methodology:**
  - Construct continuous-time / discrete-window heterogeneous cyber graphs from normalized multi-source telemetry (`network.flows`, `dns.events`, `identity.events`, `endpoint.events`).
  - Benchmark **Static GraphSAGE / GAT** vs. **Heterogeneous GNN** vs. **Temporal Graph Networks (TGN)** on three graph tasks:
    1. Suspicious entity (node) risk estimation
    2. Malicious interaction (link) prediction
    3. Multi-alert incident clustering & attack-chain reconstruction
  - Quantify accuracy vs. graph construction and inference latency overhead (CPU/GPU cost budget).
  - Run structural ablations: edge-type removal, timestamp removal, and entity-resolution degradation.

---

### R3 — Safe Autonomous Defense via Constrained RL *(Primary Contribution 2)*
**Question:** *Can constrained reinforcement learning policies trained in a high-fidelity Cyber Digital Twin minimize security damage while strictly bounding operational service disruption and false containment costs?*

- **$H_{3,0}$ (Null):** RL-learned defensive policies do not outperform tuned rule-based / threshold containment policies in cumulative security-availability utility, or they achieve higher containment only by violating operational disruption and false-containment safety budgets.
- **$H_{3,1}$ (Alternative):** Constrained/safe RL policies (progressing from Contextual Bandits $\rightarrow$ DQN $\rightarrow$ PPO $\rightarrow$ Constrained PPO / Lagrangian safe RL with hard policy-engine shielding) achieve significantly higher risk-adjusted utility and faster containment than fixed rule-based baselines across both seen and unseen attack topologies, with **zero policy-shield violations** and strictly bounded service disruption.
- **Formal Problem Formulation (Constrained MDP):**
  - **State space ($s_t$):** Vector/graph summary of current incident threat score, epistemic uncertainty, affected asset criticality tier (Tier 0–3), network topology centrality/exposure, historical alert trajectory, active containment status, and estimated service load/operational impact.
  - **Action space ($a_t$):** Discrete hierarchical defensive actions:
    1. `NO_OP / CONTINUE_MONITOR`
    2. `RAISE_ALERT`
    3. `INCREASE_TELEMETRY_GRANULARITY`
    4. `REQUEST_ADDITIONAL_EVIDENCE`
    5. `RECOMMEND_RATE_LIMIT(asset/flow, ttl)`
    6. `RECOMMEND_BLOCK_IOC(indicator, ttl)`
    7. `RECOMMEND_ISOLATE_ENDPOINT(asset, ttl)` *(hard-shielded on Tier 0/1)*
    8. `ESCALATE_HUMAN_APPROVAL`
  - **Reward function:**
    $$R(s_t, a_t, s_{t+1}) = \alpha S_t - \beta D_t - \gamma F_t - \delta C_t$$
    where:
    - $S_t$: verified containment benefit (reduction in active attack progression / compromised reachability)
    - $D_t$: security damage incurred by unresolved attack progression (weighted by asset criticality tier)
    - $F_t$: false-positive response penalty (penalizing defensive actions taken on benign traffic/assets)
    - $C_t$: operational disruption cost (service latency degradation, legitimate flow interruption, recovery overhead)
  - **Weight Calibration Protocol:** Coefficients $(\alpha, \beta, \gamma, \delta)$ MUST NOT be chosen arbitrarily. They will be calibrated via structured Pareto sensitivity sweeps and explicit safety constraints:
    $$\mathbb{E}_{\pi}\left[\sum_t \gamma^t c_{\text{disrupt}}(s_t, a_t)\right] \le d_{\text{disrupt}}, \qquad \mathbb{E}_{\pi}\left[\sum_t \gamma^t \mathbb{I}(\text{false containment})\right] \le d_{\text{FP}}$$
    plus a deterministic **Policy Shield** (Layer 8 Policy Engine) masking prohibited actions on Tier 0/1 assets prior to action execution.
  - **Training Environment:** Isolated Cyber Digital Twin built with Docker / Mininet / Containerlab wrapped in a seeded `Gymnasium` interface with realistic benign traffic baselines and scripted/adaptive multi-stage attack scenarios. RL agents NEVER train live on production infrastructure.

---

### R4 — Explainable & Uncertainty-Aware Cyber Intelligence
**Question:** *Can combining post-hoc feature/graph attribution with calibrated epistemic uncertainty improve analyst decision accuracy and enable reliable abstention (`INVESTIGATION_REQUIRED`) on ambiguous or OOD events?*

- **$H_{4,0}$ (Null):** Adding XAI attributions and calibrated uncertainty estimates does not improve abstention precision on OOD/ambiguous samples or faithfulness of root-cause identification compared to raw softmax confidence thresholds.
- **$H_{4,1}$ (Alternative):** Calibrated uncertainty estimation (temperature scaling, deep ensembles / MC dropout, OOD distance) paired with SHAP tabular explanations and GNN subgraph attributions produces high-fidelity explanations (verified via perturbation/deletion faithfulness tests) and enables selective abstention that sharply reduces false-positive escalations under distribution shift.
- **Methodology:**
  - Evaluate probability calibration using Expected Calibration Error (ECE) and Brier Score.
  - Evaluate explanation faithfulness automatically via feature/edge deletion & insertion AUC (measuring score drop when top-attributed features or graph edges are removed) alongside structured analyst-rubric checks on reconstructed incident narratives.

---

### R5 — Poisoning-Resilient Continual Adaptation
**Question:** *Can VIGILIA adapt to evolving benign network behavior and novel attack variants over time without suffering catastrophic forgetting on prior threat classes or succumbing to label/telemetry poisoning?*

- **$H_{5,0}$ (Null):** Periodic offline updates with drift triggers and analyst-verified replay buffers perform no better than naive incremental retraining or static frozen models under evolving traffic and simulated poisoning attacks.
- **$H_{5,1}$ (Alternative):** Gated offline continual adaptation combining drift detection (PSI / KS / embedding shift), exemplar replay buffers, and provenance-verified analyst label gating preserves historical recall (low backward-transfer forgetting) while resisting injected label-flipping and evasion-poisoning telemetry.
- **Methodology:**
  - Simulate sequential temporal drift streams (benign baseline shifts + emerging attack families).
  - Inject controlled adversarial label-noise / telemetry-poisoning ratios (1%, 5%, 10%) in offline experiments.
  - Compare static models, naive online fine-tuning, and VIGILIA's verification-gated offline continual pipeline.

---

## 3. Literature Review & Prior-Art Positioning Checklist

Prior to finalizing experimental designs for Releases 2 and 3, maintain a structured comparative review in `research/reports/literature_review.md` covering:

1. **Generalizable & Flow-Based IDS:** Cross-dataset NIDS studies, CICIDS/UNSW artifact critiques, feature-shift robust intrusion detection.
2. **Graph & Temporal GNN Intrusion Detection:** E-GraphSAGE, Anomal-E, TGN / TGAT / DySAT applied to provenance graphs and enterprise lateral movement (e.g., DARPA OpTC / LANL / flow-graph benchmarks).
3. **Autonomous Cyber Defense & Cyber RL:** CAGE Challenge (CybORG), NASim, CyberBattleSim, Safe/Constrained RL (CPO, PPO-Lagrangian, action shielding).
4. **Explainable Security & Continual Learning:** SHAP/GNNExplainer/PGExplainer faithfulness in security, concept drift in NIDS (CADE, Transcend/Transcendent), adversarial poisoning resilience.

---

## 4. Alignment with Engineering Releases

| Release | Active Research Tracks | Primary Research Outputs |
| :--- | :--- | :--- |
| **Release 1 (Phases 0–4)** | R1 foundation | Clean anti-leakage dataset pipeline (DVC), baseline supervised + anomaly benchmark report |
| **Release 2 (Phases 5–7)** | R1, **R2**, R4 | Hybrid OOD + temporal detector study, **Temporal GNN vs. Static/Tabular paper-ready benchmark**, XAI faithfulness report |
| **Release 3 (Phases 8–10)** | **R3**, R4 | Cyber Digital Twin environment release, **Constrained Safe RL vs. Rule-Based Defense benchmark & Pareto analysis** |
| **Release 4 (Phases 11–12)** | R5 + Full System | Continual adaptation & poisoning resilience study, end-to-end systems benchmark, complete reproducibility package |
| **Release 5 (Phases 13–20)** | **Audit Remediation & Scientific Maturation** | Real-world provenance & bootstrap CIs, CORAL/DANN UDA, leakage-proof TGN G1–G6, Level 2 Stochastic Digital Twin + Safe RL 2.0, Response 2.0 hardening, 3-pipeline CI/CD & v2.0.0 freeze |

---

## 5. Epistemic Status Matrix (Hypotheses vs. Preliminary Observations vs. Demonstrated Conclusions)

> Updated per Senior Engineering & Cybersecurity Audit (Phase 0 remediation) to strictly prevent conflating unvalidated hypotheses with demonstrated scientific conclusions.

| Research Track | Original Hypothesis | Preliminary Observation (v2.0 Evidence) | Current Scientific Conclusion |
| :--- | :--- | :--- | :--- |
| **R1 — Generalizable Detection** | $H_{1,1}$: Canonical behavioral features + adaptation improve cross-network PR-AUC & FPR. | Zero-shot transfer (`CICIDS2017 -> UNSW/TON/NSL`) suffers severe threshold collapse and covariate inversion on `TON_IoT` (`ROC-AUC=0.299`). Unsupervised `CORAL` (0 target labels) yields statistically significant `PR-AUC` gains on `UNSW` (`+0.0259`, `adj_p=0.000`) and `TON_IoT` (`+0.0853`, `adj_p=0.000`), but target FPR remains `25–51%`. | **`[DEMONSTRATED — PARTIAL]`**: UDA mitigates orientation inversion without target labels, but cross-network tabular transfer is NOT yet production-safe for automated blocking. |
| **R2 — Temporal Graph Understanding** | $H_{2,1}$: Heterogeneous TGN outperforms tabular/static baselines on multi-stage attack detection. | On controlled multi-entity synthetic enterprise graphs (`is_synthetic: true`), leakage-proof `TGN` beats `Tabular XGBoost` by `+0.1404 PR-AUC` (`adj_p=0.008`) and transfers zero-shot across disjoint networks (`F1=1.000` vs `0.650`). | **`[DEMONSTRATED — SYNTHETIC ONLY]`**: Proven in controlled synthetic graphs; live enterprise SIEM/EDR validation remains **`[PROPOSED]`**. |
| **R3 — Safe Autonomous Defense** | $H_{3,1}$: Constrained RL outperforms fixed rules with zero policy violations. | In Level 2 Stochastic Digital Twin (`is_synthetic: true`, 180 ep/policy across 3 train × 5 eval seeds), `IndependentSafetyShield` enforces **`0` policy violations**, and `ConstrainedSafePPO` beats unconstrained `PPO`, but **`RuleBased` (`+23.52` reward, `98.4%` availability) still beats all tested RL agents** under sensor dropouts and short training horizons. | **`[HYPOTHESIS NOT YET SUPPORTED — HONEST NEGATIVE]`**: Safety shielding is `[DEMONSTRATED]`; RL superiority over strong rule baselines under partial observability remains **`[PROPOSED]`**. |
| **R4 — Explainable Intelligence** | $H_{4,1}$: Attribution + calibrated uncertainty improve abstention and faithfulness. | Local attribution faithfulness, counterevidence hypotheses, `VERIFICATION_INCONCLUSIVE` on `<50%` sensor coverage, and `0%` unsupported graph edges verified. | **`[IMPLEMENTED & DEMONSTRATED — LAB]`**: Human SOC analyst user study remains **`[PROPOSED]`**. |
| **R5 — Continual Adaptation** | $H_{5,1}$: Verification-gated offline adaptation resists drift & poisoning. | Burst-poisoning baseline freeze, PSI/KS drift triggers, and verification-gated `MNEMOS` procedural memory verified in unit/security tests. | **`[IMPLEMENTED]`**: Long-horizon multi-month production drift study remains **`[PROPOSED]`**. |
