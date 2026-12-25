# VIGILIA — Evaluation & Benchmarking Protocol

**Document ID:** VIG-EVAL-001  
**Version:** 1.0 (Phase 0 Baseline)  
**Status:** Binding Evaluation Standard for Phases 3–12

---

## 1. Purpose & Core Evaluation Philosophy

> *A model that scores 99.9% accuracy on a randomly split CICIDS2017 table and collapses on an independent network is not a cyber defense intelligence system.*

This protocol enforces strict scientific validity, anti-leakage splitting, multi-axis evaluation, and reproducible benchmarking across every VIGILIA release. **Accuracy MUST NEVER be used as a primary evaluation metric** due to severe class imbalance in cybersecurity telemetry.

---

## 2. Public Benchmark Datasets & Documented Limitations

Datasets MUST be ingested into standardized, versioned schemas via **DVC**. **NEVER concatenate multiple raw datasets into a single undifferentiated training table**—their capture tools, feature semantics, flow timeouts, and label taxonomies differ substantially.

| Dataset | Primary Role in VIGILIA | Known Limitations & Mandatory Mitigations |
| :--- | :--- | :--- |
| **CICIDS2017** | Initial supervised & anomaly baseline (Phase 4) | Known CICFlowMeter bugs (duplicated/truncated flows, malformed timestamps, label noise in some captures), short 5-day lab capture. *Mitigation:* Use audited/cleaned flow splits where documented; deduplicate flows; exclude IP/source-port shortcut features; split chronologically. |
| **CSE-CIC-IDS2018** | Larger-scale evaluation & cross-time shift (Phases 3–5) | AWS enterprise lab distribution differs from 2017; heavy class imbalance (Benign/DDoS dominance); NaN/Infinity values in flow rate fields. *Mitigation:* Strict schema validation, robust imputation/clipping, per-class PR-AUC reporting. |
| **UNSW-NB15** | Cross-dataset generalization benchmark (R1) | Synthetic IXIA traffic generator; different feature definitions (Bro/Zeek + Argus) compared to CICFlowMeter. *Mitigation:* Map strictly to common flow-invariant canonical feature intersection for cross-dataset transfer tests. |
| **CIC-DDoS2019** | Volumetric & reflection DDoS robustness | Extreme attack-to-benign imbalance; synthetic reflection traffic bursts. *Mitigation:* Use for targeted DDoS stress testing and rate-limit response simulations, not general precision claims. |
| **TON_IoT** | Heterogeneous telemetry (network + OS/endpoint) | IoT/IIoT profile bias; heterogeneous sampling rates across sensors. *Mitigation:* Ideal for validating multi-source entity resolution and heterogeneous graph construction (Phase 6). |
| **CTU-13** | Botnet beaconing, C2 & temporal graph evaluation | Older capture scenarios (13 distinct botnet runs); NAT/background anonymization. *Mitigation:* Use scenario-level leave-scenarios-out splits (never mix flows from the same botnet scenario across train/test) for temporal graph & beaconing detection. |

---

## 3. Mandatory Anti-Leakage Data Splitting Protocol

Random row-wise train/test splitting of network flows is **PROHIBITED** because correlated flows from the same attack session or host appear in both train and test sets, artificially inflating metrics.

Every detection and graph model MUST report results across **four evaluation regimes**:

1. **Regime 1 — In-Distribution Temporal Split:** Chronological split (e.g., earlier days/sessions for train/validation, strictly later sessions for test) with explicit embargo gaps between adjacent windows to prevent sliding-window overlap.
2. **Regime 2 — Cross-Time / Scenario Holdout:** Hold out entire capture days or complete attack scenarios (e.g., CTU-13 scenario holdout; day-based holdout in CICIDS2017/2018).
3. **Regime 3 — Cross-Dataset Domain Shift (R1):** Train on Dataset A (using canonical behavioral features only) and evaluate zero-shot (and optionally few-shot calibrated) on Dataset B (e.g., CICIDS2017 $\rightarrow$ CSE-CIC-IDS2018; CICIDS2017 $\rightarrow$ UNSW-NB15).
4. **Regime 4 — Leave-One-Attack-Category-Out (LOAO, Unseen Threats):** Exclude an entire attack class (e.g., `INFILTRATION` or `BOTNET`) from supervised training and measure whether the anomaly/OOD/GNN subsystem flags it as `UNKNOWN_SUSPICIOUS` / `INVESTIGATION_REQUIRED`.

### Mandatory Leakage Pre-Flight Checks (Automated in Phase 3)
- Verify **0% exact duplicate rows** across train/val/test boundaries.
- Verify **strict timestamp monotonicity** (`max(train.ts) < min(val.ts) < min(test.ts)`) in temporal splits.
- Verify **no identifier leakage** (raw source/destination IP strings, MAC addresses, hostnames, or capture file IDs MUST NOT enter tabular classifiers directly; behavioral encodings must be fit on train split only).
- Fit all scalers, encoders, imputers, and threshold calibrators strictly on training/validation folds—never on test data.

---

## 4. Five Evaluation Dimensions (A–E)

### A. Detection Performance (Layers 4)
| Metric | Purpose | Reporting Standard |
| :--- | :--- | :--- |
| **PR-AUC (Average Precision)** | Primary metric under severe class imbalance | Macro + per-class + overall binary |
| **Precision, Recall, Macro-F1** | Operational trade-off per attack class | Reported at fixed FPR budgets (e.g., FPR @ 0.5%, 1.0%, 3.0%) |
| **ROC-AUC** | Threshold-independent ranking quality | Secondary metric alongside PR-AUC |
| **False Positive Rate (FPR) & False Negative Rate (FNR)** | Alert fatigue & missed-intrusion risk | Per-class and aggregate |
| **Calibration (ECE, Brier Score)** | Reliability of confidence estimates (R4) | Before and after temperature/isotonic calibration |
| **Selective Abstention Utility** | Value of `INVESTIGATION_REQUIRED` band | Risk-coverage curve (AURC) |
| **Detection Delay** | Time from first malicious event in session to alert | Median (p50) and p95 seconds / flows-to-detect |

### B. Graph Intelligence Performance (Layers 3, 6 — R2)
| Metric | Purpose |
| :--- | :--- |
| **Node Classification PR-AUC / Macro-F1** | Suspicious entity identification (compromised hosts/users) |
| **Temporal Link Prediction AP / MRR** | Detecting malicious edges & lateral movement |
| **Graph Anomaly Detection AUROC / PR-AUC** | Unsupervised anomalous subgraph / coordinated activity detection |
| **Incident Correlation Purity & Adjusted Rand Index (ARI)** | Accuracy of grouping multi-stage alerts into true attack campaigns |
| **Graph Latency & Memory Overhead** | Graph update throughput (edges/sec) and GNN inference latency (p95 ms) |

### C. Investigation & Explainability Quality (Layer 5 & XAI — R4)
| Metric | Purpose |
| :--- | :--- |
| **Timeline Reconstruction F1 / Edit Distance** | Accuracy of recovered chronological attack steps vs. ground-truth scenario |
| **Evidence Coverage Ratio** | % of incident conclusions explicitly linked to valid source `event_id`s |
| **Root-Cause Top-$k$ Accuracy** | Whether true initial entry vector/entity appears in top-1 / top-3 hypotheses |
| **XAI Faithfulness (Deletion / Insertion AUC)** | Score degradation when top-attributed features/edges are masked |
| **Explanation Stability** | Attribution consistency across small benign perturbations and random seeds |
| **MITRE ATT&CK Mapping Precision/Recall** | Alignment with ground-truth scenario technique tags (reference only) |

### D. Autonomous Defense & Safe RL Performance (Layers 7–8 — R3)
| Metric | Purpose |
| :--- | :--- |
| **Successful Containment Rate** | % of simulated/lab intrusions halted before reaching critical objective |
| **False Containment Rate** | % of benign hosts/flows disrupted by automated actions (target <= 0.1%) |
| **Mean Time to Respond (MTTR) & Mean Time to Verify (MTTV)** | Speed of containment and verification feedback loop |
| **Operational Service Disruption Index** | Normalized benign throughput loss / SLA latency degradation during defense |
| **Rollback Success Rate** | % of reversed containment actions cleanly restoring baseline connectivity |
| **Policy Violation Count** | Number of attempted/executed breaches of Tier 0/1 or autonomy policies (**MUST BE 0**) |

### E. Systems & Engineering Performance (All Layers)
| Metric | Purpose |
| :--- | :--- |
| **Ingestion Throughput** | Sustained normalized events/second before consumer lag grows |
| **End-to-End Latency (p50, p95, p99)** | Telemetry arrival $\rightarrow$ alert emission $\rightarrow$ incident update |
| **Inference Latency (p95)** | Per-batch latency across tabular, sequence, and GNN models |
| **Resource Efficiency** | Peak/steady CPU, RAM, GPU VRAM, disk IOPS, and storage growth per 1M events |
| **Fault Recovery Time** | Time to recover clean state after simulated Kafka, Redis, or worker crash |

---

## 5. Required Benchmark Comparison Suite

Every major modeling release MUST benchmark VIGILIA against progressive baselines under identical splits and preprocessing:

| # | Comparison System | Role |
| :--- | :--- | :--- |
| **B1** | **Signature-Based IDS (Suricata rules)** | Traditional deterministic baseline |
| **B2** | **Tabular ML (Random Forest / XGBoost / LightGBM)** | Supervised ML baseline |
| **B3** | **Unsupervised Anomaly (Isolation Forest / Autoencoder)** | Unsupervised novelty baseline |
| **B4** | **Temporal Sequence Model (LSTM / Temporal Transformer)** | Sequential flow baseline |
| **B5** | **Static GNN (GraphSAGE / GAT on collapsed graph)** | Non-temporal relational baseline |
| **B6** | **Temporal GNN (TGN / Hetero-TGN)** | Advanced temporal graph baseline |
| **B7** | **Hybrid VIGILIA System** | Full multi-signal detection + temporal graph + threat intel fusion |

For Phase 9 (RL Defense), benchmark progressively:
1. **No-Defense Baseline** (upper bound on damage, lower bound on disruption)
2. **Rule-Based Threshold Policy** (tuned deterministic containment baseline)
3. **Contextual Bandit** (myopic context-aware policy)
4. **DQN & PPO** (unconstrained RL policies)
5. **Constrained / Shielded Safe RL (VIGILIA)** (Lagrangian constraints + deterministic Layer 8 Policy Shield)

---

## 6. Mandatory Ablation Protocol

No component may be claimed as beneficial without an ablation experiment isolating its contribution:

- **Detection Ablations:** Supervised-only vs. Anomaly-only vs. Temporal-only vs. Hybrid Fusion.
- **Graph Ablations:** Tabular vs. Static GNN vs. Temporal GNN; removal of timestamps; removal of specific entity/edge types (e.g., DNS or Identity edges).
- **Investigation Ablations:** With vs. without Threat Intelligence enrichment; with vs. without counterevidence validation (SOPHIA).
- **RL Ablations:** Reward-term sensitivity sweeps over $(\alpha, \beta, \gamma, \delta)$; unconstrained RL vs. constrained RL vs. constrained RL + Policy Shield; seen vs. unseen network topologies.

---

## 7. Statistical Rigor & Reproducibility Standards

1. **Multi-Seed Runs:** All neural, GNN, and RL experiments MUST run across **at least 5 fixed random seeds** (`seeds = [42, 137, 256, 512, 1024]`) and report `mean ± std` plus **95% bootstrap confidence intervals**.
2. **Statistical Significance:** Pairwise model comparisons MUST report statistical significance (e.g., paired Wilcoxon signed-rank test or McNemar's test / bootstrap permutation test with $p < 0.05$ and Holm-Bonferroni correction across multiple comparisons).
3. **Full Experiment Lineage:** Every reported result MUST be logged in **MLflow** with: Git commit SHA, DVC dataset hash, exact hyperparameter YAML, Python/`uv` lockfile hash, hardware spec, and wall-clock runtime.
4. **Negative Results Reporting:** Failed hypotheses, failure modes, and dataset transfer drops MUST be documented transparently in `research/reports/`.
