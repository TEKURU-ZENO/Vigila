# VIGILIA Model Cards (v3.0.0)

> Standardized model transparency cards following scientific reproducibility requirements (Phases 20 & 30). Every model documents its intended scope, training data, statistical evaluation with 95% bootstrap CIs, calibration status, and explicit **out-of-scope / prohibited uses**.

---

## 1. Tabular & Anomaly Intrusion Detectors (Layer 4.1–4.2)

- **Models:** `IsolationForestDetector`, `OneClassSVMDetector`, `AutoencoderDetector`, `AttackClassifier` (`RandomForest`, `XGBoost`, `HistGradientBoosting`/`LightGBM`, `NeuralMLP` with `TemperatureScaler`)
- **Contract:** `backend/detection/contract.py` (`DetectionModelContract` + separated `PredictionRecord` with `raw_score`, `calibrated_score`, `decision_threshold`, `predicted_label`, `abstention_reason`, `model_version`)
- **Training Data:** Chronological splits of curated real-world subsets (`CICIDS2017 MEDIUM_SUBSET`, `NSL-KDD SMALL_SUBSET`) using strictly train-only `PreprocessingPipeline` (`median/IQR` + `log1p`).
- **Measured Performance (`research/reports/release1_2_benchmark.json`):**
  - On `CICIDS2017 MEDIUM_SUBSET` (temporal session shift across Botnet/DDoS/PortScan): `Autoencoder` (`PR-AUC=0.833`, `ROC-AUC=0.959`, `Recall=0.627`), `NeuralMLP` (`PR-AUC=0.793`, `ROC-AUC=0.959`, `Recall=0.659`), `RandomForest` (`PR-AUC=0.838`, `ROC-AUC=0.969`, `Recall=0.246`), `XGBoost` (`PR-AUC=0.804`, `ROC-AUC=0.958`, `Recall=0.072`).
  - On `NSL-KDD SMALL_SUBSET` (naturally interleaved): `RandomForest` (`F1=0.957`, `ROC-AUC=0.990`), `XGBoost` (`F1=0.964`, `ROC-AUC=0.993`), `LightGBM/HGB` (`F1=0.971`, `ROC-AUC=0.993`).
- **Known Limitations & Prohibited Uses:**
  - Severe fixed-threshold recall collapse under temporal session shift and cross-network transfer (`Recall=0.0` at default threshold `0.5` on `CICIDS2017 -> UNSW-NB15`).
  - **NEVER** trigger destructive containment based solely on single-model probability without Layer 5 corroboration and Layer 8 policy approval.

---

## 2. Cross-Domain Unsupervised Domain Adaptation (Phase 14)

- **Models:** `CORALAligner` (`backend/detection/domain_adaptation/methods.py`) + `HistGradientBoostingClassifier`; `DANNDetector` (PyTorch Gradient Reversal Layer).
- **Regime Separation:** Strictly `UNSUPERVISED_DOMAIN_ADAPTATION` — target labels are **never** accessed during adaptation (`target_labels_used_in_adaptation = false`), evaluated against `ZERO_SHOT_DOMAIN_GENERALIZATION` (`source_only_hgb`) on semantically aligned feature intersections (`backend/detection/domain_adaptation/ontology.py`).
- **Measured Performance (`research/reports/phase14_cross_domain_benchmark.json`, 2,000 stratified bootstrap resamples, Holm-Bonferroni corrected):**
  - `CICIDS2017 -> UNSW-NB15`: `CORAL` lifted `ROC-AUC` from `0.422 [0.386, 0.457]` to `0.564 [0.527, 0.603]` and `PR-AUC` by `+0.0259` (`adj_p = 0.000`, significant).
  - `CICIDS2017 -> TON_IoT`: `CORAL` recovered below-chance covariate inversion from `ROC-AUC = 0.299 [0.244, 0.352]` (`Recall=0.067`) to `0.551 [0.478, 0.619]` (`Recall=0.392`, `F1=0.514`, `PR-AUC +0.0853`, `adj_p = 0.000`).
  - `CICIDS2017 -> NSL-KDD`: `CORAL` lifted `ROC-AUC` from `0.558` to `0.655` (`F1: 0.237 -> 0.571`) and `DANN` lifted `F1` to `0.590` while cutting `ECE` from `0.397 -> 0.277`; PR-AUC deltas were not statistically significant after Holm-Bonferroni (`adj_p = 0.100` / `0.056`).
- **Known Limitations:** Even after UDA, target operational `FPR` (`0.25–0.51`) and `ECE` (`0.28–0.86`) remain too high for autonomous blocking; suitable only for triage prioritization and analyst review routing.

---

## 3. Temporal Sequence & OOD Unknown-Threat Detectors (Layer 4.3 / Phase 5)

- **Models:** `TemporalSequenceDetector` (`LSTM`, `GRU`, `Temporal Transformer`) and `OODUnknownThreatDiscovery` (`VAE` reconstruction + latent Mahalanobis distance + `HDBSCAN`).
- **Measured Performance:**
  - `Temporal Transformer` on `CICIDS2017 MEDIUM_SUBSET`: `PR-AUC=0.827`, `ROC-AUC=0.968`, `F1=0.708`.
  - `LOAO OOD` (real CICIDS2017 Botnet held out completely from training): detects unseen Botnet behavior as out-of-distribution anomaly candidates routed to `INVESTIGATION_REQUIRED`.
- **Known Limitations:** Anomalous / OOD traffic is NOT guaranteed malicious; cannot claim universal zero-day detection.

---

## 4. Temporal Graph Network & Graph Intelligence (Layer 6 / Phase 15)

- **Models:** `GraphSAGENet`, `GATNet`, `HeterogeneousGNN`, `TemporalGraphNetwork (TGN)` (`backend/graph_intelligence/gnn/models.py`).
- **Data Provenance & Leakage Controls:** Evaluated on controlled synthetic multi-entity enterprise telemetry (`is_synthetic: true`) via versioned `GraphSnapshot` (`backend/graph_intelligence/temporal_graph/snapshot.py`) enforcing strict `event_time_cutoff`, deterministic order-invariance, zero ground-truth label attributes, and entity-disjoint holdouts.
- **Measured Performance (`research/reports/phase15_graph_benchmark.json`, 1,000 bootstrap resamples):**
  - `TGN` vs `Tabular XGBoost` on identical held-out entities: `PR-AUC = 1.000` vs `0.860` (`+0.1404`, 95% CI `[+0.044, +0.253]`, Holm-Bonferroni `adj_p = 0.008`, statistically significant).
  - Ablation: removing `AUTHENTICATED_TO` edges degraded `TGN` `F1` from `1.000 -> 0.821` (`ECE: 0.0001 -> 0.081`); removing DNS edges dropped `F1` to `0.947`.
  - Cross-network zero-shot transfer (`netA -> netB`): `TGN` retained `F1 = 1.000` (`ECE = 0.00028`) while `Tabular XGBoost` degraded to `F1 = 0.650 [0.532, 0.771]`, `PR-AUC = 0.732 [0.610, 0.837]`.
- **Known Limitations:** Validated on synthetic multi-entity telemetry because public flow CSVs lack cross-domain user/process/DNS provenance; real enterprise SIEM/EDR graph validation remains future work.

---

## 5. Predictive Attack Progression Forecaster (Layer 7.1 / Phase 8)

- **Model:** Dirichlet-smoothed Bayesian Markov `AttackProgressionForecaster` + `AssetExposureAnalyzer` (`backend/prediction/`).
- **Status:** `[IMPLEMENTED]` with explicit uncertainty intervals and Brier/calibration interfaces; independent non-simulated real incident progression dataset evaluation remains `[PROPOSED]` for future enterprise deployments.

---

## 6. Safe Reinforcement Learning Defense Policies (Layer 7.2 / Phases 9 & 17)

- **Models:** `ContextualBanditPolicy (LinUCB)`, `DQNDefenseAgent`, `PPODefenseAgent`, `ConstrainedSafePPOAgent` (PPO-Lagrangian), evaluated alongside `NoDefense`, `RandomShielded`, and `RuleBased` baselines inside a 4-component architecture (`EnvironmentStateEstimator -> DefensePolicy -> IndependentSafetyShield -> DeterministicExecutionController`).
- **Mandatory Provenance Disclosure:** **`is_synthetic = true`** — trained and evaluated exclusively on VIGILIA's Level 1 (`phase9_rl_benchmark.json`) and Level 2 Stochastic (`phase17_safe_rl_v2_benchmark.json`, 180 episodes/policy across 3 training seeds, 5 eval seeds, 4 topologies, 6 stochastic scenarios) digital twins.
- **Measured Performance (`phase17_safe_rl_v2_benchmark.json`, Unseen 15–16 Asset Topologies):**
  - `Total Policy Violations`: **`0`** across all 7 policies (enforced deterministically by `IndependentSafetyShield`).
  - `RuleBased` baseline achieved the Pareto-optimal security-availability balance (`mean_reward = +23.52`, `mean_damage = 5.55`, `false_containments = 0.13`, `service_availability = 98.37%`).
  - Among learned agents, `DQN` (`reward = +17.00`, `damage = 20.89`, `availability = 97.82%`) outperformed `ConstrainedSafePPO` (`reward = -24.21`, `damage = 35.77`, `containment = 77.8%`), which in turn substantially outperformed unconstrained `PPO` (`reward = -58.51`, `damage = 67.55`, `containment = 27.2%`).
- **Prohibited Use:** **NOT certified for autonomous production containment.** Under partial observability and sensor dropouts, fixed rule-based policies still outperform short-horizon RL policies. RL outputs are restricted to simulation research and advisory recommendations guarded by Layer 8 deterministic policies.

---

## 7. Phase 28 Literature-Aligned 15-Comparator Cross-Dataset Matrix (`is_synthetic: false`)

- **Models Evaluated (`research/reports/phase28/transfer_matrix.json`, `B = 1,000`, `137,212` disjoint test flows):**
  - *Zero-Shot Classical & Deep:* `LogisticRegression`, `DecisionTree`, `RandomForest`, `Calibrated LinearSVM`, `HistGradientBoosting`, `XGBoost`, `NeuralMLP`, `TabularTransformerIDS` (Xin & Xu 2025 comparator), `IsolationForest`, `Domain-Jitter DG`.
  - *Disjoint Unsupervised Domain Adaptation (zero target labels):* `CORAL`, `SubspaceAlignment`, `MMD-RBF Weighted HGB` (Karanjekar & Pingley 2024 comparator), `DANN (GRL)`.
  - *Upper Bound Oracle (explicitly separated):* `TARGET_SUPERVISED_UPPER_BOUND` (`ROC-AUC = 0.969–1.000`, `F1 = 0.932–0.994`, `ECE = 0.004–0.033`).
- **Key Honest Findings:**
  - Classical UDA produces **statistically significant negative transfer on 2 of 4 shifts** (`CICIDS → UNSW` and `CICIDS → TON_IoT`; e.g., `CORAL -0.130`, `DANN -0.306`, `adj_p = 0.032`) and **statistically significant ranking recovery on 2 of 4 shifts** (`UNSW → CICIDS`: `CORAL +0.189`; `CICIDS → NSL-KDD`: `SubspaceAlignment +0.145`, `adj_p = 0.032`).
  - **Zero of 14 non-oracle comparators achieve operationally safe `FPR <= 1%` AND usable recall (`>= 50%`) AND calibrated probabilities (`ECE <= 0.10`) across any tested shift.** Frozen source thresholds trigger explicit `[ZERO-POS]` collapse on `CICIDS → UNSW` for `NeuralMLP` and `Domain-Jitter DG`.
- **Operational Implication:** Cross-network transfer scores MUST be treated strictly as advisory triage features routed to Layer 5 correlation and analyst review, NEVER as standalone triggers for autonomous containment.

---

## 8. Phase 26 Prospective UTC Temporal Graph Models (`is_synthetic: true`)

- **Models (`research/reports/phase26/temporal_benchmark.json`):** 9 comparators trained on strictly historical `t <= T_cutoff` graphs/features to predict NEW future-horizon attacks (`t > T_cutoff`, `0` leaked future edges).
- **Measured Performance:** `RandomForest` (`ROC=0.909`, `PR=0.721`, `Rec@5%FPR=0.700`) and `Static GAT` (`ROC=0.890`, `F1=0.597`) lead overall on the small-sample prospective horizon; `TGN` (`ROC=0.814`, `F1=0.463`) outperforms `TGN-shuffled` (`ROC=0.781`, `F1=0.374`) and `Graph-Free GRU` (`F1=0.408`), demonstrating modest positive temporal signal without claiming TGN superiority.

---

## 9. Phase 29 External NASim-Spec Cyber Range RL Models (`is_synthetic: true`)

- **Models (`research/reports/phase29/operational_and_range_report.json`):** `RuleBased`, `Shielded DQN`, `Stateless Safe PPO`, and `Recurrent Safe PPO (GRU-GAE)` evaluated across 3 independently specified NASim topologies (`nasim_tiny_5`, `nasim_small_honeypot_10`, `nasim_medium_multi_site_16`; `480` total episodes) under `FrozenSafetyShield` (`0` hard DC isolation violations).
- **Measured Trade-Off (`operational_and_range_report.json`):** Short-budget `RecurrentSafePPO` (72 ep) initially collapsed to `MONITOR_NOOP` due to unweighted majority-class BC warm-start.
- **Class-Balanced Multi-Seed Closure (`nasim_long_horizon_report.json`, 3 seeds × 120 ep):** Applying inverse-sqrt class-balanced BC warm-starting + calibrated dual budgets eliminated NOOP collapse cleanly (`RecurrentSafePPO`: **`+6.58`** on `tiny`, **`+8.75`** on `small_honeypot`, **`+8.82`** on `medium_multi_site`; **`0.0` damage**, **`0.017–0.10` FP**, **`CVaR-10 = +5.32` vs `+0.31`**, **`0` shield violations**). Reward deltas vs `RuleBased` remain statistically non-significant on small/medium (`adj_p = 1.0`); RL remains strictly advisory.

---

## 10. Phase 31 Full-Row `1,124,023`-Flow Revalidation Models (`is_synthetic: false`)

- **Core Matrix (`phase31_validated_statistics.json`, `100` `.npz`-backed experiments):**
  - *XeNIDS (`SCHEMA_ADAPTED_REPLICATION`):* 8 multi-source LODO contexts (`ROC = 0.068–0.590`) + 12 single-source contexts × `{RF, ET, DT, MLP}` (`ROC = 0.164–0.798`).
  - *DI-NIDS (`SCHEMA_ADAPTED_REPLICATION`, DANN → Benign-Only RBF OSVM):* `UNSW → CICIDS ROC = 0.715` (`Rec@1% = 0.182`, `FPR = 74.6%`); `CICIDS → NSL-KDD ROC = 0.667` (`ECE = 0.218`); `CICIDS → TON_IoT ROC = 0.059` (inverted).
  - *Canonical `5-UDA` (`CORAL`, `SA`, `TCA`, `JDA`, `DANN`):* `DANN` hits `ROC = 0.899`, `Rec@1% = 0.620` on `CICIDS → TON_IoT` yet collapses to `0.323` on `UNSW → CICIDS`; `0 / 36` paired session-block Holm-Bonferroni comparisons vs `HGB source-only` reach `adj_p < 0.05`.
- **Validation-Only Calibration & Dedup Ablations (`phase31_closure_extensions.json`):** Source-validation `Temperature`/`Platt` scaling fails to repair shifted-domain `ECE` (`0.318–0.796`); removing exact duplicates shifts prevalence and swings transfer (`-0.059` to `+0.188` `ROC-AUC`).
