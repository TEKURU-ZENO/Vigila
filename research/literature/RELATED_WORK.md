# VIGILIA Related Work & Cross-Dataset IDS Generalization Positioning

> **Epistemic Tagging Discipline (Audit Phase 28):** Every detail in [ids_generalization_matrix.csv](ids_generalization_matrix.csv) is tagged `VERIFIED_FROM_PAPER`, `REPORTED_BY_AUTHORS`, or `NOT_REPORTED`. Unreported protocol fields are never filled by inference.

---

## 1. Position Within Existing Literature

Cross-dataset performance collapse in Network Intrusion Detection Systems (NIDS) is **not** a new phenomenon claimed solely by VIGILIA:

1. **Zero-Shot Transfer Collapse:** Cantone, Marrocco & Bria (2024) demonstrated across four classifiers and four IDS datasets that cross-dataset transfer frequently degrades toward chance despite near-perfect in-domain performance. Subsequent 2026 studies further confirmed severe directional asymmetry—such as near-zero `CICIDS2017 -> target` transfer under regularized learners (MDPI Mathematics, 2026) and divergent behavior between tree ensembles (`RF`/`DT`) and margin-based `SVM` classifiers across `CICIDS2017 <-> UNSW-NB15` (ScienceDirect, 2026).
2. **Domain Adaptation & Transformer Comparators:** Karanjekar & Pingley (2024) explored harmonized feature spaces with DNNs, Maximum Mean Discrepancy (MMD) alignment, and SHAP across `NSL-KDD`, `UNSW-NB15`, and `CICIDS2017`; Xin & Xu (2025) introduced calibrated, AUC-optimized `Transformer-IDS` architectures for cross-dataset generalization.
3. **Evaluation Protocol Inflation:** Recent meta-methodology work (*Computers & Security*, 2026) demonstrated that random flow splits, cross-split duplicates, full-dataset preprocessing, and test-tuned thresholds routinely inflate reported NIDS accuracy.

---

## 2. VIGILIA's Scoped Research Contribution

Rather than claiming to have "discovered" cross-dataset collapse or "solved" cross-network IDS, VIGILIA contributes a **reproducible, operationally grounded, direction-sensitive empirical study and governed defense architecture** distinguished by five concrete controls:

1. **Strict Non-Transductive Disjoint Partitions:** Target adaptation features are strictly disjoint from target test blocks (`adapt_test_overlap_rows = 0`), with full 64-character SHA-256 hashes of every capture file and split index.
2. **Full-Capture vs Subset Comparison:** Evaluates all `1,124,023` raw flows across cached upstream captures (`703,245` CICIDS2017 Friday + `175,341` UNSW-NB15 + `211,043` TON_IoT + `34,394` NSL-KDD) under explicitly declared `raw_preserve_repeats` vs `exact_duplicate_removed` policies.
3. **Comprehensive Literature-Aligned Comparator Matrix (Phase 28):** Compares `LogisticRegression`, `DecisionTree`, `RandomForest`, `LinearSVM`, `HistGradientBoosting`, `XGBoost`, `MLP`, `TabularTransformerIDS`, `IsolationForest`, `CORAL`, `SubspaceAlignment`, `MMD`, `DANN`, `Domain-Jitter DG`, `Multi-Source LODO`, and a clearly marked `TARGET_SUPERVISED_UPPER_BOUND` oracle under identical splits.
4. **Operational & Statistical Discipline:** Reports paired 1,000-resample stratified & block-bootstrap 95% CIs, finite-sample Phipson-Smyth p-values (`p > 0`), Holm-Bonferroni correction, `Balanced Accuracy`, `MCC`, `ECE`, `Brier`, **zero-positive-prediction flags**, **score-orientation diagnostics**, and **operational alerts per million flows**.
5. **Architectural Consequence:** Connects empirical cross-domain fragility directly to VIGILIA's **Unified Governed Response Control Plane (Phase 27)**—proving why single-model IDS scores must never bypass multi-signal corroboration, human approval, distributed fencing leases, and independent post-action telemetry verification.
