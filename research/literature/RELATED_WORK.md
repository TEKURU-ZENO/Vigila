# VIGILIA Related Work & Cross-Dataset IDS Generalization Positioning (Phase 31 Revalidated)

> **Epistemic Tagging Discipline (Phase 31):** Every entry in [ids_generalization_matrix.csv](ids_generalization_matrix.csv) and [research/phase31/literature_registry/references.json](../phase31/literature_registry/references.json) is tagged `VERIFIED_FROM_PAPER`, `REPORTED_BY_AUTHORS`, `NOT_REPORTED`, or `EXCLUDED_UNVERIFIED_DOI`. Unresolved Crossref DOIs are explicitly excluded from computational method attribution.

---

## 1. Verified Prior-Work Baseline & Phase 31 Metadata Corrections

1. **P01 Correction — Cantone, Marrocco & Bria (2024):** Initially released as `arXiv:2402.10974` and published in *IEEE Access*, P01 evaluates cross-dataset zero-shot generalization across **four CIC/LycoS captures** (`CIC-IDS-2017`, `CSE-CIC-IDS2018`, `LycoS-IDS2017`, `LycoS-Unicas-IDS2018`) — **not** `UNSW-NB15` as v3.0.0 erroneously noted. Phase 31 corrects P01's dataset associations without automatically importing its three additional captures.
2. **P02 Exclusion (`10.52710/anuval.2952`):** Independent verification confirms `10.52710/anuval.2952` does **not** resolve in Crossref or indexed scholarly DOI registries. Per Phase 31 scientific discipline, P02 is marked `EXCLUDED_UNVERIFIED_DOI` and **no method in Phase 31 is attributed to P02**.
3. **XeNIDS — Apruzzese, Pajola & Conti (2022, IEEE TNSM, DOI `10.1109/TNSM.2022.3157344`):** Established the canonical 4-stage cross-evaluation protocol (**Standardize → Isolate → Contextualize → Cross-Evaluate**) across 6 public NetFlow/IP flow datasets. Phase 31 implements a **`SCHEMA_ADAPTED_REPLICATION`** of this 4-stage protocol across all `1,124,023` flows in VIGILIA's 4 datasets.
4. **DI-NIDS — Layeghy, Baktashmotlagh & Portmann (2023, *Knowledge-Based Systems* / `arXiv:2210.08252`):** Proposed a 2-stage unsupervised domain-invariant framework combining a **DANN (GRL) feature extractor** with a **benign-only One-Class SVM (OSVM)** evaluated on `NFv2-CIC-2018` and `NFv2-UNSW-NB15`. Phase 31 implements a **`SCHEMA_ADAPTED_REPLICATION`** of this 2-stage `DANN -> Benign-Only RBF OSVM` method over all `1,124,023` flows with zero target labels.
5. **Five Canonical UDA Baselines (`CORAL`, `SA`, `TCA`, `JDA`, `DANN`):** Evaluated in Phase 31 in two explicitly separated experiments: (a) a canonical standardized-space 5-UDA protocol (`outputs/replication/`) and (b) a controlled comparison inside VIGILIA's unified 18-comparator full-row protocol (`outputs/extension/`).

---

## 2. Scope Boundary (Phase 31 Discipline)

Phase 31 improves the underlying computational evidence rather than claiming paper-level novelty or publication readiness:
- **Zero row sampling (`1,124,023` / `1,124,023` flows used):** Every raw flow in all 6 cached files is accounted for from raw parse through feature alignment, deduplication audit, training/validation/adaptation, and full disjoint target testing (`562,013` held-out target test predictions per comparator).
- **Prediction-level statistical & operational recomputation:** Every bootstrap CI (both row-stratified and session-block for resampling sensitivity), paired Holm-Bonferroni test, standardized effect size, calibration score (`ECE`, `Brier`), `Recall@fixed-FPR`, and `Alerts / False Alerts per 1M flows` is recomputed strictly from saved `.npz` prediction artifacts.
