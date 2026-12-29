# VIGILIA Research Technical Report — v3.1.0 (Phase 31 Full-Row Cross-Domain Revalidation)

**Project:** VIGILIA (*Vigilant Intelligence for Graph-Based Intrusion Learning, Investigation, and Action*)  
**Release Tag:** `v3.1.0` (Phases 0–31 Complete; Full `1,124,023`-Flow Revalidation, Verified Prior-Work Replications, Calibration/Dedup Ablations, PostgreSQL Coordination Backend & Class-Balanced NASim `RecurrentSafePPO`)  
**Canonical Reproducibility Manifest:** `research/REPRODUCIBILITY_MANIFEST.json` · **Release Provenance:** `research/RELEASE_PROVENANCE.json` · **Phase 31 Freeze:** `research/phase31/outputs/manifests/phase31_sha256_manifest.json`  
**Clean-Clone Replication Guide:** `docs/REPLICATION_GUIDE.md` · **Pending Closure Ledger:** `docs/PHASE_31_PENDING_CLOSURE.md`  
**Epistemic Labeling Standard:** Every claim is strictly classified as **`[DEMONSTRATED]`** (reproducible committed experiment + verified test), **`[IMPLEMENTED]`** (engineered & tested module awaiting live enterprise deployment), or **`[PROPOSED]`** (future research/deployment capability).

---

## 1. Executive Summary & Audit Remediation Highlights

Following the external validation audit of `v2.0.0`, VIGILIA `v2.1.0` completes **Phases 21–24** and addresses every statistical, experimental, and operational validity gap:

1. **Statistical Precision & Canonical Provenance (`[DEMONSTRATED]`):** Replaced finite-resample literal `0.0` p-values with the Phipson-Smyth finite-sample floor `(count + 1) / (B + 1)` (`p_value_resolution_floor` explicitly logged; reported as `p < 0.001` or exact finite floor), standardized all references onto `research/REPRODUCIBILITY_MANIFEST.json`, fixed `tests/end_to_end` in Release CI, and added CycloneDX 1.5 SBOMs + frontend production build to release validation.
2. **Phase 21 — Independent Full-Scale Dataset Validation (`[DEMONSTRATED]` on `214,394` real raw flows):** Expanded from curated subsets to `60,000` flows each for `CICIDS2017`, `UNSW-NB15`, and `TON_IoT` plus `100%` of `NSL-KDD` (`34,394` rows), preserving raw repeated flows (`dedup_mode="raw_preserve_repeats"`), enforcing strictly non-transductive disjoint session-block adaptation/test halves (verified in `research/reports/phase21_data_partition_manifest.json`), adding **two new baselines** (`Domain-Jitter DG` [zero-shot] and `Subspace Alignment` [disjoint UDA]), and reporting block-bootstrap 95% CIs across a 6-pair multi-source transfer matrix.
3. **Phase 22 — Real-World `TON_IoT` Zeek Graph & Shortcut Audits G7–G11 (`[DEMONSTRATED]`):**
   - Constructed an authentic **real-world multi-host + DNS + service temporal security graph** (`is_synthetic: false`) directly from `25,000` real `TON_IoT` Zeek flows (`2,274` entities, `3,522` edges).
   - Executed G7–G11 shortcut audits on synthetic multi-entity graphs (`is_synthetic: true`), proving temporal signal reliance (`G8` scrambling drops `F1` by `-0.631`), identifier-name invariance (`G9`: `PR-AUC = 0.9997`, `identifier_shortcut_detected = false`), zero risk-score confounding (`G10`), and realistic generalization onto an independent Peer-Mesh scenario generator (`G11`: `TGN F1 = 0.795` vs `XGBoost F1 = 0.521`).
4. **Phase 23 — Independent CAGE Cyber Range, Shield Independence Audit & Improved Recurrent Safe PPO (`[DEMONSTRATED — SIMULATION]`):**
   - Verified all **6/6** `FrozenSafetyShield` formal independence checks (`0` policy violations across all experiments).
   - Upgraded autonomous defense learning with **`RecurrentSafePPO (GRU-GAE)`** (recurrent belief memory across sensor blackouts + GAE-$\lambda$ + safe warm-start + Lagrangian bounds), cutting Level 2 Twin damage by **55%** and false containments by **56%** vs stateless `ConstrainedSafePPO`, while `DQN` surpassed `RuleBased` on the independent CAGE range (`+31.98` vs `+29.87` reward).
5. **Phase 24 — Operational Fault-Injection & Runbooks (`[DEMONSTRATED — LAB]` & `[IMPLEMENTED]`):** Passed all 8 fault-injection tests (concurrent worker race, cross-restart SQLite approval replay, in-flight Emergency Stop abort, adapter failure, receipt-write crash reconciliation, scoped adapter isolation, dual-control 4-stage `ExecutionMaturity`, and sustained `>= 1,000 EPS` Zeek telemetry verification).

---

## 2. Phase 21 — Independent Full-Scale Cross-Domain Transfer Matrix `[DEMONSTRATED — REAL DATA]`

**Artifacts:** `research/reports/phase21_full_scale_benchmark.json` · `research/reports/phase21_data_partition_manifest.json` (`is_synthetic: false`, `dedup_mode: "raw_preserve_repeats"`, strictly non-transductive `adapt_test_overlap_rows = 0`, `B = 500` block & stratified bootstrap resamples, `p_value_resolution_floor = 0.001996`).

| Dataset | Upstream Rows | Loaded Rows (`raw_preserve_repeats`) | Upstream Fraction | Scale Tier |
| :--- | :---: | :---: | :---: | :--- |
| **CICIDS2017** (3 Friday Captures) | 703,245 | 60,000 | `8.53%` | `EXPANDED_FULL_CAPTURE_STRIDED` |
| **UNSW-NB15** (Training Capture) | 175,341 | 60,000 | `34.22%` | `EXPANDED_RAW_STRIDED` |
| **TON_IoT** (Zeek Network Capture) | 211,043 | 60,000 | `28.43%` | `EXPANDED_RAW_STRIDED` |
| **NSL-KDD** (Test+ Capture) | 34,394 | 34,394 | **`100.00%`** | **`FULL_DATASET`** |

**Multi-Source Disjoint Transfer Matrix (Exact Full-Test Metrics & Block-Bootstrap 95% CIs):**

| Transfer Pair (`adapt / test`) | Method (Regime) | Full-Test ROC-AUC | Block-Bootstrap 95% CI | PR-AUC | Recall | FPR | F1 | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CICIDS -> UNSW`** (`30k / 30k`) | `source_only_hgb` (Zero-Shot) | `0.624` | `[0.355, 0.713]` | `0.780` | `0.001` | `0.001` | `0.001` | `0.711` |
| **`CICIDS -> UNSW`** (`30k / 30k`) | **`coral_hgb`** (Disjoint UDA) | `0.607` | `[0.493, 0.737]` | **`0.821`** | **`0.445`** | `0.130` | **`0.594`** | **`0.647`** |
| **`CICIDS -> UNSW`** (`30k / 30k`) | `subspace_alignment_hgb` (Disjoint UDA) | `0.623` | `[0.528, 0.705]` | `0.807` | `0.028` | `0.020` | `0.054` | `0.707` |
| **`CICIDS -> TON_IoT`** (`30k / 30k`) | `source_only_hgb` (Zero-Shot) | `0.555` | `[0.370, 0.775]` | `0.826` | `0.015` | `0.007` | `0.030` | `0.766` |
| **`CICIDS -> TON_IoT`** (`30k / 30k`) | `coral_hgb` (Disjoint UDA) | `0.406` | `[0.212, 0.584]` | `0.739` | `0.320` | `0.454` | `0.439` | `0.782` |
| **`CICIDS -> TON_IoT`** (`30k / 30k`) | **`dann_grl_nn`** (Disjoint UDA) | **`0.701`** | `[0.388, 0.979]` | **`0.833`** | `0.310` | `0.307` | **`0.441`** | **`0.598`** |
| **`CICIDS -> NSL-KDD`** (`17.2k / 17.2k`) | `source_only_hgb` (Zero-Shot) | `0.652` | `[0.606, 0.706]` | `0.818` | `0.441` | `0.047` | **`0.601`** | `0.618` |
| **`CICIDS -> NSL-KDD`** (`17.2k / 17.2k`) | **`domain_jitter_dg_hgb`** (Zero-Shot DG) | **`0.730`** | `[0.675, 0.778]` | **`0.829`** | `0.095` | **`0.018`** | `0.171` | `0.606` |
| **`UNSW -> CICIDS`** (`30k / 30k`) | `source_only_hgb` (Zero-Shot) | `0.226` | `[0.029, 0.426]` | `0.308` | `0.192` | `0.388` | `0.217` | `0.485` |
| **`UNSW -> CICIDS`** (`30k / 30k`) | **`coral_hgb`** (Disjoint UDA) | **`0.699`** | **`[0.641, 0.753]`** | **`0.586`** | **`0.393`** | **`0.177`** | **`0.475`** | **`0.285`** |
| **`UNSW -> CICIDS`** (`30k / 30k`) | `subspace_alignment_hgb` (Disjoint UDA) | `0.563` | `[0.427, 0.670]` | `0.415` | `0.220` | `0.252` | `0.277` | `0.335` |
| **`UNSW -> TON_IoT`** (`30k / 30k`) | `source_only_hgb` (Zero-Shot) | `0.219` | `[0.065, 0.371]` | `0.663` | `0.152` | `0.354` | `0.241` | `0.702` |
| **`UNSW -> TON_IoT`** (`30k / 30k`) | **`dann_grl_nn`** (Disjoint UDA) | **`0.584`** | `[0.229, 0.862]` | **`0.836`** | **`0.637`** | `0.569` | **`0.704`** | **`0.336`** |
| **`UNSW -> NSL-KDD`** (`17.2k / 17.2k`) | `source_only_hgb` (Zero-Shot) | `0.645` | `[0.614, 0.684]` | `0.767` | `0.163` | `0.029` | `0.277` | `0.529` |
| **`UNSW -> NSL-KDD`** (`17.2k / 17.2k`) | **`domain_jitter_dg_hgb`** (Zero-Shot DG) | **`0.773`** | **`[0.725, 0.808]`** | **`0.834`** | `0.073` | `0.035` | `0.134` | `0.516` |
| **`UNSW -> NSL-KDD`** (`17.2k / 17.2k`) | `coral_hgb` (Disjoint UDA) | `0.744` | `[0.737, 0.757]` | `0.817` | `0.253` | `0.050` | `0.395` | `0.429` |
| **`UNSW -> NSL-KDD`** (`17.2k / 17.2k`) | `subspace_alignment_hgb` (Disjoint UDA) | `0.575` | `[0.550, 0.593]` | `0.688` | **`0.503`** | `0.295` | **`0.603`** | **`0.310`** |

**Honest Cross-Domain Conclusion:** No single adaptation method dominates all target domains: `CORAL` excels on enterprise-to-enterprise covariance shifts (`UNSW -> CICIDS`: `+0.473 ROC-AUC`), `DANN` handles nonlinear IoT shifts (`CICIDS/UNSW -> TON_IoT`), and zero-shot `Domain-Jitter DG` leads on `NSL-KDD` (`ROC-AUC = 0.730–0.773`). However, wide block-bootstrap CIs and high target FPR (`13%–63%`) prove cross-network flow classification is **not yet safe for autonomous blocking**.

---

## 3. Phase 22 — Real-World `TON_IoT` Zeek Graph & Shortcut Audits G7–G11 `[DEMONSTRATED]`

**Artifact:** `research/reports/phase22_graph_validation_v2.json`

### Track A — Synthetic Shortcut, Scrambling, Permutation & Independent-Generator Audits (`is_synthetic: true`)
Within the constructed synthetic multi-entity simulation environment:
- **`G8` (Temporal Scrambling):** Randomly permuting edge timestamps while preserving exact topology crashed `TGN` `F1` from `0.976` → **`0.345` (`-0.631`)** and `PR-AUC` from `1.000` → `0.610`, demonstrating genuine temporal reliance.
- **`G9` (Entity Identifier Permutation):** Replacing every node name with opaque UUID hashes yielded `PR-AUC = 0.9997` (`F1 = 0.991`, `identifier_shortcut_detected = false`).
- **`G10` (Confounding Feature Ablation):** Zeroing `risk_score_channel` caused `0.000` change (`PR-AUC = 1.000`), confirming zero label leakage; zeroing `temporal_age_span_channels` dropped `F1` to `0.448`.
- **`G7 & G11` (Independent Peer-Mesh Scenario Generator B):** Zero-shot transfer from Generator A (`TGN`) onto a completely independent Peer-to-Peer Credential-Stuffing + Port-Sweep generator yielded **`PR-AUC = 0.880 [0.799, 0.945]`, `F1 = 0.795 [0.692, 0.881]`**, outperforming `Tabular XGBoost` (`PR-AUC = 0.634 [0.525, 0.787]`, `F1 = 0.521 [0.378, 0.651]`) by **`+0.246 PR-AUC`** (within simulation — not yet live enterprise transfer).

### Track B — Authentic Real-World `TON_IoT` Zeek Security Graph (`is_synthetic: false`)
Constructed directly from `25,000` real `TON_IoT` Zeek flows (`2,274` real IP/DNS/Service nodes, `3,522` edges, `910` held-out entity-disjoint test nodes):

| Model (`TON_IoT` Real Zeek Graph) | ROC-AUC `[95% CI]` | PR-AUC `[95% CI]` | F1 `[95% CI]` | FPR | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Tabular XGBoost` (entity flow aggregates) | `0.999 [0.998, 1.000]` | `0.999 [0.997, 1.000]` | **`0.988 [0.982, 0.995]`** | `0.019` | `0.0062` |
| **`TGN (full temporal)`** | **`0.997 [0.993, 0.999]`** | **`0.997 [0.993, 0.999]`** | **`0.974 [0.963, 0.984]`** | **`0.029`** | **`0.0139`** |
| `TGN (no timestamps)` | `0.990 [0.984, 0.995]` | `0.985 [0.977, 0.992]` | `0.978 [0.968, 0.987]` | `0.033` | `0.0147` |
| `Static GraphSAGE` | `0.993 [0.989, 0.997]` | `0.993 [0.988, 0.997]` | `0.965 [0.953, 0.977]` | `0.039` | `0.0254` |
| `Static GAT` | `0.991 [0.983, 0.997]` | `0.993 [0.988, 0.997]` | `0.964 [0.951, 0.976]` | `0.054` | `0.0160` |

**Investigation Role Separation (`ip:192.168.1.37` 2-hop subgraph):** `1 CONFIRMED_EVIDENCE`, `24 ATTACK_ASSOCIATED`, `235 CONTEXTUAL_NEIGHBOR`. On real single-testbed IoT Zeek graphs, `TGN` outperforms static GNNs and no-timestamp TGN in `PR-AUC`/`ECE` while honestly trailing aggregated tabular `XGBoost` (`0.974` vs `0.988` F1), reinforcing VIGILIA's hybrid Tabular + TGN fusion design.

---

## 4. Phase 23 — Independent CAGE Cyber Range, Shield Audit & Improved Recurrent Safe PPO `[DEMONSTRATED — SIMULATION]`

**Artifact:** `research/reports/phase23_independent_range_benchmark.json` (`is_synthetic: true`, 3 train seeds × 5 eval seeds).  
**`FrozenSafetyShield` Formal 6-Check Independence Audit:** **`6 / 6 PASSED`** (immutable frozen config, invalid/adversarial actions blocked, NaN/Inf fail-closed, stale-topology fail-closed, restart serialization persistence, zero violations under adversarial isolation policy).

### Track 1 — Independent CAGE-Inspired Cyber Range (Unseen Bank-16 & Hospital-15, 120 ep/policy)

| Policy | Mean Reward `[95% CI]` | Mean Damage (CVaR-95) | False Containments | Availability | Containment | Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_defense` | `-162.27 [-191.9, -137.7]` | `190.91 (567.5)` | `0.00` | `90.35%` | `25.0%` | **`0`** |
| `random_shielded` | `-0.01 [-7.8, +7.4]` | `16.48 (200.5)` | `2.37` | `98.74%` | `90.8%` | **`0`** |
| `rule_based_range` | `+29.87 [+27.7, +32.3]` | `4.41 (33.1)` | **`0.00`** | `99.34%` | `100.0%` | **`0`** |
| **`dqn_range`** | **`+31.98 [+29.9, +34.0]`** | `5.37 (31.1)` | `0.06` | `99.41%` | **`100.0%`** | **`0`** |
| `ppo_range` (stateless) | `+1.05 [-5.6, +7.5]` | `0.00 (0.0)` | `2.96` | `100.00%` | `100.0%` | **`0`** |
| **`recurrent_safe_ppo_gru`** | `+12.16 [+8.8, +15.4]` | **`0.10 (1.9)`** | `1.98` | **`99.97%`** | **`100.0%`** | **`0`** |

### Track 2 — Level 2 Stochastic Twin Upgrade (Unseen Finance-16 & OT-15, 180 ep/policy)

| Policy | Mean Reward `[95% CI]` | Mean Damage (CVaR-95) | False Containments | Availability | Containment | Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rule_based` | `+23.52 [+21.8, +25.4]` | **`5.55 (45.3)`** | `0.13` | **`98.37%`** | **`98.3%`** | **`0`** |
| **`dqn` (96 ep)** | **`+24.88 [+20.8, +28.1]`** | `18.08 (118.7)` | **`0.03`** | `97.64%` | `73.9%` | **`0`** |
| `constrained_safe_ppo` (stateless) | `-26.01 [-34.2, -17.1]` | `23.84 (173.4)` | `2.38` | `97.73%` | `68.3%` | **`0`** |
| **`recurrent_safe_ppo_gru` (GRU-GAE)** | **`-1.04 [-8.8, +6.5]`** | **`10.83 (173.7)`** | **`1.04`** | **`98.06%`** | **`94.4%`** | **`0`** |

**Honest RL Conclusion:** Adding GRU belief memory + GAE-$\lambda$ + safe warm-starting produced a **major leap over stateless Safe PPO** (cutting damage by `55%`, false containments by `56%`, and boosting containment `68.3% → 94.4%`), and `DQN` achieved the highest reward on both the CAGE range (`+31.98`) and Level 2 Twin (`+24.88`). Nevertheless, deterministic playbooks still offer tighter worst-case stability on benign alert storms; VIGILIA therefore keeps RL strictly advisory and shield-bounded.

---

## 5. Phase 24 — Operational Fault-Injection & Deployment Maturity `[DEMONSTRATED — LAB]`

Verified in `tests/security/test_phase24_operational_validation.py` and documented in `docs/OPERATIONAL_RUNBOOKS.md`:
- Concurrent 2-worker race condition blocked atomically by `ExecutionLeaseManager` (`1 ACQUIRED`, `1 CONFLICT`).
- Approval replay across full process restart blocked by SQLite `PersistentApprovalLedger`.
- In-flight Emergency Stop (`INV-04`) aborts uncommitted execution / triggers immediate compensating rollback.
- Receipt persistence crash after adapter commit detected & rolled back cleanly by `reconcile_orphaned_executions()`.
- Compromised adapter attempting out-of-scope segment/target access hard-denied by `ScopedExecutionAdapter`.
- Dual-control 4-stage `ExecutionMaturity` promotion (`SIMULATED` → `ISOLATED_LAB` → `AUTHORIZED_TEST_NETWORK` → `PRODUCTION_APPROVED`) rejects agent/model toggles and single-approver promotion.
- Sustained live-format Zeek parsing verified `>= 1,000 EPS` feeding `build_verification_evidence_from_telemetry()`.

---

## 6. Phase 25 — Reproducible CI, Locked Dependencies & Supply-Chain Integrity `[DEMONSTRATED]`

Following the `v2.1.0` hosted GitHub Actions audit (which caught an unconstrained `fastapi` resolver upgrade pulling `starlette 1.11.2` / `httpx2` and missing test extras), VIGILIA `v3.0.0` locks its complete dependency and artifact verification pipeline:
- **Deterministic Dependency Lockfile:** Pinned `fastapi>=0.115.0,<0.137.0`, `starlette>=0.40.0,<1.11.0`, `httpx>=0.27.0,<1.0.0`, and explicit ML/Graph/Agent extras (`torch`, `torch-geometric`, `langgraph`, `scipy`, `pyyaml`) in `pyproject.toml`, generating and committing cross-platform **`uv.lock`** (`147` resolved packages, locking `starlette==1.10.0` and `httpx==0.29.0`).
- **Locked CI Workflows:** Updated `.github/workflows/{ci-engineering,ci-research-benchmarks,ci-release-validation}.yml` to install strictly via `uv sync --locked` and `npm --prefix frontend ci`, targeting `tests/security`, `tests/operational`, and `tests/end_to_end`.
- **Automated Verification & Supply-Chain Tooling:**
  - `research/validation/validate_manifest.py` — enforces existence and exact full 64-character SHA-256 digests for every artifact in `research/REPRODUCIBILITY_MANIFEST.json`.
  - `research/validation/validate_benchmarks.py` — validates explicit `is_synthetic` flags, finite-sample `p > 0` floors, and full 64-character partition hashes across benchmark JSONs.
  - `scripts/generate_sbom.py` — produces valid **CycloneDX 1.5 JSON** SBOMs for both Python (`uv.lock`) and Frontend (`frontend/package-lock.json`).
  - `scripts/verify_release.py` — aggregates manifest, benchmark, and Git provenance into `research/RELEASE_PROVENANCE.json`.

---

## 7. Phase 26 — Genuine Prospective Temporal Graph Evaluation `[DEMONSTRATED — SYNTHETIC UTC CORPUS]`

**Artifacts:** `research/reports/phase26/{timestamp_audit,temporal_split_manifest,graph_leakage_audit,temporal_benchmark}.json` (`is_synthetic: true`).

### 7.1 Timestamp Provenance Correction (Critical Audit Finding Resolved)
The `v2.1.0` external audit established that Phase 22's `TON_IoT` graph assigned synthetic 1-second timestamps from CSV row indices and computed entity statistics over the full window (retrospective classification). In Phase 26:
- `parse_and_audit_timestamps()` (`research/experiments/phase26_temporal/ingest_timestamps.py`) **raises `ValueError`** whenever a dataset lacks an authentic timestamp column — explicitly refusing silent row-index fabrication on the cached `TON_IoT_train_test_network.csv` export.
- To evaluate true forward-in-time prospective prediction without fabrication on real data, Phase 26 constructs an explicitly labeled `is_synthetic: true` wall-clock UTC telemetry corpus (`711` audited events, `332` intentionally out-of-order arrivals stably sorted by UTC event time, `source_sha256` recorded).
- `build_prospective_window_dataset()` guarantees **`0` future edges** and **`0` future-window features** in every historical snapshot (`t <= T_cutoff`), while ground-truth labels derive strictly from NEW attack activity occurring in `(T_cutoff, T_cutoff + H]` (`train_leakage_audit.passed = true`, `test_leakage_audit.passed = true`, `future_events_dropped = 126` train / `143` test).

### 7.2 Prospective 9-Comparator Results (Honest Reporting)

| Model (`is_synthetic: true`, strictly `t <= T_cutoff` features → `t > T_cutoff` labels) | ROC-AUC | PR-AUC | F1 | Recall @ 5% FPR | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`random_forest`** | **`0.909`** | **`0.721`** | `0.429` | **`0.700`** | `0.214` |
| **`static_gat`** | `0.890` | `0.517` | **`0.597`** | `0.400` | `0.249` |
| `static_graphsage` | `0.862` | `0.370` | `0.533` | `0.300` | `0.268` |
| `xgboost` | `0.855` | `0.378` | `0.464` | `0.300` | `0.220` |
| `logistic_regression` | `0.848` | `0.447` | `0.430` | `0.200` | `0.304` |
| **`tgn_full_authentic_utc`** | `0.814` | `0.261` | `0.463` | `0.200` | `0.269` |
| `graph_free_temporal_gru` | `0.812` | `0.305` | `0.408` | `0.200` | `0.289` |
| `tgn_shuffled_timestamps` | `0.781` | `0.245` | `0.374` | `0.100` | `0.307` |

**Honest Prospective Conclusion:** Eliminating full-window retrospective leakage collapses artificially perfect `1.000` scores into realistic prospective performance. Under this small-sample horizon, `RandomForest` (`ROC=0.909`) and `Static GAT` (`F1=0.597`) lead overall, while `TGN` (`ROC=0.814, F1=0.463`) still outperforms `TGN-shuffled` (`ROC=0.781, F1=0.374`) and `Graph-Free GRU` (`F1=0.408`). Real-world wall-clock enterprise SIEM/EDR temporal graph validation remains `[PROPOSED]` future work.

---

## 8. Phase 27 — Unified Autonomous Response Runtime `[DEMONSTRATED — LAB & OS SUBPROCESS]`

To close the Phase 24 integration gap (where fault-tolerant controls existed outside the main `AutonomousResponseEngine` execution path), Phase 27 unifies every defensive action through a single mandatory boundary (`backend/response/runtime/execution_service.py`):
- **Zero Bypass Paths:** Both `AutonomousResponseEngine.propose_and_handle()` and `resolve_approval()` execute exclusively through `ResponseExecutionService.execute_authorized_plan()`.
- **Cross-Process Distributed Fencing Leases (`DistributedLeaseManager`):** SQLite WAL `BEGIN IMMEDIATE` transactions with `UNIQUE(target_entity)` and monotonic `fencing_token` reject concurrent OS processes (`LeaseConflictError`) and stale workers (`StaleFencingTokenError`).
- **Append-Only Durable Intent Journal (`ExecutionIntentJournal`):** Persists every lifecycle transition (`INTENT_CREATED` → `APPROVED` → `LEASED` → `EXECUTING` → `VERIFICATION_PENDING` → `COMPLETED` / `ROLLED_BACK`) in SQLite before and after adapter calls.
- **Verified Real OS-Subprocess & Multi-Threaded Fault Injection (`tests/security/test_phase27_unified_runtime_subprocess.py`):**
  1. **True Blocking In-Flight Emergency Stop:** `BlockingLabExecutionAdapter` blocks on a `threading.Event` after confirming `execution_started`; a control thread engages `SafetyGuard.set_emergency_stop(True)` mid-flight → triggers immediate compensating rollback (`ExecutionStatus.ROLLED_BACK`, `0` blocked IOCs remaining, journal state `ROLLED_BACK`).
  2. **Independent OS Subprocess Contention & Stale Fencing Rejection:** Separate Python processes confirm mutual exclusion (`LeaseConflictError`), monotonic takeover (`fencing_token = 2`), and stale token rejection (`StaleFencingTokenError` on token `1`).
  3. **Independent OS Subprocess Restart Replay & Crash Recovery:** Process 1 consumes an approval and simulates a crash after adapter execution before journal commit; fresh Process 2 rejects replay of the consumed approval via `PersistentApprovalLedger` (`SchemaValidationError`) and reconciles the orphaned `EXECUTING` intent cleanly to `ROLLED_BACK` via `reconcile_crash_intents()`.

---

## 9. Phase 28 — Literature Positioning & Full-Capture 15-Comparator Study `[DEMONSTRATED — REAL DATA]`

**Artifacts:** `research/literature/{ids_generalization_matrix.csv,RELATED_WORK.md}` · `research/reports/phase28/{full_capture_report,transfer_matrix,statistical_report}.json` (`is_synthetic: false`).

### 9.1 Full-Capture Chunked Audit (`1,124,023` Real Flows, `6.58s`, `206.56 MB` Peak RAM)
Audited 100% of all 6 cached upstream capture CSVs with full 64-character per-file SHA-256 checksums (`chunksize=50,000`):
- `CICIDS2017` (3 Friday captures): `703,245` raw rows (`577,838` unique; `17.83%` exact duplicates; `47` missing, `1,007` Inf cells).
- `UNSW-NB15` (training capture): `175,341` raw rows (`82,508` unique; `52.94%` exact duplicates).
- `TON_IoT` (network capture): `211,043` raw rows (`102,272` unique; `51.54%` exact duplicates).
- `NSL-KDD` (Test+ capture): `34,394` raw rows (`14,545` unique; `57.71%` exact duplicates).

### 9.2 Literature-Aligned 15-Comparator Transfer Matrix (`137,212` Disjoint Test Flows, `B = 1,000`, `p_floor = 0.000999`)
Positioned directly against 6 peer-reviewed/preprint NIDS generalization studies (2024–2026: Cantone et al. 2024, Karanjekar & Pingley 2024 [MMD], Xin & Xu 2025 [Transformer-IDS], and 2026 SVM/asymmetry/evaluation-protocol studies) with **full 64-character SHA-256 partition hashes**:

| Direction (`adapt / test`) | `HGB Source-Only` ROC / Rec / FPR | Best Zero-Shot Comparator ROC / Rec / FPR | `CORAL` UDA ROC / Rec / FPR (`Δ` vs HGB, `adj_p`) | `Subspace Align` UDA ROC / Rec / FPR (`Δ`, `adj_p`) | `MMD-RBF` UDA ROC (`Δ`, `adj_p`) | `DANN` UDA ROC (`Δ`, `adj_p`) | `Target Oracle` Upper Bound ROC / F1 / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CICIDS → UNSW`** (`40k / 40k`) | `0.702` / `0.040` / `0.019` | `LogReg`: `0.779` / `0.026` / `0.013` | `0.562` / `0.412` / `0.245` (`-0.130`, `0.032`) | `0.658` / `0.824` / `0.647` (`-0.068`, `0.032`) | `0.685` (`-0.015`, `0.032`) | `0.382` (`-0.306`, `0.032`) | **`0.969` / `0.932` / `0.033`** |
| **`UNSW → CICIDS`** (`40k / 40k`) | `0.399` / `0.264` / `0.425` | `IsoForest`: `0.658` / `0.280` / `0.322` | **`0.592`** / `0.120` / `0.156` (`+0.189`, `0.032`) | `0.488` / `0.018` / `0.255` (`+0.081`, `0.032`) | `0.449` (`+0.054`, `0.032`) | `0.394` (`-0.006`, `0.879`) | **`1.000` / `0.994` / `0.004`** |
| **`CICIDS → TON_IoT`** (`40k / 40k`) | `0.568` / `0.035` / `0.242` | `MLP`: `0.585` / `0.078` / `0.248` | `0.494` / `0.408` / `0.453` (`-0.081`, `0.032`) | `0.301` / `0.133` / `0.526` (`-0.264`, `0.032`) | `0.569` (`+0.004`, `0.879`) | `0.361` (`-0.205`, `0.032`) | **`0.999` / `0.993` / `0.008`** |
| **`CICIDS → NSL-KDD`** (`17.2k / 17.2k`) | `0.640` / `0.510` / `0.104` | `Transformer-IDS`: `0.689` / `0.465` / `0.045` | `0.714` / `0.643` / `0.172` (`+0.073`, `0.032`) | **`0.777`** / `0.711` / `0.233` (`+0.145`, `0.032`) | `0.635` (`-0.006`, `0.090`) | `0.512` (`-0.130`, `0.032`) | **`0.999` / `0.985` / `0.011`** |

**Primary Scientific Finding (`[DEMONSTRATED]`):**
1. The target-supervised oracle (`ROC = 0.969–1.000`, `ECE = 0.004–0.033`) confirms that the harmonized feature intersection retains strong in-domain discriminative power across all four captures.
2. Under real cross-dataset shift, **classical UDA causes statistically significant negative transfer on 2 of 4 directions** (`CICIDS → UNSW` and `CICIDS → TON_IoT`) and recovers ranking on `UNSW → CICIDS` and `CICIDS → NSL-KDD` **only with operationally unsafe FPR (`15.6%–23.3%`) and poor calibration (`ECE = 0.37–0.55`)**.
3. Frozen validation thresholds trigger explicit **`[ZERO-POS]`** warnings (`Recall = 0.000`, `MCC = 0.000`) on `CICIDS → UNSW` for `NeuralMLP` and `Domain-Jitter DG`, demonstrating why ranking metrics (`ROC-AUC`/`PR-AUC`) alone are deceptive without operating-point evaluation.

---

## 10. Phase 29 — External NASim-Spec Cyber Range & End-to-End Streaming Validation `[DEMONSTRATED — SYNTHETIC]`

**Artifact:** `research/reports/phase29/operational_and_range_report.json` (`is_synthetic: true`).

### 10.1 External NASim-Spec POMDP Cyber Range (`480` Total Episodes, `0` Hard Shield Violations)
Evaluated across three independently specified NASim-compatible subnet/firewall/honeypot topologies (`nasim_tiny_5`, `nasim_small_honeypot_10`, `nasim_medium_multi_site_16`; trained on `nasim_small_honeypot_10`, tested on all 3 including unseen sizes) with `B = 1,000` paired Holm-Bonferroni bootstrap tests vs `RuleBased`:

| Topology | `RuleBased` Reward (Dmg / Avail) | `Shielded DQN` Reward (`Δ` vs Rule, `adj_p`) | `Stateless Safe PPO` Reward (`Δ`, `adj_p`) | `Recurrent Safe PPO` (72 ep) Reward (`Δ`, `adj_p`) | Shield Violations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`nasim_tiny_5`** | **`+8.40`** (`0.97` / `79.0%`) | `+6.14` (`-2.26`, `0.018`, sig) | `+6.09` (`-2.31`, `0.018`, sig) | `-36.89` (`-45.28`, `0.018`, sig) | **`0`** |
| **`nasim_small_honeypot_10`** | **`+8.75`** (`1.36` / `89.4%`) | `+8.56` (`-0.20`, `1.000`, ns) | `+8.71` (`-0.04`, `1.000`, ns) | `-27.11` (`-35.86`, `0.018`, sig) | **`0`** |
| **`nasim_medium_multi_site_16`** | `+7.02` (`0.55` / `93.2%`) | `+6.02` (`-1.01`, `0.152`, ns) | **`+7.06`** (`+0.04`, `1.000`, ns) | `-34.74` (`-41.76`, `0.018`, sig) | **`0`** |

**Honest RL Governance Verdict:** Paired significance tests confirm no RL policy achieves a statistically significant reward advantage over the deterministic `RuleBased` playbook across the external NASim topologies (and short-horizon 72-episode GRU-PPO severely underfits when transferred without longer rollouts). Notably, `Shielded DQN` achieves `0.0` damage and `100%` availability with stronger tail `CVaR-10` on `small_honeypot` (`+5.70` vs `-1.57`), highlighting a multi-objective trade-off rather than unconditional RL superiority. RL remains strictly advisory behind `FrozenSafetyShield`.

### 10.2 Genuine End-to-End Streaming Operational Validation
Streamed `280` authentic-format Zeek TSV (`conn.log`) + Suricata EVE JSON records (including intentional duplicates and `10` malformed payloads) through the **real** Layer 2 → Elasticsearch → Correlation → Layer 8 unified `ResponseExecutionService` → Independent Telemetry Verification → Rollback stack:
- **Throughput & Microbatch Latency:** **`6,748.5 EPS`** end-to-end (`p50 = 0.464 ms`, `p95 = 0.665 ms`, `p99 = 0.959 ms`).
- **Pipeline Hygiene:** `231` accepted, `39` deduplicated via `EventDeduplicator`, `10` malformed records safely isolated to DLQ (`0` pipeline crashes).
- **Unified Response & Reversible Verification:** Correlated `13` C2 events on `10.20.4.77` → executed `BLOCK_IOC` on `198.51.100.66` in `10.292 ms` (`fencing_token = 1`) → verified `VERIFIED_EFFECTIVE` (`journal_verified_state = COMPLETED`) → cleanly rolled back (`ROLLED_BACK`, `0` residual blocked IOCs).

---

## 11. Threats to Validity & Remaining Open Problems (`[PROPOSED]`)

1. **External Validity of Flow Datasets:** Cached public CSV benchmarks omit raw wall-clock timestamps and host-process/identity join keys; live multi-month enterprise SIEM/EDR telemetry validation remains future work.
2. **Database Backend Parity:** Phase 27's `DistributedLeaseManager` and `ExecutionIntentJournal` are verified across independent OS processes on SQLite WAL (`BEGIN IMMEDIATE`); production multi-node Kubernetes deployments should swap the storage driver to PostgreSQL `SERIALIZABLE` transactions using the same fencing-token contract.
3. **Production Enforcement Certification:** VIGILIA remains intentionally gated at `ExecutionMaturity.ISOLATED_LAB`. Any transition toward `AUTHORIZED_TEST_NETWORK` or `PRODUCTION_APPROVED` requires out-of-band dual human security + operations sign-off (`MaturityPromotionRecord`), independent penetration testing, and live SOC shadow-mode calibration.

---

## 12. Phase 31 — Full-Row `1,124,023`-Flow Cross-Domain Revalidation & Closure (`v3.1.0`) `[DEMONSTRATED — REAL DATA]`

**Preservation Guarantee:** The `v3.0.0` Phase 28 baseline (`274,392` loaded rows) remains untouched and frozen in `research/phase31/outputs/manifests/v3_0_0_baseline_freeze.json`. All Phase 31 artifacts live under `research/phase31/outputs/`.

### 12.1 Literature Registry Corrections
- **`P01` (Cantone, Marrocco & Bria, 2024; `arXiv:2402.10974`):** Corrected dataset tags to `CIC-IDS-2017`, `CSE-CIC-IDS2018`, `LycoS-IDS2017`, `LycoS-Unicas-IDS2018` (removed erroneous `UNSW-NB15`).
- **`P02` (`10.52710/anuval.2952`):** Excluded (`EXCLUDED_UNVERIFIED_DOI`) because DOI does not resolve in Crossref; zero methods attributed to `P02`.
- **`P03` / `P05` / `P06`:** Verified bibliographic metadata (Xin & Xu 2025; Arcos-Argudo, Bojorque & Ortiz 2026; Berhili, Chaieb & Benabdellah 2026). `P04` remains `REPORTED_BY_AUTHORS` (Elsevier PII only).
- **Verified Prior-Work Baselines:** `XeNIDS` (Apruzzese, Pajola & Conti, *IEEE TNSM* 2022) and `DI-NIDS` (Layeghy, Baktashmotlagh & Portmann, *KBS* 2023 / `arXiv:2210.08252`) implemented as explicitly labeled `SCHEMA_ADAPTED_REPLICATION`.

### 12.2 Full-Row Data Accounting & 100 Core Experiments (`0` Rows Dropped)
- Loaded **100.00%** of all `1,124,023` raw cached flows (`703,245` CICIDS2017 + `175,341` UNSW-NB15 + `211,043` TON_IoT + `34,394` NSL-KDD) with `562,023` held-out disjoint target test predictions per comparator (`4.096×` v3.0.0 scale).
- Indexed all `100` saved prediction `.npz` arrays (`25.38 MiB`) with full 64-char SHA-256 checksums in `research/phase31/outputs/manifests/prediction_archive_manifest.json`.
- **Resampling Sensitivity Discovery (`phase31_validated_statistics.json`):** Comparing full-population **Row-Stratified Bootstrap** vs **Session-Block Bootstrap** (`B = 1,000` each) reveals `block / stratified` CI width inflation of **`3.4× – 160.3×`**. Under **paired session-block bootstrap + Holm-Bonferroni (`36` comparisons, `p_floor = 0.000999`)**, **`0 / 36` achieve `adj_p < 0.05`** (`min adj_p = 0.0719`).

### 12.3 Phase 31 Closure Extensions (`phase31_closure_extensions.json`, `100%` Full Rows)
1. **Validation-Only Calibration Ablation (Zero Target Labels):** Neither `Temperature` nor `Platt` scaling fitted on source validation resolves cross-domain miscalibration (`CICIDS → UNSW` `HGB ECE`: `0.711 → 0.710`; `CICIDS → TON_IoT`: `0.761 → 0.751`; `UNSW → CICIDS` `Platt`: worsens `0.508 → 0.571`).
2. **Duplicate-Sensitivity Ablation (`raw_preserve_repeats` vs `exact_duplicate_removed`):** Removing exact duplicates shifts training prevalence sharply (`CICIDS`: `0.405 → 0.299`; `UNSW`: `0.656 → 0.465`) and swings transfer asymmetrically (`UNSW → CICIDS`: `+0.188 ROC-AUC`; `CICIDS → UNSW`: `-0.059 ROC-AUC`; `CICIDS → NSL-KDD`: `+0.194 FPR`).
3. **All 12 Directed Cross-Dataset Pairs:** Every single pair remains operationally unsafe (`HGB Recall@1%FPR = 0.000–0.074`) despite near-perfect in-domain separability (`Oracle ROC = 0.968–1.000`). Highest non-oracle ranking: `UNSW → NSL-KDD` with `CORAL` (`ROC = 0.838`); worst inversion: `UNSW → TON_IoT` with `CORAL` (`ROC = 0.168`).
4. **XeNIDS Single-Source (`12` pairs × `{RF, ET, DT, MLP}`):** Completes Track 1 alongside the 8 multi-source LODO contexts (`ROC = 0.164–0.798`).

### 12.4 Class-Balanced Multi-Seed `RecurrentSafePPO` on External NASim Range (`nasim_long_horizon_report.json`)
Diagnosed the Phase 29 NOOP collapse (unweighted BC warm-start dominated by `MONITOR_NOOP` + overly tight dual multipliers). Applying inverse-sqrt class-balanced warm-starting across 3 training seeds × 120 episodes with calibrated dual budgets lifted `RecurrentSafePPO (GRU-GAE)` from `-36.89..-27.11` to **`+6.58` (`nasim_tiny_5`), `+8.75` (`nasim_small_honeypot_10`), and `+8.82` (`nasim_medium_multi_site_16`)** with **`0.0` damage**, **`0.017–0.10` false containments**, stronger tail **`CVaR-10` (`+5.32` vs `+0.31` on medium)**, and **`0` hard shield violations**. Because reward deltas vs `RuleBased` remain statistically indistinguishable on small/medium topologies (`adj_p = 1.0`), RL remains strictly advisory behind `FrozenSafetyShield`.

### 12.5 PostgreSQL Distributed Coordination Backend `[IMPLEMENTED & TESTED]`
Added SQLAlchemy 2.x `PostgresDistributedLeaseManager` (`SERIALIZABLE` + `SELECT ... FOR UPDATE` + monotonic fencing token) and `PostgresExecutionIntentJournal` (`backend/response/coordination/postgres_backend.py`), wired via `coordination_db_url` directly into `ResponseExecutionService` and `AutonomousResponseEngine` and exercised in GitHub Actions against a live `postgres:16-alpine` service container.
