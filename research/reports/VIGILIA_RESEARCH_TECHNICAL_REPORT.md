# VIGILIA Research Technical Report — v2.1.0 (External Validation & Adaptive Defense Release)

**Project:** VIGILIA (*Vigilant Intelligence for Graph-Based Intrusion Learning, Investigation, and Action*)  
**Release Tag:** `v2.1.0` (Phases 0–24 Complete; External Validation Audit Remediated)  
**Canonical Reproducibility Manifest:** `research/REPRODUCIBILITY_MANIFEST.json`  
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
