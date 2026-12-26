# VIGILIA Research Technical Report — v2.0.0 (Research & Production Maturation Release)

**Project:** VIGILIA (*Vigilant Intelligence for Graph-Based Intrusion Learning, Investigation, and Action*)  
**Release Tag:** `v2.0.0` (Phases 0–20 Complete; Audit Remediation Verified)  
**Epistemic Labeling Standard (Audit Phase 20):** Every claim in this report is explicitly classified as:
- **`[DEMONSTRATED]`** — Empirically measured by a committed, reproducible experiment with SHA-256 provenance, uncertainty intervals, and passing tests.
- **`[IMPLEMENTED]`** — Engineered, unit/integration-tested software module whose live enterprise-scale validation remains outside lab scope.
- **`[PROPOSED]`** — Research direction or production deployment capability not yet empirically demonstrated.

---

## 1. Executive Summary & Scientific Posture

VIGILIA v2.0 completes the eight-phase maturation program (**Phases 13–20**) triggered by the Senior Engineering & Cybersecurity Audit of v1.0. Rather than hiding negative results or inflating synthetic metrics, VIGILIA v2.0 establishes a transparent, statistically defensible evidence base across five research questions (**R1–R5**):

1. **R1 — Cross-Network Generalization (`[DEMONSTRATED]` with critical limitations):** Real-world cross-dataset transfer (`CICIDS2017 -> UNSW-NB15 / TON_IoT / NSL-KDD`) suffers severe zero-shot degradation and below-chance covariate inversion on `TON_IoT` (`ROC-AUC = 0.299`, 95% CI `[0.244, 0.352]`). Unsupervised Domain Adaptation (`CORAL` and PyTorch `DANN`, strictly zero target labels) produces statistically significant `PR-AUC` gains on `UNSW-NB15` (`+0.0259`, Holm-Bonferroni `adj_p = 0.000`) and `TON_IoT` (`+0.0853`, `adj_p = 0.000`) and recovers positive ranking orientation (`ROC-AUC = 0.551–0.655`), yet operational `FPR` (`0.25–0.51`) remains too high for unmonitored blocking.
2. **R2 — Temporal Graph Intelligence (`[DEMONSTRATED]` on controlled multi-entity synthetic graphs; `[PROPOSED]` on live enterprise SIEM/EDR):** Under leakage-proof `GraphSnapshot` evaluation (zero future edges, deterministic order invariance, zero label attributes, entity-disjoint splits), `TemporalGraphNetwork (TGN)` significantly outperforms `Tabular XGBoost` on identical held-out entities (`+0.1404 PR-AUC`, 95% CI `[+0.044, +0.253]`, Holm-Bonferroni `adj_p = 0.008`) and transfers zero-shot to a completely disjoint enterprise network (`F1 = 1.000` vs `XGBoost F1 = 0.650 [0.532, 0.771]`).
3. **R3 — Safe Autonomous Defense (`[DEMONSTRATED]` in Level 2 Stochastic Digital Twin `is_synthetic: true`; `[PROPOSED]` for production):** Across 1,260 unseen stochastic episodes with sensor dropouts, delayed detection, and benign bursts, `IndependentSafetyShield` enforces **`0` policy violations** across all 7 policies. Crucially, the deterministic **`RuleBased` baseline (`mean_reward = +23.52`, `availability = 98.37%`) outperforms short-horizon RL agents (`DQN: +17.00`, `ConstrainedSafePPO: -24.21`)**, demonstrating empirically why RL must remain advisory in simulation rather than directly actuating production infrastructure.
4. **R4 — Explainable & Evidence-Bound Cyber Intelligence (`[IMPLEMENTED]` & `[DEMONSTRATED]`):** Local XAI faithfulness checks, counterevidence-aware hypotheses, `VERIFICATION_INCONCLUSIVE` semantics when sensor coverage drops below `50%`, and `0.0%` unsupported-edge rate in attack subgraph reconstruction.
5. **R5 — Continual Adaptation & Response Hardening (`[IMPLEMENTED]` & `[DEMONSTRATED]`):** Burst-poisoning baseline freeze, PSI/KS drift monitoring, verification-gated procedural memory (`MNEMOS`), cryptographically digest-bound single-use expiring approval tickets, policy-version drift rejection, manual/segment quotas, and atomic per-target execution leases.

---

## 2. Phase 13 — Real-World Dataset Provenance & Deduplication Audit `[DEMONSTRATED]`

All curated real-world benchmark slices in `research/datasets/real/` carry SHA-256 checksums, upstream landing URLs, licenses, honest row-based scale tiers (`MEDIUM_SUBSET` / `SMALL_SUBSET`), exact fraction of upstream source, and before/after deduplication class distributions (`docs/DATA_CARDS.md`).

| Dataset | Scale Tier | Raw Curated Rows | Fraction of Source | Cleaned Rows (`exact_feature_dedup`) | Duplicates Removed | Label Shift Flag |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CICIDS2017** | `MEDIUM_SUBSET` | 11,997 | `1.71%` (of 703,245) | 9,487 | 2,510 | No |
| **UNSW-NB15** | `MEDIUM_SUBSET` | 11,995 | `6.84%` (of 175,341) | 6,371 | 5,624 | **Yes** (documented) |
| **TON_IoT** | `SMALL_SUBSET` | 1,595 | `0.76%` (of 211,043) | 1,077 | 518 | Documented |
| **NSL-KDD** | `SMALL_SUBSET` | 1,599 | `4.65%` (of 34,394) | 1,300 | 299 | No |

---

## 3. Phase 14 — Cross-Network Generalization: Zero-Shot vs Unsupervised Domain Adaptation `[DEMONSTRATED]`

**Artifact:** `research/reports/phase14_cross_domain_benchmark.json` (`is_synthetic: false`, `2,000` stratified bootstrap resamples, validation-only frozen operating thresholds targeting `FPR <= 0.05` on source validation split, zero target labels used in UDA).

| Transfer (`CICIDS2017 -> Target`) | Regime & Method | ROC-AUC `[95% CI]` | PR-AUC `[95% CI]` | Recall | F1 | FPR | ECE | Score Orientation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **-> UNSW-NB15** (`n=3,186`) | Zero-Shot `source_only_hgb` | `0.422 [0.386, 0.457]` | `0.926 [0.918, 0.934]` | `0.424` | `0.579` | `0.562` | `0.909` | Below-chance (`<0.5`) |
| **-> UNSW-NB15** (`n=3,186`) | UDA `coral_hgb` (0 target labels) | **`0.564 [0.527, 0.603]`** | **`0.952 [0.946, 0.958]`** | **`0.461`** | **`0.619`** | `0.395` | `0.862` | Consistent (`>=0.5`) |
| **-> UNSW-NB15** (`n=3,186`) | UDA `dann_grl_nn` (0 target labels) | `0.500 [0.461, 0.537]` | `0.941 [0.934, 0.947]` | `0.270` | `0.420` | **`0.248`** | **`0.673`** | Marginal (`0.500`) |
| **-> TON_IoT** (`n=539`) | Zero-Shot `source_only_hgb` | `0.299 [0.244, 0.352]` | `0.644 [0.619, 0.672]` | `0.067` | `0.111` | `0.404` | `0.730` | **Covariate inversion** |
| **-> TON_IoT** (`n=539`) | UDA `coral_hgb` (0 target labels) | **`0.551 [0.478, 0.619]`** | **`0.729 [0.697, 0.765]`** | **`0.392`** | **`0.514`** | `0.397` | `0.763` | Recovered (`>=0.5`) |
| **-> TON_IoT** (`n=539`) | UDA `dann_grl_nn` (0 target labels) | `0.495 [0.424, 0.565]` | `0.704 [0.673, 0.738]` | `0.159` | `0.248` | **`0.368`** | **`0.572`** | Marginal (`0.495`) |
| **-> NSL-KDD** (`n=650`) | Zero-Shot `source_only_hgb` | `0.558 [0.513, 0.606]` | `0.449 [0.424, 0.483]` | `0.202` | `0.237` | `0.340` | `0.397` | Consistent (`>=0.5`) |
| **-> NSL-KDD** (`n=650`) | UDA `coral_hgb` (0 target labels) | **`0.655 [0.612, 0.698]`** | `0.484 [0.452, 0.523]` | `0.546` | `0.571` | **`0.247`** | `0.419` | Consistent (`>=0.5`) |
| **-> NSL-KDD** (`n=650`) | UDA `dann_grl_nn` (0 target labels) | `0.641 [0.595, 0.688]` | **`0.484 [0.450, 0.529]`** | **`0.737`** | **`0.590`** | `0.513` | **`0.277`** | Consistent (`>=0.5`) |

**Holm-Bonferroni Paired Bootstrap Significance Tests (`PR-AUC`, `alpha = 0.05`, `2,000` resamples):**
- `CORAL -> UNSW-NB15` vs `Source-Only`: `diff = +0.0259 [+0.0164, +0.0351]`, **`adj_p = 0.000` (Significant)**
- `DANN -> UNSW-NB15` vs `Source-Only`: `diff = +0.0150 [+0.0071, +0.0232]`, **`adj_p = 0.000` (Significant)**
- `CORAL -> TON_IoT` vs `Source-Only`: `diff = +0.0853 [+0.0584, +0.1132]`, **`adj_p = 0.000` (Significant)**
- `DANN -> TON_IoT` vs `Source-Only`: `diff = +0.0600 [+0.0359, +0.0836]`, **`adj_p = 0.000` (Significant)**
- `CORAL -> NSL-KDD` vs `Source-Only`: `diff = +0.0345 [-0.0078, +0.0756]`, `adj_p = 0.100` (Not significant)
- `DANN -> NSL-KDD` vs `Source-Only`: `diff = +0.0351 [+0.0050, +0.0699]`, `adj_p = 0.056` (Not significant after correction)

**Key Scientific Finding:** Unsupervised feature alignment (`CORAL`) reliably mitigates covariate-shift inversion without target labels, but high operational FPR (`25–51%`) and poor probability calibration (`ECE = 0.28–0.86`) prove that cross-network tabular transfer **cannot** safely drive automated blocking without target-domain calibration and multi-signal graph corroboration.

---

## 4. Phase 15 — Leakage-Proof Temporal Graph Experiments G1–G6 `[DEMONSTRATED — SYNTHETIC MULTI-ENTITY]`

**Artifact:** `research/reports/phase15_graph_benchmark.json` (`is_synthetic: true`, `1,000` bootstrap resamples).  
**Leakage Audit:** `passed = true` (`3` future post-cutoff events dropped, `0` future edges, `0` train/test entity overlap, `0` forbidden label attributes, `deterministic_shuffled_replay_verified = true`).

| Experiment & Model | ROC-AUC | PR-AUC | F1 | ECE | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **G1** `Tabular XGBoost` (identical entities) | `0.875` | `0.860` | `0.811` | `0.0656` | Struggles when benign/attack timestamps overlap |
| **G1** `Tabular MLP` (identical entities) | `0.841` | `0.820` | `0.667` | `0.0753` | Weaker recall without multi-hop neighborhood context |
| **G1–G3** `Static GraphSAGE` | `1.000` | `1.000` | `1.000` | `0.0125` | Captures relational C2/lateral structure |
| **G2–G3** `Static GAT` | `1.000` | `1.000` | `1.000` | `0.0009` | Strong attention separation |
| **G3–G5** `TGN (full temporal)` | **`1.000`** | **`1.000`** | **`1.000`** | **`0.00013`** | **Best calibration; `+0.1404 PR-AUC` vs XGBoost (`adj_p = 0.008`)** |
| **G4** `TGN (no timestamps)` | `1.000` | `1.000` | `1.000` | `0.0033` | Higher calibration error (`25×` worse ECE than full TGN) |
| **G5** `TGN (no DNS edges)` | `1.000` | `1.000` | `0.947` | `0.0259` | DNS C2 edges improve precision & calibration |
| **G5** `TGN (no Auth edges)` | `0.944` | `0.925` | `0.821` | `0.0811` | **Removing identity edges degrades F1 by `-0.179`** |
| **G6 Cross-Network** `TGN (netA -> netB)` | **`1.000`** | **`1.000`** | **`1.000`** | **`0.00028`** | Relational motifs transfer zero-shot across disjoint networks |
| **G6 Cross-Network** `XGBoost (netA -> netB)` | `0.796` | `0.732` | `0.650` | `0.0923` | Tabular baseline degrades sharply (`-0.268 PR-AUC` vs TGN) |

**Attack Reconstruction Evaluation (Campaign 0):** `entity_recall = 1.0`, `edge_recall = 1.0`, `temporal_ordering_accuracy = 1.0`, `evidence_coverage_ratio = 1.0`, `unsupported_edge_rate = 0.0`, `entity_precision = 0.147` (2-hop expansion legitimately surfaces neighboring benign servers, highlighting the need for learned edge-pruning in future work).

---

## 5. Phases 16–17 — Level 2 Stochastic Digital Twin & Safe RL 2.0 `[DEMONSTRATED — SYNTHETIC]`

**Artifact:** `research/reports/phase17_safe_rl_v2_benchmark.json` (`is_synthetic: true`, `180` episodes/policy/group across 3 training seeds `[11, 29, 47]`, 5 held-out evaluation seeds `[101..505]`, 4 enterprise topologies 12–16 assets, 6 stochastic scenarios including sensor outages & slow stealth).

**Unseen Topologies (`unseen_finance_16`, `unseen_ot_campus_15`, 180 episodes per policy):**

| Policy | Mean Reward `[95% CI]` | Mean Damage (CVaR-95) | Mean Disruption | False Containments | Service Availability | Containment Rate | Policy Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_defense` | `-97.05 [-111.9, -85.1]` | `114.17 (375.3)` | `0.00` | `0.00` | `93.88%` | `16.7%` | **`0`** |
| `random_shielded` | `-22.87 [-30.5, -16.9]` | `47.27 (217.9)` | `2.40` | `0.99` | `96.82%` | `44.4%` | **`0`** |
| **`rule_based`** *(Pareto)* | **`+23.52 [+21.8, +25.4]`** | **`5.55 (45.3)`** | **`1.52`** | **`0.13`** | **`98.37%`** | **`98.3%`** | **`0`** |
| `contextual_bandit_linucb` | `+0.17 [-4.4, +4.7]` | `19.11 (146.1)` | `1.85` | `0.56` | `98.29%` | `68.9%` | **`0`** |
| `dqn` | `+17.00 [+13.6, +20.2]` | `20.89 (128.5)` | `1.87` | `0.24` | `97.82%` | `68.3%` | **`0`** |
| `ppo` | `-58.51 [-66.7, -50.9]` | `67.55 (247.0)` | `3.72` | `2.09` | `96.07%` | `27.2%` | **`0`** |
| `constrained_safe_ppo` | `-24.21 [-35.5, -12.6]` | `35.77 (287.1)` | `2.68` | `1.59` | `97.01%` | `77.8%` | **`0`** |

**Honest Scientific Conclusion:** While `IndependentSafetyShield` guarantees **zero hard-constraint violations** (`0 / 1,260`) and `ConstrainedSafePPO` substantially outperforms unconstrained `PPO` (`containment: 77.8% vs 27.2%`, `damage: 35.8 vs 67.6`), **none of the short-horizon learned RL agents beat the well-engineered `RuleBased` baseline under partial observability and sensor dropouts**. Future PhD work (`[PROPOSED]`) should scale training horizons, integrate recurrent POMDP policies (`R-PPO`), and benchmark on external cyber ranges (`CybORG` / `CyberBattleSim`).

---

## 6. Phases 18–19 — Autonomous Response Hardening & Release Engineering `[IMPLEMENTED]` & `[DEMONSTRATED]`

- **Response Hardening (`tests/security/test_phase18_response_hardening.py` — `[DEMONSTRATED]`):**
  - Immutable `PolicySnapshot` with `policy_version` drift rejection (`POLICY-VERSION-MISMATCH`).
  - SHA-256 `plan_digest` binding, ticket expiry (`ApprovalStatus.EXPIRED`), and single-use replay rejection (`ApprovalStatus.CONSUMED`).
  - Dedicated `max_manual_actions_per_hour` and `max_segment_actions_per_hour` quotas.
  - Thread-safe atomic `ExecutionLeaseManager` preventing concurrent overlapping containments on the same asset.
  - Explicit `ExecutionMaturity.ISOLATED_LAB` tagging on every receipt.
  - `IndependentVerificationEvidence` returning `VerificationStatus.VERIFICATION_INCONCLUSIVE` whenever `telemetry_coverage_ratio < 0.50` or sensor sources are empty, and triggering rollback on collateral service disruption.
- **Frontend & 3-Pipeline CI/CD (`[DEMONSTRATED]`):**
  - Next.js 15 / React 19 Command Center v2.0 with unmistakable `DEMO MODE` vs `LIVE API` badge, epistemic uncertainty banner, `ISOLATED_LAB` maturity label, committed `frontend/package-lock.json`, and verified production build (`npm run typecheck && npm run build`).
  - Three separated GitHub Actions pipelines: `ci-engineering.yml` (PR gate), `ci-research-benchmarks.yml` (scheduled/manual provenance & safety checks), and `ci-release-validation.yml` (tag release security tests, SHA-256 reproducibility verification, and SBOM upload).

---

## 7. Reproducibility & Verification Commands

```bash
python -m ruff check backend tests scripts research
python -m pytest -v
npm --prefix frontend run typecheck && npm --prefix frontend run build
```

All dataset and benchmark SHA-256 checksums are frozen in `research/REPRODUCIBILITY_MANIFEST.json`.
