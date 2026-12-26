# VIGILIA — Phase 25–30 Implementation Issue Tracker (v3.0.0 Programme)

> **Status:** **ALL 18 ISSUES (`ISS-25-01` – `ISS-30-03`) COMPLETE & VERIFIED** for **VIGILIA `v3.0.0`**.  
> **Purpose:** Concrete task-level issue tracker with file targets, dependency DAG, and verifiable exit criteria governing Phases 25–30 (*Research Integrity, Unified Governed Autonomy, Literature-Positioned Full-Capture Study, and External Replication*).

---

## Dependency Graph

```text
Phase 25 (CI, Lockfile & Release Integrity)
   ├──► Phase 26 (Genuine Prospective Temporal Graph Intelligence)
   ├──► Phase 27 (Unified Autonomous Response Runtime)
   └──► Phase 28 (Literature Matrix & Full-Capture Cross-Domain Study)
           │
           ▼
        Phase 29 (External NASim-Spec Range & Full-Pipeline Operational Validation)
           │
           ▼
        Phase 30 (v3.0.0 Research Release, Provenance & Replication Package)
```

---

## Phase 25 — Reproducible CI & Release Integrity (`P0 · Immediate`)

| Issue ID | Task | Target Files | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **ISS-25-01** | Pin compatible FastAPI/Starlette/httpx & complete ML/Graph/Agent extras (`starlette<1.11.0`, `httpx`, `torch`, `torch-geometric`, `langgraph`, `scipy`, `pyyaml`) | `pyproject.toml` | None | Clean Python 3.12 env installs without `httpx2` failure; `pytest` collects 100% of test files |
| **ISS-25-02** | Generate & commit deterministic `uv.lock` and switch CI workflows to `uv sync --locked` | `uv.lock`, `.github/workflows/*.yml` | ISS-25-01 | `uv sync --locked` succeeds cleanly with zero floating resolution drift |
| **ISS-25-03** | Build automated manifest & benchmark validators enforcing full 64-char SHA-256s, per-result `is_synthetic`, CI bounds, and finite-sample `p > 0` | `research/validation/validate_manifest.py`, `research/validation/validate_benchmarks.py` | None | Validators exit `0` on valid artifacts and fail non-zero on truncated hashes or missing provenance |
| **ISS-25-04** | Build CycloneDX 1.5 SBOM & release provenance scripts and wire into CI | `scripts/generate_sbom.py`, `scripts/verify_release.py`, `.github/workflows/ci-release-validation.yml` | ISS-25-03 | Generates valid `CycloneDX 1.5` JSON for Python & Node + `research/RELEASE_PROVENANCE.json` |

**Exit Gate:** Zero lint/test errors, all artifact checksums verified (64-char SHA-256), valid SBOMs & manifests, frontend `typecheck` + `build` passing.

---

## Phase 26 — Genuine Prospective Temporal Graph Intelligence (`P0 · Research-Critical`)

| Issue ID | Task | Target Files | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **ISS-26-01** | Build authentic UTC timestamp ingestion & quality audit (rejecting silent row-index fabrication) | `research/experiments/phase26_temporal/ingest_timestamps.py` | Phase 25 | Produces `timestamp_audit.json` logging source column, timezone, missing/malformed/duplicate/out-of-order counts & source SHA-256 |
| **ISS-26-02** | Build strictly cutoff-safe historical graph builder (`t <= T_cutoff`) and independent future-horizon labeler (`T_cutoff < t <= T_cutoff + H`) | `research/experiments/phase26_temporal/build_temporal_graph.py`, `build_future_labels.py` | ISS-26-01 | `graph_leakage_audit.json` proves `0` future edges in historical snapshots and `0` future-window features |
| **ISS-26-03** | Benchmark Logistic Regression, RF, XGBoost, Static GraphSAGE, GAT, Graph-Free GRU, Full TGN, No-Timestamp TGN & Shuffled-Time TGN under prospective, cold-start & progressive early-detection protocols | `research/experiments/phase26_temporal/run_temporal_benchmarks.py` | ISS-26-02 | Saves `research/reports/phase26/temporal_benchmark.json` with detection delay, recall@FPR budgets, calibration, and honest reporting regardless of winner |
| **ISS-26-04** | Add automated anti-leakage & prospective-horizon tests | `tests/model/test_phase26_prospective_temporal_graph.py` | ISS-26-03 | Verifies cutoff isolation, timestamp audit fields, and prospective label independence |

**Exit Gate:** Reproducible prospective temporal graph evaluation with authentic timestamps, zero full-window leakage, and explicit comparison against strong tabular/static/sequence baselines.

---

## Phase 27 — Unified Autonomous Response Runtime (`P0 · Security-Critical`)

| Issue ID | Task | Target Files | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **ISS-27-01** | Build transactional multi-process distributed lease manager with monotonic fencing tokens | `backend/response/coordination/distributed_lease.py` | Phase 25 | Concurrent OS subprocesses competing for same target yield exactly 1 holder; stale fencing tokens rejected |
| **ISS-27-02** | Build durable append-only Execution Intent Journal & crash-recovery reconciler | `backend/response/runtime/execution_journal.py` | ISS-27-01 | All lifecycle states (`INTENT_CREATED`..`ROLLED_BACK`) persisted in SQLite; orphaned executing intents cleanly rolled back across restarts |
| **ISS-27-03** | Build unified `ResponseExecutionService` & refactor `AutonomousResponseEngine` so **every** action flows through Policy → Maturity Gate → Durable Single-Use Approval → Distributed Lease → Intent Journal → Scoped Adapter → In-Flight E-Stop → Independent Verification | `backend/response/runtime/execution_service.py`, `backend/response/orchestrator.py` | ISS-27-01, ISS-27-02 | Zero bypass paths; existing Phase 10/12/18/24 tests pass through unified runtime |
| **ISS-27-04** | Add true blocking in-flight Emergency Stop test and **real OS subprocess** crash-recovery & restart-replay tests | `tests/security/test_phase27_unified_runtime_subprocess.py` | ISS-27-03 | Blocking adapter interrupted mid-execution by second thread; separate Python subprocesses prove replay rejection, lease exclusion & crash recovery |

**Exit Gate:** Every normal orchestrator action enforces durable approval, distributed fencing lease, maturity gate, intent journal, and verification; real subprocess crash & blocking E-Stop tests pass.

---

## Phase 28 — Literature Matrix & Full-Capture Cross-Domain Expansion (`P1 · Research`)

| Issue ID | Task | Target Files | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **ISS-28-01** | Author structured literature matrix & related-work synthesis with `VERIFIED_FROM_PAPER`, `REPORTED_BY_AUTHORS`, `NOT_REPORTED` tags | `research/literature/ids_generalization_matrix.csv`, `research/literature/RELATED_WORK.md` | Phase 25 | Covers all 6 core NIDS generalization papers (2024–2026) with zero inferred claims |
| **ISS-28-02** | Build chunked full-capture ingestion pipeline streaming **100% of cached upstream captures (`1,124,023` real flows)** comparing `raw_preserve_repeats` vs `exact_duplicate_removed` | `research/experiments/phase28/ingest_full_capture.py` | Phase 25 | Logs full 64-char per-file SHA-256s, upstream/cleaned counts, duplicate rates, runtime & peak memory |
| **ISS-28-03** | Run full literature comparator matrix (`LogReg`, `DecisionTree`, `RF`, `LinearSVM`, `HGB`, `MLP`, `TransformerIDS`, `IsolationForest`, `CORAL`, `SubspaceAlignment`, `MMD`, `DANN`, `Domain-Jitter DG`, `Multi-Source LODO`, `Target-Supervised Upper Bound`) with `1,000` bootstrap resamples & zero-positive diagnostics | `research/experiments/phase28/benchmark_transfer_matrix.py` | ISS-28-02 | Saves `research/reports/phase28/{full_capture_report,transfer_matrix,statistical_report}.json` with full 64-char hashes, Balanced Acc, MCC, ECE, Brier, alerts/1M flows & paired CIs |
| **ISS-28-04** | Add Phase 28 schema, literature-matrix, and full-64-char-hash verification tests | `tests/model/test_phase28_literature_and_full_capture.py` | ISS-28-03 | Verifies all 64-char hashes, zero-positive diagnostics, and honest reporting of negative/near-zero adaptation deltas |

**Exit Gate:** Full-capture (`1.12M` flows) transfer matrix reproducible with literature-aligned baselines, 1,000-resample CIs, and transparent negative findings.

---

## Phase 29 — External NASim-Spec Range & Full-Pipeline Operational Validation (`P1 · Deployment Research`)

| Issue ID | Task | Target Files | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **ISS-29-01** | Implement independently specified NASim-compatible POMDP benchmark (`tiny`, `small-honeypot`, `medium-multi-site`) + paired bootstrap comparison (`RecurrentSafePPO`, `DQN`, `ConstrainedSafePPO` vs `RuleBased`) | `backend/simulation/external_range/nasim_spec.py`, `research/validation/phase29/range_benchmark.py` | Phase 25 | Explicitly labeled `is_synthetic: true`, `0` shield violations, paired bootstrap CIs & p-values testing significance vs `RuleBased` |
| **ISS-29-02** | Build full end-to-end streaming telemetry benchmark & failure-injection suite (`ZeekCollector`/`SuricataCollector` → `EventNormalizer` → `StreamingIngestionEngine` [Kafka/Dedup/DLQ] → `Elasticsearch` → `Detection` → `Incident` → Unified `ResponseExecutionService` → Live Telemetry Verification) | `research/validation/phase29/operational_validation.py`, `tests/operational/test_phase29_end_to_end_pipeline.py` | Phase 27 | Measures genuine end-to-end pipeline EPS, p50/p95/p99 latency, DLQ recovery, multi-worker contention & blocking E-Stop under active load |

**Exit Gate:** Full detection-to-verification loop verified over authentic Zeek/Suricata wire formats through Kafka/ES/Response runtime, plus paired statistical evaluation on external NASim-spec topologies.

---

## Phase 30 — v3.0.0 Research Release & Independent Replication Package (`P1 · Final Gate`)

| Issue ID | Task | Target Files | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **ISS-30-01** | Author publication-grade Technical Report v3.0.0 integrating Phases 0–29, literature positioning, negative results & threats to validity | `research/reports/VIGILIA_RESEARCH_TECHNICAL_REPORT.md` | Phases 25–29 | Every number traces to committed JSON artifacts; zero overclaimed production readiness |
| **ISS-30-02** | Author clean-clone external Replication Guide and reconcile `README.md`, `MODEL_CARDS.md`, `DATA_CARDS.md`, `PHASE_TRACKER.md` | `docs/REPLICATION_GUIDE.md`, `README.md`, `docs/MODEL_CARDS.md`, `docs/DATA_CARDS.md`, `docs/PHASE_TRACKER.md` | ISS-30-01 | External reviewer can run smoke test + full-capture reproduction from exact documented commands |
| **ISS-30-03** | Freeze canonical `research/REPRODUCIBILITY_MANIFEST.json` (all full 64-char SHA-256s), generate CycloneDX SBOMs & `research/RELEASE_PROVENANCE.json`, verify all tests + frontend build, tag `v3.0.0`, and push | `research/REPRODUCIBILITY_MANIFEST.json`, `research/RELEASE_PROVENANCE.json` | ISS-30-02 | `validate_manifest.py`, `validate_benchmarks.py`, `verify_release.py`, `ruff`, `pytest`, and `next build` all pass `0` errors |
