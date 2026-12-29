# VIGILIA — Phase 31 Closure & Remaining External Dependencies (`v3.1.0`)

This document records the exact disposition of every item tracked in the post-Phase-31 pending audit.

---

## 1. Completed in `v3.1.0` (Implemented, Executed & Verified)

| Area | Resolution | Artifact / Verification |
| :--- | :--- | :--- |
| **Bibliographic Verification (`P01`–`P06`)** | Corrected `P01` datasets (removed `UNSW-NB15`); verified exact authors/titles/venues for `P03`, `P05`, `P06`; kept `P02` explicitly `EXCLUDED_UNVERIFIED_DOI` (no Crossref record) and `P04` marked `REPORTED_BY_AUTHORS` (PII only). | [references.json](../research/phase31/literature_registry/references.json), [ids_generalization_matrix.csv](../research/literature/ids_generalization_matrix.csv) |
| **Validation-Only Calibration Ablation** | Implemented source-validation `TemperatureScaler` & `PlattScaler` (zero target labels) comparing `none` vs `temperature` vs `platt` across the 4 canonical directions on full 100% target test sets. | `research/phase31/evaluation/calibration/posthoc.py`, `phase31_closure_extensions.json` |
| **Duplicate-Sensitivity Ablation** | Compared `raw_preserve_repeats` vs `exact_duplicate_removed` training on identical raw target test populations across all 4 canonical directions. | `phase31_closure_extensions.json` |
| **XeNIDS Single-Source + `DT` / `MLP` Variants** | Added all 12 single-source directed pairs across `{RF, ET, DT, MLP}` complementing the 8 multi-source LODO contexts from Track 1. | `phase31_closure_extensions.json` |
| **All 12 Directed Cross-Dataset Pairs** | Expanded from 4 canonical directions to all 12 directed pairs `{src -> tgt | src != tgt}` across `{CICIDS2017, UNSW-NB15, TON_IoT, NSL-KDD}` over 100% of `1,124,023` raw flows. | `phase31_closure_extensions.json` |
| **Prediction `.npz` Archival Manifest** | Indexed all 100 prediction `.npz` files (`25.38 MiB`) with full 64-character SHA-256 checksums for external GitHub Release / Zenodo upload. | [package_predictions.py](../scripts/package_predictions.py), [prediction_archive_manifest.json](../research/phase31/outputs/manifests/prediction_archive_manifest.json) |
| **Longer-Horizon Multi-Seed `RecurrentSafePPO` on NASim** | Diagnosed and fixed unweighted majority-class NOOP collapse during BC warm-start; class-balanced 3-seed GRU-GAE lifted reward from `-36.9..-27.1` to `+6.58..+8.82` with `0.0` damage, `0.017–0.10` FP, and `0` shield violations across all 3 NASim topologies. | [nasim_long_horizon.py](../research/validation/phase29/nasim_long_horizon.py), [nasim_long_horizon_report.json](../research/reports/phase29/nasim_long_horizon_report.json) |
| **PostgreSQL Coordination Backend** | Built SQLAlchemy 2.x `PostgresDistributedLeaseManager` (`SERIALIZABLE` + `SELECT ... FOR UPDATE` + monotonic fencing token) and `PostgresExecutionIntentJournal`; wired `coordination_db_url` directly into `ResponseExecutionService` and `AutonomousResponseEngine`. | [postgres_backend.py](../backend/response/coordination/postgres_backend.py), [test_postgres_coordination.py](../tests/security/test_postgres_coordination.py) |
| **CI Hardening & Supply-Chain Security** | Added `gitleaks` secret scan, `pip-audit` & `npm audit` advisory scans, Trivy filesystem scan, `SHA256SUMS.txt` + GitHub build-provenance attestation, PostgreSQL 16 service container testing, and Phase 31 validators into all 3 workflows. | `.github/workflows/ci-*.yml` |
| **Documentation Sync & Tag** | Synced `README.md`, `VIGILIA_RESEARCH_TECHNICAL_REPORT.md`, `MODEL_CARDS.md`, `DATA_CARDS.md`, `PHASE_TRACKER.md`, `REPLICATION_GUIDE.md`, and `REPRODUCIBILITY_MANIFEST.json`; tagged `v3.1.0`. | Git tag `v3.1.0` |

---

## 2. Genuine External / Deferred Dependencies (Cannot Be Satisfied by Local Code Alone)

These items require external dataset access, live enterprise infrastructure, human governance sign-off, or are explicitly deferred by project policy:

1. **Additional Upstream Public Captures:** Downloading and harmonizing `CICIDS2017` Mon–Thu PCAP CSVs (5 files), `UNSW_NB15_testing-set.csv`, `NSL-KDD` `KDDTrain+`, `P01`'s external datasets (`CSE-CIC-IDS2018`, `LycoS-IDS2017`, `LycoS-Unicas-IDS2018`), and `NFv2-CIC-2018`/`NFv2-UNSW-NB15` requires external downloads and separate feature-harmonization decisions.
2. **Real-World Wall-Clock Temporal Graph Validation:** Requires enterprise SIEM/EDR/Zeek `conn.log` exports carrying authentic wall-clock `ts` timestamps (public CSV exports currently cached omit `ts`).
3. **Live Containerized Infrastructure & External Pentest:** Requires a running Docker/Kubernetes cluster with live Zeek, Suricata, Kafka, PostgreSQL, Redis, Elasticsearch, and Neo4j (local sandbox blocks Docker daemon pipe access) plus independent penetration testing.
4. **Operational Maturity Promotion Beyond `ISOLATED_LAB`:** Intentionally gated on out-of-band dual human Security + Operations sign-off (`MaturityPromotionRecord`), never automated.
5. **Hosted GitHub Actions Pass Check:** Requires inspecting the GitHub UI after `git push` (workflows are configured and locally validated via YAML + script execution).
6. **External DOI / Research Paper Deferral:** `P02` (`10.52710/anuval.2952`) remains excluded unless resolved in Crossref; paper writing and novelty claims remain explicitly deferred per Phase 31 instructions.
