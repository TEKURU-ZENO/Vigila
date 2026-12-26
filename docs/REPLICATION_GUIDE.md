# VIGILIA v3.0.0 — Clean-Clone Replication & Audit Guide

This guide documents how an independent researcher or security engineer can reproduce every test suite, benchmark artifact, manifest checksum, and CycloneDX 1.5 SBOM in **VIGILIA v3.0.0** from a clean checkout.

---

## 1. Environment & Deterministic Dependency Setup

VIGILIA v3.0.0 pins its full Python dependency graph in [`uv.lock`](../uv.lock) (fixing the upstream `starlette 1.11.2` / `httpx2` test breakage) and its frontend dependency graph in [`frontend/package-lock.json`](../frontend/package-lock.json).

### Hardware & Software Baseline
- **OS:** Linux (GitHub Actions `ubuntu-latest`) or Windows 10/11 (PowerShell 5.1+ / WSL2)
- **Python:** `3.11+` (tested on `3.12` in CI and `3.14.3` locally)
- **Node.js:** `20+` (tested on `20` in CI and `24.13.1` locally)
- **RAM:** ≥ 4 GB (chunked 1.12M-flow full-capture audit peaks at **~207 MB RSS**)
- **CPU:** Standard multi-core x86_64/ARM64 CPU (no GPU required; all PyTorch benchmarks are deterministic CPU runs)

### Clean-Clone Install
```bash
git clone https://github.com/TEKURU-ZENO/Vigila.git
cd Vigila
git checkout v3.0.0

# 1. Reproducible locked Python environment (zero resolver drift)
uv sync --locked --all-extras

# 2. Reproducible locked Frontend environment
npm --prefix frontend ci
```

---

## 2. Verification Tiers

### Tier A — Fast Smoke & Integrity Audit (~30 seconds, zero external dataset downloads)
Validates all unit, integration, security, red-team, OS-subprocess crash/lease/replay, operational streaming, and artifact integrity checks:

```bash
uv run ruff check backend tests scripts research
uv run pytest -v
uv run python -m research.validation.validate_manifest
uv run python -m research.validation.validate_benchmarks
uv run python -m scripts.verify_release
uv run python -m scripts.generate_sbom
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

### Tier B — Reproducing Synthetic Research Benchmarks (No External Datasets Required)
1. **Phase 26 — Prospective Temporal Graph Intelligence** (`is_synthetic: true`, ~30s):
   ```bash
   uv run python -m research.experiments.phase26_temporal.run_temporal_benchmarks
   ```
   Outputs:
   - `research/reports/phase26/timestamp_audit.json`
   - `research/reports/phase26/temporal_split_manifest.json`
   - `research/reports/phase26/graph_leakage_audit.json`
   - `research/reports/phase26/temporal_benchmark.json`

2. **Phase 29 — External NASim-Spec Cyber Range & End-to-End Streaming Validation** (`is_synthetic: true`, ~45s):
   ```bash
   uv run python -m research.validation.phase29.operational_and_range_validation
   ```
   Outputs:
   - `research/reports/phase29/operational_and_range_report.json`

### Tier C — Reproducing Real-Data Cross-Dataset Benchmarks (1,124,023 Flows)
Real raw datasets are **not committed to Git** due to upstream licensing and archive sizes. Place or download the four canonical CSV exports into `research/datasets/raw/` using the provenance fetcher (`research/datasets/fetch_real_datasets.py`):
- `CICIDS2017`: `Friday-WorkingHours-Morning.pcap_ISCX.csv`, `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`, `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` (`703,245` flows)
- `UNSW-NB15`: `UNSW_NB15_training-set.csv` (`175,341` flows)
- `TON_IoT`: `TON_IoT_train_test_network.csv` (`211,043` flows)
- `NSL-KDD`: `NSL_KDD_test.csv` (`34,394` flows)

Then execute:
```bash
# 1. Chunked 100%-coverage SHA-256 & class/duplicate audit across all 1,124,023 flows (~7s)
uv run python -m research.experiments.phase28.ingest_full_capture

# 2. Literature-aligned 15-comparator matrix (B=1,000 resamples, Holm-Bonferroni, full 64-char hashes, ~3m)
uv run python -m research.experiments.phase28.benchmark_transfer_matrix
```

---

## 3. Verifying Artifact Provenance & Checksums

Every canonical research artifact is registered in [`research/REPRODUCIBILITY_MANIFEST.json`](../research/REPRODUCIBILITY_MANIFEST.json) with full 64-character SHA-256 digests and verified against `research/RELEASE_PROVENANCE.json`:

```bash
uv run python -m scripts.verify_release
```

To confirm tag-to-commit binding on GitHub:
```bash
git rev-parse HEAD
git rev-parse "v3.0.0^{commit}"
```
Both commands MUST print the exact same 40-character Git commit SHA.

---

## 4. Known Scope Boundaries (Honest Scientific Disclosure)
- **Not a Production Autonomous Blocker:** VIGILIA's execution maturity remains `ExecutionMaturity.ISOLATED_LAB`. Promotion to `AUTHORIZED_TEST_NETWORK` or `PRODUCTION_APPROVED` requires dual human sign-off (`MaturityPromotionRecord`), never an AI/RL toggle.
- **Cross-Dataset Transfer Collapse Preserved:** Under the tested feature harmonization and disjoint UDA protocol, classical UDA methods do not reliably deliver operationally safe FPR/ECE across network shifts.
- **Timestamp Provenance Honesty:** The cached `TON_IoT_train_test_network.csv` export omits raw wall-clock timestamps; Phase 26 explicitly refuses synthetic row-index timestamp substitution on real data and marks its prospective UTC benchmark `is_synthetic: true`.
- **Advisory RL:** Deterministic playbooks remain the primary baseline; RL agents remain advisory behind `FrozenSafetyShield` (`0` invariant violations across tested episodes).
