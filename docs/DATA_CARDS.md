# VIGILIA Data Cards (v3.0.0)

> Complete dataset provenance, full-capture 1.12M-flow chunked audit, scale tier classification, deduplication audit, license metadata, and documented biases for all 4 real-world cybersecurity benchmarks tracked in `research/datasets/real/real_datasets_manifest.json` and `research/reports/phase28/full_capture_report.json`.

---

## Scale Tier Taxonomy (Audit Section 3.1 Remediation)

VIGILIA v2.0 replaces ambiguous cell-count labels with honest row-based scale tiers relative to canonical upstream captures:

| Tier | Definition |
| :--- | :--- |
| `SMALL_SUBSET` | `< 5,000` curated rows sampled chronologically from canonical public source |
| `MEDIUM_SUBSET` | `5,000 – 50,000` curated rows sampled chronologically from canonical public source |
| `FULL_DATASET` | `100%` of the published benchmark split |
| `FULL_CAPTURE` | Raw multi-day PCAP/Zeek full capture |

---

## 1. CICIDS2017 (`cicids2017_real.csv.gz`)

- **Official Landing Page:** https://www.unb.ca/cic/datasets/ids-2017.html
- **License:** Academic / Research Use (Canadian Institute for Cybersecurity, UNB)
- **Scale Tier:** `MEDIUM_SUBSET` (`11,997` rows × `80` cols = `959,760` cells; **`1.706%`** of `703,245` raw Friday capture rows across Botnet, DDoS, and PortScan captures)
- **Curated File SHA-256:** `6d5e55922063ca73876620994bd8c3e222f72ea2a2f3df38402dc41a60011894`
- **Sampling Method:** `stratified_evenly_spaced_chronological_order_preserved` (preserves original timestamp sequence without shuffling)
- **Deduplication Audit (`exact_feature_dedup`):**
  - Raw rows: `11,997` → Cleaned rows: `9,487` (`2,510` exact feature-vector duplicates removed on canonical numeric + protocol key)
  - Optional `dedup_mode="raw_preserve_repeats"` preserves repeated probe/flood flows for prevalence sensitivity analysis.
- **Known Limitations & Biases:**
  - Known CICFlowMeter flow-termination and `NaN`/`+/-Inf` rate artifacts.
  - Sequential session ordering means Friday morning (Botnet) and afternoon (DDoS, PortScan) exhibit sharp attack-family temporal drift.
  - Raw IP addresses and source ports are explicitly excluded to prevent testbed shortcut memorization.

---

## 2. UNSW-NB15 (`unsw_nb15_real.csv.gz`)

- **Official Landing Page:** https://research.unsw.edu.au/projects/unsw-nb15-dataset
- **License:** Academic / Research Use (UNSW Canberra)
- **Scale Tier:** `MEDIUM_SUBSET` (`11,995` rows × `45` cols = `539,775` cells; **`6.841%`** of `175,341` raw training-set rows)
- **Curated File SHA-256:** `49ee146a4d4c93ff3d0f4fc36028b198d17aa2aac7d87b008ce1cead89326bea`
- **Sampling Method:** `stratified_evenly_spaced_chronological_order_preserved`
- **Deduplication Audit (`exact_feature_dedup` vs `raw_preserve_repeats`):**
  - Raw rows: `11,995` → Cleaned rows: `6,371` (`5,624` exact canonical-feature duplicates removed).
  - **Critical Audit Warning:** Removing `5,624` repeated IXIA/Argus flows alters class prevalence (`label_shift_detected = true` when repeated benign/generic flows collapse); VIGILIA exposes `dedup_mode="raw_preserve_repeats"` and logs `class_distribution_before` vs `class_distribution` in every `DataQualityReport`.
- **Known Limitations & Biases:**
  - Generated via IXIA PerfectStorm + Argus/Bro; duration (`dur` in seconds) and flow-rate definitions differ semantically from CICFlowMeter.
  - Upstream CSV is block-ordered by `attack_cat`, requiring careful cross-dataset rather than naive single-file chronological evaluation.

---

## 3. TON_IoT Network (`ton_iot_real_compact.csv.gz`)

- **Official Landing Page:** https://research.unsw.edu.au/projects/toniot-datasets
- **License:** Academic / Research Use (UNSW Canberra)
- **Scale Tier:** `SMALL_SUBSET` (`1,595` rows × `44` cols = `70,180` cells; **`0.756%`** of `211,043` raw network CSV rows)
- **Curated File SHA-256:** `a8c7d1731bb3038c2a53ed7d8ca89b08a89b9cf51c80879ec815846e52097ca7`
- **Deduplication Audit:** Raw `1,595` → Cleaned `1,077` (`518` exact canonical duplicates removed).
- **Known Limitations & Biases:**
  - Real Zeek IoT/IIoT telemetry covering 9 attack categories (`backdoor`, `ddos`, `dos`, `injection`, `mitm`, `password`, `ransomware`, `scanning`, `xss`).
  - Flow-volume statistics differ dramatically from enterprise HTTP/TCP captures, causing severe covariate inversion (`ROC-AUC = 0.299`) for unadapted CICIDS2017 models.

---

## 4. NSL-KDD (`nsl_kdd_real_compact.csv.gz`)

- **Official Landing Page:** https://www.unb.ca/cic/datasets/nsl.html
- **License:** Public Research Benchmark (UNB CIC)
- **Scale Tier:** `SMALL_SUBSET` (`1,599` rows × `42` cols = `67,158` cells; **`4.649%`** of `34,394` raw test-plus rows)
- **Curated File SHA-256:** `b4ef947f61603c2688d5ef036da32be14bf64259623e7bb504b42e14b9c06708`
- **Deduplication Audit:** Raw `1,599` → Cleaned `1,300` (`299` exact canonical duplicates removed).
- **Known Limitations & Biases:**
  - Legacy DARPA/KDD-derived connection records with naturally interleaved normal/anomaly classes.
  - Lacks destination ports and true bidirectional packet counts (`count`/`srv_count` are connection-window proxies classified as `TRANSFORMABLE` rather than `DIRECTLY_COMPATIBLE` in `backend/detection/domain_adaptation/ontology.py`).

---

## 5. Phase 28 Full-Capture Chunked Audit (`1,124,023` Real Flows)

In v3.0.0 (`research/reports/phase28/full_capture_report.json`), VIGILIA audited **100%** of all six local raw capture files (`chunksize=50,000`, `6.58s` runtime, `206.56 MB` peak RAM) with full 64-character SHA-256 checksums:

| Capture Corpus | Files | Raw Flows (`raw_preserve_repeats`) | Exact Unique Flows | Exact Duplicate Rate | Missing / Inf Cells | Per-File SHA-256 (64-char) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **CICIDS2017 Friday Full** | 3 | `703,245` | `577,838` | `17.83%` | `47` / `1,007` | Verified in `full_capture_report.json` |
| **UNSW-NB15 Training Full** | 1 | `175,341` | `82,508` | `52.94%` | `0` / `0` | `bec7dd5ec88dc2a0...dfe0648fa` |
| **TON_IoT Network Full** | 1 | `211,043` | `102,272` | `51.54%` | `0` / `0` | `26ddc513552de36d...a64e1974` |
| **NSL-KDD Test+ Full** | 1 | `34,394` | `14,545` | `57.71%` | `0` / `0` | `c037e0a40883235d...382d99637` |
| **TOTAL REAL FLOWS** | **6** | **`1,124,023`** | **`777,163`** | — | — | 100% 64-char SHA-256 verified |

> **Timestamp Provenance Disclosure (Phase 26):** None of these four preprocessed CSV exports include a raw wall-clock `Timestamp`/`ts` column. VIGILIA v3.0.0 strictly rejects silent row-index timestamp fabrication (`parse_and_audit_timestamps`) and runs its prospective UTC temporal graph evaluation on an explicitly marked `is_synthetic: true` wall-clock corpus.

---

## 6. Synthetic Research Artifacts (Explicitly Labelled `is_synthetic: true`)

Four research evaluations cannot be executed on flow-only CSVs lacking wall-clock timestamps or interactive infrastructure and therefore carry mandatory `is_synthetic: true` headers:
1. **Phase 15 Multi-Entity Telemetry Graph (`phase15_graph_benchmark.json`):** Generates cross-domain `User`, `Endpoint`, `Process`, and `Domain` telemetry with zero ground-truth label attributes leaked onto nodes/edges.
2. **Phase 26 Prospective UTC Temporal Graph (`phase26/temporal_benchmark.json`):** Wall-clock UTC multi-stage telemetry with strict `t <= T_cutoff` historical features and independent `t > T_cutoff` future-horizon attack labels.
3. **Phases 9, 17 & 23 Cyber Digital Twin / CAGE-Inspired Simulators (`phase9_rl_benchmark.json`, `phase17_safe_rl_v2_benchmark.json`, `phase23_independent_range_benchmark.json`):** Multi-topology POMDP simulators with sensor dropouts and benign bursts.
4. **Phase 29 External NASim-Spec Cyber Range & E2E Streaming Benchmark (`phase29/operational_and_range_report.json` & `nasim_long_horizon_report.json`):** Independently specified NASim-compatible subnet/firewall/honeypot topologies (`nasim_tiny_5`, `nasim_small_honeypot_10`, `nasim_medium_multi_site_16`) plus synthetic Zeek TSV + Suricata EVE streaming load validation.

---

## 7. Phase 31 Full-Row `1,124,023`-Flow Canonical Data Accounting (`v3.1.0`)

Recorded programmatically in `research/phase31/outputs/data_accounting/canonical_data_inventory.json` (`0` rows dropped, `0` adapt/test overlap, `4.096×` v3.0.0 scale, full 64-char SHA-256 per file & split):

- **Grand Total:** `1,124,023` raw upstream = `1,124,023` loaded (`703,245` CICIDS2017 Friday, `175,341` UNSW-NB15 train, `211,043` TON_IoT network, `34,394` NSL-KDD Test+), yielding **`562,023` disjoint held-out target test predictions per comparator** across the 4 canonical directions.
- **Duplicate-Sensitivity Audit:** Exact duplicates are preserved under `raw_preserve_repeats` and separately ablated under `exact_duplicate_removed` in `phase31_closure_extensions.json` (source prevalence shifts: `CICIDS 0.405 → 0.299`, `UNSW 0.656 → 0.465`).
- **Prediction Archive Manifest:** All `100` gitignored `.npz` prediction files (`25.38 MiB`) are SHA-256-indexed in `research/phase31/outputs/manifests/prediction_archive_manifest.json` for external release archival.
