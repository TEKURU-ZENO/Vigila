# VIGILIA Data Cards (v2.0.0)

> Complete dataset provenance, scale tier classification, deduplication audit, license metadata, and documented biases for all 4 real-world cybersecurity benchmarks tracked in `research/datasets/real/real_datasets_manifest.json`.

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

## 5. Synthetic Research Artifacts (Explicitly Labelled `is_synthetic: true`)

Two research evaluations cannot be run on public flow-only CSVs and therefore use seeded synthetic generators with mandatory `is_synthetic: true` metadata:
1. **Phase 15 Multi-Entity Telemetry Graph (`phase15_graph_benchmark.json`):** Generates cross-domain `User`, `Endpoint`, `Process`, and `Domain` telemetry with zero ground-truth label attributes leaked onto nodes/edges.
2. **Phases 9 & 17 Cyber Digital Twin Simulators (`phase9_rl_benchmark.json`, `phase17_safe_rl_v2_benchmark.json`):** Level 1 deterministic and Level 2 stochastic (12–16 asset) enterprise topologies with sensor dropouts, delayed detection, and benign bursts.
