# VIGILIA — Real-World Multi-Scale Research Datasets & Provenance

VIGILIA uses **100% authentic public cybersecurity datasets** (zero synthetic generators) spanning both **large (>100k cells)** and **compact (<100k cells)** multi-domain benchmarks.

## Curated Real-World Datasets (Tracked in `research/datasets/real/`)

Every curated file preserves exact real-world rows in original chronological order with SHA-256 lineage in [real_datasets_manifest.json](real/real_datasets_manifest.json):

| Dataset | Scale Tier | File | Real Rows × Cols | Real Cells | Upstream Source (Full Raw Scale) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **CICIDS2017** | Large (`>100k` cells) | `cicids2017_real.csv.gz` | 11,997 × 80 | **959,760** | `c01dsnap/CIC-IDS2017` (703,245 × 79 = **55.56M cells**) |
| **UNSW-NB15** | Large (`>100k` cells) | `unsw_nb15_real.csv.gz` | 11,995 × 45 | **539,775** | `Mouwiya/UNSW-NB15` (175,341 × 45 = **7.89M cells**) |
| **TON_IoT** | Compact (`<100k` cells) | `ton_iot_real_compact.csv.gz` | 1,595 × 44 | **70,180** | `codymlewis/TON_IoT_network` (211,043 × 44 = **9.29M cells**) |
| **NSL-KDD** | Compact (`<100k` cells) | `nsl_kdd_real_compact.csv.gz` | 1,599 × 42 | **67,158** | `Mireu-Lab/NSL-KDD` (34,394 × 42 = **1.44M cells**) |

## Downloading Full Multi-Million-Cell Raw Captures (~74.18M Real Cells)

```bash
python -m scripts.dataset.fetch_real_datasets
```

Full raw CSVs are stored in `research/datasets/raw/` (gitignored; tracked via SHA-256 manifest & DVC).
