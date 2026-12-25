# VIGILIA — Research Datasets & DVC Lineage

Raw and processed datasets are excluded from Git (`.gitignore`) and tracked via **DVC** and **FeatureStore SHA-256 manifests** (`manifest.json`).

## Supported Public Datasets

| Dataset | Loader Key | Documented Limitations |
| :--- | :--- | :--- |
| **CICIDS2017** | `cicids2017` | CICFlowMeter truncated/duplicate flow bugs, NaN/Inf rates, short 5-day lab capture, severe rare-class imbalance |
| **UNSW-NB15** | `unsw_nb15` | Synthetic IXIA traffic generator; Bro/Argus feature semantics differ from CICFlowMeter; blank `attack_cat` on benign rows |
| **CSE-CIC-IDS2018** | `cse_cic_ids2018` | AWS lab distribution shift vs. 2017, `Infilteration` label typo, NaN/Inf artifacts, severe class imbalance |

> **Binding Rule (ADR-005):** Never blindly merge raw rows across datasets and never randomly split flows across train/val/test. Always load through `DatasetLoader` and split through `DataSplitManager` (`temporal_split`, `scenario_holdout_split`, `cross_dataset_split`, `leave_one_attack_out_split`).

## Quick Local Validation (Synthetic Schema Datasets)

```bash
python scripts/dataset/generate_synthetic_datasets.py --output-dir research/datasets/raw
```
