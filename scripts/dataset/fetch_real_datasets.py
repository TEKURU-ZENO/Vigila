"""Reproducible real-world IDS dataset downloader & curator (UNSW-NB15 & CICIDS2017).

Downloads authentic public cybersecurity benchmark datasets from Hugging Face into
`research/datasets/raw/` (gitignored, multi-million cells) and builds verified,
chronologically ordered >100k-cell real-world benchmark slices in `research/datasets/real/`
(gzip-compressed CSVs with SHA-256 provenance manifests) for reproducible CI & evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

REAL_DATASET_SOURCES: dict[str, list[dict[str, str]]] = {
    "unsw_nb15": [
        {
            "filename": "UNSW_NB15_training-set.csv",
            "url": "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_training-set.csv",
            "scenario": "unsw_nb15_train_capture",
        }
    ],
    "cicids2017": [
        {
            "filename": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
            "url": "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/Friday-WorkingHours-Morning.pcap_ISCX.csv",
            "scenario": "friday_morning_botnet",
        },
        {
            "filename": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
            "url": "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
            "scenario": "friday_afternoon_ddos",
        },
        {
            "filename": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
            "url": "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
            "scenario": "friday_afternoon_portscan",
        },
    ],
    "ton_iot": [
        {
            "filename": "TON_IoT_train_test_network.csv",
            "url": "https://huggingface.co/datasets/codymlewis/TON_IoT_network/resolve/main/train_test_network.csv",
            "scenario": "ton_iot_network",
        }
    ],
    "nsl_kdd": [
        {
            "filename": "NSL_KDD_test.csv",
            "url": "https://huggingface.co/datasets/Mireu-Lab/NSL-KDD/resolve/main/test.csv",
            "scenario": "nsl_kdd_test_plus",
        }
    ],
}


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file(url: str, dest: Path, *, force: bool = False) -> Path:
    """Download a public dataset file via streaming HTTPS."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    if not url.startswith("https://"):
        raise ValueError(f"Only HTTPS dataset URLs are permitted; got {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "VIGILIA-DatasetFetcher/1.0"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:  # noqa: S310
        while True:
            chunk = resp.read(1024 * 512)
            if not chunk:
                break
            out.write(chunk)
    return dest


def _balanced_chronological_slice(df: pd.DataFrame, *, label_col: str, target_rows: int) -> pd.DataFrame:
    """Take a real-row slice preserving chronological order and ensuring minority attacks are represented."""
    if len(df) <= target_rows:
        return df.reset_index(drop=True)

    # Preserve original row order by sampling evenly spaced indices per class
    selected_indices: list[int] = []
    groups = df.groupby(label_col, sort=False)
    n_groups = max(len(groups), 1)
    per_class_floor = max(target_rows // (n_groups * 2), 150)

    remaining_budget = target_rows
    group_dfs: list[tuple[str, pd.DataFrame]] = [(str(k), g) for k, g in groups]
    # First give minority classes up to per_class_floor (all rows if smaller)
    chosen_per_class: dict[str, pd.DataFrame] = {}
    for key, g in sorted(group_dfs, key=lambda kv: len(kv[1])):
        take = min(len(g), per_class_floor)
        pos = pd.Series(range(len(g))).iloc[[int(i * (len(g) - 1) / max(take - 1, 1)) for i in range(take)]].tolist()
        chosen_per_class[key] = g.iloc[pos]
        remaining_budget -= take

    # Distribute remaining budget proportionally across larger classes (especially BENIGN/Normal)
    if remaining_budget > 0:
        large_groups = [(k, g) for k, g in group_dfs if len(g) > len(chosen_per_class[k])]
        total_extra = sum(len(g) - len(chosen_per_class[k]) for k, g in large_groups)
        for key, g in large_groups:
            already = len(chosen_per_class[key])
            avail = len(g) - already
            extra = min(avail, int(remaining_budget * (avail / max(total_extra, 1))))
            total_take = already + extra
            pos = [int(i * (len(g) - 1) / max(total_take - 1, 1)) for i in range(total_take)]
            chosen_per_class[key] = g.iloc[pos]

    for sub in chosen_per_class.values():
        selected_indices.extend(sub.index.tolist())

    # Restore exact original chronological order (never shuffle!)
    unique_sorted = sorted(set(selected_indices))
    return df.loc[unique_sorted].reset_index(drop=True)


def fetch_and_curate(
    *,
    raw_dir: Path,
    real_dir: Path,
    unsw_rows: int = 12000,
    cicids_rows_per_file: int = 4000,
    force: bool = False,
) -> dict[str, Any]:
    """Download full real UNSW-NB15 & CICIDS2017 CSVs and curate >100k-cell real benchmark sets."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    real_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "raw_files": {},
        "curated_real_benchmarks": {},
    }

    # 1. UNSW-NB15
    unsw_src = REAL_DATASET_SOURCES["unsw_nb15"][0]
    unsw_raw_path = download_file(unsw_src["url"], raw_dir / unsw_src["filename"], force=force)
    unsw_df = pd.read_csv(unsw_raw_path, low_memory=False)
    unsw_df.columns = [str(c).strip() for c in unsw_df.columns]
    manifest["raw_files"]["unsw_nb15"] = {
        "file": unsw_raw_path.name,
        "source_url": unsw_src["url"],
        "rows": int(len(unsw_df)),
        "columns": int(len(unsw_df.columns)),
        "cells": int(len(unsw_df) * len(unsw_df.columns)),
        "sha256": sha256_file(unsw_raw_path),
    }

    unsw_slice = _balanced_chronological_slice(unsw_df, label_col="attack_cat", target_rows=unsw_rows)
    unsw_out = real_dir / "unsw_nb15_real.csv.gz"
    unsw_slice.to_csv(unsw_out, index=False, compression="gzip")
    manifest["curated_real_benchmarks"]["unsw_nb15"] = {
        "file": unsw_out.name,
        "scale_tier": "MEDIUM_SUBSET",
        "fraction_of_source": round(len(unsw_slice) / max(len(unsw_df), 1), 5),
        "source_denominator_rows": int(len(unsw_df)),
        "landing_url": "https://research.unsw.edu.au/projects/unsw-nb15-dataset",
        "license": "Academic / Research Use (UNSW Canberra)",
        "sampling_method": "stratified_evenly_spaced_chronological_order_preserved",
        "preprocessing_version": "2.0.0",
        "rows": int(len(unsw_slice)),
        "columns": int(len(unsw_slice.columns)),
        "cells": int(len(unsw_slice) * len(unsw_slice.columns)),
        "size_bytes": int(unsw_out.stat().st_size),
        "sha256": sha256_file(unsw_out),
        "attack_categories": {str(k): int(v) for k, v in unsw_slice["attack_cat"].value_counts().items()},
    }

    # 2. CICIDS2017 (real multi-day captures)
    cic_parts: list[pd.DataFrame] = []
    manifest["raw_files"]["cicids2017"] = []
    for entry in REAL_DATASET_SOURCES["cicids2017"]:
        raw_path = download_file(entry["url"], raw_dir / entry["filename"], force=force)
        part_df = pd.read_csv(raw_path, low_memory=False)
        part_df.columns = [str(c).strip() for c in part_df.columns]
        manifest["raw_files"]["cicids2017"].append(
            {
                "file": raw_path.name,
                "source_url": entry["url"],
                "scenario": entry["scenario"],
                "rows": int(len(part_df)),
                "columns": int(len(part_df.columns)),
                "cells": int(len(part_df) * len(part_df.columns)),
                "sha256": sha256_file(raw_path),
            }
        )
        sliced = _balanced_chronological_slice(part_df, label_col="Label", target_rows=cicids_rows_per_file)
        sliced["Scenario"] = entry["scenario"]
        cic_parts.append(sliced)

    cic_combined = pd.concat(cic_parts, ignore_index=True)
    cic_out = real_dir / "cicids2017_real.csv.gz"
    cic_combined.to_csv(cic_out, index=False, compression="gzip")
    cic_total_raw = sum(item["rows"] for item in manifest["raw_files"]["cicids2017"])
    manifest["curated_real_benchmarks"]["cicids2017"] = {
        "file": cic_out.name,
        "scale_tier": "MEDIUM_SUBSET",
        "fraction_of_source": round(len(cic_combined) / max(cic_total_raw, 1), 5),
        "source_denominator_rows": int(cic_total_raw),
        "landing_url": "https://www.unb.ca/cic/datasets/ids-2017.html",
        "license": "Academic / Research Use (Canadian Institute for Cybersecurity)",
        "sampling_method": "stratified_evenly_spaced_chronological_order_preserved",
        "preprocessing_version": "2.0.0",
        "rows": int(len(cic_combined)),
        "columns": int(len(cic_combined.columns)),
        "cells": int(len(cic_combined) * len(cic_combined.columns)),
        "size_bytes": int(cic_out.stat().st_size),
        "sha256": sha256_file(cic_out),
        "labels": {str(k): int(v) for k, v in cic_combined["Label"].value_counts().items()},
    }

    # 3. TON_IoT Network (SMALL_SUBSET real IoT/IIoT Zeek benchmark)
    ton_src = REAL_DATASET_SOURCES["ton_iot"][0]
    ton_raw_path = download_file(ton_src["url"], raw_dir / ton_src["filename"], force=force)
    ton_df = pd.read_csv(ton_raw_path, low_memory=False)
    ton_df.columns = [str(c).strip() for c in ton_df.columns]
    ton_label_col = "type" if "type" in ton_df.columns else "label"
    manifest["raw_files"]["ton_iot"] = {
        "file": ton_raw_path.name,
        "source_url": ton_src["url"],
        "rows": int(len(ton_df)),
        "columns": int(len(ton_df.columns)),
        "cells": int(len(ton_df) * len(ton_df.columns)),
        "sha256": sha256_file(ton_raw_path),
    }
    ton_target_rows = max(500, min(1600, 75000 // max(len(ton_df.columns), 1)))
    ton_slice = _balanced_chronological_slice(ton_df, label_col=ton_label_col, target_rows=ton_target_rows)
    ton_out = real_dir / "ton_iot_real_compact.csv.gz"
    ton_slice.to_csv(ton_out, index=False, compression="gzip")
    manifest["curated_real_benchmarks"]["ton_iot"] = {
        "file": ton_out.name,
        "scale_tier": "SMALL_SUBSET",
        "fraction_of_source": round(len(ton_slice) / max(len(ton_df), 1), 5),
        "source_denominator_rows": int(len(ton_df)),
        "landing_url": "https://research.unsw.edu.au/projects/toniot-datasets",
        "license": "Academic / Research Use (UNSW Canberra)",
        "sampling_method": "stratified_evenly_spaced_chronological_order_preserved",
        "preprocessing_version": "2.0.0",
        "rows": int(len(ton_slice)),
        "columns": int(len(ton_slice.columns)),
        "cells": int(len(ton_slice) * len(ton_slice.columns)),
        "size_bytes": int(ton_out.stat().st_size),
        "sha256": sha256_file(ton_out),
        "labels": {str(k): int(v) for k, v in ton_slice[ton_label_col].value_counts().items()},
    }

    # 4. NSL-KDD (SMALL_SUBSET real classic DARPA/KDD multi-class benchmark)
    nsl_src = REAL_DATASET_SOURCES["nsl_kdd"][0]
    nsl_raw_path = download_file(nsl_src["url"], raw_dir / nsl_src["filename"], force=force)
    nsl_df = pd.read_csv(nsl_raw_path, low_memory=False)
    nsl_df.columns = [str(c).strip() for c in nsl_df.columns]
    nsl_label_col = "class" if "class" in nsl_df.columns else nsl_df.columns[-1]
    manifest["raw_files"]["nsl_kdd"] = {
        "file": nsl_raw_path.name,
        "source_url": nsl_src["url"],
        "rows": int(len(nsl_df)),
        "columns": int(len(nsl_df.columns)),
        "cells": int(len(nsl_df) * len(nsl_df.columns)),
        "sha256": sha256_file(nsl_raw_path),
    }
    nsl_target_rows = max(500, min(1600, 70000 // max(len(nsl_df.columns), 1)))
    nsl_slice = _balanced_chronological_slice(nsl_df, label_col=nsl_label_col, target_rows=nsl_target_rows)
    nsl_out = real_dir / "nsl_kdd_real_compact.csv.gz"
    nsl_slice.to_csv(nsl_out, index=False, compression="gzip")
    manifest["curated_real_benchmarks"]["nsl_kdd"] = {
        "file": nsl_out.name,
        "scale_tier": "SMALL_SUBSET",
        "fraction_of_source": round(len(nsl_slice) / max(len(nsl_df), 1), 5),
        "source_denominator_rows": int(len(nsl_df)),
        "landing_url": "https://www.unb.ca/cic/datasets/nsl.html",
        "license": "Public Research Benchmark (UNB CIC)",
        "sampling_method": "stratified_evenly_spaced_chronological_order_preserved",
        "preprocessing_version": "2.0.0",
        "rows": int(len(nsl_slice)),
        "columns": int(len(nsl_slice.columns)),
        "cells": int(len(nsl_slice) * len(nsl_slice.columns)),
        "size_bytes": int(nsl_out.stat().st_size),
        "sha256": sha256_file(nsl_out),
        "labels": {str(k): int(v) for k, v in nsl_slice[nsl_label_col].value_counts().items()},
    }

    manifest_path = real_dir / "real_datasets_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real-world UNSW-NB15 and CICIDS2017 datasets")
    parser.add_argument("--raw-dir", type=Path, default=Path("research/datasets/raw"))
    parser.add_argument("--real-dir", type=Path, default=Path("research/datasets/real"))
    parser.add_argument("--unsw-rows", type=int, default=12000)
    parser.add_argument("--cicids-rows-per-file", type=int, default=4000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = fetch_and_curate(
        raw_dir=args.raw_dir,
        real_dir=args.real_dir,
        unsw_rows=args.unsw_rows,
        cicids_rows_per_file=args.cicids_rows_per_file,
        force=args.force,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
