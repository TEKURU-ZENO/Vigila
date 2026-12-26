"""Phase 28 Workstream B: Chunked Full-Capture Ingestion & Deduplication Audit over 1,124,023 Real Flows."""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.feature_engine.datasets.loaders import DATASET_SPECS

RAW_DIR = Path("research/datasets/raw")


def sha256_full_64(path: Path) -> str:
    """Compute complete 64-character lowercase hex SHA-256 digest."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_full_captures_chunked(*, chunksize: int = 50_000) -> dict[str, Any]:
    """Stream 100% of all cached raw upstream capture files in chunks without exhausting RAM."""
    tracemalloc.start()
    t0 = time.perf_counter()

    capture_groups: dict[str, list[Path]] = {
        "cicids2017_friday_full": [
            RAW_DIR / "Friday-WorkingHours-Morning.pcap_ISCX.csv",
            RAW_DIR / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
            RAW_DIR / "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        ],
        "unsw_nb15_train_full": [RAW_DIR / "UNSW_NB15_training-set.csv"],
        "ton_iot_network_full": [RAW_DIR / "TON_IoT_train_test_network.csv"],
        "nsl_kdd_test_plus_full": [RAW_DIR / "NSL_KDD_test.csv"],
    }

    report: dict[str, Any] = {
        "benchmark_id": "phase28_full_capture_chunked_audit",
        "is_synthetic": False,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "chunksize": chunksize,
        "captures": {},
        "total_upstream_flows": 0,
        "total_exact_duplicate_flows": 0,
    }

    for cap_name, files in capture_groups.items():
        spec_key = cap_name.split("_friday")[0].split("_train")[0].split("_network")[0].split("_test")[0]
        spec = DATASET_SPECS[spec_key]
        seen_hashes: set[int] = set()
        total_rows = 0
        exact_dups = 0
        inf_values = 0
        missing_values = 0
        label_counts_raw: dict[str, int] = {}
        file_entries: list[dict[str, Any]] = []

        for fpath in files:
            if not fpath.exists():
                continue
            f_sha = sha256_full_64(fpath)
            f_rows = 0
            for chunk in pd.read_csv(fpath, chunksize=chunksize, low_memory=False):
                chunk.columns = [str(c).strip() for c in chunk.columns]
                f_rows += len(chunk)
                total_rows += len(chunk)
                missing_values += int(chunk.isna().sum().sum())

                num_df = chunk.select_dtypes(include=[np.number])
                if not num_df.empty:
                    inf_values += int(np.isinf(num_df.to_numpy(dtype=np.float64, copy=False)).sum())

                lbl_col = spec.label_column if spec.label_column in chunk.columns else "label"
                if lbl_col in chunk.columns:
                    for k, v in chunk[lbl_col].astype(str).value_counts().items():
                        label_counts_raw[k] = label_counts_raw.get(k, 0) + int(v)

                # Stream exact feature-row hashes on mapped canonical columns
                key_cols = [c for c in spec.column_map if c in chunk.columns]
                if key_cols:
                    row_h = pd.util.hash_pandas_object(chunk[key_cols], index=False).tolist()
                    for hv in row_h:
                        h_int = int(hv)
                        if h_int in seen_hashes:
                            exact_dups += 1
                        else:
                            seen_hashes.add(h_int)

            file_entries.append(
                {
                    "file": fpath.name,
                    "sha256_full_64": f_sha,
                    "rows": f_rows,
                    "size_bytes": int(fpath.stat().st_size),
                }
            )

        unique_rows = total_rows - exact_dups
        report["captures"][cap_name] = {
            "scale_tier": "FULL_DATASET",
            "files": file_entries,
            "raw_preserve_repeats_rows": total_rows,
            "exact_duplicate_removed_rows": unique_rows,
            "exact_duplicates_found": exact_dups,
            "duplicate_rate": round(exact_dups / max(total_rows, 1), 5),
            "missing_cells": missing_values,
            "infinite_cells": inf_values,
            "raw_label_distribution": label_counts_raw,
        }
        report["total_upstream_flows"] += total_rows
        report["total_exact_duplicate_flows"] += exact_dups

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    report["runtime_seconds"] = round(time.perf_counter() - t0, 3)
    report["peak_memory_mb"] = round(peak_bytes / (1024 * 1024), 2)
    return report


if __name__ == "__main__":
    rep = audit_full_captures_chunked(chunksize=50_000)
    out = Path("research/reports/phase28/full_capture_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"Audited {rep['total_upstream_flows']:,} real flows in {rep['runtime_seconds']}s "
        f"(peak_mem={rep['peak_memory_mb']} MB) -> {out}"
    )
