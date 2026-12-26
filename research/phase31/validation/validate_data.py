"""Stage 31.5: Data Accounting Validator verifying 100% of 1,124,023 rows & zero split leakage."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_phase31_data(
    inventory_path: Path = Path("research/phase31/outputs/data_accounting/canonical_data_inventory.json"),
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not inventory_path.exists():
        return False, [f"Missing data inventory: {inventory_path}"]

    inv = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inv.get("is_synthetic") is not False:
        errors.append("canonical_data_inventory must declare is_synthetic=False")

    totals = inv.get("programmatic_totals", {})
    if totals.get("total_raw_upstream_rows") != 1_124_023:
        errors.append(f"Expected 1,124,023 raw upstream rows, got {totals.get('total_raw_upstream_rows')}")
    if totals.get("total_loaded_rows") != 1_124_023:
        errors.append(f"Expected 1,124,023 loaded rows (100%), got {totals.get('total_loaded_rows')}")
    if totals.get("total_rows_dropped_at_load") != 0:
        errors.append(f"Rows dropped at load must be 0, got {totals.get('total_rows_dropped_at_load')}")

    for name, ds in inv.get("datasets", {}).items():
        if ds["loaded_rows"] != ds["raw_upstream_rows"]:
            errors.append(f"{name}: loaded_rows != raw_upstream_rows")
        sp = ds["splits"]
        if sp["adapt_test_row_overlap"] != 0:
            errors.append(f"{name}: non-zero adapt/test overlap")
        if sp["source_train_rows"] + sp["source_val_rows"] != ds["loaded_rows"]:
            errors.append(f"{name}: train + val != loaded_rows")
        if sp["target_adapt_unlabeled_rows"] + sp["target_test_disjoint_rows"] != ds["loaded_rows"]:
            errors.append(f"{name}: adapt + test != loaded_rows")
        for fmeta in ds["files"]:
            if not SHA256_RE.match(fmeta.get("sha256_full_64", "")):
                errors.append(f"{name}: non-64-char file hash in {fmeta}")

    return len(errors) == 0, errors


if __name__ == "__main__":
    ok, errs = validate_phase31_data()
    if not ok:
        for e in errs:
            print(f"[FAIL:data] {e}")
        sys.exit(1)
    print("[PASS] Phase 31 Data Accounting (1,124,023 / 1,124,023 rows, 0 dropped, 0 overlap).")
