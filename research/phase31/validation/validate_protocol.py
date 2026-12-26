"""Stage 31.5: Experimental Protocol Validator (identical test populations, zero target label leakage)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_CFG_FIELDS = {
    "experiment_id",
    "source_dataset",
    "target_dataset",
    "feature_schema",
    "label_mapping",
    "preprocessing_config",
    "adaptation_method",
    "model_config",
    "random_seed",
    "threshold_selection_method",
    "calibration_method",
    "train_split",
    "validation_split",
    "test_split",
    "reproduction_fidelity",
}


def validate_phase31_protocol(
    index_path: Path = Path("research/phase31/outputs/extension/unified_experiments_index.json"),
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not index_path.exists():
        return False, [f"Missing experiment index: {index_path}"]

    idx = json.loads(index_path.read_text(encoding="utf-8"))
    if idx.get("total_loaded_rows") != 1_124_023:
        errors.append(f"Expected total_loaded_rows=1,124,023, got {idx.get('total_loaded_rows')}")

    exps = idx.get("experiments", [])
    if len(exps) < 90:
        errors.append(f"Expected >= 90 experiments across all 3 tracks, got {len(exps)}")

    # Verify identical target test row SHA-256 across all unified comparators per transfer direction!
    dir_test_hashes: dict[str, set[str]] = {}
    for e in exps:
        missing = REQUIRED_CFG_FIELDS - set(e.keys())
        if missing:
            errors.append(f"{e.get('experiment_id')}: missing config fields {sorted(missing)}")
        if e.get("regime") != "TARGET_SUPERVISED_UPPER_BOUND" and e.get("target_labels_used_in_adaptation"):
            errors.append(f"{e.get('experiment_id')}: non-oracle method accessed target labels!")
        if e.get("threshold_selection_method") != "val_max_recall_at_fpr<=0.05":
            errors.append(f"{e.get('experiment_id')}: unexpected threshold_selection_method")
        p_sha = e.get("prediction_artifact", {}).get("prediction_sha256_64", "")
        if not SHA256_RE.match(p_sha):
            errors.append(f"{e.get('experiment_id')}: invalid prediction_sha256_64")

        if e.get("track") == "unified_extension":
            pair = f"{e['source_dataset']}_to_{e['target_dataset']}"
            t_sha = e["test_split"].get("test_row_id_sha256_64", "")
            dir_test_hashes.setdefault(pair, set()).add(t_sha)

    for pair, hashes in dir_test_hashes.items():
        if len(hashes) != 1:
            errors.append(f"{pair}: mismatched target evaluation populations across methods ({hashes})")

    return len(errors) == 0, errors


if __name__ == "__main__":
    ok, errs = validate_phase31_protocol()
    if not ok:
        for e in errs:
            print(f"[FAIL:protocol] {e}")
        sys.exit(1)
    print("[PASS] Phase 31 Protocol (identical full-row target test populations, zero leakage).")
