"""Stage 31.0: Freeze v3.0.0 Phase 28 baseline evidence before Phase 31 revalidation.

Preserves untouched historical v3.0.0 artifacts, Git commit SHA, dependency lockfile hashes,
and raw dataset SHA-256 checksums into a versioned baseline freeze manifest so corrected
Phase 31 full-row (1,124,023 flows) outputs are strictly separated from v3.0.0 (274,394 rows).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_v3_baseline(
    output_path: Path = Path("research/phase31/outputs/manifests/v3_0_0_baseline_freeze.json"),
) -> dict[str, Any]:
    """Record immutable hashes & summary metrics of v3.0.0 Phase 28 baseline artifacts."""
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()  # noqa: S607
    except Exception:
        git_sha = "unknown"
    try:
        tag_sha = subprocess.check_output(["git", "rev-parse", "v3.0.0^{commit}"], text=True).strip()  # noqa: S607
    except Exception:
        tag_sha = "unknown"

    baseline_artifacts = [
        "research/reports/phase28/full_capture_report.json",
        "research/reports/phase28/transfer_matrix.json",
        "research/reports/phase28/statistical_report.json",
        "research/REPRODUCIBILITY_MANIFEST.json",
        "research/RELEASE_PROVENANCE.json",
        "uv.lock",
        "pyproject.toml",
        "frontend/package-lock.json",
    ]
    frozen_hashes: dict[str, dict[str, Any]] = {}
    for rel in baseline_artifacts:
        p = Path(rel)
        if p.exists():
            frozen_hashes[rel] = {
                "sha256_full_64": _sha256_file(p),
                "size_bytes": p.stat().st_size,
            }

    # Summarize v3.0.0 Phase 28 row counts & headline metrics for later side-by-side comparison
    p28_matrix = json.loads(Path("research/reports/phase28/transfer_matrix.json").read_text(encoding="utf-8"))
    p28_summary: dict[str, Any] = {
        "benchmark_id": p28_matrix["benchmark_id"],
        "n_bootstrap_resamples": p28_matrix["n_bootstrap_resamples"],
        "loaded_rows_by_dataset": {k: v["loaded_rows"] for k, v in p28_matrix["datasets"].items()},
        "total_loaded_rows_v3_0_0": sum(v["loaded_rows"] for v in p28_matrix["datasets"].values()),
        "total_disjoint_test_rows_v3_0_0": sum(p["n_target_test_disjoint"] for p in p28_matrix["transfer_matrix"]),
        "directions": {},
    }
    for row in p28_matrix["transfer_matrix"]:
        p28_summary["directions"][row["pair"]] = {
            "n_target_adapt": row["n_target_adapt_unlabeled"],
            "n_target_test": row["n_target_test_disjoint"],
            "methods": {
                m["method"]: {
                    "roc_auc": m["exact_full_test_roc_auc"],
                    "pr_auc": m["exact_full_test_pr_auc"],
                    "f1": m["operating_point"]["f1"],
                    "fpr": m["operating_point"]["fpr"],
                    "recall": m["operating_point"]["recall"],
                    "zero_pos": m["zero_positive_predictions_warning"],
                }
                for m in row["methods"]
            },
        }

    raw_files = [
        "research/datasets/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "research/datasets/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        "research/datasets/raw/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "research/datasets/raw/UNSW_NB15_training-set.csv",
        "research/datasets/raw/TON_IoT_train_test_network.csv",
        "research/datasets/raw/NSL_KDD_test.csv",
    ]
    raw_hashes = {
        rel: {"sha256_full_64": _sha256_file(Path(rel)), "size_bytes": Path(rel).stat().st_size}
        for rel in raw_files
        if Path(rel).exists()
    }

    freeze = {
        "freeze_schema": "vigilia.phase31.baseline_freeze.v1",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "baseline_tag": "v3.0.0",
        "baseline_tag_commit_sha": tag_sha,
        "head_commit_at_freeze": git_sha,
        "preservation_policy": (
            "Historical v3.0.0 Phase 28 artifacts in research/reports/phase28/ remain unmodified; "
            "all Phase 31 full-row (1,124,023-flow) outputs are written exclusively to research/phase31/outputs/."
        ),
        "frozen_artifacts": frozen_hashes,
        "raw_dataset_hashes": raw_hashes,
        "v3_0_0_phase28_baseline_summary": p28_summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    return freeze


if __name__ == "__main__":
    rep = freeze_v3_baseline()
    print(
        f"Froze v3.0.0 baseline (commit={rep['baseline_tag_commit_sha'][:12]}, "
        f"v3.0.0_loaded={rep['v3_0_0_phase28_baseline_summary']['total_loaded_rows_v3_0_0']:,}, "
        f"raw_files={len(rep['raw_dataset_hashes'])})"
    )
