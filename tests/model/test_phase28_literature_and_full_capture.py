"""Phase 28 tests: Literature matrix provenance, 1.12M full-capture audit, and 15-comparator matrix."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def test_literature_matrix_and_related_work_present_and_labeled() -> None:
    csv_path = Path("research/literature/ids_generalization_matrix.csv")
    md_path = Path("research/literature/RELATED_WORK.md")
    assert csv_path.exists()
    assert md_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 6
    valid_labels = {"VERIFIED_FROM_PAPER", "REPORTED_BY_AUTHORS", "NOT_REPORTED", "EXCLUDED_UNVERIFIED_DOI"}
    for row in rows:
        assert row["evidence_status"] in valid_labels
        assert row["doi_or_url"].startswith("http")


def test_phase28_full_capture_report_covers_all_cached_flows() -> None:
    rep_path = Path("research/reports/phase28/full_capture_report.json")
    assert rep_path.exists()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["is_synthetic"] is False
    captures = rep["captures"]
    assert len(captures) == 4
    total_raw = sum(ds["raw_preserve_repeats_rows"] for ds in captures.values())
    assert total_raw >= 1_124_000
    for ds in captures.values():
        assert ds["scale_tier"] == "FULL_DATASET"
        for fmeta in ds["files"]:
            assert SHA256_RE.match(fmeta["sha256_full_64"]), f"Truncated or invalid SHA-256: {fmeta}"


def test_phase28_transfer_matrix_integrity_and_statistical_hygiene() -> None:
    mat_path = Path("research/reports/phase28/transfer_matrix.json")
    stat_path = Path("research/reports/phase28/statistical_report.json")
    assert mat_path.exists()
    assert stat_path.exists()

    mat = json.loads(mat_path.read_text(encoding="utf-8"))
    assert mat["is_synthetic"] is False
    assert mat["n_bootstrap_resamples"] >= 1000
    assert len(mat["transfer_matrix"]) == 4

    for pair in mat["transfer_matrix"]:
        assert SHA256_RE.match(pair["adapt_row_id_sha256_full_64"])
        assert SHA256_RE.match(pair["test_row_id_sha256_full_64"])
        assert len(pair["methods"]) == 15
        for m in pair["methods"]:
            assert "zero_positive_predictions_warning" in m
            assert "balanced_accuracy" in m
            assert "mcc" in m
            if m["regime"] != "TARGET_SUPERVISED_UPPER_BOUND":
                assert m["target_labels_used_in_adaptation"] is False

    stats = json.loads(stat_path.read_text(encoding="utf-8"))
    for test in stats["paired_significance_tests"]:
        assert test["p_value_two_sided"] > 0.0, "Finite-sample bootstrap p-value must never be exact 0.0"
        assert test["adjusted_p_value"] > 0.0
