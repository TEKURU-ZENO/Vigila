"""Phase 31 Closure tests: calibration ablation, dedup sensitivity, XeNIDS single-source, 12 pairs, NASim long-horizon."""

from __future__ import annotations

import json
import re
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def test_prediction_archive_manifest_present_and_complete() -> None:
    p = Path("research/phase31/outputs/manifests/prediction_archive_manifest.json")
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["prediction_file_count"] == 100
    assert len(data["files"]) == 100
    for f in data["files"]:
        assert SHA256_RE.match(f["sha256_full_64"])


def test_phase31_closure_extensions_artifact_complete() -> None:
    p = Path("research/phase31/outputs/extension/phase31_closure_extensions.json")
    assert p.exists()
    rep = json.loads(p.read_text(encoding="utf-8"))
    assert rep["is_synthetic"] is False
    assert rep["total_loaded_rows"] == 1_124_023
    assert len(rep["validation_only_calibration_ablation"]) == 4
    assert len(rep["duplicate_sensitivity_ablation"]) == 4
    assert len(rep["xenids_single_source_replication"]) == 12
    assert len(rep["all_12_directed_cross_dataset_matrix"]) == 12
    for cal in rep["validation_only_calibration_ablation"]:
        assert cal["source_validation_only"] is True
        assert cal["target_labels_used"] is False


def test_nasim_long_horizon_report_complete_and_safe() -> None:
    p = Path("research/reports/phase29/nasim_long_horizon_report.json")
    assert p.exists()
    rep = json.loads(p.read_text(encoding="utf-8"))
    assert rep["is_synthetic"] is True
    assert rep["shield_hard_invariant_violations_total"] == 0
    assert len(rep["paired_vs_rule_based_holm_bonferroni"]) == 9
    for t in rep["paired_vs_rule_based_holm_bonferroni"]:
        assert t["p_value_two_sided"] > 0.0
        assert t["adjusted_p_value"] > 0.0
