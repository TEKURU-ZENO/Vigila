"""Phase 31 automated verification suite: baseline freeze, literature corrections, 1.12M accounting, and stats."""

from __future__ import annotations

import json
from pathlib import Path

from research.phase31.data_audit.provenance import sha256_file
from research.phase31.literature_registry.doi_verifier import verify_literature_registry
from research.phase31.validation.validate_data import validate_phase31_data
from research.phase31.validation.validate_metrics import validate_phase31_metrics
from research.phase31.validation.validate_protocol import validate_phase31_protocol


def test_v3_0_0_phase28_baseline_preserved_untouched() -> None:
    freeze_path = Path("research/phase31/outputs/manifests/v3_0_0_baseline_freeze.json")
    assert freeze_path.exists()
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    assert freeze["baseline_tag"] == "v3.0.0"
    for rel in (
        "research/reports/phase28/full_capture_report.json",
        "research/reports/phase28/transfer_matrix.json",
        "research/reports/phase28/statistical_report.json",
    ):
        expected = freeze["frozen_artifacts"][rel]["sha256_full_64"]
        assert sha256_file(Path(rel)) == expected, f"Historical v3.0.0 artifact modified: {rel}"


def test_phase31_literature_registry_p01_corrected_and_p02_excluded() -> None:
    ok, errs, summ = verify_literature_registry()
    assert ok, f"Literature registry errors: {errs}"
    assert summ["verified_from_paper"] >= 4
    assert summ["excluded_unverified_doi"] == 1


def test_phase31_data_accounting_uses_100pct_of_1_12m_rows() -> None:
    ok, errs = validate_phase31_data()
    assert ok, f"Data accounting errors: {errs}"


def test_phase31_protocol_and_replications_valid() -> None:
    ok, errs = validate_phase31_protocol()
    assert ok, f"Protocol errors: {errs}"
    idx = json.loads(Path("research/phase31/outputs/extension/unified_experiments_index.json").read_text(encoding="utf-8"))
    tracks = {e["track"] for e in idx["experiments"]}
    assert tracks == {"xenids_replication", "five_uda_canonical_replication", "unified_extension"}
    methods = {e["adaptation_method"] for e in idx["experiments"] if e["track"] == "unified_extension"}
    assert {"tca_hgb", "jda_hgb", "di_nids_dann_osvm", "coral_hgb", "subspace_alignment_hgb", "dann_grl_nn"}.issubset(
        methods
    )


def test_phase31_statistical_and_operational_recomputation_valid() -> None:
    ok, errs = validate_phase31_metrics()
    assert ok, f"Metrics validation errors: {errs}"
    rep = json.loads(
        Path("research/phase31/outputs/statistics/phase31_validated_statistics.json").read_text(encoding="utf-8")
    )
    assert len(rep["paired_significance_tests"]) == 36
    assert "baseline_v3_0_0_vs_phase31_full_row_comparison" in rep
