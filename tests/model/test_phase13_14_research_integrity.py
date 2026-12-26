"""Phase 13-14 Tests: Bootstrap CIs, Holm-Bonferroni, Operating Points, Dedup Audit, and UDA (CORAL/DANN)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from backend.detection.contract import PredictionRecord
from backend.detection.domain_adaptation.methods import CORALAligner, DANNDetector
from backend.detection.domain_adaptation.ontology import (
    FEATURE_COMPATIBILITY_MATRIX,
    FeatureCompatibility,
    compatible_feature_intersection,
)
from backend.feature_engine.datasets.loaders import DatasetLoader
from research.evaluation.bootstrap.resampling import (
    apply_holm_bonferroni,
    grouped_bootstrap_metric,
    paired_bootstrap_compare,
    stratified_bootstrap_metrics,
)
from research.evaluation.operating_points.thresholds import (
    diagnose_score_orientation,
    evaluate_operating_point,
    select_validation_threshold,
)


def test_stratified_and_grouped_bootstrap_ci_and_holm_bonferroni() -> None:
    rng = np.random.default_rng(7)
    y = np.array([0] * 80 + [1] * 40, dtype=int)
    scores_good = np.clip(y * 0.65 + rng.normal(0.2, 0.15, size=len(y)), 0.01, 0.99)
    scores_weak = np.clip(y * 0.15 + rng.normal(0.4, 0.20, size=len(y)), 0.01, 0.99)
    groups = np.repeat(np.arange(12), 10)

    strat = stratified_bootstrap_metrics(y, scores_good, threshold=0.5, n_resamples=300, seed=42)
    assert strat["roc_auc"].ci_low <= strat["roc_auc"].point <= strat["roc_auc"].ci_high
    assert strat["pr_auc"].point > 0.80

    grp = grouped_bootstrap_metric(y, scores_good, groups, roc_auc_score, n_resamples=200, seed=42)
    assert grp.method == "grouped_block"
    assert grp.ci_low <= grp.ci_high

    t1 = paired_bootstrap_compare(
        y, scores_good, scores_weak, model_a="good", model_b="weak", metric_name="pr_auc", n_resamples=300, seed=42
    )
    t2 = paired_bootstrap_compare(
        y, scores_good, scores_good, model_a="good", model_b="good", metric_name="pr_auc", n_resamples=300, seed=42
    )
    corrected = apply_holm_bonferroni([t1, t2], alpha=0.05)
    assert corrected[0].significant_alpha_005 is True
    assert corrected[1].significant_alpha_005 is False
    assert corrected[1].adjusted_p_value >= corrected[1].p_value_two_sided


def test_operating_point_and_below_chance_orientation_diagnostic() -> None:
    y = np.array([0] * 60 + [1] * 40, dtype=int)
    # Deliberately inverted scores (diagnostic MUST flag below_chance_detected without mutating scores)
    inverted = np.where(y == 1, 0.20, 0.80)
    diag = diagnose_score_orientation(y, inverted)
    assert diag.below_chance_detected is True
    assert diag.roc_auc_original < 0.5
    assert diag.roc_auc_inverted_diagnostic > 0.9
    assert "DO NOT INVERT" in diag.diagnostic_note

    good = np.where(y == 1, 0.85, 0.15)
    thr = select_validation_threshold(y, good, max_fpr=0.05)
    op = evaluate_operating_point(y, good, frozen_threshold=thr, selection_criterion="val_max_recall_at_fpr<=0.05")
    assert op.recall == 1.0
    assert op.fpr == 0.0
    assert op.alerts_per_million_flows > 0


def test_dataset_loader_dedup_modes_and_manifest_scale_tiers() -> None:
    manifest_path = Path("research/datasets/real/real_datasets_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, meta in manifest["curated_real_benchmarks"].items():
        assert meta["scale_tier"] in {"SMALL_SUBSET", "MEDIUM_SUBSET", "FULL_DATASET"}, name
        assert 0.0 < float(meta["fraction_of_source"]) <= 1.0
        assert meta["license"]
        assert meta["landing_url"].startswith("https://")

    unsw_path = Path("research/datasets/real/unsw_nb15_real.csv.gz")
    raw_preserved = DatasetLoader.load_csv("unsw_nb15", unsw_path, dedup_mode="raw_preserve_repeats")
    deduped = DatasetLoader.load_csv("unsw_nb15", unsw_path, dedup_mode="exact_feature_dedup")
    assert raw_preserved.quality_report.dedup_mode == "raw_preserve_repeats"
    assert raw_preserved.quality_report.duplicate_rows_removed == 0
    assert deduped.quality_report.dedup_mode == "exact_feature_dedup"
    assert deduped.quality_report.duplicate_rows_removed > 0
    assert len(deduped.quality_report.dedup_key_columns) > 0
    assert deduped.quality_report.class_distribution_before


def test_feature_ontology_and_unsupervised_coral_dann_and_prediction_contract() -> None:
    direct = compatible_feature_intersection("cicids2017", "nsl_kdd", include_transformable=False)
    assert "bytes_sent" in direct
    assert "dst_port_bucket" not in direct  # NSL-KDD lacks destination port

    assert FEATURE_COMPATIBILITY_MATRIX["cicids2017"]["bytes_sent"] == FeatureCompatibility.DIRECTLY_COMPATIBLE
    assert FEATURE_COMPATIBILITY_MATRIX["cicids2017"]["duration_sec"] == FeatureCompatibility.TRANSFORMABLE
    assert FEATURE_COMPATIBILITY_MATRIX["nsl_kdd"]["dst_port_bucket"] == FeatureCompatibility.UNAVAILABLE

    rng = np.random.default_rng(123)
    x_src = rng.normal(0.0, 1.0, size=(120, 6))
    y_src = (x_src[:, 0] + x_src[:, 1] > 0.3).astype(int)
    x_tgt_unlabeled = rng.normal(2.5, 1.8, size=(100, 6))

    coral = CORALAligner(reg_lambda=0.05).fit(x_src, x_tgt_unlabeled)
    x_aligned = coral.transform_source(x_src)
    assert x_aligned.shape == x_src.shape
    # Aligned source mean should match unlabeled target mean closely
    assert np.allclose(x_aligned.mean(axis=0), x_tgt_unlabeled.mean(axis=0), atol=1e-4)

    dann = DANNDetector(epochs=6, seed=42).fit(x_src, y_src, x_tgt_unlabeled)
    probs = dann.predict_proba(x_tgt_unlabeled)
    assert probs.shape == (len(x_tgt_unlabeled),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    rec = PredictionRecord(
        raw_score=0.72,
        calibrated_score=0.68,
        decision_threshold=0.50,
        predicted_label="MALICIOUS",
        abstention_reason=None,
        model_version="v2.0.0",
    )
    assert rec.to_dict()["raw_score"] == 0.72
    assert rec.to_dict()["calibrated_score"] == 0.68
    with pytest.raises(ValueError):
        DatasetLoader.load_csv("unsw_nb15", Path("research/datasets/real/unsw_nb15_real.csv.gz"), dedup_mode="invalid")
