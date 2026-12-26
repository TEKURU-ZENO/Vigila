"""Phase 14 Experiment Runner: Zero-Shot vs Unsupervised Domain Adaptation (CORAL, DANN) with Bootstrap 95% CIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from backend.detection.domain_adaptation.methods import CORALAligner, DANNDetector
from backend.detection.domain_adaptation.ontology import compatible_feature_intersection
from backend.feature_engine.datasets.loaders import DatasetLoader
from backend.feature_engine.datasets.splitter import DataSplitManager
from backend.feature_engine.transformation.pipeline import PreprocessingPipeline
from research.evaluation.bootstrap.resampling import (
    apply_holm_bonferroni,
    paired_bootstrap_compare,
    stratified_bootstrap_metrics,
)
from research.evaluation.operating_points.thresholds import (
    diagnose_score_orientation,
    evaluate_operating_point,
    select_validation_threshold,
)

REAL_DATASETS: dict[str, Path] = {
    "cicids2017": Path("research/datasets/real/cicids2017_real.csv.gz"),
    "unsw_nb15": Path("research/datasets/real/unsw_nb15_real.csv.gz"),
    "ton_iot": Path("research/datasets/real/ton_iot_real_compact.csv.gz"),
    "nsl_kdd": Path("research/datasets/real/nsl_kdd_real_compact.csv.gz"),
}


def run_phase14_cross_domain_study(
    *,
    source_name: str = "cicids2017",
    target_names: tuple[str, ...] = ("unsw_nb15", "ton_iot", "nsl_kdd"),
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run controlled Zero-Shot vs UDA (CORAL, DANN) transfers with 2,000-resample bootstrap CIs."""
    src_loaded = DatasetLoader.load_csv(source_name, REAL_DATASETS[source_name])
    src_split = DataSplitManager.temporal_split(src_loaded.dataframe, embargo_seconds=30.0)
    assert src_split.leakage_audit.passed

    study: dict[str, Any] = {
        "benchmark_id": "phase14_cross_domain_generalization",
        "is_synthetic": False,
        "source_dataset": source_name,
        "n_bootstrap_resamples": n_bootstrap,
        "seed": seed,
        "transfers": [],
        "paired_significance_tests": [],
    }
    raw_paired_tests = []

    for tgt_name in target_names:
        tgt_loaded = DatasetLoader.load_csv(tgt_name, REAL_DATASETS[tgt_name])
        # Strictly split target into unlabeled adaptation half (NO LABELS USED) and held-out test half
        tgt_df = tgt_loaded.dataframe
        mid = len(tgt_df) // 2
        tgt_adapt_df = tgt_df.iloc[:mid].reset_index(drop=True)
        tgt_eval_df = tgt_df.iloc[mid:].reset_index(drop=True)
        # Ensure eval split has both classes; if block-ordered, evaluate on full target while strictly keeping labels unseen
        if len(np.unique(tgt_eval_df["is_malicious"].to_numpy())) < 2:
            tgt_eval_df = tgt_df.copy()

        compat_features = compatible_feature_intersection(source_name, tgt_name, include_transformable=True)
        direct_only = compatible_feature_intersection(source_name, tgt_name, include_transformable=False)

        pipe = PreprocessingPipeline(numeric_columns=compat_features, categorical_columns=["protocol_norm"])
        x_src_tr = pipe.fit_transform(src_split.train).to_numpy(dtype=np.float64)
        x_src_va = pipe.transform(src_split.val).to_numpy(dtype=np.float64)
        x_tgt_adapt = pipe.transform(tgt_adapt_df).to_numpy(dtype=np.float64)
        x_tgt_eval = pipe.transform(tgt_eval_df).to_numpy(dtype=np.float64)

        y_src_tr = src_split.train["is_malicious"].to_numpy(dtype=int)
        y_src_va = src_split.val["is_malicious"].to_numpy(dtype=int)
        y_tgt_eval = tgt_eval_df["is_malicious"].to_numpy(dtype=int)

        # Method 1: Zero-Shot Source-Only (no target data at all)
        src_clf = HistGradientBoostingClassifier(max_iter=120, random_state=seed, class_weight="balanced")
        src_clf.fit(x_src_tr, y_src_tr)
        val_scores_src = src_clf.predict_proba(x_src_va)[:, 1]
        thr_src = select_validation_threshold(y_src_va, val_scores_src, max_fpr=0.05)
        scores_zeroshot = src_clf.predict_proba(x_tgt_eval)[:, 1]

        # Method 2: Unsupervised Domain Adaptation — CORAL (unlabeled target features only!)
        coral = CORALAligner(reg_lambda=0.05).fit(x_src_tr, x_tgt_adapt)
        x_src_coral = coral.transform_source(x_src_tr)
        x_va_coral = coral.transform_source(x_src_va)
        coral_clf = HistGradientBoostingClassifier(max_iter=120, random_state=seed, class_weight="balanced")
        coral_clf.fit(x_src_coral, y_src_tr)
        thr_coral = select_validation_threshold(y_src_va, coral_clf.predict_proba(x_va_coral)[:, 1], max_fpr=0.05)
        scores_coral = coral_clf.predict_proba(x_tgt_eval)[:, 1]

        # Method 3: Unsupervised Domain Adaptation — PyTorch DANN (GRL, unlabeled target features only!)
        dann = DANNDetector(epochs=16, seed=seed).fit(x_src_tr, y_src_tr, x_tgt_adapt)
        thr_dann = select_validation_threshold(y_src_va, dann.predict_proba(x_src_va), max_fpr=0.05)
        scores_dann = dann.predict_proba(x_tgt_eval)

        method_results = []
        for regime, name, sc, thr in (
            ("ZERO_SHOT_DOMAIN_GENERALIZATION", "source_only_hgb", scores_zeroshot, thr_src),
            ("UNSUPERVISED_DOMAIN_ADAPTATION", "coral_hgb", scores_coral, thr_coral),
            ("UNSUPERVISED_DOMAIN_ADAPTATION", "dann_grl_nn", scores_dann, thr_dann),
        ):
            boot = stratified_bootstrap_metrics(y_tgt_eval, sc, threshold=thr, n_resamples=n_bootstrap, seed=seed)
            op = evaluate_operating_point(
                y_tgt_eval, sc, frozen_threshold=thr, selection_criterion="val_max_recall_at_fpr<=0.05"
            )
            orient = diagnose_score_orientation(y_tgt_eval, sc)
            method_results.append(
                {
                    "method": name,
                    "adaptation_regime": regime,
                    "target_labels_used_in_adaptation": False,
                    "operating_point": op.to_dict(),
                    "bootstrap_95_ci": {k: v.to_dict() for k, v in boot.items()},
                    "score_orientation_diagnostic": orient.to_dict(),
                }
            )

        # Paired bootstrap tests: CORAL vs Source-Only and DANN vs Source-Only (PR-AUC)
        raw_paired_tests.append(
            paired_bootstrap_compare(
                y_tgt_eval,
                scores_coral,
                scores_zeroshot,
                model_a=f"coral->{tgt_name}",
                model_b=f"source_only->{tgt_name}",
                metric_name="pr_auc",
                n_resamples=n_bootstrap,
                seed=seed,
            )
        )
        raw_paired_tests.append(
            paired_bootstrap_compare(
                y_tgt_eval,
                scores_dann,
                scores_zeroshot,
                model_a=f"dann->{tgt_name}",
                model_b=f"source_only->{tgt_name}",
                metric_name="pr_auc",
                n_resamples=n_bootstrap,
                seed=seed,
            )
        )

        study["transfers"].append(
            {
                "source": source_name,
                "target": tgt_name,
                "n_eval_samples": int(len(y_tgt_eval)),
                "n_eval_positives": int(np.sum(y_tgt_eval == 1)),
                "n_eval_negatives": int(np.sum(y_tgt_eval == 0)),
                "compatible_features": compat_features,
                "directly_compatible_only": direct_only,
                "methods": method_results,
            }
        )

    corrected = apply_holm_bonferroni(raw_paired_tests, alpha=0.05)
    study["paired_significance_tests"] = [t.to_dict() for t in corrected]
    return study


if __name__ == "__main__":
    report = run_phase14_cross_domain_study(n_bootstrap=2000, seed=42)
    out = Path("research/reports/phase14_cross_domain_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 14 cross-domain study to {out}")
