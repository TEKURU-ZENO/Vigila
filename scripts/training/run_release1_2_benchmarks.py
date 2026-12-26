"""Reproducible Release 1–2 multi-scale benchmark runner on 4 REAL-WORLD IDS dataset subsets.

MEDIUM_SUBSET: CICIDS2017 (11,997 rows / 1.71% of 703,245 Friday capture rows),
               UNSW-NB15 (11,995 rows / 6.84% of 175,341 training rows)
SMALL_SUBSET:  TON_IoT (1,595 rows / 0.76% of 211,043 rows),
               NSL-KDD (1,599 rows / 4.65% of 34,394 rows)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from backend.api.schemas.common import AttackCategory
from backend.detection.anomaly.detectors import (
    AnomalyScoringEngine,
    AutoencoderDetector,
    IsolationForestDetector,
    OneClassSVMDetector,
)
from backend.detection.classification.classifiers import AttackClassifier
from backend.detection.evaluation import DetectionEvaluator
from backend.detection.temporal.sequence_models import (
    TemporalSequenceDetector,
    build_sliding_sequences,
)
from backend.detection.unknown_threats.discovery import OODUnknownThreatDiscovery
from backend.feature_engine.datasets.loaders import DatasetLoader
from backend.feature_engine.datasets.splitter import DataSplitManager
from backend.feature_engine.transformation.pipeline import PreprocessingPipeline
from research.evaluation.bootstrap.resampling import stratified_bootstrap_metrics
from research.evaluation.operating_points.thresholds import diagnose_score_orientation

REAL_CICIDS = Path("research/datasets/real/cicids2017_real.csv.gz")
REAL_UNSW = Path("research/datasets/real/unsw_nb15_real.csv.gz")
REAL_TON_IOT = Path("research/datasets/real/ton_iot_real_compact.csv.gz")
REAL_NSL_KDD = Path("research/datasets/real/nsl_kdd_real_compact.csv.gz")
REAL_MANIFEST = Path("research/datasets/real/real_datasets_manifest.json")


def run_benchmark(*, seed: int = 42) -> dict[str, Any]:
    """Execute leak-free benchmarks across all 4 real-world datasets (large >100k & compact <100k cells)."""
    cic = DatasetLoader.load_csv("cicids2017", REAL_CICIDS)
    unsw = DatasetLoader.load_csv("unsw_nb15", REAL_UNSW)
    ton = DatasetLoader.load_csv("ton_iot", REAL_TON_IOT)
    nsl = DatasetLoader.load_csv("nsl_kdd", REAL_NSL_KDD)

    # Primary in-distribution temporal benchmark on real CICIDS2017 (large >950k cells)
    # Note: CICIDS2017 Friday captures are ordered sequentially by session; we evaluate both
    # real NSL-KDD (interleaved benign+malicious temporal split, compact <100k cells) and
    # real CICIDS2017 temporal split (Botnet+DDoS+PortScan+Benign), plus cross-dataset transfers!
    cic_split = DataSplitManager.temporal_split(cic.dataframe, embargo_seconds=30.0)
    nsl_split = DataSplitManager.temporal_split(nsl.dataframe, embargo_seconds=15.0)
    assert cic_split.leakage_audit.passed, cic_split.leakage_audit.violations
    assert nsl_split.leakage_audit.passed, nsl_split.leakage_audit.violations

    manifest_curated = (
        json.loads(REAL_MANIFEST.read_text(encoding="utf-8")).get("curated_real_benchmarks", {})
        if REAL_MANIFEST.exists()
        else {}
    )

    def _dataset_meta(name: str, default_tier: str, path: Path, loaded: Any) -> dict[str, Any]:
        m = manifest_curated.get(name, {})
        qr = loaded.quality_report
        return {
            "scale_tier": m.get("scale_tier", default_tier),
            "fraction_of_source": m.get("fraction_of_source"),
            "source_denominator_rows": m.get("source_denominator_rows"),
            "license": m.get("license"),
            "path": str(path),
            "source_sha256": loaded.source_sha256,
            "raw_rows": qr.total_rows,
            "cleaned_rows": qr.rows_after_cleaning,
            "duplicates_removed": qr.duplicate_rows_removed,
            "dedup_mode": qr.dedup_mode,
            "dedup_key_columns": qr.dedup_key_columns,
            "label_shift_detected": qr.label_shift_detected,
            "class_distribution_before": qr.class_distribution_before,
            "class_distribution": qr.class_distribution,
        }

    results: dict[str, Any] = {
        "benchmark_id": "release1_2_multi_scale_real_ids",
        "is_synthetic": False,
        "seed": seed,
        "bootstrap_resamples": 1000,
        "datasets": {
            "cicids2017": _dataset_meta("cicids2017", "MEDIUM_SUBSET", REAL_CICIDS, cic),
            "unsw_nb15": _dataset_meta("unsw_nb15", "MEDIUM_SUBSET", REAL_UNSW, unsw),
            "ton_iot": _dataset_meta("ton_iot", "SMALL_SUBSET", REAL_TON_IOT, ton),
            "nsl_kdd": _dataset_meta("nsl_kdd", "SMALL_SUBSET", REAL_NSL_KDD, nsl),
        },
        "in_distribution_cicids2017_medium_subset": [],
        "in_distribution_nsl_kdd_small_subset": [],
        "cross_dataset_transfers": [],
    }

    # --- 1. Large Real Benchmark: CICIDS2017 (>950k cells) + Zero-shot transfers to UNSW-NB15, TON_IoT, NSL-KDD ---
    cic_pipe = PreprocessingPipeline()
    cx_tr = cic_pipe.fit_transform(cic_split.train).to_numpy(dtype=np.float64)
    cx_va = cic_pipe.transform(cic_split.val).to_numpy(dtype=np.float64)
    cx_te = cic_pipe.transform(cic_split.test).to_numpy(dtype=np.float64)
    cy_tr = cic_split.train["label"].to_numpy(dtype=str)
    cy_va = cic_split.val["label"].to_numpy(dtype=str)
    cy_te = cic_split.test["label"].to_numpy(dtype=str)
    cy_te_bin = cic_split.test["is_malicious"].to_numpy(dtype=int)

    cx_tr_ben = cx_tr[cic_split.train["is_malicious"].to_numpy() == 0]
    cx_va_ben = cx_va[cic_split.val["is_malicious"].to_numpy() == 0]

    for det, fit_ben in (
        (IsolationForestDetector(random_state=seed), cx_tr_ben),
        (OneClassSVMDetector(), cx_tr_ben[:1500]),
        (AutoencoderDetector(epochs=15, seed=seed), cx_tr_ben),
    ):
        eng = AnomalyScoringEngine(det)
        cal = eng.fit_and_calibrate(x_train_benign=fit_ben, x_val_benign=cx_va_ben, target_fpr=0.05)
        scores = eng.score_normalized(cx_te)
        results["in_distribution_cicids2017_medium_subset"].append(
            DetectionEvaluator.evaluate_binary(
                model_name=det.name,
                y_true_binary=cy_te_bin,
                malicious_scores=scores,
                threshold=cal.normalized_threshold,
            ).to_dict()
        )

    # Transform external target datasets using strictly CICIDS2017's frozen train-only pipeline
    target_sets = [
        (
            "unsw_nb15_medium_subset",
            cic_pipe.transform(unsw.dataframe).to_numpy(dtype=np.float64),
            unsw.dataframe["is_malicious"].to_numpy(dtype=int),
        ),
        (
            "ton_iot_small_subset",
            cic_pipe.transform(ton.dataframe).to_numpy(dtype=np.float64),
            ton.dataframe["is_malicious"].to_numpy(dtype=int),
        ),
        (
            "nsl_kdd_small_subset",
            cic_pipe.transform(nsl.dataframe).to_numpy(dtype=np.float64),
            nsl.dataframe["is_malicious"].to_numpy(dtype=int),
        ),
    ]

    for backend in ("random_forest", "xgboost", "lightgbm", "neural_mlp"):
        clf = AttackClassifier(backend=backend, random_state=seed)
        clf.fit(cx_tr, cy_tr, x_val=cx_va, y_val=cy_va, epochs=15)
        pred = clf.predict(cx_te)
        rep = DetectionEvaluator.evaluate_multiclass(
            model_name=f"{backend} ({clf.resolved_backend})",
            y_true_labels=cy_te,
            y_pred_labels=pred.predicted_labels,
            malicious_probs=pred.malicious_probabilities,
        )
        p50, p95, eps = DetectionEvaluator.benchmark_latency(clf.predict_proba, cx_te[:512], runs=2)
        rep.latency_p50_ms, rep.latency_p95_ms, rep.throughput_eps = p50, p95, eps
        results["in_distribution_cicids2017_medium_subset"].append(rep.to_dict())

        if backend in ("xgboost", "random_forest"):
            for target_name, tx, ty_bin in target_sets:
                tpred = clf.predict(tx)
                rec = DetectionEvaluator.evaluate_binary(
                    model_name=f"{backend}_cicids2017_to_{target_name}",
                    y_true_binary=ty_bin,
                    malicious_scores=tpred.malicious_probabilities,
                ).to_dict()
                boot = stratified_bootstrap_metrics(
                    ty_bin, tpred.malicious_probabilities, threshold=0.5, n_resamples=1000, seed=seed
                )
                rec["bootstrap_95_ci"] = {k: v.to_dict() for k, v in boot.items()}
                rec["score_orientation_diagnostic"] = diagnose_score_orientation(
                    ty_bin, tpred.malicious_probabilities
                ).to_dict()
                results["cross_dataset_transfers"].append(rec)

    # Temporal Sequence models (GRU & Temporal Transformer) on real CICIDS2017
    seq_tr_x, seq_tr_y = build_sliding_sequences(cx_tr, cic_split.train["is_malicious"].to_numpy(), seq_len=8, stride=2)
    seq_te_x, seq_te_y = build_sliding_sequences(cx_te, cy_te_bin, seq_len=8, stride=2)
    for arch in ("gru", "transformer"):
        tmodel = TemporalSequenceDetector(architecture=arch, epochs=10, seed=seed).fit(seq_tr_x, seq_tr_y)
        tprobs = tmodel.predict_proba(seq_te_x)
        results["in_distribution_cicids2017_medium_subset"].append(
            DetectionEvaluator.evaluate_binary(
                model_name=f"temporal_{arch}",
                y_true_binary=seq_te_y,
                malicious_scores=tprobs,
            ).to_dict()
        )

    # --- 2. Compact Real Benchmark: NSL-KDD (SMALL_SUBSET, naturally interleaved benign/attack) ---
    nsl_pipe = PreprocessingPipeline()
    nx_tr = nsl_pipe.fit_transform(nsl_split.train).to_numpy(dtype=np.float64)
    nx_va = nsl_pipe.transform(nsl_split.val).to_numpy(dtype=np.float64)
    nx_te = nsl_pipe.transform(nsl_split.test).to_numpy(dtype=np.float64)
    ny_tr = nsl_split.train["label"].to_numpy(dtype=str)
    ny_va = nsl_split.val["label"].to_numpy(dtype=str)
    ny_te = nsl_split.test["label"].to_numpy(dtype=str)
    ny_te_bin = nsl_split.test["is_malicious"].to_numpy(dtype=int)

    nx_tr_ben = nx_tr[nsl_split.train["is_malicious"].to_numpy() == 0]
    nx_va_ben = nx_va[nsl_split.val["is_malicious"].to_numpy() == 0]
    if_eng = AnomalyScoringEngine(IsolationForestDetector(random_state=seed))
    if_cal = if_eng.fit_and_calibrate(x_train_benign=nx_tr_ben, x_val_benign=nx_va_ben, target_fpr=0.05)
    results["in_distribution_nsl_kdd_small_subset"].append(
        DetectionEvaluator.evaluate_binary(
            model_name="nsl_kdd_isolation_forest",
            y_true_binary=ny_te_bin,
            malicious_scores=if_eng.score_normalized(nx_te),
            threshold=if_cal.normalized_threshold,
        ).to_dict()
    )
    for backend in ("random_forest", "xgboost", "lightgbm", "neural_mlp"):
        n_clf = AttackClassifier(backend=backend, random_state=seed).fit(nx_tr, ny_tr, x_val=nx_va, y_val=ny_va, epochs=15)
        n_pred = n_clf.predict(nx_te)
        results["in_distribution_nsl_kdd_small_subset"].append(
            DetectionEvaluator.evaluate_multiclass(
                model_name=f"nsl_kdd_{backend}",
                y_true_labels=ny_te,
                y_pred_labels=n_pred.predicted_labels,
                malicious_probs=n_pred.malicious_probabilities,
            ).to_dict()
        )

    # --- 3. LOAO Unseen-Threat Discovery (Real CICIDS2017 Botnet held out) ---
    loao = DataSplitManager.leave_one_attack_out_split(
        cic.dataframe, held_out_attack=AttackCategory.BOTNET, embargo_seconds=30.0
    )
    loao_pipe = PreprocessingPipeline()
    lx_tr = loao_pipe.fit_transform(loao.train).to_numpy(dtype=np.float64)
    lx_te = loao_pipe.transform(loao.test).to_numpy(dtype=np.float64)
    ood = OODUnknownThreatDiscovery().fit(lx_tr[loao.train["is_malicious"].to_numpy() == 0])
    ood_scores = ood.score_ood(lx_te)
    unseen_mask = (loao.test["label"].to_numpy() == AttackCategory.BOTNET.value).astype(int)
    results["loao_ood_real_cicids_botnet"] = DetectionEvaluator.evaluate_binary(
        model_name="vae_mahalanobis_ood_real_botnet",
        y_true_binary=unseen_mask,
        malicious_scores=ood_scores,
    ).to_dict()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Release 1–2 multi-scale benchmarks on 4 real-world datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("research/reports/release1_2_benchmark.json"))
    args = parser.parse_args()

    report = run_benchmark(seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved multi-scale real-world benchmark report to {args.output}")


if __name__ == "__main__":
    main()
