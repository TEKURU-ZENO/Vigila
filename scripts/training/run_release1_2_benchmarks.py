"""Reproducible Release 1 & Release 2 benchmark runner (Phases 4, 5, and 6 ablations)."""

from __future__ import annotations

import json
import tempfile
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
from scripts.dataset.generate_synthetic_datasets import (
    generate_cicids2017_csv,
    generate_unsw_nb15_csv,
)


def run_benchmark(*, seed: int = 42) -> dict[str, Any]:
    """Execute leak-free benchmarks across anomaly, supervised, temporal, OOD, and cross-dataset regimes."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cic_csv = generate_cicids2017_csv(tmp_dir / "cicids2017.csv", n_rows=450, seed=seed)
        unsw_csv = generate_unsw_nb15_csv(tmp_dir / "unsw_nb15.csv", n_rows=260, seed=seed + 95)

        cic = DatasetLoader.load_csv("cicids2017", cic_csv)
        unsw = DatasetLoader.load_csv("unsw_nb15", unsw_csv)
        split = DataSplitManager.temporal_split(cic.dataframe, embargo_seconds=45.0)
        assert split.leakage_audit.passed

        pipe = PreprocessingPipeline()
        x_tr = pipe.fit_transform(split.train).to_numpy(dtype=np.float64)
        x_va = pipe.transform(split.val).to_numpy(dtype=np.float64)
        x_te = pipe.transform(split.test).to_numpy(dtype=np.float64)
        x_unsw = pipe.transform(unsw.dataframe).to_numpy(dtype=np.float64)

        y_tr = split.train["label"].to_numpy(dtype=str)
        y_va = split.val["label"].to_numpy(dtype=str)
        y_te = split.test["label"].to_numpy(dtype=str)
        y_te_bin = split.test["is_malicious"].to_numpy(dtype=int)
        y_unsw_bin = unsw.dataframe["is_malicious"].to_numpy(dtype=int)

        tr_benign = x_tr[split.train["is_malicious"].to_numpy() == 0]
        va_benign = x_va[split.val["is_malicious"].to_numpy() == 0]

        results: dict[str, Any] = {"seed": seed, "in_distribution": [], "cross_dataset": []}

        # Phase 4A: Anomaly baselines
        for det in (
            IsolationForestDetector(random_state=seed),
            OneClassSVMDetector(),
            AutoencoderDetector(epochs=15, seed=seed),
        ):
            engine = AnomalyScoringEngine(det)
            cal = engine.fit_and_calibrate(x_train_benign=tr_benign, x_val_benign=va_benign, target_fpr=0.05)
            scores = engine.score_normalized(x_te)
            rep = DetectionEvaluator.evaluate_binary(
                model_name=det.name,
                y_true_binary=y_te_bin,
                malicious_scores=scores,
                threshold=cal.normalized_threshold,
            )
            results["in_distribution"].append(rep.to_dict())

        # Phase 4B: Supervised baselines + Cross-dataset transfer (R1)
        for backend in ("random_forest", "xgboost", "lightgbm", "neural_mlp"):
            clf = AttackClassifier(backend=backend, random_state=seed)
            clf.fit(x_tr, y_tr, x_val=x_va, y_val=y_va, epochs=15)
            pred_te = clf.predict(x_te)
            rep_te = DetectionEvaluator.evaluate_multiclass(
                model_name=f"{backend} ({clf.resolved_backend})",
                y_true_labels=y_te,
                y_pred_labels=pred_te.predicted_labels,
                malicious_probs=pred_te.malicious_probabilities,
            )
            p50, p95, eps = DetectionEvaluator.benchmark_latency(clf.predict_proba, x_te, runs=2)
            rep_te.latency_p50_ms, rep_te.latency_p95_ms, rep_te.throughput_eps = p50, p95, eps
            results["in_distribution"].append(rep_te.to_dict())

            pred_cross = clf.predict(x_unsw)
            rep_cross = DetectionEvaluator.evaluate_binary(
                model_name=f"{backend}_to_unsw",
                y_true_binary=y_unsw_bin,
                malicious_scores=pred_cross.malicious_probabilities,
            )
            results["cross_dataset"].append(rep_cross.to_dict())

        # Phase 5: Temporal Sequence Detectors (GRU & Temporal Transformer)
        seq_tr_x, seq_tr_y = build_sliding_sequences(x_tr, split.train["is_malicious"].to_numpy(), seq_len=6)
        seq_te_x, seq_te_y = build_sliding_sequences(x_te, y_te_bin, seq_len=6)
        for arch in ("gru", "transformer"):
            tmodel = TemporalSequenceDetector(architecture=arch, epochs=12, seed=seed).fit(seq_tr_x, seq_tr_y)
            tprobs = tmodel.predict_proba(seq_te_x)
            results["in_distribution"].append(
                DetectionEvaluator.evaluate_binary(
                    model_name=f"temporal_{arch}",
                    y_true_binary=seq_te_y,
                    malicious_scores=tprobs,
                ).to_dict()
            )

        # Phase 5: LOAO Unseen-Threat Discovery (OOD)
        loao = DataSplitManager.leave_one_attack_out_split(
            cic.dataframe, held_out_attack=AttackCategory.BOTNET, embargo_seconds=30.0
        )
        loao_pipe = PreprocessingPipeline()
        lx_tr = loao_pipe.fit_transform(loao.train).to_numpy(dtype=np.float64)
        lx_te = loao_pipe.transform(loao.test).to_numpy(dtype=np.float64)
        ood = OODUnknownThreatDiscovery().fit(lx_tr[loao.train["is_malicious"].to_numpy() == 0])
        ood_scores = ood.score_ood(lx_te)
        unseen_mask = (loao.test["label"].to_numpy() == AttackCategory.BOTNET.value).astype(int)
        results["loao_ood_unseen_botnet"] = DetectionEvaluator.evaluate_binary(
            model_name="vae_mahalanobis_ood_loao",
            y_true_binary=unseen_mask,
            malicious_scores=ood_scores,
        ).to_dict()

        return results


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, indent=2))
