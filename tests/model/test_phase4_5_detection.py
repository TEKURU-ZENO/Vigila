"""Phase 4 & Phase 5 tests: Anomaly, Supervised, Calibration, Temporal, VAE/HDBSCAN OOD, XAI, Drift."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from backend.api.schemas.common import AttackCategory, SourceType
from backend.api.schemas.telemetry import EventProvenance, VigiliaEvent
from backend.detection.anomaly.detectors import (
    AnomalyScoringEngine,
    AutoencoderDetector,
    IsolationForestDetector,
    OneClassSVMDetector,
)
from backend.detection.classification.classifiers import AttackClassifier
from backend.detection.evaluation import DetectionEvaluator
from backend.detection.explainability.explainer import LocalFeatureExplainer
from backend.detection.orchestrator import DetectionOrchestrator
from backend.detection.temporal.sequence_models import (
    TemporalSequenceDetector,
    build_sliding_sequences,
)
from backend.detection.unknown_threats.discovery import OODUnknownThreatDiscovery
from backend.feature_engine.datasets.loaders import DatasetLoader
from backend.feature_engine.datasets.splitter import DataSplitManager
from backend.feature_engine.transformation.pipeline import PreprocessingPipeline
from backend.ingestion.kafka.pipeline import InMemoryKafkaBroker
from backend.ingestion.kafka.topics import KafkaTopic
from backend.monitoring.drift import DriftMonitor
from backend.storage.elasticsearch.client import ElasticsearchEventStore
from backend.storage.redis.client import RedisStateStore
from scripts.dataset.generate_synthetic_datasets import generate_cicids2017_csv


@pytest.mark.model
def test_phase4_anomaly_supervised_calibration_and_orchestrator(tmp_path: Path) -> None:
    csv_path = generate_cicids2017_csv(tmp_path / "cicids2017.csv", n_rows=320, seed=42)
    loaded = DatasetLoader.load_csv("cicids2017", csv_path)
    split = DataSplitManager.temporal_split(loaded.dataframe, embargo_seconds=45.0)
    assert split.leakage_audit.passed is True

    pipe = PreprocessingPipeline()
    x_tr = pipe.fit_transform(split.train).to_numpy(dtype=np.float64)
    x_va = pipe.transform(split.val).to_numpy(dtype=np.float64)
    x_te = pipe.transform(split.test).to_numpy(dtype=np.float64)
    assert pipe.state is not None
    feat_names = pipe.state.output_feature_names

    y_tr = split.train["label"].to_numpy(dtype=str)
    y_va = split.val["label"].to_numpy(dtype=str)
    y_te = split.test["label"].to_numpy(dtype=str)
    y_te_bin = split.test["is_malicious"].to_numpy(dtype=int)

    tr_benign = x_tr[split.train["is_malicious"].to_numpy() == 0]
    va_benign = x_va[split.val["is_malicious"].to_numpy() == 0]

    # 4A: Isolation Forest, One-Class SVM, PyTorch Autoencoder
    for detector in (
        IsolationForestDetector(n_estimators=50, random_state=42),
        OneClassSVMDetector(),
        AutoencoderDetector(epochs=10, seed=42),
    ):
        engine = AnomalyScoringEngine(detector)
        cal = engine.fit_and_calibrate(x_train_benign=tr_benign, x_val_benign=va_benign, target_fpr=0.05)
        scores = engine.score_normalized(x_te)
        assert scores.shape == (len(x_te),)
        assert float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0
        rep = DetectionEvaluator.evaluate_binary(
            model_name=detector.name,
            y_true_binary=y_te_bin,
            malicious_scores=scores,
            threshold=cal.normalized_threshold,
        )
        assert 0.0 <= rep.pr_auc_binary <= 1.0

    # 4B: Random Forest, XGBoost, LightGBM/HGB, PyTorch MLP + Temperature calibration
    xgb_clf = None
    for backend in ("random_forest", "xgboost", "lightgbm", "neural_mlp"):
        clf = AttackClassifier(backend=backend, random_state=42)
        clf.fit(x_tr, y_tr, x_val=x_va, y_val=y_va, epochs=12)
        pred = clf.predict(x_te)
        assert len(pred.predicted_labels) == len(x_te)
        assert clf.calibrator.temperature > 0.0
        rep = DetectionEvaluator.evaluate_multiclass(
            model_name=backend,
            y_true_labels=y_te,
            y_pred_labels=pred.predicted_labels,
            malicious_probs=pred.malicious_probabilities,
        )
        assert rep.ece is not None and 0.0 <= rep.ece <= 1.0
        assert rep.pr_auc_binary > 0.5
        if backend == "xgboost":
            xgb_clf = clf

    assert xgb_clf is not None

    # 4C: DetectionOrchestrator with XAI, Kafka security.alerts, and Redis alert dedup
    ae_engine = AnomalyScoringEngine(IsolationForestDetector(n_estimators=50, random_state=42))
    ae_engine.fit_and_calibrate(x_train_benign=tr_benign, x_val_benign=va_benign, target_fpr=0.05)
    explainer = LocalFeatureExplainer(feature_names=feat_names, reference_baseline=tr_benign)

    broker = InMemoryKafkaBroker()
    orch = DetectionOrchestrator(
        preprocessing_pipeline=pipe,
        anomaly_engine=ae_engine,
        classifier=xgb_clf,
        explainer=explainer,
        redis_store=RedisStateStore(force_memory=True),
        kafka_broker=broker,
        es_store=ElasticsearchEventStore(use_memory_fallback=True),
    )

    t0 = datetime(2026, 12, 26, 2, 0, 0, tzinfo=UTC)
    ddos_evt = VigiliaEvent(
        event_id="evt_ddos_0001",
        timestamp=t0,
        source_type=SourceType.NETWORK,
        event_type="connection",
        source_entity="198.51.100.44",
        destination_entity="web-prod-01",
        protocol="TCP",
        features={
            "duration_sec": 0.005,
            "bytes_sent": 250000,
            "bytes_received": 100,
            "packets_sent": 350,
            "packets_received": 1,
            "dst_port": 80,
        },
        provenance=EventProvenance(collector="zeek", source_event_id="z_ddos_1"),
    )
    ddos_evt_dup = ddos_evt.model_copy(update={"event_id": "evt_ddos_0002", "timestamp": t0 + timedelta(seconds=1)})
    summary = orch.evaluate_events([ddos_evt, ddos_evt_dup])
    assert summary.evaluated == 2
    assert summary.alerts_emitted == 1
    assert summary.deduplicated_alerts == 1
    assert broker.topic_count(KafkaTopic.SECURITY_ALERTS.value) == 1
    assert summary.detections is not None and len(summary.detections[0].explanation.top_contributors) > 0

    # Verify XAI faithfulness metrics run cleanly
    faith = explainer.evaluate_faithfulness(x_te[0], lambda arr: xgb_clf.predict(arr).malicious_probabilities)
    assert 0.0 <= faith.deletion_auc <= 1.0
    assert 0.0 <= faith.insertion_auc <= 1.0


@pytest.mark.model
def test_phase5_temporal_models_vae_ood_hdbscan_and_drift_monitor(tmp_path: Path) -> None:
    csv_path = generate_cicids2017_csv(tmp_path / "cicids2017.csv", n_rows=280, seed=77)
    loaded = DatasetLoader.load_csv("cicids2017", csv_path)
    split = DataSplitManager.temporal_split(loaded.dataframe, embargo_seconds=30.0)

    pipe = PreprocessingPipeline()
    x_tr = pipe.fit_transform(split.train).to_numpy(dtype=np.float64)
    x_te = pipe.transform(split.test).to_numpy(dtype=np.float64)
    y_tr_bin = split.train["is_malicious"].to_numpy(dtype=int)
    y_te_bin = split.test["is_malicious"].to_numpy(dtype=int)
    assert pipe.state is not None
    feat_names = pipe.state.output_feature_names

    # Temporal LSTM, GRU, and Temporal Transformer
    seq_tr_x, seq_tr_y = build_sliding_sequences(x_tr, y_tr_bin, seq_len=6)
    seq_te_x, seq_te_y = build_sliding_sequences(x_te, y_te_bin, seq_len=6)
    for arch in ("lstm", "gru", "transformer"):
        model = TemporalSequenceDetector(architecture=arch, epochs=6, seed=42).fit(seq_tr_x, seq_tr_y)
        probs = model.predict_proba(seq_te_x)
        assert probs.shape == (len(seq_te_y),)
        assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0

    # VAE + OOD Discovery + HDBSCAN unknown-pattern clustering
    tr_benign = x_tr[y_tr_bin == 0]
    ood = OODUnknownThreatDiscovery(min_cluster_size=3).fit(tr_benign, target_fpr=0.05)
    ood_scores = ood.score_ood(x_te)
    assert ood_scores.shape == (len(x_te),)

    # Synthetic extreme OOD cluster should score higher than benign median and cluster cleanly
    rng = np.random.default_rng(12)
    synthetic_unknown = np.tile(np.full(x_tr.shape[1], 8.0), (12, 1)) + rng.normal(0.0, 0.05, size=(12, x_tr.shape[1]))
    assert float(np.mean(ood.score_ood(synthetic_unknown))) > float(np.mean(ood.score_ood(tr_benign)))
    clusters = ood.cluster_unknown_patterns(synthetic_unknown)
    assert clusters.n_clusters >= 1

    # Drift Monitor (no drift on same distribution vs severe drift on shifted data)
    monitor = DriftMonitor(feature_names=feat_names, reference_x=x_tr)
    no_drift = monitor.evaluate(x_tr[:60])
    assert no_drift.overall_drift_detected is False

    shifted = x_te + 5.0
    drifted = monitor.evaluate(shifted)
    assert drifted.overall_drift_detected is True
    assert drifted.drifted_feature_count >= 5
    assert "RETRAIN" in drifted.recommended_action
    assert AttackCategory.UNKNOWN_SUSPICIOUS.value == "UNKNOWN_SUSPICIOUS"
