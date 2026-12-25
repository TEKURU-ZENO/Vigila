"""Module 4C: DetectionOrchestrator fusing anomaly, supervised, and behavioral signals into DetectionEvents."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from backend.api.schemas.common import AttackCategory
from backend.api.schemas.detection import (
    DetectionDisposition,
    DetectionEvent,
    DetectionExplanation,
    FeatureContribution,
)
from backend.api.schemas.telemetry import VigiliaEvent
from backend.detection.anomaly.detectors import AnomalyScoringEngine
from backend.detection.classification.classifiers import AttackClassifier
from backend.detection.explainability.explainer import LocalFeatureExplainer
from backend.feature_engine.behavioral.profiler import BehavioralProfiler
from backend.feature_engine.extraction.extractor import FeatureExtractor
from backend.feature_engine.transformation.pipeline import PreprocessingPipeline
from backend.ingestion.kafka.pipeline import KafkaBrokerProtocol
from backend.ingestion.kafka.topics import KafkaTopic
from backend.storage.elasticsearch.client import ElasticsearchEventStore
from backend.storage.redis.client import RedisStateStore


@dataclass(slots=True)
class DetectionBatchSummary:
    """Summary of events evaluated by DetectionOrchestrator."""

    evaluated: int = 0
    alerts_emitted: int = 0
    deduplicated_alerts: int = 0
    detections: list[DetectionEvent] | None = None

    def __post_init__(self) -> None:
        if self.detections is None:
            self.detections = []


class DetectionOrchestrator:
    """Runs anomaly + supervised + behavioral detection and emits canonical DetectionEvents (never blocks)."""

    def __init__(
        self,
        *,
        preprocessing_pipeline: PreprocessingPipeline | None = None,
        anomaly_engine: AnomalyScoringEngine | None = None,
        classifier: AttackClassifier | None = None,
        explainer: LocalFeatureExplainer | None = None,
        behavioral_profiler: BehavioralProfiler | None = None,
        redis_store: RedisStateStore | None = None,
        kafka_broker: KafkaBrokerProtocol | None = None,
        es_store: ElasticsearchEventStore | None = None,
        dedup_window_seconds: int = 120,
    ) -> None:
        self.pipeline = preprocessing_pipeline
        self.anomaly_engine = anomaly_engine
        self.classifier = classifier
        self.explainer = explainer
        self.behavioral_profiler = behavioral_profiler or BehavioralProfiler()
        self.redis_store = redis_store
        self.kafka_broker = kafka_broker
        self.es_store = es_store
        self.dedup_window_seconds = dedup_window_seconds
        self.recent_detections: list[DetectionEvent] = []

    def _is_duplicate_alert(self, event: DetectionEvent) -> bool:
        if self.redis_store is None:
            return False
        sig = f"{event.predicted_label.value}:{','.join(sorted(event.entities))}:{event.disposition.value}"
        key = f"vigilia:alert_dedup:{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:24]}"
        return not self.redis_store.set_if_absent(key, event.detection_id, ttl_seconds=self.dedup_window_seconds)

    def _behavioral_heuristic_score(
        self, raw_feats: dict[str, Any], beh_z: float, beh_fanout: float, new_dst: float
    ) -> tuple[float, list[FeatureContribution]]:
        """Fallback/fusion behavioral risk score when ML models are not yet trained or augmenting ML."""
        score = 0.05
        contributors: list[FeatureContribution] = []

        if raw_feats.get("is_auth_failure", 0.0) >= 1.0:
            score += 0.42
            contributors.append(FeatureContribution(feature="is_auth_failure", contribution=0.42))
        if float(raw_feats.get("dns_query_entropy", 0.0)) >= 3.5:
            score += 0.35
            contributors.append(FeatureContribution(feature="dns_query_entropy", contribution=0.35))
        if float(raw_feats.get("bytes_per_sec", 0.0)) >= 1e6:
            score += 0.30
            contributors.append(FeatureContribution(feature="bytes_per_sec", contribution=0.30))
        if new_dst >= 1.0:
            score += 0.20
            contributors.append(FeatureContribution(feature="is_new_destination", contribution=0.20))
        if beh_fanout >= 2.5:
            score += 0.25
            contributors.append(FeatureContribution(feature="fanout_ratio_vs_baseline", contribution=0.25))
        if abs(beh_z) >= 3.0:
            score += 0.25
            contributors.append(FeatureContribution(feature="bytes_z_score", contribution=0.25))

        return min(score, 0.99), contributors

    def evaluate_events(self, events: list[VigiliaEvent]) -> DetectionBatchSummary:
        """Score canonical VigiliaEvents, emit traceable DetectionEvents, and publish alerts to Kafka."""
        summary = DetectionBatchSummary()
        if not events:
            return summary

        raw_feature_rows = [FeatureExtractor.extract_from_event(e) for e in events]
        beh_results = [self.behavioral_profiler.observe_and_score(e) for e in events]

        x_matrix: np.ndarray | None = None
        if self.pipeline is not None and self.pipeline.is_fitted:
            df_raw = pd.DataFrame(raw_feature_rows)
            x_df = self.pipeline.transform(df_raw)
            x_matrix = x_df.to_numpy(dtype=np.float64)

        anom_scores = (
            self.anomaly_engine.score_normalized(x_matrix)
            if (self.anomaly_engine is not None and x_matrix is not None)
            else np.zeros(len(events), dtype=np.float64)
        )
        cls_result = self.classifier.predict(x_matrix) if (self.classifier is not None and x_matrix is not None) else None

        for idx, evt in enumerate(events):
            beh = beh_results[idx]
            raw_feats = raw_feature_rows[idx]
            beh_score, beh_contribs = self._behavioral_heuristic_score(
                raw_feats, beh.bytes_z_score, beh.fanout_ratio_vs_baseline, beh.is_new_destination
            )

            ml_anom = float(anom_scores[idx])
            anomaly_score = max(ml_anom, beh_score)

            if cls_result is not None:
                pred_label = AttackCategory(cls_result.predicted_labels[idx])
                confidence = float(cls_result.max_confidences[idx])
                mal_prob = float(cls_result.malicious_probabilities[idx])
                uncertainty = float(cls_result.uncertainties[idx])
                module_name = f"hybrid_{self.classifier.resolved_backend}"
                model_ver = self.classifier.version
            else:
                # Deterministic behavioral triage when no supervised model is mounted yet
                if raw_feats.get("is_auth_failure", 0.0) >= 1.0:
                    pred_label = AttackCategory.BRUTEFORCE
                elif float(raw_feats.get("dns_query_entropy", 0.0)) >= 3.5:
                    pred_label = AttackCategory.BOTNET
                elif anomaly_score >= 0.55:
                    pred_label = AttackCategory.UNKNOWN_SUSPICIOUS
                else:
                    pred_label = AttackCategory.BENIGN
                confidence = round(min(max(anomaly_score, 0.5), 0.92), 4)
                mal_prob = anomaly_score
                uncertainty = round(1.0 - confidence, 4)
                module_name = "behavioral_baseline_detector"
                model_ver = "behavioral-v1.0.0"

            # Hybrid fusion & uncertainty-aware disposition (never overclaim on weak evidence)
            if pred_label == AttackCategory.BENIGN and anomaly_score >= 0.65:
                pred_label = AttackCategory.UNKNOWN_SUSPICIOUS
                disposition = DetectionDisposition.INVESTIGATION_REQUIRED
            elif pred_label == AttackCategory.UNKNOWN_SUSPICIOUS:
                disposition = (
                    DetectionDisposition.INVESTIGATION_REQUIRED
                    if anomaly_score >= 0.45 or mal_prob >= 0.45
                    else DetectionDisposition.ANOMALY_OBSERVED
                )
            elif pred_label != AttackCategory.BENIGN:
                if confidence >= 0.75 and (mal_prob >= 0.65 or anomaly_score >= 0.55):
                    disposition = DetectionDisposition.SUSPICIOUS_ALERT
                else:
                    disposition = DetectionDisposition.INVESTIGATION_REQUIRED
            else:
                disposition = (
                    DetectionDisposition.ANOMALY_OBSERVED if anomaly_score >= 0.45 else DetectionDisposition.BENIGN_LOG
                )

            # Build XAI explanation
            if self.explainer is not None and x_matrix is not None and self.classifier is not None:
                explanation = self.explainer.explain_instance(
                    x_matrix[idx],
                    lambda arr: self.classifier.predict(arr).malicious_probabilities,  # type: ignore[union-attr]
                )
            else:
                explanation = DetectionExplanation(
                    method="BEHAVIORAL_ATTRIBUTION",
                    top_contributors=beh_contribs[:5],
                    summary=(
                        f"Disposition {disposition.value} with anomaly={anomaly_score:.2f}, "
                        f"confidence={confidence:.2f}."
                    ),
                    known_limitations="Anomaly or heuristic evidence requires corroboration before containment.",
                )

            entities = [evt.source_entity]
            if evt.destination_entity:
                entities.append(evt.destination_entity)

            det = DetectionEvent(
                detection_id=f"det_{uuid.uuid4().hex[:16]}",
                timestamp=evt.timestamp,
                module=module_name,
                model_version=model_ver,
                predicted_label=pred_label,
                disposition=disposition,
                confidence=round(min(max(confidence, 0.0), 1.0), 4),
                anomaly_score=round(min(max(anomaly_score, 0.0), 1.0), 4),
                uncertainty=round(min(max(uncertainty, 0.0), 1.0), 4),
                entities=entities,
                supporting_event_ids=[evt.event_id],
                explanation=explanation,
                metadata={
                    "malicious_probability": round(mal_prob, 4),
                    "behavioral_fanout": beh.window_distinct_destinations,
                    "behavioral_bytes_z": beh.bytes_z_score,
                },
            )
            summary.evaluated += 1

            is_alert = disposition in {
                DetectionDisposition.SUSPICIOUS_ALERT,
                DetectionDisposition.INVESTIGATION_REQUIRED,
            }
            if is_alert and self._is_duplicate_alert(det):
                summary.deduplicated_alerts += 1
                continue

            self.recent_detections.append(det)
            assert summary.detections is not None
            summary.detections.append(det)

            if is_alert:
                summary.alerts_emitted += 1
                serialized = det.model_dump(mode="json")
                if self.kafka_broker is not None:
                    self.kafka_broker.publish(
                        KafkaTopic.SECURITY_ALERTS.value,
                        evt.source_entity,
                        serialized,
                    )
                if self.es_store is not None:
                    self.es_store.index_event("vigilia-security-alerts", det.detection_id, serialized)

        return summary
