"""Unified DetectionModel contract and separated PredictionRecord (Audit Section 4.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """Strictly separates raw score, calibrated score, threshold, and final decision."""

    raw_score: float
    calibrated_score: float
    decision_threshold: float
    predicted_label: str
    abstention_reason: str | None
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_score": round(self.raw_score, 5),
            "calibrated_score": round(self.calibrated_score, 5),
            "decision_threshold": round(self.decision_threshold, 5),
            "predicted_label": self.predicted_label,
            "abstention_reason": self.abstention_reason,
            "model_version": self.model_version,
        }


class DetectionModelContract(Protocol):
    """Unified interface required across supervised, unsupervised, and domain-adapted detectors."""

    version: str

    def fit(self, x: np.ndarray, y: np.ndarray | None = None) -> Any: ...

    def score_samples(self, x: np.ndarray) -> np.ndarray: ...

    def predict_proba(self, x: np.ndarray) -> np.ndarray: ...

    def predict(self, x: np.ndarray, *, threshold: float | None = None) -> list[PredictionRecord]: ...
