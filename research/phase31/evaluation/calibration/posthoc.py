"""Validation-only Temperature & Platt Scaling (strictly ZERO target-label access)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(logits, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class TemperatureScaler:
    """1-parameter binary temperature scaling fitted strictly on source-validation NLL."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, val_probs: np.ndarray, y_val: np.ndarray) -> TemperatureScaler:
        logits = _safe_logit(val_probs)
        y = np.asarray(y_val, dtype=np.float64)

        def nll(temp: float) -> float:
            p = np.clip(_sigmoid(logits / max(temp, 1e-3)), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

        res = minimize_scalar(nll, bounds=(0.1, 20.0), method="bounded")
        self.temperature = float(res.x)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return _sigmoid(_safe_logit(probs) / max(self.temperature, 1e-3)).astype(np.float32)


class PlattScaler:
    """2-parameter logistic Platt scaling fitted strictly on source-validation logits."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1.0, max_iter=200)

    def fit(self, val_probs: np.ndarray, y_val: np.ndarray) -> PlattScaler:
        self._lr.fit(_safe_logit(val_probs).reshape(-1, 1), np.asarray(y_val, dtype=int))
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(_safe_logit(probs).reshape(-1, 1))[:, 1].astype(np.float32)
