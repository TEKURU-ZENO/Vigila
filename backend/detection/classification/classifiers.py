"""Module 4B: Random Forest, XGBoost, LightGBM/HGB, PyTorch Neural Classifier, and Temperature Calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from torch import nn

from backend.api.schemas.common import AttackCategory


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-12)


class TemperatureScaler:
    """Post-hoc multi-class temperature scaling fit strictly on validation probabilities (R4)."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, probs_val: np.ndarray, y_val_idx: np.ndarray) -> float:
        eps = 1e-9
        logits = np.log(np.clip(probs_val, eps, 1.0))

        def _nll(params: np.ndarray) -> float:
            temp = max(float(params[0]), 0.05)
            calibrated = _softmax(logits / temp)
            picked = np.clip(calibrated[np.arange(len(y_val_idx)), y_val_idx], eps, 1.0)
            return float(-np.mean(np.log(picked)))

        res = minimize(_nll, x0=np.array([1.0]), bounds=[(0.1, 10.0)], method="L-BFGS-B")
        self.temperature = float(res.x[0])
        return self.temperature

    def transform(self, probs: np.ndarray) -> np.ndarray:
        eps = 1e-9
        logits = np.log(np.clip(probs, eps, 1.0))
        return _softmax(logits / self.temperature)


@dataclass(slots=True)
class ClassificationResult:
    """Structured multi-class prediction with calibrated probabilities and abstention flag."""

    predicted_labels: list[str]
    max_confidences: np.ndarray
    malicious_probabilities: np.ndarray
    uncertainties: np.ndarray
    class_probabilities: np.ndarray
    classes: list[str]


class _TorchMLPNet(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttackClassifier:
    """Unified multi-class attack classifier supporting RF, XGBoost, LightGBM/HGB, and PyTorch MLP."""

    def __init__(
        self,
        *,
        backend: str = "xgboost",
        random_state: int = 42,
        abstention_threshold: float = 0.55,
        version: str | None = None,
    ) -> None:
        self.backend = backend.lower()
        self.random_state = random_state
        self.abstention_threshold = abstention_threshold
        self.version = version or f"{self.backend}-v1.0.0"
        self.label_encoder = LabelEncoder()
        self.calibrator = TemperatureScaler()
        self._estimator: object | None = None
        self._torch_net: _TorchMLPNet | None = None
        self.resolved_backend: str = self.backend

    def _build_sklearn_estimator(self, n_classes: int) -> object:
        if self.backend == "random_forest":
            self.resolved_backend = "random_forest"
            return RandomForestClassifier(
                n_estimators=150,
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=-1,
            )
        if self.backend == "xgboost":
            try:
                from xgboost import XGBClassifier

                self.resolved_backend = "xgboost"
                return XGBClassifier(
                    n_estimators=120,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=self.random_state,
                    eval_metric="mlogloss" if n_classes > 2 else "logloss",
                    n_jobs=-1,
                )
            except ImportError:
                self.resolved_backend = "hist_gradient_boosting_fallback"
                return HistGradientBoostingClassifier(max_iter=120, random_state=self.random_state, class_weight="balanced")
        if self.backend == "lightgbm":
            try:
                from lightgbm import LGBMClassifier

                self.resolved_backend = "lightgbm"
                return LGBMClassifier(
                    n_estimators=120,
                    class_weight="balanced",
                    random_state=self.random_state,
                    verbose=-1,
                )
            except ImportError:
                self.resolved_backend = "hist_gradient_boosting_fallback"
                return HistGradientBoostingClassifier(max_iter=120, random_state=self.random_state, class_weight="balanced")
        raise ValueError(f"Unsupported backend '{self.backend}'.")

    def fit(
        self,
        x_train: np.ndarray,
        y_train: list[str] | np.ndarray,
        *,
        x_val: np.ndarray | None = None,
        y_val: list[str] | np.ndarray | None = None,
        epochs: int = 25,
    ) -> AttackClassifier:
        """Fit classifier strictly on training split and calibrate temperature on validation split."""
        y_enc = self.label_encoder.fit_transform(np.asarray(y_train, dtype=str))
        n_classes = len(self.label_encoder.classes_)

        if self.backend == "neural_mlp":
            self.resolved_backend = "pytorch_mlp"
            self._fit_torch_mlp(x_train, y_enc, n_classes=n_classes, epochs=epochs)
        else:
            est = self._build_sklearn_estimator(n_classes)
            est.fit(x_train, y_enc)  # type: ignore[attr-defined]
            self._estimator = est

        if x_val is not None and y_val is not None and len(x_val) > 0:
            known_classes = set(self.label_encoder.classes_.tolist())
            y_val_arr = np.asarray(y_val, dtype=str)
            mask = np.array([lbl in known_classes for lbl in y_val_arr], dtype=bool)
            if np.any(mask):
                raw_probs = self._raw_predict_proba(x_val[mask])
                val_idx = self.label_encoder.transform(y_val_arr[mask])
                self.calibrator.fit(raw_probs, val_idx)
        return self

    def _fit_torch_mlp(self, x_train: np.ndarray, y_enc: np.ndarray, *, n_classes: int, epochs: int) -> None:
        torch.manual_seed(self.random_state)
        arr = np.asarray(x_train, dtype=np.float32)
        net = _TorchMLPNet(input_dim=arr.shape[1], num_classes=n_classes)
        # Inverse-frequency class weights for imbalanced training
        counts = np.bincount(y_enc, minlength=n_classes).astype(np.float32)
        weights = len(y_enc) / (n_classes * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
        optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)

        tx = torch.from_numpy(arr)
        ty = torch.from_numpy(y_enc.astype(np.int64))
        net.train()
        for _ in range(epochs):
            perm = torch.randperm(len(tx))
            for start in range(0, len(tx), 64):
                idx = perm[start : start + 64]
                optimizer.zero_grad()
                loss = criterion(net(tx[idx]), ty[idx])
                loss.backward()
                optimizer.step()
        self._torch_net = net

    def _raw_predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.backend == "neural_mlp":
            if self._torch_net is None:
                raise RuntimeError("Neural classifier is not fitted.")
            self._torch_net.eval()
            with torch.no_grad():
                logits = self._torch_net(torch.from_numpy(np.asarray(x, dtype=np.float32))).numpy()
            return _softmax(logits)
        if self._estimator is None:
            raise RuntimeError("Classifier is not fitted.")
        return np.asarray(self._estimator.predict_proba(x), dtype=np.float64)  # type: ignore[attr-defined]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return temperature-calibrated class probabilities."""
        raw = self._raw_predict_proba(x)
        return self.calibrator.transform(raw)

    def predict(self, x: np.ndarray) -> ClassificationResult:
        """Predict labels with uncertainty quantification and explicit UNKNOWN_SUSPICIOUS abstention."""
        probs = self.predict_proba(x)
        classes = [str(c) for c in self.label_encoder.classes_.tolist()]
        best_idx = np.argmax(probs, axis=1)
        max_conf = probs[np.arange(len(probs)), best_idx]

        # Normalized Shannon entropy as epistemic/predictive uncertainty in [0, 1]
        eps = 1e-12
        n_cls = max(len(classes), 2)
        entropy = -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=1) / np.log(n_cls)
        uncertainties = np.clip(entropy, 0.0, 1.0)

        benign_idx = classes.index(AttackCategory.BENIGN.value) if AttackCategory.BENIGN.value in classes else None
        malicious_probs = 1.0 - probs[:, benign_idx] if benign_idx is not None else max_conf

        predicted_labels: list[str] = []
        for idx, conf in zip(best_idx, max_conf, strict=True):
            raw_lbl = classes[int(idx)]
            if float(conf) < self.abstention_threshold:
                predicted_labels.append(AttackCategory.UNKNOWN_SUSPICIOUS.value)
            else:
                predicted_labels.append(raw_lbl)

        return ClassificationResult(
            predicted_labels=predicted_labels,
            max_confidences=max_conf,
            malicious_probabilities=np.clip(malicious_probs, 0.0, 1.0),
            uncertainties=uncertainties,
            class_probabilities=probs,
            classes=classes,
        )

    def feature_importances(self, feature_names: list[str]) -> dict[str, float]:
        """Return normalized global feature importances when supported by the estimator."""
        est = self._estimator
        if est is not None and hasattr(est, "feature_importances_"):
            raw = np.asarray(est.feature_importances_, dtype=float)
            total = float(np.sum(raw)) or 1.0
            return {name: float(val / total) for name, val in zip(feature_names, raw, strict=False)}
        return {name: 1.0 / max(len(feature_names), 1) for name in feature_names}
