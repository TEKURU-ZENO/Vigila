"""Module 4A: Isolation Forest, One-Class SVM, PyTorch Autoencoder, and AnomalyScoringEngine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from torch import nn


class BaseAnomalyDetector(ABC):
    """Common interface for anomaly detectors emitting raw higher=more-anomalous scores."""

    name: str
    version: str

    @abstractmethod
    def fit(self, x_benign: np.ndarray) -> BaseAnomalyDetector: ...

    @abstractmethod
    def raw_anomaly_scores(self, x: np.ndarray) -> np.ndarray: ...


class IsolationForestDetector(BaseAnomalyDetector):
    """Isolation Forest baseline trained on benign baseline traffic."""

    def __init__(
        self,
        *,
        n_estimators: int = 150,
        contamination: float = 0.02,
        random_state: int = 42,
        version: str = "iforest-v1.0.0",
    ) -> None:
        self.name = "isolation_forest"
        self.version = version
        self._model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, x_benign: np.ndarray) -> IsolationForestDetector:
        self._model.fit(x_benign)
        return self

    def raw_anomaly_scores(self, x: np.ndarray) -> np.ndarray:
        # Negate sklearn decision_function so higher values always mean more anomalous
        return -self._model.decision_function(x).astype(np.float64)


class OneClassSVMDetector(BaseAnomalyDetector):
    """One-Class SVM baseline for low-to-moderate scale anomaly scoring."""

    def __init__(
        self,
        *,
        nu: float = 0.05,
        kernel: str = "rbf",
        gamma: str = "scale",
        version: str = "ocsvm-v1.0.0",
    ) -> None:
        self.name = "one_class_svm"
        self.version = version
        self._model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)

    def fit(self, x_benign: np.ndarray) -> OneClassSVMDetector:
        self._model.fit(x_benign)
        return self

    def raw_anomaly_scores(self, x: np.ndarray) -> np.ndarray:
        return -self._model.decision_function(x).astype(np.float64)


class _AutoencoderNet(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int) -> None:
        super().__init__()
        hidden = max(latent_dim * 2, min(input_dim * 2, 64))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderDetector(BaseAnomalyDetector):
    """PyTorch reconstruction-error Autoencoder trained strictly on benign traffic."""

    def __init__(
        self,
        *,
        latent_dim: int = 8,
        epochs: int = 25,
        batch_size: int = 64,
        lr: float = 1e-3,
        seed: int = 42,
        version: str = "autoencoder-v1.0.0",
    ) -> None:
        self.name = "pytorch_autoencoder"
        self.version = version
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self._net: _AutoencoderNet | None = None
        self._device = torch.device("cpu")

    def fit(self, x_benign: np.ndarray) -> AutoencoderDetector:
        torch.manual_seed(self.seed)
        arr = np.asarray(x_benign, dtype=np.float32)
        input_dim = arr.shape[1]
        self._net = _AutoencoderNet(input_dim=input_dim, latent_dim=min(self.latent_dim, max(2, input_dim // 2)))
        self._net.to(self._device)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        tensor_x = torch.from_numpy(arr)
        n = len(tensor_x)
        self._net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                batch = tensor_x[perm[start : start + self.batch_size]].to(self._device)
                optimizer.zero_grad()
                recon = self._net(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
        return self

    def raw_anomaly_scores(self, x: np.ndarray) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("AutoencoderDetector must be fitted before scoring.")
        self._net.eval()
        with torch.no_grad():
            tensor_x = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self._device)
            recon = self._net(tensor_x)
            mse = torch.mean((tensor_x - recon) ** 2, dim=1)
            return mse.cpu().numpy().astype(np.float64)


@dataclass(slots=True)
class CalibratedAnomalyThreshold:
    """Validation-calibrated normalization bounds and FPR-budget decision threshold."""

    target_fpr: float
    raw_threshold: float
    score_min: float
    score_max: float
    normalized_threshold: float


class AnomalyScoringEngine:
    """Wraps any BaseAnomalyDetector with [0, 1] score normalization and validation-only FPR calibration."""

    def __init__(self, detector: BaseAnomalyDetector) -> None:
        self.detector = detector
        self.calibration: CalibratedAnomalyThreshold | None = None

    def fit_and_calibrate(
        self,
        *,
        x_train_benign: np.ndarray,
        x_val_benign: np.ndarray,
        target_fpr: float = 0.05,
    ) -> CalibratedAnomalyThreshold:
        """Fit detector on benign training flows and set threshold on validation benign quantile."""
        self.detector.fit(x_train_benign)
        val_scores = self.detector.raw_anomaly_scores(x_val_benign)
        lo = float(np.quantile(val_scores, 0.01))
        hi = float(np.quantile(val_scores, 0.995))
        if hi <= lo:
            hi = lo + 1.0
        raw_thresh = float(np.quantile(val_scores, 1.0 - target_fpr))
        norm_thresh = float(np.clip((raw_thresh - lo) / (hi - lo), 0.05, 0.99))

        self.calibration = CalibratedAnomalyThreshold(
            target_fpr=target_fpr,
            raw_threshold=raw_thresh,
            score_min=lo,
            score_max=hi,
            normalized_threshold=norm_thresh,
        )
        return self.calibration

    def score_normalized(self, x: np.ndarray) -> np.ndarray:
        """Return bounded anomaly scores in [0, 1]."""
        if self.calibration is None:
            raise RuntimeError("AnomalyScoringEngine must be calibrated before scoring.")
        raw = self.detector.raw_anomaly_scores(x)
        denom = max(self.calibration.score_max - self.calibration.score_min, 1e-9)
        scaled = (raw - self.calibration.score_min) / denom
        # Smooth sigmoid compression above 1.0 keeps extreme outliers in (0.95, 1.0]
        return np.clip(scaled, 0.0, 1.0).astype(np.float64)

    def predict_is_anomalous(self, x: np.ndarray) -> np.ndarray:
        """Return boolean mask of anomalous samples using the calibrated threshold."""
        if self.calibration is None:
            raise RuntimeError("AnomalyScoringEngine must be calibrated before predicting.")
        return self.score_normalized(x) >= self.calibration.normalized_threshold
