"""Phase 5: PyTorch VAE deep anomaly detection, HDBSCAN pattern clustering, and OOD scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import HDBSCAN
from torch import nn

from backend.detection.anomaly.detectors import BaseAnomalyDetector


class _VAENet(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int) -> None:
        super().__init__()
        hidden = max(latent_dim * 2, min(input_dim * 2, 64))
        self.enc_fc = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU())
        self.fc_mu = nn.Linear(hidden, latent_dim)
        self.fc_logvar = nn.Linear(hidden, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, input_dim),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_fc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        std = torch.exp(0.5 * torch.clamp(logvar, -10.0, 10.0))
        eps = torch.randn_like(std)
        z = mu + eps * std
        recon = self.decoder(z)
        return recon, mu, logvar


class VAEDetector(BaseAnomalyDetector):
    """Variational Autoencoder deep anomaly detector (ELBO reconstruction + KL divergence score)."""

    def __init__(
        self,
        *,
        latent_dim: int = 6,
        epochs: int = 25,
        batch_size: int = 64,
        beta_kl: float = 0.1,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.name = "pytorch_vae"
        self.version = "vae-v1.0.0"
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.beta_kl = beta_kl
        self.lr = lr
        self.seed = seed
        self._net: _VAENet | None = None

    def fit(self, x_benign: np.ndarray) -> VAEDetector:
        torch.manual_seed(self.seed)
        arr = np.asarray(x_benign, dtype=np.float32)
        in_dim = arr.shape[1]
        self._net = _VAENet(in_dim, min(self.latent_dim, max(2, in_dim // 2)))
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        tx = torch.from_numpy(arr)
        self._net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(tx))
            for start in range(0, len(tx), self.batch_size):
                batch = tx[perm[start : start + self.batch_size]]
                opt.zero_grad()
                recon, mu, logvar = self._net(batch)
                recon_loss = torch.mean((batch - recon) ** 2)
                kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + self.beta_kl * kl_loss
                loss.backward()
                opt.step()
        return self

    def raw_anomaly_scores(self, x: np.ndarray) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("VAEDetector must be fitted before scoring.")
        self._net.eval()
        with torch.no_grad():
            tx = torch.from_numpy(np.asarray(x, dtype=np.float32))
            mu, logvar = self._net.encode(tx)
            recon = self._net.decoder(mu)
            recon_err = torch.mean((tx - recon) ** 2, dim=1)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
            return (recon_err + self.beta_kl * kl).numpy().astype(np.float64)

    def encode_latent(self, x: np.ndarray) -> np.ndarray:
        """Project feature vectors into the learned VAE latent representation."""
        if self._net is None:
            raise RuntimeError("VAEDetector must be fitted before encoding.")
        self._net.eval()
        with torch.no_grad():
            mu, _ = self._net.encode(torch.from_numpy(np.asarray(x, dtype=np.float32)))
            return mu.numpy().astype(np.float64)


@dataclass(slots=True)
class UnknownPatternClusters:
    """Result of HDBSCAN clustering on anomalous/OOD embeddings."""

    cluster_labels: np.ndarray
    n_clusters: int
    noise_count: int
    cluster_sizes: dict[int, int]


class OODUnknownThreatDiscovery:
    """Combines regularized Mahalanobis OOD distance + VAE score + HDBSCAN pattern discovery.

    Note: Anomalous/OOD activity is flagged for investigation — never claimed as guaranteed zero-day.
    """

    def __init__(self, *, vae: VAEDetector | None = None, min_cluster_size: int = 5) -> None:
        self.vae = vae or VAEDetector()
        self.min_cluster_size = min_cluster_size
        self._mean: np.ndarray | None = None
        self._inv_cov: np.ndarray | None = None
        self._ood_threshold: float = 0.8
        self._score_lo: float = 0.0
        self._score_hi: float = 1.0

    def fit(self, x_in_dist: np.ndarray, *, target_fpr: float = 0.05) -> OODUnknownThreatDiscovery:
        arr = np.asarray(x_in_dist, dtype=np.float64)
        self.vae.fit(arr)
        z = self.vae.encode_latent(arr)
        self._mean = np.mean(z, axis=0)
        cov = np.cov(z, rowvar=False) + np.eye(z.shape[1]) * 1e-3
        self._inv_cov = np.linalg.inv(cov)

        raw = self._raw_ood_score(arr)
        self._score_lo = float(np.quantile(raw, 0.01))
        self._score_hi = max(float(np.quantile(raw, 0.995)), self._score_lo + 1.0)
        raw_thresh = float(np.quantile(raw, 1.0 - target_fpr))
        self._ood_threshold = float(np.clip((raw_thresh - self._score_lo) / (self._score_hi - self._score_lo), 0.1, 0.99))
        return self

    def _raw_ood_score(self, x: np.ndarray) -> np.ndarray:
        assert self._mean is not None and self._inv_cov is not None
        z = self.vae.encode_latent(x)
        diff = z - self._mean
        maha = np.sqrt(np.maximum(np.sum((diff @ self._inv_cov) * diff, axis=1), 0.0))
        vae_err = self.vae.raw_anomaly_scores(x)
        return 0.5 * maha + 0.5 * np.log1p(np.maximum(vae_err, 0.0))

    def score_ood(self, x: np.ndarray) -> np.ndarray:
        """Return bounded OOD score in [0, 1]."""
        raw = self._raw_ood_score(np.asarray(x, dtype=np.float64))
        return np.clip((raw - self._score_lo) / (self._score_hi - self._score_lo), 0.0, 1.0)

    def predict_ood(self, x: np.ndarray) -> np.ndarray:
        return self.score_ood(x) >= self._ood_threshold

    def cluster_unknown_patterns(self, x_anomalous: np.ndarray) -> UnknownPatternClusters:
        """Cluster discovered OOD/anomalous events in VAE latent space using HDBSCAN."""
        arr = np.asarray(x_anomalous, dtype=np.float64)
        if len(arr) < self.min_cluster_size:
            labels = np.full(len(arr), -1, dtype=int)
            return UnknownPatternClusters(labels, 0, len(arr), {})

        z = self.vae.encode_latent(arr)
        clusterer = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            allow_single_cluster=True,
            copy=True,
        )
        labels = clusterer.fit_predict(z)
        unique_clusters = sorted(int(c) for c in set(labels.tolist()) if c >= 0)
        sizes = {c: int(np.sum(labels == c)) for c in unique_clusters}
        noise = int(np.sum(labels == -1))
        return UnknownPatternClusters(
            cluster_labels=labels,
            n_clusters=len(unique_clusters),
            noise_count=noise,
            cluster_sizes=sizes,
        )
