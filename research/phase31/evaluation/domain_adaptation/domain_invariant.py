"""Full-row scalable DANN (Ganin et al., 2016) & DI-NIDS (Layeghy, Baktashmotlagh & Portmann, 2023).

DI-NIDS (Knowledge-Based Systems Vol. 273 / arXiv:2210.08252) verified 2-stage architecture:
  Stage 1: Domain-Adversarial Neural Network (DANN with Gradient Reversal Layer) trained on
           100% of labeled source flows + 100% of unlabeled target-adapt flows to learn a
           domain-invariant feature extractor G_f(x).
  Stage 2: Extract domain-invariant embeddings strictly for source benign traffic G_f(X_src_benign)
           and train an unsupervised RBF-kernel One-Class SVM (scaled to 400k+ rows via exact
           Nystroem RBF feature map + SGDOneClassSVM) to detect intrusions on G_f(X_tgt) with
           ZERO target labels!
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from torch import nn


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:  # type: ignore[override]
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        return -ctx.alpha * grad_output, None


class _DANNBackbone(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, emb_dim),
            nn.ReLU(),
        )
        self.label_head = nn.Linear(emb_dim, 1)
        self.domain_head = nn.Sequential(
            nn.Linear(emb_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        y_logit = self.label_head(z).squeeze(-1)
        d_logit = self.domain_head(_GRL.apply(z, alpha)).squeeze(-1)
        return y_logit, d_logit, z


class FullRowDANN:
    """Mini-batch DANN trained over 100% of source & unlabeled target-adapt rows (zero target labels)."""

    method_name = "dann_grl_nn"
    citation = "Ganin et al. (JMLR 2016)"

    def __init__(
        self,
        *,
        emb_dim: int = 32,
        epochs: int = 4,
        batch_size: int = 4096,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> None:
        self.emb_dim = emb_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self._net: _DANNBackbone | None = None

    def fit(self, x_src: np.ndarray, y_src: np.ndarray, x_tgt_unlabeled: np.ndarray) -> FullRowDANN:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        xs = np.ascontiguousarray(x_src, dtype=np.float32)
        ys = np.ascontiguousarray(y_src, dtype=np.float32)
        xt = np.ascontiguousarray(x_tgt_unlabeled, dtype=np.float32)

        net = _DANNBackbone(xs.shape[1], emb_dim=self.emb_dim)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)
        pos = float(np.sum(ys == 1))
        neg = float(np.sum(ys == 0))
        y_crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([max(neg / max(pos, 1.0), 1.0)], dtype=torch.float32))
        d_crit = nn.BCEWithLogitsLoss()

        n_s = len(xs)
        n_t = len(xt)
        n_steps = max(n_s // self.batch_size, 1)
        net.train()

        for ep in range(self.epochs):
            alpha = 0.25 + 0.75 * ((ep + 1) / max(self.epochs, 1))
            perm_s = rng.permutation(n_s)
            perm_t = rng.permutation(n_t)
            for step in range(n_steps):
                s_sl = perm_s[step * self.batch_size : (step + 1) * self.batch_size]
                if len(s_sl) < 16:
                    continue
                t_start = (step * self.batch_size) % n_t
                t_sl = perm_t[t_start : t_start + len(s_sl)]
                if len(t_sl) < 16:
                    t_sl = perm_t[: min(len(s_sl), n_t)]

                bx_s = torch.from_numpy(xs[s_sl])
                by_s = torch.from_numpy(ys[s_sl])
                bx_t = torch.from_numpy(xt[t_sl])

                opt.zero_grad()
                y_log_s, d_log_s, _ = net(bx_s, alpha=alpha)
                _, d_log_t, _ = net(bx_t, alpha=alpha)
                loss_y = y_crit(y_log_s, by_s)
                loss_d = 0.5 * (d_crit(d_log_s, torch.zeros_like(d_log_s)) + d_crit(d_log_t, torch.ones_like(d_log_t)))
                loss = loss_y + 0.5 * loss_d
                loss.backward()
                opt.step()

        net.eval()
        self._net = net
        return self

    def encode(self, x: np.ndarray, *, chunk_size: int = 32_768) -> np.ndarray:
        """Extract domain-invariant bottleneck embeddings G_f(x) across 100% of rows."""
        assert self._net is not None
        out = np.empty((len(x), self.emb_dim), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(x), chunk_size):
                end = min(start + chunk_size, len(x))
                chunk = torch.from_numpy(np.ascontiguousarray(x[start:end], dtype=np.float32))
                out[start:end] = self._net.encoder(chunk).numpy()
        return out

    def predict_proba(self, x: np.ndarray, *, chunk_size: int = 32_768) -> np.ndarray:
        assert self._net is not None
        out = np.empty(len(x), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(x), chunk_size):
                end = min(start + chunk_size, len(x))
                chunk = torch.from_numpy(np.ascontiguousarray(x[start:end], dtype=np.float32))
                y_log, _, _ = self._net(chunk, alpha=0.0)
                out[start:end] = torch.sigmoid(y_log).numpy()
        return out


class DINIDSDetector:
    """DI-NIDS (Layeghy, Baktashmotlagh & Portmann, KBS 2023 / arXiv:2210.08252):
    Stage 1 DANN feature extractor -> Stage 2 Benign-Only Unsupervised RBF One-Class SVM.
    """

    method_name = "di_nids_dann_osvm"
    citation = "Layeghy, Baktashmotlagh & Portmann (Knowledge-Based Systems 2023 / arXiv:2210.08252)"
    reproduction_fidelity = "SCHEMA_ADAPTED_REPLICATION"

    def __init__(self, *, nu: float = 0.05, n_components: int = 128, seed: int = 42) -> None:
        self.nu = nu
        self.n_components = n_components
        self.seed = seed
        self._dann: FullRowDANN | None = None
        self._nystroem: Nystroem | None = None
        self._osvm: SGDOneClassSVM | None = None
        self._lo: float = 0.0
        self._hi: float = 1.0

    def fit(
        self,
        x_src: np.ndarray,
        y_src: np.ndarray,
        x_tgt_unlabeled: np.ndarray,
        *,
        pretrained_dann: FullRowDANN | None = None,
    ) -> DINIDSDetector:
        """Fit Stage 1 DANN (or reuse exact pretrained DANN) + Stage 2 Benign-Only RBF OSVM on 100% benign rows."""
        self._dann = (
            pretrained_dann
            if pretrained_dann is not None
            else FullRowDANN(seed=self.seed).fit(x_src, y_src, x_tgt_unlabeled)
        )
        benign_mask = y_src == 0
        z_benign = self._dann.encode(x_src[benign_mask])

        rng = np.random.default_rng(self.seed)
        sub_idx = rng.choice(len(z_benign), size=min(4096, len(z_benign)), replace=False)
        z_sub = z_benign[sub_idx].astype(np.float64)
        d2 = np.sum((z_sub[:512, None, :] - z_sub[None, :512, :]) ** 2, axis=-1)
        med = float(np.median(d2[d2 > 0])) if np.any(d2 > 0) else 1.0
        gamma = 1.0 / max(med, 1e-4)

        self._nystroem = Nystroem(
            kernel="rbf", gamma=gamma, n_components=min(self.n_components, len(z_sub)), random_state=self.seed
        ).fit(z_sub)

        osvm = SGDOneClassSVM(nu=self.nu, random_state=self.seed, max_iter=1, tol=None)
        # Stream ALL 100% of benign domain-invariant embeddings via partial_fit
        for start in range(0, len(z_benign), 32_768):
            phi = self._nystroem.transform(z_benign[start : start + 32_768])
            osvm.partial_fit(phi)
        self._osvm = osvm

        # Calibrate anomaly score scale strictly on source embeddings (zero target labels!)
        z_src_all = self._dann.encode(x_src)
        raw_src = self._raw_anomaly_score_from_z(z_src_all)
        self._lo = float(np.percentile(raw_src, 1))
        self._hi = float(np.percentile(raw_src, 99)) + 1e-6
        return self

    def _raw_anomaly_score_from_z(self, z: np.ndarray, *, chunk_size: int = 32_768) -> np.ndarray:
        assert self._nystroem is not None and self._osvm is not None
        out = np.empty(len(z), dtype=np.float32)
        for start in range(0, len(z), chunk_size):
            end = min(start + chunk_size, len(z))
            phi = self._nystroem.transform(z[start:end])
            # Negate decision_function so higher score = more anomalous / malicious
            out[start:end] = (-self._osvm.decision_function(phi)).astype(np.float32)
        return out

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        assert self._dann is not None
        z = self._dann.encode(x)
        raw = self._raw_anomaly_score_from_z(z)
        return np.clip((raw - self._lo) / (self._hi - self._lo), 0.0, 1.0).astype(np.float32)
