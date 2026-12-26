"""Phase 14.2: CORAL (Correlation Alignment) and PyTorch DANN (Gradient Reversal) Unsupervised Domain Adaptation.

STRICT SAFEGUARD: Target labels are NEVER accepted or accessed during adaptation (unsupervised UDA only).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.linalg import fractional_matrix_power
from torch import nn


class CORALAligner:
    """Correlation Alignment (Sun et al.) aligning source covariance to unlabeled target covariance."""

    def __init__(self, *, reg_lambda: float = 1e-2) -> None:
        self.reg_lambda = reg_lambda
        self._src_mean: np.ndarray | None = None
        self._tgt_mean: np.ndarray | None = None
        self._transform_mat: np.ndarray | None = None

    def fit(self, x_source: np.ndarray, x_target_unlabeled: np.ndarray) -> CORALAligner:
        """Fit whitening/coloring alignment strictly on unlabeled target features (no target labels!)."""
        xs = np.asarray(x_source, dtype=np.float64)
        xt = np.asarray(x_target_unlabeled, dtype=np.float64)
        d = xs.shape[1]

        self._src_mean = np.mean(xs, axis=0)
        self._tgt_mean = np.mean(xt, axis=0)

        cs = np.cov(xs - self._src_mean, rowvar=False) + np.eye(d) * self.reg_lambda
        ct = np.cov(xt - self._tgt_mean, rowvar=False) + np.eye(d) * self.reg_lambda

        cs_inv_sqrt = np.real(fractional_matrix_power(cs, -0.5))
        ct_sqrt = np.real(fractional_matrix_power(ct, 0.5))
        self._transform_mat = cs_inv_sqrt @ ct_sqrt
        return self

    def transform_source(self, x_source: np.ndarray) -> np.ndarray:
        """Project source features into the aligned target covariance geometry."""
        if self._src_mean is None or self._tgt_mean is None or self._transform_mat is None:
            raise RuntimeError("CORALAligner must be fitted before transform_source().")
        xs = np.asarray(x_source, dtype=np.float64)
        return ((xs - self._src_mean) @ self._transform_mat) + self._tgt_mean


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd  # type: ignore[attr-defined]
        return x.view_as(x)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -float(ctx.lambd) * grad_output, None  # type: ignore[attr-defined]


class _DANNNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        feat_dim = hidden_dim // 2
        self.label_head = nn.Linear(feat_dim, 1)
        self.domain_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, x: torch.Tensor, *, grl_lambda: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.feature_extractor(x)
        label_logits = self.label_head(feats).squeeze(-1)
        rev_feats = _GradientReversalFn.apply(feats, grl_lambda)
        domain_logits = self.domain_head(rev_feats).squeeze(-1)
        return label_logits, domain_logits


class DANNDetector:
    """Domain-Adversarial Neural Network (Ganin et al.) trained on labeled source + unlabeled target."""

    def __init__(
        self,
        *,
        hidden_dim: int = 48,
        epochs: int = 20,
        batch_size: int = 128,
        lr: float = 2e-3,
        grl_lambda: float = 0.4,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.grl_lambda = grl_lambda
        self.seed = seed
        self.version = "dann-uda-v1.0.0"
        self._net: _DANNNet | None = None

    def fit(
        self,
        x_source: np.ndarray,
        y_source_binary: np.ndarray,
        x_target_unlabeled: np.ndarray,
    ) -> DANNDetector:
        """Train DANN using labeled source flows and UNLABELED target features only."""
        torch.manual_seed(self.seed)
        xs = np.asarray(x_source, dtype=np.float32)
        ys = np.asarray(y_source_binary, dtype=np.float32)
        xt = np.asarray(x_target_unlabeled, dtype=np.float32)

        self._net = _DANNNet(input_dim=xs.shape[1], hidden_dim=self.hidden_dim)
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr, weight_decay=1e-4)

        pos = float(np.sum(ys == 1.0))
        neg = float(np.sum(ys == 0.0))
        label_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([max(neg / max(pos, 1.0), 1.0)], dtype=torch.float32))
        domain_loss_fn = nn.BCEWithLogitsLoss()

        txs = torch.from_numpy(xs)
        tys = torch.from_numpy(ys)
        txt = torch.from_numpy(xt)
        n_s, n_t = len(txs), len(txt)

        self._net.train()
        for ep in range(self.epochs):
            # Progressive GRL schedule
            p = float(ep + 1) / max(self.epochs, 1)
            lam = self.grl_lambda * (2.0 / (1.0 + np.exp(-5.0 * p)) - 1.0)
            perm_s = torch.randperm(n_s)
            perm_t = torch.randperm(n_t)

            steps = max(min(n_s, n_t) // self.batch_size, 1)
            for step in range(steps):
                s_idx = perm_s[step * self.batch_size : (step + 1) * self.batch_size]
                t_idx = perm_t[step * self.batch_size : (step + 1) * self.batch_size]
                if len(s_idx) < 4 or len(t_idx) < 4:
                    continue
                bx_s, by_s = txs[s_idx], tys[s_idx]
                bx_t = txt[t_idx]

                opt.zero_grad()
                lbl_logits_s, dom_logits_s = self._net(bx_s, grl_lambda=lam)
                _, dom_logits_t = self._net(bx_t, grl_lambda=lam)

                loss_cls = label_loss_fn(lbl_logits_s, by_s)
                loss_dom = domain_loss_fn(dom_logits_s, torch.zeros_like(dom_logits_s)) + domain_loss_fn(
                    dom_logits_t, torch.ones_like(dom_logits_t)
                )
                loss = loss_cls + 0.5 * loss_dom
                loss.backward()
                nn.utils.clip_grad_norm_(self._net.parameters(), 1.0)
                opt.step()
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return malicious probability estimates in [0, 1]."""
        if self._net is None:
            raise RuntimeError("DANNDetector must be fitted before prediction.")
        self._net.eval()
        with torch.no_grad():
            tx = torch.from_numpy(np.asarray(x, dtype=np.float32))
            logits, _ = self._net(tx, grl_lambda=0.0)
            return torch.sigmoid(logits).numpy().astype(np.float64)


class SubspaceAlignmentAdapter:
    """Unsupervised Subspace Alignment (Fernando et al., ICCV 2013) projecting source PCA onto unlabeled target PCA."""

    def __init__(self, *, n_components: int | None = None) -> None:
        self.n_components = n_components
        self._src_mean: np.ndarray | None = None
        self._tgt_mean: np.ndarray | None = None
        self._xs_aligned_proj: np.ndarray | None = None
        self._xt_proj: np.ndarray | None = None

    def fit(self, x_source: np.ndarray, x_target_unlabeled: np.ndarray) -> SubspaceAlignmentAdapter:
        """Fit PCA subspaces strictly on source and UNLABELED target adaptation features (zero target labels)."""
        xs = np.asarray(x_source, dtype=np.float64)
        xt = np.asarray(x_target_unlabeled, dtype=np.float64)
        d = min(xs.shape[1], xt.shape[1])
        k = min(self.n_components or max(d - 2, 2), d)

        self._src_mean = np.mean(xs, axis=0)
        self._tgt_mean = np.mean(xt, axis=0)

        xs_c = xs - self._src_mean
        xt_c = xt - self._tgt_mean

        _, _, vt_s = np.linalg.svd(xs_c, full_matrices=False)
        _, _, vt_t = np.linalg.svd(xt_c, full_matrices=False)
        basis_s = vt_s[:k].T  # (d, k)
        basis_t = vt_t[:k].T  # (d, k)
        # Optimal linear mapping M* = X_S^T X_T aligns source coordinates to target principal subspace
        m_star = basis_s.T @ basis_t
        self._xs_aligned_proj = basis_s @ m_star  # (d, k)
        self._xt_proj = basis_t  # (d, k)
        return self

    def transform_source(self, x_source: np.ndarray) -> np.ndarray:
        if self._src_mean is None or self._xs_aligned_proj is None:
            raise RuntimeError("SubspaceAlignmentAdapter must be fitted first.")
        return (np.asarray(x_source, dtype=np.float64) - self._src_mean) @ self._xs_aligned_proj

    def transform_target(self, x_target: np.ndarray) -> np.ndarray:
        if self._tgt_mean is None or self._xt_proj is None:
            raise RuntimeError("SubspaceAlignmentAdapter must be fitted first.")
        return (np.asarray(x_target, dtype=np.float64) - self._tgt_mean) @ self._xt_proj


def augment_source_domain_jitter(
    x_source: np.ndarray,
    y_source: np.ndarray,
    *,
    n_views: int = 2,
    scale_std: float = 0.25,
    noise_std: float = 0.15,
    dropout_prob: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-shot Domain Generalization augmentation (ZERO target data): multi-scale jitter + feature dropout."""
    rng = np.random.default_rng(seed)
    xs_list = [np.asarray(x_source, dtype=np.float64)]
    ys_list = [np.asarray(y_source, dtype=int)]
    base_x = xs_list[0]
    for _ in range(n_views):
        # Random multiplicative domain scaling per feature + additive sensor jitter + feature masking
        col_scales = np.clip(rng.normal(1.0, scale_std, size=(1, base_x.shape[1])), 0.4, 2.0)
        noise = rng.normal(0.0, noise_std, size=base_x.shape)
        mask = (rng.random(size=base_x.shape) >= dropout_prob).astype(np.float64)
        aug = (base_x * col_scales + noise) * mask
        xs_list.append(aug)
        ys_list.append(ys_list[0])
    return np.vstack(xs_list), np.concatenate(ys_list)
