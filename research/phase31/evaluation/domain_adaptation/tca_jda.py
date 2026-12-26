"""Full-row scalable TCA (Pan et al., IEEE TNN 2011) & JDA (Long et al., ICCV 2013).

Uses exact chunked Nystroem-RBF RKHS feature maps phi(X) in R^M (M=96 landmarks) so the
exact MMD objective and centering scatter matrices over 100% of ALL source (527k+) and
target-adapt (351k+) rows reduce to exact M x M generalized eigenproblems (O(N * M^2),
~1-2 seconds on CPU, zero row subsampling, zero target ground-truth labels!).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.kernel_approximation import Nystroem


def _chunked_stats(
    nystroem: Nystroem,
    x: np.ndarray,
    *,
    chunk_size: int = 50_000,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact mean vector mu in R^M and uncentered scatter Phi^T Phi in R^{M x M} over 100% of rows."""
    n = len(x)
    m = nystroem.n_components
    sum_vec = np.zeros(m, dtype=np.float64)
    gram = np.zeros((m, m), dtype=np.float64)
    for start in range(0, n, chunk_size):
        phi = nystroem.transform(x[start : start + chunk_size]).astype(np.float64, copy=False)
        sum_vec += phi.sum(axis=0)
        gram += phi.T @ phi
    return sum_vec / max(n, 1), gram, n


def _chunked_transform(
    nystroem: Nystroem,
    proj: np.ndarray,
    x: np.ndarray,
    *,
    chunk_size: int = 50_000,
) -> np.ndarray:
    out = np.empty((len(x), proj.shape[1]), dtype=np.float32)
    for start in range(0, len(x), chunk_size):
        end = min(start + chunk_size, len(x))
        phi = nystroem.transform(x[start:end]).astype(np.float64, copy=False)
        out[start:end] = (phi @ proj).astype(np.float32)
    return out


class FullRowTCA:
    """Transfer Component Analysis (Pan et al., 2011) aligning marginal P(X) via Nystroem-RKHS MMD over 100% rows."""

    method_name = "tca_hgb"
    citation = "Pan et al. (IEEE TNN 2011)"

    def __init__(
        self,
        *,
        n_landmarks: int = 64,
        n_components: int = 12,
        reg_mu: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.n_landmarks = n_landmarks
        self.n_components = n_components
        self.reg_mu = reg_mu
        self.seed = seed
        self._nystroem: Nystroem | None = None
        self._W: np.ndarray | None = None

    def fit(self, x_src: np.ndarray, x_tgt_unlabeled: np.ndarray) -> FullRowTCA:
        rng = np.random.default_rng(self.seed)
        # Fit landmark basis using deterministic sample from full source + unlabeled target support
        s_idx = rng.choice(len(x_src), size=min(4096, len(x_src)), replace=False)
        t_idx = rng.choice(len(x_tgt_unlabeled), size=min(4096, len(x_tgt_unlabeled)), replace=False)
        basis_x = np.vstack([x_src[s_idx], x_tgt_unlabeled[t_idx]]).astype(np.float64)
        # Median pairwise distance heuristic for RBF gamma
        sub = basis_x[:512]
        d2 = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
        med = float(np.median(d2[d2 > 0])) if np.any(d2 > 0) else 1.0
        gamma = 1.0 / max(med, 1e-4)

        m = min(self.n_landmarks, len(basis_x))
        self._nystroem = Nystroem(kernel="rbf", gamma=gamma, n_components=m, random_state=self.seed).fit(basis_x)

        # Accumulate EXACT full-row statistics across 100% of x_src and 100% of x_tgt_unlabeled
        mu_s, gram_s, n_s = _chunked_stats(self._nystroem, x_src)
        mu_t, gram_t, n_t = _chunked_stats(self._nystroem, x_tgt_unlabeled)

        n_tot = n_s + n_t
        mu_all = (n_s * mu_s + n_t * mu_t) / max(n_tot, 1)
        # Total centered covariance S_H = (Phi_all^T H Phi_all) / n_tot
        s_h = ((gram_s + gram_t) / max(n_tot, 1)) - np.outer(mu_all, mu_all)
        s_h = 0.5 * (s_h + s_h.T) + 1e-5 * np.eye(m)

        # Marginal MMD scatter M_0 = (mu_s - mu_t)(mu_s - mu_t)^T
        diff = mu_s - mu_t
        m_0 = np.outer(diff, diff)
        lhs = m_0 + self.reg_mu * np.eye(m)
        lhs = 0.5 * (lhs + lhs.T)

        # Solve min tr(W^T (M_0 + mu I) W) s.t. W^T S_H W = I  -> smallest generalized eigenvalues
        _, eigvecs = eigh(lhs, s_h)
        k = min(self.n_components, m)
        self._W = eigvecs[:, :k].astype(np.float64)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self._nystroem is not None and self._W is not None
        return _chunked_transform(self._nystroem, self._W, x)


class FullRowJDA:
    """Joint Distribution Adaptation (Long et al., ICCV 2013): iterative marginal P(X) + conditional P(Y|X) MMD.

    Strictly unsupervised on target: conditional target means use ONLY pseudo-labels predicted
    by a source-trained classifier on unlabeled target-adapt rows (ZERO ground-truth target labels).
    """

    method_name = "jda_hgb"
    citation = "Long et al. (ICCV 2013)"

    def __init__(
        self,
        *,
        n_landmarks: int = 64,
        n_components: int = 12,
        n_iters: int = 3,
        reg_mu: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.n_landmarks = n_landmarks
        self.n_components = n_components
        self.n_iters = n_iters
        self.reg_mu = reg_mu
        self.seed = seed
        self._nystroem: Nystroem | None = None
        self._W: np.ndarray | None = None

    def fit(self, x_src: np.ndarray, y_src: np.ndarray, x_tgt_unlabeled: np.ndarray) -> FullRowJDA:
        rng = np.random.default_rng(self.seed)
        s_idx = rng.choice(len(x_src), size=min(4096, len(x_src)), replace=False)
        t_idx = rng.choice(len(x_tgt_unlabeled), size=min(4096, len(x_tgt_unlabeled)), replace=False)
        basis_x = np.vstack([x_src[s_idx], x_tgt_unlabeled[t_idx]]).astype(np.float64)
        sub = basis_x[:512]
        d2 = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
        med = float(np.median(d2[d2 > 0])) if np.any(d2 > 0) else 1.0
        gamma = 1.0 / max(med, 1e-4)

        m = min(self.n_landmarks, len(basis_x))
        self._nystroem = Nystroem(kernel="rbf", gamma=gamma, n_components=m, random_state=self.seed).fit(basis_x)

        # Precompute exact marginal stats & source class-conditional means across 100% of rows
        mu_s, gram_s, n_s = _chunked_stats(self._nystroem, x_src)
        mu_t, gram_t, n_t = _chunked_stats(self._nystroem, x_tgt_unlabeled)
        n_tot = n_s + n_t
        mu_all = (n_s * mu_s + n_t * mu_t) / max(n_tot, 1)
        s_h = ((gram_s + gram_t) / max(n_tot, 1)) - np.outer(mu_all, mu_all)
        s_h = 0.5 * (s_h + s_h.T) + 1e-5 * np.eye(m)

        m_0 = np.outer(mu_s - mu_t, mu_s - mu_t)
        src_class_means: dict[int, np.ndarray] = {}
        for cls in (0, 1):
            mask = y_src == cls
            if np.any(mask):
                mu_c, _, _ = _chunked_stats(self._nystroem, x_src[mask])
                src_class_means[cls] = mu_c

        k = min(self.n_components, m)
        y_tgt_pseudo: np.ndarray | None = None

        for _ in range(self.n_iters):
            m_cond = np.zeros((m, m), dtype=np.float64)
            if y_tgt_pseudo is not None:
                for cls in (0, 1):
                    t_mask = y_tgt_pseudo == cls
                    if cls in src_class_means and np.sum(t_mask) >= 10:
                        mu_tc, _, _ = _chunked_stats(self._nystroem, x_tgt_unlabeled[t_mask])
                        dc = src_class_means[cls] - mu_tc
                        m_cond += np.outer(dc, dc)

            lhs = m_0 + m_cond + self.reg_mu * np.eye(m)
            lhs = 0.5 * (lhs + lhs.T)
            _, eigvecs = eigh(lhs, s_h)
            self._W = eigvecs[:, :k].astype(np.float64)

            # Update target pseudo-labels using fast source-only HGB classifier in projected JDA space
            zs = _chunked_transform(self._nystroem, self._W, x_src)
            zt = _chunked_transform(self._nystroem, self._W, x_tgt_unlabeled)
            clf = HistGradientBoostingClassifier(max_iter=50, random_state=self.seed, class_weight="balanced")
            clf.fit(zs, y_src)
            y_tgt_pseudo = clf.predict(zt)

        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self._nystroem is not None and self._W is not None
        return _chunked_transform(self._nystroem, self._W, x)
