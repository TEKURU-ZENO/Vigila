"""Full-row scalable Subspace Alignment (Fernando et al., ICCV 2013)."""

from __future__ import annotations

import numpy as np

from backend.detection.domain_adaptation.methods import SubspaceAlignmentAdapter


class FullRowSubspaceAlignment:
    """Exact PCA Subspace Alignment over 100% of source and unlabeled target-adapt rows."""

    method_name = "subspace_alignment_hgb"
    citation = "Fernando et al. (ICCV 2013)"

    def __init__(self, n_components: int | None = None) -> None:
        self._adapter = SubspaceAlignmentAdapter(n_components=n_components)

    def fit(self, x_src: np.ndarray, x_tgt_unlabeled: np.ndarray) -> FullRowSubspaceAlignment:
        self._adapter.fit(
            np.asarray(x_src, dtype=np.float64),
            np.asarray(x_tgt_unlabeled, dtype=np.float64),
        )
        return self

    def transform_source(self, x_src: np.ndarray) -> np.ndarray:
        return self._adapter.transform_source(np.asarray(x_src, dtype=np.float64)).astype(np.float32)

    def transform_target(self, x_tgt: np.ndarray) -> np.ndarray:
        return self._adapter.transform_target(np.asarray(x_tgt, dtype=np.float64)).astype(np.float32)
