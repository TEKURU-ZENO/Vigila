"""Full-row scalable CORAL (Sun et al., AAAI 2016) second-order covariance alignment."""

from __future__ import annotations

import numpy as np

from backend.detection.domain_adaptation.methods import CORALAligner


class FullRowCORAL:
    """Exact closed-form CORAL alignment over 100% of source and unlabeled target-adapt rows."""

    method_name = "coral_hgb"
    citation = "Sun, Feng & Saenko (AAAI 2016)"

    def __init__(self, reg_lambda: float = 0.05) -> None:
        self._aligner = CORALAligner(reg_lambda=reg_lambda)

    def fit(self, x_src: np.ndarray, x_tgt_unlabeled: np.ndarray) -> FullRowCORAL:
        self._aligner.fit(
            np.asarray(x_src, dtype=np.float64),
            np.asarray(x_tgt_unlabeled, dtype=np.float64),
        )
        return self

    def transform_source(self, x_src: np.ndarray) -> np.ndarray:
        return self._aligner.transform_source(np.asarray(x_src, dtype=np.float64)).astype(np.float32)

    def transform_target(self, x_tgt: np.ndarray) -> np.ndarray:
        return np.asarray(x_tgt, dtype=np.float32)
