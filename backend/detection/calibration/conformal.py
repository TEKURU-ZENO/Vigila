"""Mondrian Split-Conformal Prediction & Bounded-FPR Abstention Gate (Blue Team Safety Control).

Uses class-conditional nonconformity scores calibrated strictly on held-out calibration data
(e.g., source validation set — ZERO target test labels!) to emit exact prediction sets:
  - `{0}`    -> `ALLOW_BENIGN`           (confident benign)
  - `{0, 1}` -> `INVESTIGATION_REQUIRED` (uncertain / OOD abstention routed to analyst)
  - `{1}`    -> `SUSPICIOUS_TRIAGE`      (confident malicious candidate)

Under exchangeability, Mondrian conformal guarantees finite-sample false-alarm control:
  P(0 not in C(X) | Y = 0) <= alpha_benign
and attack miss control:
  P(1 not in C(X) | Y = 1) <= alpha_attack.
Under cross-network distribution shift, empirical violations are surfaced honestly so operators
treat abstention/drift spikes as an explicit signal to pause automated escalation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np


class ConformalDisposition(StrEnum):
    ALLOW_BENIGN = "ALLOW_BENIGN"
    INVESTIGATION_REQUIRED = "INVESTIGATION_REQUIRED"
    SUSPICIOUS_TRIAGE = "SUSPICIOUS_TRIAGE"
    EMPTY_UNRECOGNIZED = "EMPTY_UNRECOGNIZED"


@dataclass(frozen=True, slots=True)
class ConformalDecision:
    prediction_set: tuple[int, ...]
    disposition: ConformalDisposition
    p_value_benign: float
    p_value_malicious: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction_set": list(self.prediction_set),
            "disposition": self.disposition.value,
            "p_value_benign": round(self.p_value_benign, 5),
            "p_value_malicious": round(self.p_value_malicious, 5),
        }


class SplitConformalGate:
    """Class-conditional (Mondrian) split-conformal abstention gate for intrusion detection scores."""

    def __init__(self, *, alpha_benign: float = 0.05, alpha_attack: float = 0.05) -> None:
        if not (0.0 < alpha_benign < 1.0 and 0.0 < alpha_attack < 1.0):
            raise ValueError("alpha_benign and alpha_attack must lie strictly in (0, 1).")
        self.alpha_benign = float(alpha_benign)
        self.alpha_attack = float(alpha_attack)
        self._cal_scores_benign: np.ndarray | None = None
        self._cal_scores_attack: np.ndarray | None = None
        self.q_benign_cutoff: float = 1.0
        self.q_attack_cutoff: float = 0.0

    def fit(self, cal_probs: np.ndarray, y_cal: np.ndarray) -> SplitConformalGate:
        """Calibrate Mondrian quantiles strictly on labeled validation data."""
        p = np.clip(np.asarray(cal_probs, dtype=np.float64), 0.0, 1.0)
        y = np.asarray(y_cal, dtype=np.uint8)
        ben = np.sort(p[y == 0])  # nonconformity for Y=0 is s_0(x) = p(x)
        atk = np.sort(1.0 - p[y == 1])  # nonconformity for Y=1 is s_1(x) = 1 - p(x)
        if len(ben) == 0 or len(atk) == 0:
            raise ValueError("Calibration set must contain both benign (0) and malicious (1) observations.")

        self._cal_scores_benign = ben
        self._cal_scores_attack = atk

        # Exact finite-sample conformal quantile ceil((n + 1)(1 - alpha)) / n
        kb = min(int(np.ceil((len(ben) + 1) * (1.0 - self.alpha_benign))), len(ben))
        ka = min(int(np.ceil((len(atk) + 1) * (1.0 - self.alpha_attack))), len(atk))
        self.q_benign_cutoff = float(ben[kb - 1])
        self.q_attack_cutoff = float(1.0 - atk[ka - 1])
        return self

    def predict_batch(self, probs: np.ndarray) -> dict[str, Any]:
        """Vectorized conformal set evaluation returning counts, empirical FPR, coverage & abstention rate."""
        if self._cal_scores_benign is None or self._cal_scores_attack is None:
            raise RuntimeError("SplitConformalGate must be fitted before prediction.")
        p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
        in_benign = p <= self.q_benign_cutoff
        in_attack = p >= self.q_attack_cutoff

        only_benign = in_benign & (~in_attack)
        only_attack = (~in_benign) & in_attack
        abstain = in_benign & in_attack
        empty = (~in_benign) & (~in_attack)
        return {
            "in_benign": in_benign,
            "in_attack": in_attack,
            "only_benign": only_benign,
            "only_attack": only_attack,
            "abstain": abstain,
            "empty": empty,
            "n_total": int(len(p)),
            "abstention_rate": float(np.mean(abstain)),
            "empty_set_rate": float(np.mean(empty)),
            "suspicious_triage_rate": float(np.mean(only_attack)),
            "allow_benign_rate": float(np.mean(only_benign)),
        }

    def evaluate(self, probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
        """Evaluate empirical Mondrian coverage, false-alarm rate, attack miss rate & abstention rate."""
        y = np.asarray(y_true, dtype=np.uint8)
        out = self.predict_batch(probs)
        ben_m = y == 0
        atk_m = y == 1
        ben_coverage = float(np.mean(out["in_benign"][ben_m])) if np.any(ben_m) else 1.0
        atk_coverage = float(np.mean(out["in_attack"][atk_m])) if np.any(atk_m) else 1.0
        # Auto-blocking / triage FPR strictly counts confident {1}-only predictions (excluding abstentions)
        strict_fpr = float(np.mean(out["only_attack"][ben_m])) if np.any(ben_m) else 0.0
        strict_recall = float(np.mean(out["only_attack"][atk_m])) if np.any(atk_m) else 0.0
        # Total benign error (0 omitted from prediction set = alpha_benign target under exchangeability)
        ben_miscov = 1.0 - ben_coverage
        return {
            "alpha_benign_target": self.alpha_benign,
            "alpha_attack_target": self.alpha_attack,
            "q_benign_cutoff": round(self.q_benign_cutoff, 6),
            "q_attack_cutoff": round(self.q_attack_cutoff, 6),
            "n_samples": int(len(y)),
            "benign_coverage": round(ben_coverage, 5),
            "benign_miscoverage_rate": round(ben_miscov, 5),
            "attack_coverage": round(atk_coverage, 5),
            "strict_triage_fpr_excluding_abstain": round(strict_fpr, 5),
            "strict_triage_recall_excluding_abstain": round(strict_recall, 5),
            "abstention_rate": round(out["abstention_rate"], 5),
            "empty_set_rate": round(out["empty_set_rate"], 5),
            "shift_violation_detected": bool(ben_miscov > self.alpha_benign + 0.02),
        }

    def decide_single(self, prob: float) -> ConformalDecision:
        if self._cal_scores_benign is None or self._cal_scores_attack is None:
            raise RuntimeError("SplitConformalGate must be fitted before prediction.")
        p = float(np.clip(prob, 0.0, 1.0))
        # Smoothed conformal p-values
        nb = len(self._cal_scores_benign)
        na = len(self._cal_scores_attack)
        pv_b = float((np.sum(self._cal_scores_benign >= p) + 1) / (nb + 1))
        pv_a = float((np.sum(self._cal_scores_attack >= (1.0 - p)) + 1) / (na + 1))
        in_b = p <= self.q_benign_cutoff
        in_a = p >= self.q_attack_cutoff
        if in_b and in_a:
            return ConformalDecision((0, 1), ConformalDisposition.INVESTIGATION_REQUIRED, pv_b, pv_a)
        if in_a:
            return ConformalDecision((1,), ConformalDisposition.SUSPICIOUS_TRIAGE, pv_b, pv_a)
        if in_b:
            return ConformalDecision((0,), ConformalDisposition.ALLOW_BENIGN, pv_b, pv_a)
        return ConformalDecision((), ConformalDisposition.EMPTY_UNRECOGNIZED, pv_b, pv_a)
