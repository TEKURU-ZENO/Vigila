"""AttackProgressionForecaster with Dirichlet-smoothed transitions and calibrated uncertainty intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

ATTACK_STAGES: tuple[str, ...] = (
    "RECONNAISSANCE",
    "INITIAL_ACCESS",
    "CREDENTIAL_ACCESS",
    "EXECUTION",
    "COMMAND_AND_CONTROL",
    "LATERAL_MOVEMENT",
    "EXFILTRATION_OR_IMPACT",
)

_LABEL_TO_STAGE: dict[str, str] = {
    "PORTSCAN": "RECONNAISSANCE",
    "WEB_ATTACK": "INITIAL_ACCESS",
    "BRUTEFORCE": "CREDENTIAL_ACCESS",
    "BOTNET": "COMMAND_AND_CONTROL",
    "LATERAL_MOVEMENT": "LATERAL_MOVEMENT",
    "INFILTRATION": "EXFILTRATION_OR_IMPACT",
    "DOS": "EXFILTRATION_OR_IMPACT",
    "DDOS": "EXFILTRATION_OR_IMPACT",
    "UNKNOWN_SUSPICIOUS": "EXECUTION",
}


@dataclass(frozen=True, slots=True)
class StageForecast:
    """Probabilistic forecast for a candidate next attack stage with 90% credible interval."""

    next_stage: str
    probability: float
    ci_90_low: float
    ci_90_high: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_stage": self.next_stage,
            "probability": round(self.probability, 4),
            "ci_90": [round(self.ci_90_low, 4), round(self.ci_90_high, 4)],
        }


@dataclass(slots=True)
class ProgressionForecastReport:
    """Complete uncertainty-calibrated attack progression forecast."""

    observed_stages: list[str]
    current_stage: str
    candidate_next_stages: list[StageForecast]
    escalation_probability: float
    epistemic_uncertainty: float
    calibration_samples: int
    caveat: str = (
        "Forecasts express statistical progression likelihoods with explicit uncertainty, "
        "not deterministic knowledge of attacker intent."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_stages": self.observed_stages,
            "current_stage": self.current_stage,
            "candidate_next_stages": [s.to_dict() for s in self.candidate_next_stages],
            "escalation_probability": round(self.escalation_probability, 4),
            "epistemic_uncertainty": round(self.epistemic_uncertainty, 4),
            "calibration_samples": self.calibration_samples,
            "caveat": self.caveat,
        }


class AttackProgressionForecaster:
    """Bayesian Dirichlet-Markov sequence forecaster quantifying epistemic uncertainty."""

    def __init__(self, *, prior_alpha: float = 0.75) -> None:
        self.prior_alpha = prior_alpha
        self.stage_to_idx = {s: i for i, s in enumerate(ATTACK_STAGES)}
        n = len(ATTACK_STAGES)
        # Weak informative domain prior favoring forward kill-chain progression
        self._counts = np.full((n, n), prior_alpha, dtype=np.float64)
        for i in range(n - 1):
            self._counts[i, i + 1] += 2.0
            if i + 2 < n:
                self._counts[i, i + 2] += 0.75
        self._counts[n - 1, n - 1] += 2.0
        self._observed_transitions = 0

    def fit_historical_sequences(self, incident_stage_sequences: list[list[str]]) -> AttackProgressionForecaster:
        """Update transition counts from verified historical incident timelines."""
        for seq in incident_stage_sequences:
            mapped = [self.map_label_to_stage(s) for s in seq]
            for prev_s, next_s in zip(mapped[:-1], mapped[1:], strict=True):
                i = self.stage_to_idx[prev_s]
                j = self.stage_to_idx[next_s]
                self._counts[i, j] += 1.0
                self._observed_transitions += 1
        return self

    @staticmethod
    def map_label_to_stage(raw: str) -> str:
        upper = raw.strip().upper()
        if upper in ATTACK_STAGES:
            return upper
        return _LABEL_TO_STAGE.get(upper, "EXECUTION")

    def forecast(
        self,
        observed_labels_or_stages: list[str],
        *,
        top_k: int = 3,
        mc_samples: int = 400,
        seed: int = 42,
    ) -> ProgressionForecastReport:
        """Predict next probable attack stages with Monte Carlo Dirichlet 90% credible intervals."""
        stages = [self.map_label_to_stage(s) for s in observed_labels_or_stages] or ["RECONNAISSANCE"]
        current = stages[-1]
        idx = self.stage_to_idx[current]
        alpha_vec = self._counts[idx]

        rng = np.random.default_rng(seed)
        draws = rng.dirichlet(alpha_vec, size=mc_samples)
        means = np.mean(draws, axis=0)
        lo_90 = np.quantile(draws, 0.05, axis=0)
        hi_90 = np.quantile(draws, 0.95, axis=0)

        # Normalized entropy of posterior mean + Dirichlet concentration uncertainty
        eps = 1e-12
        entropy = float(-np.sum(means * np.log(np.clip(means, eps, 1.0))) / np.log(len(ATTACK_STAGES)))
        concentration_unc = float(len(ATTACK_STAGES) / (np.sum(alpha_vec) + len(ATTACK_STAGES)))
        epistemic_unc = min(1.0, 0.6 * entropy + 0.4 * concentration_unc)

        # Escalation probability = probability of advancing to LATERAL_MOVEMENT or EXFILTRATION_OR_IMPACT
        esc_indices = [
            self.stage_to_idx["LATERAL_MOVEMENT"],
            self.stage_to_idx["EXFILTRATION_OR_IMPACT"],
        ]
        escalation_prob = float(np.sum(means[esc_indices]))

        ranked = np.argsort(-means)[:top_k]
        candidates = [
            StageForecast(
                next_stage=ATTACK_STAGES[int(i)],
                probability=float(means[int(i)]),
                ci_90_low=float(lo_90[int(i)]),
                ci_90_high=float(hi_90[int(i)]),
            )
            for i in ranked
        ]

        return ProgressionForecastReport(
            observed_stages=stages,
            current_stage=current,
            candidate_next_stages=candidates,
            escalation_probability=min(max(escalation_prob, 0.0), 1.0),
            epistemic_uncertainty=round(epistemic_unc, 4),
            calibration_samples=self._observed_transitions,
        )

    @staticmethod
    def evaluate_forecast_calibration(
        predicted_probs: list[float],
        observed_outcomes: list[int],
    ) -> dict[str, float]:
        """Measure Brier score of progression forecasts against observed outcomes."""
        p = np.clip(np.asarray(predicted_probs, dtype=float), 0.0, 1.0)
        y = np.asarray(observed_outcomes, dtype=float)
        if len(p) == 0:
            return {"brier_score": 0.0, "mean_predicted": 0.0, "observed_rate": 0.0}
        return {
            "brier_score": round(float(np.mean((p - y) ** 2)), 5),
            "mean_predicted": round(float(np.mean(p)), 5),
            "observed_rate": round(float(np.mean(y)), 5),
        }
