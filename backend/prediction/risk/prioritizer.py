"""PredictiveRiskEngine unifying progression forecasts, blast radius, and Tier 0–3 prioritization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.governance.safety.guard import AssetTier
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph
from backend.investigation.incidents.manager import CanonicalIncident
from backend.prediction.forecasting.progression import (
    AttackProgressionForecaster,
    ProgressionForecastReport,
)
from backend.prediction.propagation.exposure import AssetExposureAnalyzer, AssetExposureEstimate


@dataclass(slots=True)
class HorizonRiskEstimate:
    """Calibrated risk forecast over a specific lookahead horizon."""

    horizon: str  # 15m | 1h | 24h
    risk_score: float
    ci_90_low: float
    ci_90_high: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "risk_score": round(self.risk_score, 4),
            "ci_90": [round(self.ci_90_low, 4), round(self.ci_90_high, 4)],
        }


@dataclass(slots=True)
class PredictiveAlert:
    """Anticipatory risk assessment with explicit uncertainty intervals and priority assets."""

    incident_id: str
    progression_forecast: ProgressionForecastReport
    exposed_assets: list[AssetExposureEstimate]
    horizon_forecasts: list[HorizonRiskEstimate]
    tier0_or_tier1_at_risk: bool
    recommended_proactive_action: str
    uncertainty_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "progression_forecast": self.progression_forecast.to_dict(),
            "exposed_assets": [e.to_dict() for e in self.exposed_assets],
            "horizon_forecasts": [h.to_dict() for h in self.horizon_forecasts],
            "tier0_or_tier1_at_risk": self.tier0_or_tier1_at_risk,
            "recommended_proactive_action": self.recommended_proactive_action,
            "uncertainty_note": self.uncertainty_note,
        }


class PredictiveRiskEngine:
    """Generates calibrated multi-horizon risk forecasts and critical asset priority rankings."""

    def __init__(
        self,
        *,
        forecaster: AttackProgressionForecaster | None = None,
        exposure_analyzer: AssetExposureAnalyzer | None = None,
    ) -> None:
        self.forecaster = forecaster or AttackProgressionForecaster()
        self.exposure_analyzer = exposure_analyzer or AssetExposureAnalyzer()

    def predict_for_incident(
        self,
        incident: CanonicalIncident,
        cyber_graph: TemporalCyberGraph,
        *,
        asset_tiers: dict[str, AssetTier] | None = None,
    ) -> PredictiveAlert:
        """Estimate likely attack progression, critical asset exposure, and horizon risk bands."""
        observed_labels: list[str] = []
        for entry in incident.attack_timeline:
            stage = str(entry.get("stage", ""))
            if stage.startswith("DETECTION:"):
                observed_labels.append(stage.split(":", 1)[1])

        prog = self.forecaster.forecast(observed_labels)
        exposed = self.exposure_analyzer.analyze_exposure(
            cyber_graph,
            compromised_entities=incident.affected_assets,
            asset_tiers=asset_tiers,
            max_hops=3,
        )

        tier01_exposed = any(
            e.asset_tier in {AssetTier.TIER_0, AssetTier.TIER_1} and e.exposure_probability >= 0.25 for e in exposed
        )
        max_exposure_risk = exposed[0].weighted_risk_score if exposed else 0.15
        base_risk = min(
            0.98,
            0.40 * incident.confidence + 0.35 * prog.escalation_probability + 0.25 * max_exposure_risk,
        )

        # Risk compounds over longer uncontained horizons while uncertainty bands widen
        horizons: list[HorizonRiskEstimate] = []
        for label, time_factor, unc_mult in (("15m", 0.85, 0.14), ("1h", 1.00, 0.20), ("24h", 1.15, 0.28)):
            r = min(0.99, base_risk * time_factor)
            hw = min(0.40, prog.epistemic_uncertainty * unc_mult + 0.05)
            horizons.append(
                HorizonRiskEstimate(
                    horizon=label,
                    risk_score=r,
                    ci_90_low=max(0.0, r - hw),
                    ci_90_high=min(1.0, r + hw),
                )
            )

        if tier01_exposed:
            action = "ESCALATE_HUMAN_APPROVAL_AND_PROTECT_TIER0_TIER1_SEGMENT"
        elif base_risk >= 0.65:
            action = "INCREASE_TELEMETRY_AND_PREPARE_RATE_LIMIT_PLAN"
        else:
            action = "CONTINUE_TARGETED_MONITORING_AND_GATHER_EVIDENCE"

        return PredictiveAlert(
            incident_id=incident.incident_id,
            progression_forecast=prog,
            exposed_assets=exposed,
            horizon_forecasts=horizons,
            tier0_or_tier1_at_risk=tier01_exposed,
            recommended_proactive_action=action,
            uncertainty_note=(
                f"Epistemic uncertainty={prog.epistemic_uncertainty:.2f}; "
                "all horizon risk intervals reflect statistical exposure estimates."
            ),
        )
