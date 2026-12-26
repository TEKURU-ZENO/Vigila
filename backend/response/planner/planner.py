"""ResponsePlanner & RiskEvaluator creating idempotent, TTL-bounded defensive plans."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.governance.safety.guard import AssetTier
from backend.response.policy_engine.engine import ResponseActionType


@dataclass(frozen=True, slots=True)
class OperationalRiskAssessment:
    """Pre-execution operational disruption estimate."""

    disruption_score: float  # 0.0 - 1.0
    blast_radius_level: str  # LOW | MEDIUM | HIGH | CRITICAL
    reversible: bool
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "disruption_score": round(self.disruption_score, 4),
            "blast_radius_level": self.blast_radius_level,
            "reversible": self.reversible,
            "notes": self.notes,
        }


@dataclass(slots=True)
class ResponseActionPlan:
    """Structured defensive action plan submitted to PolicyEngine and ApprovalManager."""

    action_id: str
    idempotency_key: str
    incident_id: str
    action_type: ResponseActionType
    target_entity: str
    target_asset_tier: AssetTier
    confidence: float
    corroborating_signals: int
    ttl_seconds: int
    risk_assessment: OperationalRiskAssessment
    rationale: str
    target_segment: str = "default"
    plan_digest: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime = field(default_factory=lambda: datetime.now(UTC) + timedelta(minutes=15))

    def compute_digest(self) -> str:
        """Deterministic SHA-256 digest binding action plan parameters to approval tickets."""
        canonical = (
            f"{self.incident_id}|{self.action_type.value}|{self.target_entity.lower()}|"
            f"{self.target_asset_tier.value}|{self.target_segment}|{self.ttl_seconds}"
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "idempotency_key": self.idempotency_key,
            "incident_id": self.incident_id,
            "action_type": self.action_type.value,
            "target_entity": self.target_entity,
            "target_asset_tier": self.target_asset_tier.value,
            "target_segment": self.target_segment,
            "confidence": round(self.confidence, 4),
            "corroborating_signals": self.corroborating_signals,
            "ttl_seconds": self.ttl_seconds,
            "risk_assessment": self.risk_assessment.to_dict(),
            "rationale": self.rationale,
            "plan_digest": self.plan_digest or self.compute_digest(),
            "created_at": self.created_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
        }


class RiskEvaluator:
    """Estimates operational service disruption before executing a defensive action."""

    @staticmethod
    def evaluate(action_type: ResponseActionType, tier: AssetTier) -> OperationalRiskAssessment:
        base_action = {
            ResponseActionType.INCREASE_MONITORING: 0.05,
            ResponseActionType.ESCALATE: 0.02,
            ResponseActionType.BLOCK_IOC: 0.20,
            ResponseActionType.RATE_LIMIT: 0.35,
            ResponseActionType.ISOLATE_ENDPOINT: 0.65,
        }[action_type]
        tier_mult = {
            AssetTier.TIER_0: 1.5,
            AssetTier.TIER_1: 1.3,
            AssetTier.TIER_2: 0.9,
            AssetTier.TIER_3: 0.5,
        }[tier]
        score = min(1.0, base_action * tier_mult)
        if score >= 0.75:
            level = "CRITICAL"
        elif score >= 0.50:
            level = "HIGH"
        elif score >= 0.25:
            level = "MEDIUM"
        else:
            level = "LOW"
        return OperationalRiskAssessment(
            disruption_score=score,
            blast_radius_level=level,
            reversible=True,
            notes=f"{action_type.value} on {tier.value} asset estimated as {level} operational impact.",
        )


class ResponsePlanner:
    """Builds deterministic, idempotent, TTL-bounded ResponseActionPlan proposals."""

    @staticmethod
    def build_plan(
        *,
        incident_id: str,
        action_type: ResponseActionType,
        target_entity: str,
        target_asset_tier: AssetTier,
        confidence: float,
        corroborating_signals: int,
        ttl_seconds: int = 900,
        rationale: str = "",
        idempotency_key: str | None = None,
        target_segment: str = "default",
        plan_expiry_seconds: int = 900,
    ) -> ResponseActionPlan:
        raw_idem = f"{incident_id}:{action_type.value}:{target_entity.lower()}"
        idem_key = idempotency_key or hashlib.sha256(raw_idem.encode("utf-8")).hexdigest()[:32]
        risk = RiskEvaluator.evaluate(action_type, target_asset_tier)
        now = datetime.now(UTC)
        plan = ResponseActionPlan(
            action_id=f"act_{uuid.uuid4().hex[:16]}",
            idempotency_key=idem_key,
            incident_id=incident_id,
            action_type=action_type,
            target_entity=target_entity,
            target_asset_tier=target_asset_tier,
            target_segment=target_segment,
            confidence=confidence,
            corroborating_signals=corroborating_signals,
            ttl_seconds=ttl_seconds,
            risk_assessment=risk,
            rationale=rationale or f"Proposed {action_type.value} for incident {incident_id}.",
            created_at=now,
            expires_at=now + timedelta(seconds=max(plan_expiry_seconds, 1)),
        )
        plan.plan_digest = plan.compute_digest()
        return plan
