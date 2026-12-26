"""Phases 8–10 API routes: Predictive Intelligence & Policy-Bounded Autonomous Response Engine."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import get_db_session, require_permission
from backend.core.config import AutonomyMode
from backend.core.exceptions import NotFoundError
from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.governance.safety.guard import AssetTier
from backend.graph_intelligence.temporal_graph.graph import TemporalCyberGraph
from backend.investigation.incidents.manager import IncidentManager
from backend.prediction.risk.prioritizer import PredictiveRiskEngine
from backend.response.orchestrator import AutonomousResponseEngine
from backend.response.policy_engine.engine import ResponseActionType
from backend.storage.postgres.models import AssetModel

router = APIRouter(tags=["autonomy"])


class ResponseProposeRequest(BaseModel):
    incident_id: str = Field(min_length=3, max_length=64)
    action_type: ResponseActionType
    target_entity: str = Field(min_length=1, max_length=128)
    target_asset_tier: AssetTier = AssetTier.TIER_2
    confidence: float = Field(ge=0.0, le=1.0)
    corroborating_signals: int = Field(ge=1, le=100)
    ttl_seconds: int = Field(default=900, ge=1, le=86400)
    rationale: str = Field(default="", max_length=500)
    idempotency_key: str | None = Field(default=None, max_length=64)


class ApprovalDecisionRequest(BaseModel):
    approve: bool
    justification: str = Field(min_length=3, max_length=500)


class VerifyActionRequest(BaseModel):
    post_action_malicious_events: int = Field(ge=0)
    confirmed_false_positive: bool = False


class RollbackRequest(BaseModel):
    reason: str = Field(min_length=3, max_length=500)


class AutonomyModeUpdateRequest(BaseModel):
    autonomy_mode: AutonomyMode
    reason: str = Field(min_length=3, max_length=500)


@router.get("/prediction/incidents/{incident_id}")
def predict_incident_progression(
    incident_id: str,
    request: Request,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Generate calibrated attack progression, exposure, and horizon risk forecast for an incident."""
    inc_mgr: IncidentManager = request.app.state.incident_manager
    cyber_graph: TemporalCyberGraph = request.app.state.cyber_graph
    pred_engine: PredictiveRiskEngine = request.app.state.predictive_engine

    incident = inc_mgr.incidents.get(incident_id)
    if incident is None:
        raise NotFoundError(f"Incident '{incident_id}' not found.")

    assets = list(db.execute(select(AssetModel)).scalars())
    tier_map: dict[str, AssetTier] = {}
    for a in assets:
        tier_map[a.asset_id] = AssetTier(a.asset_tier)
        tier_map[a.hostname.lower()] = AssetTier(a.asset_tier)
        if a.ip_address:
            tier_map[a.ip_address] = AssetTier(a.asset_tier)

    alert = pred_engine.predict_for_incident(incident, cyber_graph, asset_tiers=tier_map)
    return alert.to_dict()


@router.put("/response/policy/mode")
def update_autonomy_mode(
    payload: AutonomyModeUpdateRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_POLICIES)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Update active autonomy mode (SECURITY_ADMIN only, audit-logged)."""
    resp_engine: AutonomousResponseEngine = request.app.state.response_engine
    prev = resp_engine.policy_engine.autonomy_mode
    resp_engine.policy_engine.autonomy_mode = payload.autonomy_mode
    request.app.state.settings.vigilia_autonomy_mode = payload.autonomy_mode

    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="response.autonomy_mode_changed",
        resource_type="policy",
        resource_id="autonomy_mode",
        details={
            "from": prev.value,
            "to": payload.autonomy_mode.value,
            "reason": payload.reason,
        },
    )
    return {"previous_mode": prev.value, "autonomy_mode": payload.autonomy_mode.value}


@router.post("/response/propose", status_code=status.HTTP_202_ACCEPTED)
def propose_response_action(
    payload: ResponseProposeRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_INCIDENTS)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Submit a defensive action plan through PolicyEngine -> Approval Gate / Bounded Execution."""
    resp_engine: AutonomousResponseEngine = request.app.state.response_engine
    res = resp_engine.propose_and_handle(
        incident_id=payload.incident_id,
        action_type=payload.action_type,
        target_entity=payload.target_entity,
        target_asset_tier=payload.target_asset_tier,
        confidence=payload.confidence,
        corroborating_signals=payload.corroborating_signals,
        ttl_seconds=payload.ttl_seconds,
        rationale=payload.rationale,
        idempotency_key=payload.idempotency_key,
    )
    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="response.action_proposed",
        resource_type="response_action",
        resource_id=res.plan.action_id,
        details={
            "decision": res.policy_evaluation.decision.value,
            "rule_id": res.policy_evaluation.rule_id,
            "target": payload.target_entity,
            "tier": payload.target_asset_tier.value,
        },
    )
    return res.to_dict()


@router.get("/response/approvals/pending")
def list_pending_approvals(
    request: Request,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
) -> list[dict[str, Any]]:
    """List pending human approval tickets."""
    resp_engine: AutonomousResponseEngine = request.app.state.response_engine
    return [t.to_dict() for t in resp_engine.list_pending_approvals()]


@router.post("/response/approvals/{action_id}")
def decide_approval(
    action_id: str,
    payload: ApprovalDecisionRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.APPROVE_CONTAINMENT_LOW)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Approve or reject a pending response action (Tier 0/1 enforces APPROVE_CONTAINMENT_HIGH)."""
    resp_engine: AutonomousResponseEngine = request.app.state.response_engine
    res = resp_engine.resolve_approval(
        action_id,
        principal=principal,
        approve=payload.approve,
        justification=payload.justification,
    )
    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="response.approval_decided",
        resource_type="response_action",
        resource_id=action_id,
        details={"approved": payload.approve, "justification": payload.justification},
    )
    return res.to_dict()


@router.post("/response/actions/{action_id}/verify")
def verify_executed_action(
    action_id: str,
    payload: VerifyActionRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_INCIDENTS)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Verify real post-action security impact; auto-rolls back if confirmed false positive."""
    resp_engine: AutonomousResponseEngine = request.app.state.response_engine
    if action_id not in resp_engine.adapter.receipts_by_id:
        raise NotFoundError(f"Execution receipt '{action_id}' not found.")
    outcome, receipt = resp_engine.verify_action(
        action_id,
        post_action_malicious_events=payload.post_action_malicious_events,
        confirmed_false_positive=payload.confirmed_false_positive,
    )
    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="response.action_verified",
        resource_type="response_action",
        resource_id=action_id,
        details=outcome.to_dict(),
    )
    return {"verification": outcome.to_dict(), "receipt": receipt.to_dict()}


@router.post("/response/actions/{action_id}/rollback")
def rollback_executed_action(
    action_id: str,
    payload: RollbackRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.APPROVE_CONTAINMENT_LOW)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Manually roll back an executed containment action and restore connectivity."""
    resp_engine: AutonomousResponseEngine = request.app.state.response_engine
    receipt = resp_engine.rollback(action_id, reason=payload.reason)
    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="response.action_rolled_back",
        resource_type="response_action",
        resource_id=action_id,
        details={"reason": payload.reason},
    )
    return receipt.to_dict()


@router.get("/response/receipts")
def list_execution_receipts(
    request: Request,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
) -> list[dict[str, Any]]:
    """List immutable execution receipts."""
    resp_engine: AutonomousResponseEngine = request.app.state.response_engine
    return [r.to_dict() for r in resp_engine.adapter.receipts_by_id.values()]
