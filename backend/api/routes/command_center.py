"""Phase 11 Command Center APIs: Multi-Agent Orchestrator, Memory, SOC Overview, and Live WebSocket."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.agents.orchestrator.workflow import VigiliaAgentOrchestrator
from backend.api.deps import get_db_session, require_permission
from backend.api.routes.intelligence import _load_recent_events
from backend.governance.audit.service import AuditService
from backend.governance.permissions.rbac import AuthenticatedPrincipal, Permission
from backend.governance.safety.guard import SafetyGuard
from backend.memory.store import SecurityMemoryStore
from backend.storage.postgres.models import AssetModel, AuditLogModel, EventRecordModel, ModelRegistryModel

router = APIRouter(tags=["command_center"])


class AgentInvestigationRequest(BaseModel):
    limit: int = Field(default=100, ge=1, le=500)


class VerifyProcedureMemoryRequest(BaseModel):
    attack_pattern: str = Field(min_length=2, max_length=64)
    action_taken: str = Field(min_length=2, max_length=64)
    verification_status: str = Field(min_length=2, max_length=64)


@router.post("/agents/investigate")
def run_multi_agent_investigation(
    payload: AgentInvestigationRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_INCIDENTS)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Invoke the 8-agent LangGraph workflow (SENTINEL -> ... -> MNEMOS) over recent telemetry."""
    orchestrator: VigiliaAgentOrchestrator = request.app.state.agent_orchestrator
    raw_events = _load_recent_events(db, limit=payload.limit)
    result = orchestrator.run_investigation(raw_events=raw_events)

    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="agents.workflow_executed",
        resource_type="agent_workflow",
        resource_id=str(result["workflow_id"]),
        details={
            "incidents_created": len(result["incidents"]),
            "prompt_injection_flags": len(result["prompt_injection_alerts"]),
        },
    )
    return result


@router.get("/agents/memory")
def get_security_memory(
    request: Request,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
) -> dict[str, Any]:
    """Inspect MNEMOS Episodic, Semantic, and verified Procedural memory."""
    memory_store: SecurityMemoryStore = request.app.state.memory_store
    return memory_store.snapshot()


@router.post("/agents/memory/procedural")
def admit_procedural_memory(
    payload: VerifyProcedureMemoryRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(require_permission(Permission.MANAGE_INCIDENTS)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Admit a defensive playbook ONLY if verification_status == 'VERIFIED_EFFECTIVE' (R5)."""
    memory_store: SecurityMemoryStore = request.app.state.memory_store
    pb = memory_store.admit_verified_procedure(
        attack_pattern=payload.attack_pattern,
        action_taken=payload.action_taken,
        verification_status=payload.verification_status,
    )
    AuditService.record(
        db,
        actor=principal.username,
        actor_role=principal.role.value,
        action="memory.procedural_admission",
        resource_type="procedural_memory",
        resource_id=payload.attack_pattern,
        outcome="ADMITTED" if pb is not None else "REJECTED_UNVERIFIED",
        details={"verification_status": payload.verification_status},
    )
    return {
        "admitted": pb is not None,
        "playbook": pb.to_dict() if pb is not None else None,
        "rejected_unverified_count": memory_store.rejected_unverified_count,
    }


@router.get("/command-center/overview")
def get_command_center_overview(
    request: Request,
    _principal: AuthenticatedPrincipal = Depends(require_permission(Permission.VIEW_TELEMETRY)),
    db: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Unified SOC Security Overview payload for the Next.js Command Center."""
    safety_guard: SafetyGuard = request.app.state.safety_guard
    inc_mgr = request.app.state.incident_manager
    det_orch = request.app.state.detection_orchestrator
    resp_eng = request.app.state.response_engine
    cyber_graph = request.app.state.cyber_graph
    mem_store: SecurityMemoryStore = request.app.state.memory_store

    incidents = list(inc_mgr.incidents.values())
    active_critical = sum(1 for i in incidents if i.severity.value == "CRITICAL")
    active_high = sum(1 for i in incidents if i.severity.value == "HIGH")
    threat_level = (
        "CRITICAL" if active_critical > 0 else ("ELEVATED" if active_high > 0 else ("GUARDED" if incidents else "NORMAL"))
    )

    event_count = int(db.execute(select(func.count(EventRecordModel.id))).scalar() or 0)
    asset_count = int(db.execute(select(func.count(AssetModel.id))).scalar() or 0)
    model_count = int(db.execute(select(func.count(ModelRegistryModel.id))).scalar() or 0)
    audit_count = int(db.execute(select(func.count(AuditLogModel.id))).scalar() or 0)

    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "threat_level": threat_level,
        "autonomy_mode": resp_eng.policy_engine.autonomy_mode.value,
        "emergency_stop_active": safety_guard.is_emergency_stop_active(),
        "metrics": {
            "total_events": event_count,
            "total_assets": asset_count,
            "total_detections": len(det_orch.recent_detections),
            "active_incidents": len(incidents),
            "pending_approvals": len(resp_eng.list_pending_approvals()),
            "graph_nodes": len(cyber_graph.nodes_meta),
            "graph_edges": len(cyber_graph._edge_records),
            "registered_models": model_count,
            "audit_entries": audit_count,
            "episodic_memories": len(mem_store.episodic),
        },
        "recent_incidents": [i.to_dict() for i in incidents[-10:]],
        "pending_approvals": [t.to_dict() for t in resp_eng.list_pending_approvals()],
        "recent_receipts": [r.to_dict() for r in list(resp_eng.adapter.receipts_by_id.values())[-10:]],
    }


@router.websocket("/ws/telemetry")
async def telemetry_websocket(websocket: WebSocket) -> None:
    """Real-time SOC status stream pushing live telemetry, incident, and safety snapshots."""
    await websocket.accept()
    try:
        app = websocket.app
        await websocket.send_json(
            {
                "type": "vigilia.snapshot",
                "timestamp": datetime.now(UTC).isoformat(),
                "autonomy_mode": app.state.response_engine.policy_engine.autonomy_mode.value,
                "emergency_stop_active": app.state.safety_guard.is_emergency_stop_active(),
                "detections_count": len(app.state.detection_orchestrator.recent_detections),
                "incidents_count": len(app.state.incident_manager.incidents),
                "pending_approvals_count": len(app.state.response_engine.list_pending_approvals()),
            }
        )
        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_json({"type": "pong", "timestamp": datetime.now(UTC).isoformat()})
            else:
                await websocket.send_json(
                    {
                        "type": "vigilia.snapshot",
                        "timestamp": datetime.now(UTC).isoformat(),
                        "detections_count": len(app.state.detection_orchestrator.recent_detections),
                        "incidents_count": len(app.state.incident_manager.incidents),
                    }
                )
    except WebSocketDisconnect:
        return
