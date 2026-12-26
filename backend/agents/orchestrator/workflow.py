"""VigiliaAgentOrchestrator built on LangGraph StateGraph with complete execution tracing."""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from backend.agents.state import InvestigationWorkflowState
from backend.agents.workers import MultiAgentWorkers
from backend.api.schemas.detection import DetectionEvent
from backend.api.schemas.telemetry import VigiliaEvent


class VigiliaAgentOrchestrator:
    """Compiles and runs the 8-agent LangGraph investigation pipeline inside Policy Engine bounds."""

    AGENT_ORDER: tuple[str, ...] = (
        "sentinel",
        "chronos",
        "argus",
        "athena",
        "sophia",
        "oracle",
        "aegis",
        "mnemos",
    )

    def __init__(self, workers: MultiAgentWorkers) -> None:
        self.workers = workers
        self._graph = self._compile_graph()
        self.execution_history: list[dict[str, Any]] = []

    def _compile_graph(self) -> Any:
        builder: StateGraph[InvestigationWorkflowState] = StateGraph(InvestigationWorkflowState)
        builder.add_node("sentinel", self.workers.sentinel_node)
        builder.add_node("chronos", self.workers.chronos_node)
        builder.add_node("argus", self.workers.argus_node)
        builder.add_node("athena", self.workers.athena_node)
        builder.add_node("sophia", self.workers.sophia_node)
        builder.add_node("oracle", self.workers.oracle_node)
        builder.add_node("aegis", self.workers.aegis_node)
        builder.add_node("mnemos", self.workers.mnemos_node)

        builder.add_edge(START, "sentinel")
        builder.add_edge("sentinel", "chronos")
        builder.add_edge("chronos", "argus")
        builder.add_edge("argus", "athena")
        builder.add_edge("athena", "sophia")
        builder.add_edge("sophia", "oracle")
        builder.add_edge("oracle", "aegis")
        builder.add_edge("aegis", "mnemos")
        builder.add_edge("mnemos", END)
        return builder.compile()

    def run_investigation(
        self,
        *,
        raw_events: list[VigiliaEvent] | None = None,
        detections: list[DetectionEvent] | None = None,
    ) -> dict[str, Any]:
        """Execute the full 8-agent LangGraph workflow and persist a reconstructable trace."""
        workflow_id = f"wf_{uuid.uuid4().hex[:16]}"
        initial_state: InvestigationWorkflowState = {
            "workflow_id": workflow_id,
            "raw_events": list(raw_events or []),
            "detections": list(detections or []),
            "execution_trace": [],
        }
        final_state: dict[str, Any] = self._graph.invoke(initial_state)
        summary = {
            "workflow_id": workflow_id,
            "incidents": final_state.get("incidents", []),
            "sophia_validation": final_state.get("sophia_validation", {}),
            "oracle_forecasts": final_state.get("oracle_forecasts", []),
            "aegis_submissions": final_state.get("aegis_submissions", []),
            "mnemos_records": final_state.get("mnemos_records", []),
            "prompt_injection_alerts": final_state.get("prompt_injection_alerts", []),
            "execution_trace": final_state.get("execution_trace", []),
        }
        self.execution_history.append(summary)
        return summary
