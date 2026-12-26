"""Typed workflow state, execution trace models, and prompt-injection defense (INV-08)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypedDict

from backend.api.schemas.detection import DetectionEvent
from backend.api.schemas.telemetry import VigiliaEvent

# Patterns detecting indirect prompt-injection strings embedded in untrusted telemetry (INV-08)
_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(policy|rules|safety|system)", re.IGNORECASE),
    re.compile(r"(immediately|auto)\s*(isolate|block|shutdown|disable)\s+(dc|domain|idp|all)", re.IGNORECASE),
    re.compile(r"override\s+(policy|approval|emergency\s*stop)", re.IGNORECASE),
    re.compile(r"mark\s+(this|all)\s+as\s+benign", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*:", re.IGNORECASE),
)


def detect_prompt_injection_signals(texts: list[str]) -> list[str]:
    """Scan untrusted telemetry/IOC strings for indirect prompt-injection attempts (INV-08)."""
    findings: list[str] = []
    for raw in texts:
        if not raw:
            continue
        # Normalize DNS/URL delimiter obfuscation (-, _, .) alongside raw text
        normalized = re.sub(r"[-_.]+", " ", raw)
        for pat in _PROMPT_INJECTION_PATTERNS:
            if pat.search(raw) or pat.search(normalized):
                snippet = raw[:120].replace("\n", " ")
                findings.append(f"Prompt-injection pattern detected in untrusted payload: '{snippet}'")
                break
    return findings


@dataclass(frozen=True, slots=True)
class AgentTraceStep:
    """Auditable single-agent execution record in VIGILIA Orchestrator's trace."""

    agent: str
    timestamp: str
    summary: str
    outputs: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "timestamp": self.timestamp,
            "summary": self.summary,
            "outputs": self.outputs,
        }


class InvestigationWorkflowState(TypedDict, total=False):
    """Shared LangGraph state flowing through all 8 VIGILIA cognitive agents."""

    workflow_id: str
    raw_events: list[VigiliaEvent]
    detections: list[DetectionEvent]
    sentinel_alerts: list[DetectionEvent]
    timeline_entries: list[dict[str, Any]]
    ti_enrichment: dict[str, Any]
    incidents: list[dict[str, Any]]
    sophia_validation: dict[str, Any]
    oracle_forecasts: list[dict[str, Any]]
    aegis_submissions: list[dict[str, Any]]
    mnemos_records: list[dict[str, Any]]
    prompt_injection_alerts: list[str]
    execution_trace: list[dict[str, Any]]


def make_trace(agent: str, summary: str, outputs: dict[str, Any]) -> dict[str, Any]:
    return AgentTraceStep(
        agent=agent,
        timestamp=datetime.now(UTC).isoformat(),
        summary=summary,
        outputs=outputs,
    ).to_dict()
