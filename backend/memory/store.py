"""Verification-gated Episodic, Semantic, and Procedural Security Memory (Verification before learning)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True, slots=True)
class EpisodicRecord:
    """Historical record of a specific investigated incident and its execution trace."""

    incident_id: str
    recorded_at: str
    severity: str
    affected_assets: list[str]
    campaigns: list[str]
    mitre_techniques: list[str]
    verified: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "recorded_at": self.recorded_at,
            "severity": self.severity,
            "affected_assets": self.affected_assets,
            "campaigns": self.campaigns,
            "mitre_techniques": self.mitre_techniques,
            "verified": self.verified,
            "summary": self.summary,
        }


@dataclass(slots=True)
class ProceduralPlaybook:
    """Verified defensive response pattern admitted ONLY after post-action verification succeeds."""

    playbook_key: str
    attack_pattern: str
    recommended_action: str
    verified_success_count: int = 1
    last_verified_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "playbook_key": self.playbook_key,
            "attack_pattern": self.attack_pattern,
            "recommended_action": self.recommended_action,
            "verified_success_count": self.verified_success_count,
            "last_verified_at": self.last_verified_at,
        }


class SecurityMemoryStore:
    """Three-tier security memory enforcing Verification-Before-Learning (ADR-010 / R5)."""

    def __init__(self) -> None:
        self.episodic: list[EpisodicRecord] = []
        self.semantic: dict[str, set[str]] = {}  # campaign/IOC -> observed MITRE techniques & entities
        self.procedural: dict[str, ProceduralPlaybook] = {}
        self.rejected_unverified_count: int = 0

    def record_episodic(
        self,
        *,
        incident_id: str,
        severity: str,
        affected_assets: list[str],
        campaigns: list[str],
        mitre_techniques: list[str],
        verified: bool,
        summary: str,
    ) -> EpisodicRecord:
        rec = EpisodicRecord(
            incident_id=incident_id,
            recorded_at=datetime.now(UTC).isoformat(),
            severity=severity,
            affected_assets=list(affected_assets),
            campaigns=list(campaigns),
            mitre_techniques=list(mitre_techniques),
            verified=verified,
            summary=summary,
        )
        self.episodic.append(rec)
        if verified:
            for camp in campaigns:
                self.semantic.setdefault(camp, set()).update(mitre_techniques)
        return rec

    def admit_verified_procedure(
        self,
        *,
        attack_pattern: str,
        action_taken: str,
        verification_status: str,
    ) -> ProceduralPlaybook | None:
        """Admit a defensive procedure ONLY when verification_status == 'VERIFIED_EFFECTIVE'."""
        if verification_status != "VERIFIED_EFFECTIVE":
            self.rejected_unverified_count += 1
            return None

        key = f"{attack_pattern.upper()}::{action_taken.upper()}"
        existing = self.procedural.get(key)
        if existing is not None:
            existing.verified_success_count += 1
            existing.last_verified_at = datetime.now(UTC).isoformat()
            return existing

        pb = ProceduralPlaybook(
            playbook_key=key,
            attack_pattern=attack_pattern.upper(),
            recommended_action=action_taken.upper(),
        )
        self.procedural[key] = pb
        return pb

    def snapshot(self) -> dict[str, Any]:
        return {
            "episodic_count": len(self.episodic),
            "episodic_recent": [e.to_dict() for e in self.episodic[-20:]],
            "semantic_knowledge": {k: sorted(v) for k, v in self.semantic.items()},
            "procedural_playbooks": [p.to_dict() for p in self.procedural.values()],
            "rejected_unverified_count": self.rejected_unverified_count,
        }
