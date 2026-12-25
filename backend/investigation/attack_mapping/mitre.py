"""MITRE ATT&CK behavioral mapper mapping observed alerts to reference tactics & techniques."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.api.schemas.common import AttackCategory
from backend.api.schemas.detection import DetectionEvent


@dataclass(frozen=True, slots=True)
class MitreTechniqueMatch:
    """Behavioral reference mapping to MITRE ATT&CK."""

    technique_id: str
    technique_name: str
    tactic: str
    supporting_detection_ids: tuple[str, ...]
    reference_note: str = "Behavioral reference aligned with MITRE ATT&CK; NOT standalone proof of compromise."

    def to_dict(self) -> dict[str, Any]:
        return {
            "technique_id": self.technique_id,
            "technique_name": self.technique_name,
            "tactic": self.tactic,
            "supporting_detection_ids": list(self.supporting_detection_ids),
            "reference_note": self.reference_note,
        }


_CATEGORY_TO_MITRE: dict[AttackCategory, tuple[str, str, str]] = {
    AttackCategory.PORTSCAN: ("T1046", "Network Service Discovery", "Discovery"),
    AttackCategory.BRUTEFORCE: ("T1110", "Brute Force", "Credential Access"),
    AttackCategory.BOTNET: ("T1071", "Application Layer Protocol (C2 Beaconing)", "Command and Control"),
    AttackCategory.DOS: ("T1498", "Network Denial of Service", "Impact"),
    AttackCategory.DDOS: ("T1498.001", "Direct Network Flood", "Impact"),
    AttackCategory.WEB_ATTACK: ("T1190", "Exploit Public-Facing Application", "Initial Access"),
    AttackCategory.INFILTRATION: ("T1041", "Exfiltration Over C2 Channel", "Exfiltration"),
    AttackCategory.LATERAL_MOVEMENT: ("T1021", "Remote Services", "Lateral Movement"),
    AttackCategory.UNKNOWN_SUSPICIOUS: ("TA0000", "Unclassified Anomalous Behavior", "Investigation Required"),
}


class MitreAttackMapper:
    """Maps correlated DetectionEvents to deduplicated MITRE ATT&CK behavioral references."""

    @staticmethod
    def map_detections(detections: list[DetectionEvent]) -> list[MitreTechniqueMatch]:
        grouped: dict[tuple[str, str, str], list[str]] = {}
        for det in detections:
            mapping = _CATEGORY_TO_MITRE.get(det.predicted_label)
            if mapping is None:
                continue
            grouped.setdefault(mapping, []).append(det.detection_id)

        return [
            MitreTechniqueMatch(
                technique_id=tid,
                technique_name=tname,
                tactic=tactic,
                supporting_detection_ids=tuple(det_ids),
            )
            for (tid, tname, tactic), det_ids in grouped.items()
        ]
