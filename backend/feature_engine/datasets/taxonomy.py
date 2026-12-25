"""LabelManager mapping heterogeneous dataset attack labels into canonical AttackCategory."""

from __future__ import annotations

import pandas as pd

from backend.api.schemas.common import AttackCategory

# Normalized lowercase prefix/exact mappings across CICIDS2017, CSE-CIC-IDS2018,
# UNSW-NB15, CIC-DDoS2019, TON_IoT, and CTU-13.
_EXACT_LABEL_MAP: dict[str, AttackCategory] = {
    "benign": AttackCategory.BENIGN,
    "normal": AttackCategory.BENIGN,
    "background": AttackCategory.BENIGN,
    "0": AttackCategory.BENIGN,
    "ddos": AttackCategory.DDOS,
    "dos": AttackCategory.DOS,
    "dos hulk": AttackCategory.DOS,
    "dos goldeneye": AttackCategory.DOS,
    "dos slowloris": AttackCategory.DOS,
    "dos slowhttptest": AttackCategory.DOS,
    "heartbleed": AttackCategory.INFILTRATION,
    "portscan": AttackCategory.PORTSCAN,
    "reconnaissance": AttackCategory.PORTSCAN,
    "scanning": AttackCategory.PORTSCAN,
    "ftp-patator": AttackCategory.BRUTEFORCE,
    "ssh-patator": AttackCategory.BRUTEFORCE,
    "ftp-bruteforce": AttackCategory.BRUTEFORCE,
    "ssh-bruteforce": AttackCategory.BRUTEFORCE,
    "bruteforce": AttackCategory.BRUTEFORCE,
    "brute force": AttackCategory.BRUTEFORCE,
    "password": AttackCategory.BRUTEFORCE,
    "bot": AttackCategory.BOTNET,
    "botnet": AttackCategory.BOTNET,
    "backdoor": AttackCategory.INFILTRATION,
    "backdoors": AttackCategory.INFILTRATION,
    "infiltration": AttackCategory.INFILTRATION,
    "infilteration": AttackCategory.INFILTRATION,  # known typo in CSE-CIC-IDS2018
    "exploits": AttackCategory.WEB_ATTACK,
    "web attack": AttackCategory.WEB_ATTACK,
    "sql injection": AttackCategory.WEB_ATTACK,
    "injection": AttackCategory.WEB_ATTACK,
    "xss": AttackCategory.WEB_ATTACK,
    "lateral_movement": AttackCategory.LATERAL_MOVEMENT,
    "lateral movement": AttackCategory.LATERAL_MOVEMENT,
    "worms": AttackCategory.LATERAL_MOVEMENT,
    "analysis": AttackCategory.PORTSCAN,
    "fuzzers": AttackCategory.WEB_ATTACK,
    "generic": AttackCategory.UNKNOWN_SUSPICIOUS,
    "shellcode": AttackCategory.INFILTRATION,
    "ransomware": AttackCategory.INFILTRATION,
    "mitm": AttackCategory.LATERAL_MOVEMENT,
}


class LabelManager:
    """Translates raw dataset-specific attack labels into VIGILIA canonical labels."""

    @staticmethod
    def map_label(raw_label: object) -> AttackCategory:
        """Map a single raw label string/int into AttackCategory."""
        if raw_label is None or (isinstance(raw_label, float) and pd.isna(raw_label)):
            return AttackCategory.UNKNOWN_SUSPICIOUS

        cleaned = str(raw_label).strip().lower()
        # Normalize non-breaking spaces or mojibake dashes commonly found in CICIDS2017 CSVs
        cleaned = cleaned.replace("\ufffd", "-").replace("–", "-").replace("—", "-")
        cleaned = " ".join(cleaned.split())

        if cleaned in _EXACT_LABEL_MAP:
            return _EXACT_LABEL_MAP[cleaned]

        if "ddos" in cleaned or "drdos" in cleaned:
            return AttackCategory.DDOS
        if "dos" in cleaned:
            return AttackCategory.DOS
        if "brute" in cleaned or "patator" in cleaned or "password" in cleaned:
            return AttackCategory.BRUTEFORCE
        if "web attack" in cleaned or "sql" in cleaned or "xss" in cleaned:
            return AttackCategory.WEB_ATTACK
        if "scan" in cleaned or "recon" in cleaned:
            return AttackCategory.PORTSCAN
        if "bot" in cleaned or "c2" in cleaned:
            return AttackCategory.BOTNET
        if "infilt" in cleaned or "exfilt" in cleaned or "backdoor" in cleaned:
            return AttackCategory.INFILTRATION
        if "lateral" in cleaned or "worm" in cleaned:
            return AttackCategory.LATERAL_MOVEMENT
        if cleaned in {"benign", "normal"}:
            return AttackCategory.BENIGN

        return AttackCategory.UNKNOWN_SUSPICIOUS

    @classmethod
    def map_series(cls, raw_labels: pd.Series) -> pd.Series:
        """Vectorized label mapping returning canonical AttackCategory string values."""
        return raw_labels.map(lambda v: cls.map_label(v).value)

    @staticmethod
    def compute_class_weights(labels: pd.Series) -> dict[str, float]:
        """Compute inverse-frequency balanced class weights for imbalanced training sets."""
        counts = labels.value_counts()
        total = float(len(labels))
        n_classes = float(len(counts))
        if total == 0 or n_classes == 0:
            return {}
        return {
            str(label): round(total / (n_classes * float(cnt)), 6) for label, cnt in counts.items()
        }
