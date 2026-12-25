"""Canonical FeatureExtractor for both streaming VigiliaEvents and tabular datasets."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from backend.api.schemas.telemetry import VigiliaEvent

# Flow-invariant numeric feature intersection across CICIDS2017, CSE-CIC-IDS2018, UNSW-NB15,
# and live Zeek/Suricata telemetry (excludes raw IPs/MACs/hostnames per R1).
CANONICAL_NUMERIC_FEATURES: tuple[str, ...] = (
    "duration_sec",
    "bytes_sent",
    "bytes_received",
    "packets_sent",
    "packets_received",
    "total_bytes",
    "total_packets",
    "bytes_per_sec",
    "packets_per_sec",
    "bytes_per_packet_sent",
    "bytes_per_packet_received",
    "byte_asymmetry_ratio",
    "packet_asymmetry_ratio",
    "dst_port_bucket",
    "dns_query_length",
    "dns_query_entropy",
    "is_auth_failure",
)

CANONICAL_CATEGORICAL_FEATURES: tuple[str, ...] = ("protocol_norm",)


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy of a string (e.g., DNS FQDN for DGA detection)."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = float(len(text))
    return -sum((cnt / length) * math.log2(cnt / length) for cnt in counts.values())


def bucket_port(port: int) -> int:
    """Map destination port to invariant coarse bucket (0=unknown, 1=well-known, 2=registered, 3=ephemeral)."""
    if port <= 0:
        return 0
    if port < 1024:
        return 1
    if port < 49152:
        return 2
    return 3


def normalize_protocol(proto: Any) -> str:
    """Normalize protocol strings or IANA numbers to a compact canonical vocabulary."""
    if proto is None:
        return "OTHER"
    raw = str(proto).strip().upper()
    mapping = {
        "6": "TCP",
        "TCP": "TCP",
        "17": "UDP",
        "UDP": "UDP",
        "1": "ICMP",
        "ICMP": "ICMP",
        "DNS": "DNS",
        "HTTP": "HTTP",
        "HTTPS": "TLS",
        "TLS": "TLS",
        "SSL": "TLS",
        "SSH": "SSH",
    }
    return mapping.get(raw, "OTHER")


class FeatureExtractor:
    """Extracts canonical flow-invariant features from streaming events or DataFrames."""

    @staticmethod
    def extract_from_event(event: VigiliaEvent) -> dict[str, Any]:
        """Convert a single VigiliaEvent into a canonical feature dictionary."""
        f = event.features
        duration = max(float(f.get("duration_sec", 0.0) or 0.0), 0.0)
        b_sent = max(float(f.get("bytes_sent", 0.0) or 0.0), 0.0)
        b_recv = max(float(f.get("bytes_received", 0.0) or 0.0), 0.0)
        p_sent = max(float(f.get("packets_sent", 0.0) or 0.0), 0.0)
        p_recv = max(float(f.get("packets_received", 0.0) or 0.0), 0.0)

        total_bytes = b_sent + b_recv
        total_pkts = p_sent + p_recv
        denom_dur = max(duration, 1e-6)

        dst_port = int(f.get("dst_port", 0) or 0)
        dns_query = str(f.get("query", "") or "")
        is_auth_failure = 1.0 if event.event_type == "auth_failure" else 0.0

        return {
            "duration_sec": duration,
            "bytes_sent": b_sent,
            "bytes_received": b_recv,
            "packets_sent": p_sent,
            "packets_received": p_recv,
            "total_bytes": total_bytes,
            "total_packets": total_pkts,
            "bytes_per_sec": total_bytes / denom_dur,
            "packets_per_sec": total_pkts / denom_dur,
            "bytes_per_packet_sent": b_sent / max(p_sent, 1.0),
            "bytes_per_packet_received": b_recv / max(p_recv, 1.0),
            "byte_asymmetry_ratio": (b_sent - b_recv) / max(total_bytes, 1.0),
            "packet_asymmetry_ratio": (p_sent - p_recv) / max(total_pkts, 1.0),
            "dst_port_bucket": float(bucket_port(dst_port)),
            "dns_query_length": float(len(dns_query)),
            "dns_query_entropy": shannon_entropy(dns_query),
            "is_auth_failure": is_auth_failure,
            "protocol_norm": normalize_protocol(event.protocol),
        }

    @staticmethod
    def enrich_canonical_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Compute derived flow-invariant features on a standardized tabular DataFrame."""
        out = df.copy()
        for base_col in (
            "duration_sec",
            "bytes_sent",
            "bytes_received",
            "packets_sent",
            "packets_received",
            "dst_port",
        ):
            if base_col not in out.columns:
                out[base_col] = 0.0
            out[base_col] = pd.to_numeric(out[base_col], errors="coerce").clip(lower=0.0)

        duration = out["duration_sec"].fillna(0.0).clip(lower=0.0)
        b_sent = out["bytes_sent"].fillna(0.0)
        b_recv = out["bytes_received"].fillna(0.0)
        p_sent = out["packets_sent"].fillna(0.0)
        p_recv = out["packets_received"].fillna(0.0)

        total_bytes = b_sent + b_recv
        total_pkts = p_sent + p_recv
        safe_dur = np.maximum(duration.to_numpy(dtype=float), 1e-6)

        out["total_bytes"] = total_bytes
        out["total_packets"] = total_pkts
        out["bytes_per_sec"] = total_bytes.to_numpy(dtype=float) / safe_dur
        out["packets_per_sec"] = total_pkts.to_numpy(dtype=float) / safe_dur
        out["bytes_per_packet_sent"] = b_sent / np.maximum(p_sent, 1.0)
        out["bytes_per_packet_received"] = b_recv / np.maximum(p_recv, 1.0)
        out["byte_asymmetry_ratio"] = (b_sent - b_recv) / np.maximum(total_bytes, 1.0)
        out["packet_asymmetry_ratio"] = (p_sent - p_recv) / np.maximum(total_pkts, 1.0)
        out["dst_port_bucket"] = (
            out["dst_port"].fillna(0).astype(int).map(bucket_port).astype(float)
        )

        if "dns_query_length" not in out.columns:
            out["dns_query_length"] = 0.0
        if "dns_query_entropy" not in out.columns:
            out["dns_query_entropy"] = 0.0
        if "is_auth_failure" not in out.columns:
            out["is_auth_failure"] = 0.0

        proto_col = out["protocol"] if "protocol" in out.columns else pd.Series(["TCP"] * len(out))
        out["protocol_norm"] = proto_col.map(normalize_protocol)
        return out
