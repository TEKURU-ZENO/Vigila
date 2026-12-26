"""Phase 14.1: Canonical Feature Semantic Compatibility Matrix across heterogeneous IDS datasets."""

from __future__ import annotations

from enum import StrEnum


class FeatureCompatibility(StrEnum):
    """Explicit semantic compatibility status between a canonical feature and a dataset."""

    DIRECTLY_COMPATIBLE = "DIRECTLY_COMPATIBLE"
    TRANSFORMABLE = "TRANSFORMABLE"
    DATASET_SPECIFIC = "DATASET_SPECIFIC"
    UNAVAILABLE = "UNAVAILABLE"


# Semantic compatibility registry preventing silent conflation of distinct flow-generator semantics.
FEATURE_COMPATIBILITY_MATRIX: dict[str, dict[str, FeatureCompatibility]] = {
    "cicids2017": {
        "duration_sec": FeatureCompatibility.TRANSFORMABLE,  # microseconds -> seconds
        "bytes_sent": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_received": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packets_sent": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packets_received": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "total_bytes": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "total_packets": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_per_sec": FeatureCompatibility.TRANSFORMABLE,
        "packets_per_sec": FeatureCompatibility.TRANSFORMABLE,
        "bytes_per_packet_sent": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_per_packet_received": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "byte_asymmetry_ratio": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packet_asymmetry_ratio": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "dst_port_bucket": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "dns_query_length": FeatureCompatibility.UNAVAILABLE,
        "dns_query_entropy": FeatureCompatibility.UNAVAILABLE,
        "is_auth_failure": FeatureCompatibility.UNAVAILABLE,
    },
    "unsw_nb15": {
        "duration_sec": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_sent": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_received": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packets_sent": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packets_received": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "total_bytes": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "total_packets": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_per_sec": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packets_per_sec": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_per_packet_sent": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_per_packet_received": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "byte_asymmetry_ratio": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packet_asymmetry_ratio": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "dst_port_bucket": FeatureCompatibility.UNAVAILABLE,  # training-set CSV omits dsport
        "dns_query_length": FeatureCompatibility.UNAVAILABLE,
        "dns_query_entropy": FeatureCompatibility.UNAVAILABLE,
        "is_auth_failure": FeatureCompatibility.UNAVAILABLE,
    },
    "ton_iot": {
        "duration_sec": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_sent": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_received": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packets_sent": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packets_received": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "total_bytes": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "total_packets": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_per_sec": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packets_per_sec": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_per_packet_sent": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_per_packet_received": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "byte_asymmetry_ratio": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packet_asymmetry_ratio": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "dst_port_bucket": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "dns_query_length": FeatureCompatibility.DATASET_SPECIFIC,
        "dns_query_entropy": FeatureCompatibility.DATASET_SPECIFIC,
        "is_auth_failure": FeatureCompatibility.UNAVAILABLE,
    },
    "nsl_kdd": {
        "duration_sec": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_sent": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "bytes_received": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packets_sent": FeatureCompatibility.TRANSFORMABLE,  # connection count proxy
        "packets_received": FeatureCompatibility.TRANSFORMABLE,  # srv_count proxy
        "total_bytes": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "total_packets": FeatureCompatibility.TRANSFORMABLE,
        "bytes_per_sec": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packets_per_sec": FeatureCompatibility.TRANSFORMABLE,
        "bytes_per_packet_sent": FeatureCompatibility.TRANSFORMABLE,
        "bytes_per_packet_received": FeatureCompatibility.TRANSFORMABLE,
        "byte_asymmetry_ratio": FeatureCompatibility.DIRECTLY_COMPATIBLE,
        "packet_asymmetry_ratio": FeatureCompatibility.TRANSFORMABLE,
        "dst_port_bucket": FeatureCompatibility.UNAVAILABLE,
        "dns_query_length": FeatureCompatibility.UNAVAILABLE,
        "dns_query_entropy": FeatureCompatibility.UNAVAILABLE,
        "is_auth_failure": FeatureCompatibility.DATASET_SPECIFIC,
    },
}


def compatible_feature_intersection(
    source_dataset: str,
    target_dataset: str,
    *,
    include_transformable: bool = True,
) -> list[str]:
    """Return strictly semantically compatible features shared between source and target datasets."""
    src_map = FEATURE_COMPATIBILITY_MATRIX[source_dataset.lower()]
    tgt_map = FEATURE_COMPATIBILITY_MATRIX[target_dataset.lower()]
    allowed = {FeatureCompatibility.DIRECTLY_COMPATIBLE}
    if include_transformable:
        allowed.add(FeatureCompatibility.TRANSFORMABLE)
    return [feat for feat, status in src_map.items() if status in allowed and tgt_map.get(feat) in allowed]
