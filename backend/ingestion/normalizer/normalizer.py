"""Canonical Event Normalizer converting heterogeneous sensor records into VigiliaEvent v1.0.0."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from backend.api.schemas.common import SourceType
from backend.api.schemas.telemetry import (
    CANONICAL_SCHEMA_VERSION,
    EventProvenance,
    VigiliaEvent,
)
from backend.core.exceptions import SchemaValidationError


def generate_event_id() -> str:
    """Generate a time-sortable unique VIGILIA event ID."""
    ts_ms = int(time.time() * 1000)
    rand_hex = uuid.uuid4().hex[:12]
    return f"evt_{ts_ms:013x}_{rand_hex}"


def _parse_timestamp(raw_ts: Any) -> datetime:
    if isinstance(raw_ts, datetime):
        return raw_ts.astimezone(UTC) if raw_ts.tzinfo else raw_ts.replace(tzinfo=UTC)
    if isinstance(raw_ts, (int, float)):
        return datetime.fromtimestamp(float(raw_ts), tz=UTC)
    if isinstance(raw_ts, str):
        cleaned = raw_ts.strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(cleaned)
            return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            try:
                return datetime.fromtimestamp(float(cleaned), tz=UTC)
            except ValueError as exc:
                raise SchemaValidationError(f"Unparseable timestamp: '{raw_ts}'") from exc
    raise SchemaValidationError(f"Missing or invalid timestamp field: {raw_ts!r}")


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "-" or val == "":
        return default
    try:
        parsed = float(val)
        return parsed if parsed == parsed else default  # guard NaN
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "-" or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


class EventNormalizer:
    """Normalizes Zeek, Suricata, Endpoint, Identity, and canonical telemetry to VigiliaEvent."""

    def normalize(
        self,
        collector: str,
        raw_record: dict[str, Any],
        *,
        sensor_id: str = "default_sensor",
    ) -> VigiliaEvent:
        """Dispatch raw telemetry record to the matching collector normalizer."""
        collector_norm = collector.strip().lower()
        try:
            if collector_norm == "zeek":
                return self._normalize_zeek(raw_record, sensor_id=sensor_id)
            if collector_norm == "suricata":
                return self._normalize_suricata(raw_record, sensor_id=sensor_id)
            if collector_norm == "endpoint":
                return self._normalize_endpoint(raw_record, sensor_id=sensor_id)
            if collector_norm == "identity":
                return self._normalize_identity(raw_record, sensor_id=sensor_id)
            if collector_norm == "canonical":
                return VigiliaEvent.model_validate(raw_record)
            raise SchemaValidationError(f"Unsupported telemetry collector '{collector}'.")
        except ValidationError as exc:
            raise SchemaValidationError(
                f"Canonical schema validation failed for collector '{collector}': {exc.errors()}",
                details={"collector": collector, "errors": exc.errors()},
            ) from exc

    def _normalize_zeek(self, rec: dict[str, Any], *, sensor_id: str) -> VigiliaEvent:
        ts = _parse_timestamp(rec.get("ts"))
        uid = str(rec.get("uid") or "").strip()
        src = str(rec.get("id.orig_h") or rec.get("orig_h") or "").strip()
        dst = str(rec.get("id.resp_h") or rec.get("resp_h") or "").strip()
        if not uid or not src:
            raise SchemaValidationError("Zeek record missing required 'uid' or 'id.orig_h'.")

        is_dns = "query" in rec or rec.get("log_type") == "dns"
        if is_dns:
            query = str(rec.get("query") or "")
            return VigiliaEvent(
                event_id=generate_event_id(),
                schema_version=CANONICAL_SCHEMA_VERSION,
                timestamp=ts,
                source_type=SourceType.DNS,
                event_type="dns_query",
                source_entity=src,
                destination_entity=query or dst or None,
                protocol=str(rec.get("proto") or "UDP").upper(),
                features={
                    "query": query,
                    "qtype_name": str(rec.get("qtype_name") or "UNKNOWN"),
                    "rcode_name": str(rec.get("rcode_name") or "UNKNOWN"),
                    "src_port": _safe_int(rec.get("id.orig_p")),
                    "dst_port": _safe_int(rec.get("id.resp_p"), 53),
                    "rejected": bool(rec.get("rejected", False)),
                },
                provenance=EventProvenance(
                    collector="zeek",
                    sensor_id=sensor_id,
                    source_event_id=uid,
                ),
            )

        return VigiliaEvent(
            event_id=generate_event_id(),
            schema_version=CANONICAL_SCHEMA_VERSION,
            timestamp=ts,
            source_type=SourceType.NETWORK,
            event_type="connection",
            source_entity=src,
            destination_entity=dst or None,
            protocol=str(rec.get("proto") or "TCP").upper(),
            features={
                "duration_sec": _safe_float(rec.get("duration")),
                "bytes_sent": _safe_int(rec.get("orig_bytes")),
                "bytes_received": _safe_int(rec.get("resp_bytes")),
                "packets_sent": _safe_int(rec.get("orig_pkts")),
                "packets_received": _safe_int(rec.get("resp_pkts")),
                "src_port": _safe_int(rec.get("id.orig_p")),
                "dst_port": _safe_int(rec.get("id.resp_p")),
                "conn_state": str(rec.get("conn_state") or "OTH"),
                "service": str(rec.get("service") or "unknown"),
            },
            provenance=EventProvenance(
                collector="zeek",
                sensor_id=sensor_id,
                source_event_id=uid,
            ),
        )

    def _normalize_suricata(self, rec: dict[str, Any], *, sensor_id: str) -> VigiliaEvent:
        ts = _parse_timestamp(rec.get("timestamp"))
        src = str(rec.get("src_ip") or "").strip()
        dst = str(rec.get("dest_ip") or "").strip()
        if not src:
            raise SchemaValidationError("Suricata EVE record missing required 'src_ip'.")

        eve_type = str(rec.get("event_type") or "flow").lower()
        flow_id = str(rec.get("flow_id") or f"suricata_{int(ts.timestamp())}_{src}_{dst}")
        proto = str(rec.get("proto") or "TCP").upper()

        if eve_type == "alert":
            alert_obj = rec.get("alert") or {}
            return VigiliaEvent(
                event_id=generate_event_id(),
                schema_version=CANONICAL_SCHEMA_VERSION,
                timestamp=ts,
                source_type=SourceType.NETWORK,
                event_type="suricata_alert",
                source_entity=src,
                destination_entity=dst or None,
                protocol=proto,
                features={
                    "signature": str(alert_obj.get("signature") or "unknown"),
                    "signature_id": _safe_int(alert_obj.get("signature_id")),
                    "category": str(alert_obj.get("category") or "unknown"),
                    "severity": _safe_int(alert_obj.get("severity"), 3),
                    "src_port": _safe_int(rec.get("src_port")),
                    "dst_port": _safe_int(rec.get("dest_port")),
                },
                provenance=EventProvenance(
                    collector="suricata",
                    sensor_id=sensor_id,
                    source_event_id=flow_id,
                ),
            )

        if eve_type == "dns":
            dns_obj = rec.get("dns") or {}
            rrname = str(dns_obj.get("rrname") or "")
            return VigiliaEvent(
                event_id=generate_event_id(),
                schema_version=CANONICAL_SCHEMA_VERSION,
                timestamp=ts,
                source_type=SourceType.DNS,
                event_type="dns_query",
                source_entity=src,
                destination_entity=rrname or dst or None,
                protocol=proto,
                features={
                    "query": rrname,
                    "qtype_name": str(dns_obj.get("rrtype") or "UNKNOWN"),
                    "rcode_name": str(dns_obj.get("rcode") or "UNKNOWN"),
                    "src_port": _safe_int(rec.get("src_port")),
                    "dst_port": _safe_int(rec.get("dest_port"), 53),
                },
                provenance=EventProvenance(
                    collector="suricata",
                    sensor_id=sensor_id,
                    source_event_id=flow_id,
                ),
            )

        flow_obj = rec.get("flow") or {}
        return VigiliaEvent(
            event_id=generate_event_id(),
            schema_version=CANONICAL_SCHEMA_VERSION,
            timestamp=ts,
            source_type=SourceType.NETWORK,
            event_type="connection",
            source_entity=src,
            destination_entity=dst or None,
            protocol=proto,
            features={
                "bytes_sent": _safe_int(flow_obj.get("bytes_toserver")),
                "bytes_received": _safe_int(flow_obj.get("bytes_toclient")),
                "packets_sent": _safe_int(flow_obj.get("pkts_toserver")),
                "packets_received": _safe_int(flow_obj.get("pkts_toclient")),
                "src_port": _safe_int(rec.get("src_port")),
                "dst_port": _safe_int(rec.get("dest_port")),
            },
            provenance=EventProvenance(
                collector="suricata",
                sensor_id=sensor_id,
                source_event_id=flow_id,
            ),
        )

    def _normalize_endpoint(self, rec: dict[str, Any], *, sensor_id: str) -> VigiliaEvent:
        ts = _parse_timestamp(rec.get("timestamp") or rec.get("unixTime"))
        host = str(rec.get("host_id") or rec.get("hostIdentifier") or "").strip()
        if not host:
            raise SchemaValidationError("Endpoint record missing 'host_id' / 'hostIdentifier'.")

        src_id = str(rec.get("record_id") or rec.get("audit_id") or uuid.uuid4().hex[:12])
        event_type = str(rec.get("event_type") or rec.get("name") or "process_exec")
        proc = str(rec.get("process_name") or rec.get("exe") or "unknown")
        return VigiliaEvent(
            event_id=generate_event_id(),
            schema_version=CANONICAL_SCHEMA_VERSION,
            timestamp=ts,
            source_type=SourceType.ENDPOINT,
            event_type=event_type,
            source_entity=host,
            destination_entity=proc,
            protocol=None,
            features={
                "pid": _safe_int(rec.get("pid")),
                "ppid": _safe_int(rec.get("ppid")),
                "uid": _safe_int(rec.get("uid")),
                "process_name": proc,
                "cmdline": str(rec.get("cmdline") or ""),
                "parent_process": str(rec.get("parent_process") or ""),
            },
            provenance=EventProvenance(
                collector=str(rec.get("collector") or "osquery"),
                sensor_id=sensor_id,
                source_event_id=src_id,
            ),
        )

    def _normalize_identity(self, rec: dict[str, Any], *, sensor_id: str) -> VigiliaEvent:
        ts = _parse_timestamp(rec.get("timestamp"))
        user = str(rec.get("username") or rec.get("user") or "").strip()
        target = str(rec.get("target_host") or rec.get("service") or "").strip()
        if not user:
            raise SchemaValidationError("Identity record missing required 'username'.")

        outcome = str(rec.get("outcome") or "unknown").lower()
        event_type = (
            "auth_failure" if outcome in {"fail", "failed", "failure", "denied"} else "auth_success"
        )
        src_id = str(rec.get("auth_event_id") or uuid.uuid4().hex[:12])
        return VigiliaEvent(
            event_id=generate_event_id(),
            schema_version=CANONICAL_SCHEMA_VERSION,
            timestamp=ts,
            source_type=SourceType.IDENTITY,
            event_type=event_type,
            source_entity=user,
            destination_entity=target or None,
            protocol=str(rec.get("auth_method") or "IAM").upper(),
            features={
                "outcome": outcome,
                "source_ip": str(rec.get("source_ip") or ""),
                "auth_method": str(rec.get("auth_method") or "password"),
                "mfa_used": bool(rec.get("mfa_used", False)),
            },
            provenance=EventProvenance(
                collector=str(rec.get("collector") or "identity_monitor"),
                sensor_id=sensor_id,
                source_event_id=src_id,
            ),
        )
