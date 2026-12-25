"""Endpoint (osquery/auditd) and Identity log collector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class EndpointCollector:
    """Reads osquery JSON logs or structured OS audit records."""

    def __init__(self, *, sensor_id: str = "endpoint_sensor_01") -> None:
        self.sensor_id = sensor_id

    def parse_osquery_line(self, line: str) -> dict[str, Any]:
        """Flatten an osquery result JSON line into EventNormalizer endpoint format."""
        raw = json.loads(line)
        columns = raw.get("columns") or {}
        return {
            "collector": "osquery",
            "unixTime": raw.get("unixTime"),
            "hostIdentifier": raw.get("hostIdentifier"),
            "name": raw.get("name", "process_exec"),
            "pid": columns.get("pid"),
            "ppid": columns.get("parent"),
            "uid": columns.get("uid"),
            "process_name": columns.get("name") or columns.get("path"),
            "cmdline": columns.get("cmdline", ""),
            "record_id": raw.get("decorations", {}).get("event_id")
            or f"osq_{raw.get('unixTime')}_{columns.get('pid')}",
        }

    def read_osquery_file(self, path: Path) -> list[dict[str, Any]]:
        """Parse an osquery JSONL log file."""
        return [
            self.parse_osquery_line(ln)
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
