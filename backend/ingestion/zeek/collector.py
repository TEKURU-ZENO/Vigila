"""Zeek log reader supporting JSON-lines and standard Zeek tab-separated logs."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class ZeekCollector:
    """Parses Zeek conn.log / dns.log / ssl.log files into raw telemetry dictionaries."""

    def __init__(self, *, sensor_id: str = "zeek_sensor_01") -> None:
        self.sensor_id = sensor_id

    def parse_jsonl(
        self, lines: Iterator[str] | list[str], *, log_type: str = "conn"
    ) -> list[dict[str, Any]]:
        """Parse newline-delimited JSON Zeek records."""
        records: list[dict[str, Any]] = []
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            item = json.loads(line)
            item.setdefault("log_type", log_type)
            records.append(item)
        return records

    def parse_tsv(
        self, lines: Iterator[str] | list[str], *, log_type: str = "conn"
    ) -> list[dict[str, Any]]:
        """Parse standard Zeek TSV log format using #fields header."""
        fields: list[str] = []
        records: list[dict[str, Any]] = []
        for raw_line in lines:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("#fields"):
                fields = line.split("\t")[1:]
                continue
            if line.startswith("#"):
                continue
            if not fields:
                continue
            values = line.split("\t")
            row: dict[str, Any] = {
                key: (None if val == "-" else val) for key, val in zip(fields, values, strict=False)
            }
            row["log_type"] = log_type
            records.append(row)
        return records

    def read_file(self, path: Path, *, log_type: str = "conn") -> list[dict[str, Any]]:
        """Auto-detect JSON vs TSV Zeek log file and parse records."""
        lines = path.read_text(encoding="utf-8").splitlines()
        first_non_empty = next((ln.strip() for ln in lines if ln.strip()), "")
        if first_non_empty.startswith("{"):
            return self.parse_jsonl(lines, log_type=log_type)
        return self.parse_tsv(lines, log_type=log_type)
