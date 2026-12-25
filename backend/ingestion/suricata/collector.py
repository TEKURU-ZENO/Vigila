"""Suricata EVE JSON collector reading alert, flow, and DNS records."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class SuricataCollector:
    """Parses Suricata eve.json streams into raw dictionaries for EventNormalizer."""

    def __init__(self, *, sensor_id: str = "suricata_sensor_01") -> None:
        self.sensor_id = sensor_id

    def parse_eve_lines(self, lines: Iterator[str] | list[str]) -> list[dict[str, Any]]:
        """Parse newline-delimited Suricata EVE JSON objects."""
        records: list[dict[str, Any]] = []
        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue
            records.append(json.loads(line))
        return records

    def read_file(self, path: Path) -> list[dict[str, Any]]:
        """Read a Suricata eve.json file."""
        return self.parse_eve_lines(path.read_text(encoding="utf-8").splitlines())
