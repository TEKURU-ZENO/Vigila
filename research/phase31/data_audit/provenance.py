"""Full 64-character SHA-256 provenance helpers for files, partitions, and schemas."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    """Compute exact full 64-character SHA-256 digest of a file via 1 MiB streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_indices(indices: np.ndarray) -> str:
    """Compute exact full 64-character SHA-256 digest of an int64 row-index array."""
    arr = np.ascontiguousarray(indices, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def sha256_json(payload: Any) -> str:
    """Compute deterministic full 64-character SHA-256 digest of canonical JSON."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
