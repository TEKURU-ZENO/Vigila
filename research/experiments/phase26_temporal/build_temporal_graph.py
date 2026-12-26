"""Phase 26.2 & 26.3: Strictly Prospective Historical Graph Builder & Independent Future-Horizon Labeler."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from backend.api.schemas.common import SourceType
from backend.api.schemas.telemetry import EventProvenance, VigiliaEvent
from backend.graph_intelligence.temporal_graph.snapshot import (
    GraphLeakageAudit,
    GraphSnapshot,
    audit_graph_leakage,
    build_temporal_snapshot,
)


def rows_to_vigilia_events(df: pd.DataFrame) -> list[VigiliaEvent]:
    """Convert timestamp-audited event DataFrame into canonical VigiliaEvent objects (NO label fields attached)."""
    events: list[VigiliaEvent] = []
    for _, row in df.iterrows():
        src_type = SourceType(str(row["source_type"]))
        events.append(
            VigiliaEvent(
                event_id=str(row["event_id"]),
                timestamp=row["timestamp_utc"],
                source_type=src_type,
                event_type=str(row["event_type"]),
                source_entity=str(row["source_entity"]),
                destination_entity=str(row["destination_entity"]),
                protocol=str(row["protocol"]),
                features={
                    "bytes_sent": float(row.get("bytes_sent", 0.0)),
                    "bytes_received": float(row.get("bytes_received", 0.0)),
                },
                provenance=EventProvenance(
                    collector=str(row.get("collector", "zeek")),
                    source_event_id=str(row["event_id"]),
                ),
            )
        )
    return events


def build_prospective_window_dataset(
    df_audited: pd.DataFrame,
    *,
    cutoff_utc: datetime,
    horizon_end_utc: datetime,
    snapshot_id: str,
    include_timestamps: bool = True,
    scramble_timestamps: bool = False,
    seed: int = 42,
) -> tuple[Data, list[str], np.ndarray, GraphSnapshot, GraphLeakageAudit, dict[str, Any]]:
    """Build strictly historical graph/features (t <= cutoff_utc) & future-horizon labels (cutoff < t <= horizon_end).

    ZERO full-window feature aggregation: every node feature, degree, byte count, and edge comes
    strictly from events with timestamp_utc <= cutoff_utc. Labels come strictly from NEW attack events
    in (cutoff_utc, horizon_end_utc].
    """
    hist_df = df_audited[df_audited["timestamp_utc"] <= cutoff_utc].copy()
    fut_df = df_audited[(df_audited["timestamp_utc"] > cutoff_utc) & (df_audited["timestamp_utc"] <= horizon_end_utc)].copy()

    hist_events = rows_to_vigilia_events(hist_df)
    if scramble_timestamps and len(hist_events) > 1:
        rng = np.random.default_rng(seed)
        perm_ts = [e.timestamp for e in hist_events]
        rng.shuffle(perm_ts)
        hist_events = [e.model_copy(update={"timestamp": ts}) for e, ts in zip(hist_events, perm_ts, strict=True)]

    # Pass ALL events (hist + future) into build_temporal_snapshot to verify cutoff drops every future event!
    fut_events = rows_to_vigilia_events(fut_df)
    cyber_graph, snapshot, data, node_ids, dropped_future = build_temporal_snapshot(
        hist_events + fut_events,
        snapshot_id=snapshot_id,
        event_time_cutoff=cutoff_utc,
        include_timestamps=include_timestamps,
    )

    # Compute strictly historical per-entity flow statistics (ONLY from hist_df!)
    hist_bytes_out: dict[str, float] = {}
    hist_bytes_in: dict[str, float] = {}
    hist_evt_count: dict[str, float] = {}
    hist_auth_fail: dict[str, float] = {}
    for _, row in hist_df.iterrows():
        s_cid, _ = cyber_graph.resolver.resolve(str(row["source_entity"]))
        d_cid, _ = cyber_graph.resolver.resolve(str(row["destination_entity"]))
        b_out = float(row.get("bytes_sent", 0.0))
        b_in = float(row.get("bytes_received", 0.0))
        is_af = 1.0 if "fail" in str(row.get("event_type", "")).lower() else 0.0
        for cid in (s_cid, d_cid):
            hist_evt_count[cid] = hist_evt_count.get(cid, 0.0) + 1.0
            hist_bytes_out[cid] = hist_bytes_out.get(cid, 0.0) + b_out
            hist_bytes_in[cid] = hist_bytes_in.get(cid, 0.0) + b_in
            hist_auth_fail[cid] = hist_auth_fail.get(cid, 0.0) + is_af

    hist_extra = np.zeros((len(node_ids), 4), dtype=np.float32)
    for i, nid in enumerate(node_ids):
        hist_extra[i, 0] = np.log1p(hist_evt_count.get(nid, 0.0))
        hist_extra[i, 1] = np.log1p(max(hist_bytes_out.get(nid, 0.0), 0.0))
        hist_extra[i, 2] = np.log1p(max(hist_bytes_in.get(nid, 0.0), 0.0))
        hist_extra[i, 3] = np.log1p(hist_auth_fail.get(nid, 0.0))
    data.x = torch.cat([data.x, torch.from_numpy(hist_extra)], dim=1)

    # Derive PROSPECTIVE FUTURE LABELS strictly from fut_df (t > cutoff_utc)!
    future_attack_entities: set[str] = set()
    future_first_attack_time: dict[str, datetime] = {}
    for _, row in fut_df.iterrows():
        if int(row["is_attack_event"]) == 1:
            for raw_ent in (str(row["source_entity"]), str(row["destination_entity"])):
                cid, _ = cyber_graph.resolver.resolve(raw_ent)
                future_attack_entities.add(cid)
                ts = row["timestamp_utc"]
                if cid not in future_first_attack_time or ts < future_first_attack_time[cid]:
                    future_first_attack_time[cid] = ts

    y_future = np.array([1 if nid in future_attack_entities else 0 for nid in node_ids], dtype=int)
    leak_audit = audit_graph_leakage(
        snapshot,
        train_node_ids=set(),
        test_node_ids=set(node_ids),
        future_events_dropped=dropped_future,
    )
    meta = {
        "historical_events": int(len(hist_df)),
        "future_horizon_events": int(len(fut_df)),
        "future_events_dropped_by_cutoff": int(dropped_future),
        "historical_nodes": int(len(node_ids)),
        "future_positive_nodes": int(np.sum(y_future == 1)),
        "future_first_attack_times": {k: v.isoformat() for k, v in future_first_attack_time.items()},
    }
    return data, node_ids, y_future, snapshot, leak_audit, meta
