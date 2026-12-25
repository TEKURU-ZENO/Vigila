"""Phase 6 (R2): GraphSAGE, GAT (with attention XAI), Heterogeneous GNN, and Temporal Graph Network (TGN)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, SAGEConv


class TimeEncoder(nn.Module):
    """Continuous-time sinusoidal encoding Phi(dt) = [cos(w*dt + b), sin(w*dt + b)] for TGN."""

    def __init__(self, time_dim: int = 8) -> None:
        super().__init__()
        self.half_dim = max(time_dim // 2, 1)
        self.w = nn.Parameter(torch.linspace(0.1, 2.0, self.half_dim))
        self.b = nn.Parameter(torch.zeros(self.half_dim))

    def forward(self, dt: torch.Tensor) -> torch.Tensor:
        proj = dt.unsqueeze(-1) * self.w + self.b
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1) / math.sqrt(self.half_dim)


class GraphSAGENet(nn.Module):
    """Inductive 2-layer PyTorch Geometric GraphSAGE node risk classifier."""

    def __init__(self, in_channels: int, hidden_channels: int = 32) -> None:
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.head = nn.Linear(hidden_channels, 1)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv1(x, edge_index))
        h = torch.relu(self.conv2(h, edge_index))
        return h

    def forward(self, data: Data) -> torch.Tensor:
        h = self.encode(data.x, data.edge_index)
        return self.head(h).squeeze(-1)


class GATNet(nn.Module):
    """2-layer PyTorch Geometric Graph Attention Network exposing interpretable edge attention weights."""

    def __init__(self, in_channels: int, hidden_channels: int = 16, heads: int = 2) -> None:
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, concat=True)
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False)
        self.head = nn.Linear(hidden_channels, 1)

    def forward(
        self, data: Data, *, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h = F.elu(self.conv1(data.x, data.edge_index))
        if return_attention:
            h2, attn = self.conv2(h, data.edge_index, return_attention_weights=True)
            return self.head(F.elu(h2)).squeeze(-1), attn
        h2 = F.elu(self.conv2(h, data.edge_index))
        return self.head(h2).squeeze(-1)


class HeterogeneousGNN(nn.Module):
    """Relation-aware GNN with dedicated SAGEConv message passing per cyber edge type."""

    def __init__(self, in_channels: int, num_relations: int = 6, hidden_channels: int = 32) -> None:
        super().__init__()
        self.num_relations = num_relations
        self.rel_convs = nn.ModuleList([SAGEConv(in_channels, hidden_channels) for _ in range(num_relations)])
        self.self_proj = nn.Linear(in_channels, hidden_channels)
        self.out_conv = SAGEConv(hidden_channels, hidden_channels)
        self.head = nn.Linear(hidden_channels, 1)

    def forward(self, data: Data) -> torch.Tensor:
        h = self.self_proj(data.x)
        edge_types = getattr(data, "edge_type", None)
        if edge_types is not None and data.edge_index.numel() > 0:
            for rel_id in range(self.num_relations):
                mask = edge_types == rel_id
                if torch.any(mask):
                    rel_edges = data.edge_index[:, mask]
                    h = h + self.rel_convs[rel_id](data.x, rel_edges)
        h = torch.relu(h)
        h = torch.relu(self.out_conv(h, data.edge_index))
        return self.head(h).squeeze(-1)


class TemporalGraphNetwork(nn.Module):
    """Temporal Graph Network (TGN) with continuous-time encoding, GRU node memory, and node+link heads (R2)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        time_dim: int = 8,
        num_relations: int = 6,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.time_encoder = TimeEncoder(time_dim=time_dim)
        self.rel_emb = nn.Embedding(num_relations, 8)
        self.node_proj = nn.Linear(in_channels, hidden_channels)
        # Edge-conditioned message MLP: [src_h, dst_h, rel_emb(8), time_enc, edge_conf, edge_freq]
        msg_in = hidden_channels * 2 + 8 + time_dim + 2
        self.msg_mlp = nn.Sequential(
            nn.Linear(msg_in, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.memory_gru = nn.GRUCell(hidden_channels, hidden_channels)
        self.spatial_conv = GATConv(hidden_channels, hidden_channels, heads=1, concat=False)
        self.node_risk_head = nn.Linear(hidden_channels, 1)
        self.link_pred_head = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def encode_temporal_nodes(self, data: Data) -> torch.Tensor:
        """Compute time-aware entity representations combining temporal messages and GRU memory."""
        h0 = torch.relu(self.node_proj(data.x))
        n_nodes = h0.size(0)
        if n_nodes == 0:
            return h0

        agg_msg = torch.zeros((n_nodes, self.hidden_channels), dtype=h0.dtype, device=h0.device)
        if data.edge_index.numel() > 0:
            src, dst = data.edge_index[0], data.edge_index[1]
            edge_attr = data.edge_attr
            conf = edge_attr[:, 0:1]
            freq = edge_attr[:, 1:2]
            dt_enc = self.time_encoder(edge_attr[:, 2])
            rel_e = self.rel_emb(torch.clamp(data.edge_type, 0, self.rel_emb.num_embeddings - 1))
            msg_input = torch.cat([h0[src], h0[dst], rel_e, dt_enc, conf, freq], dim=-1)
            messages = self.msg_mlp(msg_input)
            # Mean-aggregate incoming temporal messages per destination node
            agg_msg.index_add_(0, dst, messages)
            deg = torch.zeros(n_nodes, dtype=h0.dtype, device=h0.device)
            deg.index_add_(0, dst, torch.ones_like(dst, dtype=h0.dtype))
            agg_msg = agg_msg / torch.clamp(deg.unsqueeze(-1), min=1.0)

        h_mem = self.memory_gru(agg_msg, h0)
        h_final = F.elu(self.spatial_conv(h_mem, data.edge_index))
        return h_final

    def forward(self, data: Data) -> torch.Tensor:
        """Return node risk logits [N]."""
        h = self.encode_temporal_nodes(data)
        return self.node_risk_head(h).squeeze(-1)

    def predict_link_risk(self, data: Data, query_edges: torch.Tensor) -> torch.Tensor:
        """Predict malicious link probability for candidate edges [2, E_query]."""
        h = self.encode_temporal_nodes(data)
        src_h = h[query_edges[0]]
        dst_h = h[query_edges[1]]
        logits = self.link_pred_head(torch.cat([src_h, dst_h], dim=-1)).squeeze(-1)
        return torch.sigmoid(logits)


@dataclass(slots=True)
class GraphRiskAssessment:
    """Node-level and coordinated-subgraph threat assessment produced by a GNN model."""

    model_name: str
    node_scores: dict[str, float]
    top_suspicious_entities: list[tuple[str, float]]
    coordinated_activity_score: float


class GraphThreatTrainer:
    """Trains and scores GraphSAGE, GAT, Heterogeneous GNN, and TGN models on TemporalCyberGraph Data."""

    def __init__(self, *, architecture: str = "tgn", hidden_channels: int = 32, seed: int = 42) -> None:
        self.architecture = architecture.lower()
        self.hidden_channels = hidden_channels
        self.seed = seed
        self.model: nn.Module | None = None

    def _build(self, in_channels: int) -> nn.Module:
        if self.architecture == "graphsage":
            return GraphSAGENet(in_channels, self.hidden_channels)
        if self.architecture == "gat":
            return GATNet(in_channels, max(self.hidden_channels // 2, 8))
        if self.architecture == "hetero":
            return HeterogeneousGNN(in_channels, hidden_channels=self.hidden_channels)
        if self.architecture == "tgn":
            return TemporalGraphNetwork(in_channels, hidden_channels=self.hidden_channels)
        raise ValueError(f"Unsupported GNN architecture '{self.architecture}'.")

    def fit_node_classifier(
        self,
        data: Data,
        y_node_binary: np.ndarray,
        *,
        train_mask: np.ndarray | None = None,
        epochs: int = 40,
        lr: float = 5e-3,
    ) -> GraphThreatTrainer:
        torch.manual_seed(self.seed)
        self.model = self._build(in_channels=int(data.x.size(1)))
        y = torch.tensor(y_node_binary, dtype=torch.float32)
        mask = (
            torch.tensor(train_mask, dtype=torch.bool)
            if train_mask is not None
            else torch.ones(len(y_node_binary), dtype=torch.bool)
        )
        pos = float(y[mask].sum().item())
        neg = float((1.0 - y[mask]).sum().item())
        pos_weight = torch.tensor([max(neg / max(pos, 1.0), 1.0)], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)

        self.model.train()
        for _ in range(epochs):
            opt.zero_grad()
            logits = self.model(data)
            loss = criterion(logits[mask], y[mask])
            loss.backward()
            opt.step()
        return self

    def score_graph(self, data: Data, node_ids: list[str], *, top_k: int = 10) -> GraphRiskAssessment:
        if self.model is None:
            raise RuntimeError("GraphThreatTrainer must be fitted before scoring.")
        self.model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.model(data)).numpy().astype(np.float64)
        node_scores = {nid: round(float(p), 5) for nid, p in zip(node_ids, probs, strict=True)}
        ranked = sorted(node_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_vals = [v for _, v in ranked[: max(3, min(top_k, len(ranked)))]]
        coord_score = float(np.mean(top_vals)) if top_vals else 0.0
        return GraphRiskAssessment(
            model_name=self.architecture,
            node_scores=node_scores,
            top_suspicious_entities=ranked[:top_k],
            coordinated_activity_score=round(coord_score, 5),
        )
