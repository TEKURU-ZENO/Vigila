"""Phase 5: Temporal event sequence builders and PyTorch LSTM, GRU, and Temporal Transformer models."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def build_sliding_sequences(
    x_ordered: np.ndarray,
    y_binary: np.ndarray,
    *,
    seq_len: int = 8,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct chronological sliding windows [N_seq, seq_len, F] with window-max malicious label."""
    arr = np.asarray(x_ordered, dtype=np.float32)
    labels = np.asarray(y_binary, dtype=np.int64)
    if len(arr) < seq_len:
        raise ValueError(f"Need at least seq_len={seq_len} chronological events, got {len(arr)}.")

    xs: list[np.ndarray] = []
    ys: list[int] = []
    for start in range(0, len(arr) - seq_len + 1, stride):
        end = start + seq_len
        xs.append(arr[start:end])
        # Window is malicious if the final event (or any active event in tail) is malicious
        ys.append(int(labels[end - 1]))
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)


class _RNNSequenceNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, *, cell_type: str = "gru") -> None:
        super().__init__()
        rnn_cls = nn.LSTM if cell_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


class _TemporalTransformerNet(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 32, nhead: int = 4, max_len: int = 64) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        h = self.proj(x) + self.pos_emb[:, :seq_len, :]
        encoded = self.encoder(h)
        pooled = encoded.mean(dim=1)
        return self.head(pooled).squeeze(-1)


class TemporalSequenceDetector:
    """Unified PyTorch temporal detector supporting LSTM, GRU, and Temporal Transformer."""

    def __init__(
        self,
        *,
        architecture: str = "gru",
        hidden_dim: int = 32,
        epochs: int = 18,
        batch_size: int = 32,
        lr: float = 2e-3,
        seed: int = 42,
    ) -> None:
        arch = architecture.lower()
        if arch not in {"lstm", "gru", "transformer"}:
            raise ValueError(f"Unsupported temporal architecture '{architecture}'.")
        self.architecture = arch
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.version = f"temporal-{arch}-v1.0.0"
        self._net: nn.Module | None = None

    def fit(self, x_seq: np.ndarray, y_binary: np.ndarray) -> TemporalSequenceDetector:
        torch.manual_seed(self.seed)
        arr = np.asarray(x_seq, dtype=np.float32)
        labels = np.asarray(y_binary, dtype=np.float32)
        input_dim = arr.shape[2]

        if self.architecture == "transformer":
            d_model = max(16, (self.hidden_dim // 4) * 4)
            self._net = _TemporalTransformerNet(input_dim=input_dim, d_model=d_model, nhead=4)
        else:
            self._net = _RNNSequenceNet(input_dim=input_dim, hidden_dim=self.hidden_dim, cell_type=self.architecture)

        pos_count = float(np.sum(labels == 1))
        neg_count = float(np.sum(labels == 0))
        pos_weight = torch.tensor([max(neg_count / max(pos_count, 1.0), 1.0)], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr)

        tx = torch.from_numpy(arr)
        ty = torch.from_numpy(labels)
        self._net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(tx))
            for start in range(0, len(tx), self.batch_size):
                idx = perm[start : start + self.batch_size]
                optimizer.zero_grad()
                logits = self._net(tx[idx])
                loss = criterion(logits, ty[idx])
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, x_seq: np.ndarray) -> np.ndarray:
        """Return malicious probability per sequence window in [0, 1]."""
        if self._net is None:
            raise RuntimeError("TemporalSequenceDetector must be fitted before prediction.")
        self._net.eval()
        with torch.no_grad():
            tx = torch.from_numpy(np.asarray(x_seq, dtype=np.float32))
            probs = torch.sigmoid(self._net(tx)).numpy().astype(np.float64)
        return np.clip(probs, 0.0, 1.0)
