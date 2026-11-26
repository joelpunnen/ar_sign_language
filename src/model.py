"""Phase 2: Neural network models for isolated ASL sign classification."""
from __future__ import annotations

import torch
import torch.nn as nn


class SignGRU(nn.Module):
    """Baseline Bidirectional GRU with masked mean pooling and linear classifier."""

    def __init__(
        self,
        input_dim: int = 150,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 20,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, _ = self.gru(x)  # (B, T, 2*H)

        # Masked mean pooling over non-zero (non-padded) frames
        mask = (x.abs().sum(dim=-1) > 0).float()  # (B, T)
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (out * mask.unsqueeze(-1)).sum(dim=1) / lengths

        pooled = self.drop(self.norm(pooled))
        return self.fc(pooled)
