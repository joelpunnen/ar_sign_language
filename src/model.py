"""Neural network models for isolated ASL sign classification."""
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
        out, _ = self.gru(x)
        mask = (x.abs().sum(dim=-1) > 0).float()
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (out * mask.unsqueeze(-1)).sum(dim=1) / lengths
        pooled = self.drop(self.norm(pooled))
        return self.fc(pooled)


class SignCNN1D(nn.Module):
    """Temporal 1D-CNN with masked global average pooling."""

    def __init__(
        self,
        input_dim: int = 150,
        num_classes: int = 20,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Conv1d(128, 192, kernel_size=5, padding=2),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(192, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T)
        mask = (x.abs().sum(dim=-1) > 0).float()  # (B, T)
        h = self.net(x.transpose(1, 2))  # (B, C, T)
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h * mask.unsqueeze(1)).sum(dim=2) / lengths
        return self.fc(pooled)


def build_model(model_name: str, input_dim: int = 150, num_classes: int = 20) -> nn.Module:
    """Instantiate a model by name ('SignGRU' or 'SignCNN1D')."""
    name = model_name.lower()
    if name in ("signgru", "gru"):
        return SignGRU(input_dim=input_dim, hidden_dim=128, num_layers=2, num_classes=num_classes, dropout=0.3)
    if name in ("signcnn1d", "cnn", "cnn1d"):
        return SignCNN1D(input_dim=input_dim, num_classes=num_classes, dropout=0.3)
    raise ValueError(f"Unknown model name: {model_name}")
