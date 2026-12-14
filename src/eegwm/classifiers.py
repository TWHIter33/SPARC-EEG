from __future__ import annotations

import torch
from torch import nn


class EEGNetClassifier(nn.Module):
    """Compact EEGNet-style temporal-spatial classifier."""

    def __init__(self, channels: int, classes: int):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv2d(1, 8, (1, 33), padding="same", bias=False),
            nn.BatchNorm2d(8),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(8, 16, (channels, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.35),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(16, 16, (1, 17), padding="same", groups=16, bias=False),
            nn.Conv2d(16, 24, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.35),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(24, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal(x[:, None])
        x = self.spatial(x)
        x = self.separable(x).flatten(1)
        return self.head(x)
