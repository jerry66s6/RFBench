"""Small CNN surrogate: 16x16 binary layout -> real/imag S-parameters."""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, out_channels),
            nn.SiLU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleRFSurrogate(nn.Module):
    """Predict [real, imag] with shape [B, 2, 201, 2, 2]."""

    def __init__(
        self,
        channels: int = 64,
        hidden: int = 512,
        dropout: float = 0.05,
        freq_count: int = 201,
    ):
        super().__init__()
        self.channels = channels
        self.hidden = hidden
        self.dropout = dropout
        self.freq_count = freq_count
        self.encoder = nn.Sequential(
            ConvBlock(1, channels, dropout=dropout),
            nn.MaxPool2d(2),
            ConvBlock(channels, channels * 2, dropout=dropout),
            nn.MaxPool2d(2),
            ConvBlock(channels * 2, channels * 4, dropout=dropout),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
        )
        enc_dim = channels * 4 * 2 * 2
        self.head = nn.Sequential(
            nn.Linear(enc_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2 * freq_count * 2 * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x[:, None, :, :]
        y = self.head(self.encoder(x.float()))
        return y.view(x.shape[0], 2, self.freq_count, 2, 2)

    def config(self) -> dict[str, float | int]:
        return {
            "channels": self.channels,
            "hidden": self.hidden,
            "dropout": self.dropout,
            "freq_count": self.freq_count,
        }

