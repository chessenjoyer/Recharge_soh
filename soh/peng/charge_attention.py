"""CCT-Net-inspired ablation on windows of Peng cycle descriptors (Liang et al.,
doi:10.1016/j.est.2026.124183). The input window ends at the cycle being scored.
"""

import torch
from torch import nn


class ChargeCBAM(nn.Module):
    """Reweight learned CNN channels, then positions within the observed window."""

    def __init__(self, channels):
        super().__init__()
        self.channel_scores = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.ReLU(),
            nn.Linear(channels // 4, channels),
        )
        self.time_scores = nn.Conv1d(2, 1, kernel_size=7, padding=3)

    def forward(self, x):
        avg = self.channel_scores(x.mean(dim=-1))
        peak = self.channel_scores(x.amax(dim=-1))
        x = x * (avg + peak).sigmoid().unsqueeze(-1)
        summary = torch.stack([x.mean(dim=1), x.amax(dim=1)], dim=1)
        return x * self.time_scores(summary).sigmoid()


class ChargeAttentionNet(nn.Module):
    """Estimate endpoint SoH from ten charges of one cell, ordered oldest first."""

    def __init__(self, input_dim: int, use_cbam: bool):
        super().__init__()
        width = 32
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, width, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.position = nn.Parameter(torch.empty(1, 10, width))
        nn.init.normal_(self.position, std=0.02)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=64, dropout=0.1,
            activation="gelu", batch_first=True,
        )
        self.readout = nn.Linear(width, 1)
        # Construct this last so paired seeds initialize all shared layers identically.
        self.attention = ChargeCBAM(width) if use_cbam else nn.Identity()

    def forward(self, x):
        if x.ndim != 3 or x.size(1) != self.position.size(1):
            raise ValueError("Expected windows of shape (batch, 10, input_dim)")
        encoded = self.attention(self.cnn(x.transpose(1, 2))).transpose(1, 2)
        tokens = self.encoder(encoded + self.position)
        return self.readout(tokens[:, -1]).squeeze(-1)
