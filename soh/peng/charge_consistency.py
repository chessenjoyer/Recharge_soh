"""GRU and ordered-pair loss from the SC-PINN ablation (Wang et al., 2026).

Reference: https://doi.org/10.3390/batteries12100414, equations 2 and 18.
"""

import torch
from torch import Tensor, nn


class ChargeConsistencyGRU(nn.Module):
    """Estimate SoH at the last charge in a chronological feature window."""

    def __init__(self, input_dim: int, width: int = 32):
        super().__init__()
        self.encoder = nn.GRU(input_dim, width, batch_first=True)
        self.readout = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, 1))

    def forward(self, x: Tensor) -> Tensor:
        _, state = self.encoder(x)
        return self.readout(state[-1]).squeeze(-1)


def consistency_loss(
    pred_current: Tensor,
    pred_previous: Tensor,
    true_current: Tensor,
    true_previous: Tensor,
) -> Tensor:
    """Equation 18 for ordered pairs from the same training cell, in SoH fractions."""
    if not (pred_current.shape == pred_previous.shape == true_current.shape == true_previous.shape):
        raise ValueError("All four tensors must have the same shape, with one entry per pair.")
    predicted_change = pred_current - pred_previous
    observed_change = true_current - true_previous
    penalties = torch.relu(-predicted_change * observed_change)
    return penalties.mean() if penalties.numel() else penalties.sum()
