"""Learned missing heat f_theta(x_i, {x_j}): a small MLP shared across cells, with
neighbour messages averaged. Ablations (graph attention, GRU) go here only if it underfits."""

from __future__ import annotations

import torch
from torch import nn


class MeanMessageMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(2 * in_dim, hidden), nn.Tanh())
        self.update = nn.Sequential(
            nn.Linear(in_dim + hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """x: (..., n_cells, in_dim) -> (..., n_cells) heat in W."""
        n = x.shape[-2]
        xi = x.unsqueeze(-2).expand(*x.shape[:-2], n, n, x.shape[-1])
        xj = x.unsqueeze(-3).expand(*x.shape[:-2], n, n, x.shape[-1])
        msg = self.message(torch.cat([xi, xj], dim=-1))  # (..., n, n, hidden)
        deg = adjacency.sum(-1, keepdim=True).clamp(min=1.0)
        agg = (adjacency.unsqueeze(-1) * msg).sum(-2) / deg  # mean over neighbours
        return self.update(torch.cat([x, agg], dim=-1)).squeeze(-1)
