"""Losses. Trajectory fit on observed cells plus an APHYNITY-style penalty on the learned term."""

from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE over observed cells only. mask is boolean (n_cells,)."""
    return ((pred - target) ** 2)[..., mask].mean()


def aphynity_loss(traj_loss: torch.Tensor, learned: torch.Tensor, lam: float) -> torch.Tensor:
    """traj_loss + lam * ||f_theta||^2, so the physics explains as much as it can."""
    return traj_loss + lam * (learned**2).mean()
