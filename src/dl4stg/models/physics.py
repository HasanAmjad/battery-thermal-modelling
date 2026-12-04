"""Known heat balance (torch), written for dT = T - T_amb:

    m c_p d(dT_i)/dt = I^2 R - hA g_i dT_i + k sum_{j in N(i)} (dT_j - dT_i)

Constant R, one cooling coefficient hA (g_i is the known exposed-surface fraction from the
layout geometry) and one conduction coefficient k. Mirrors data/thermal_network.known_heat.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ThermalParams:
    m_cp: float  # heat capacity per cell [J/K]
    R: float  # internal resistance [Ohm]
    hA: float  # cooling conductance of a fully exposed cell [W/K]
    k: float  # cell-to-cell conductance [W/K]


def known_heat(
    dT: torch.Tensor,  # (..., n_cells)
    current: torch.Tensor,  # scalar or (...,)
    adjacency: torch.Tensor,  # (n_cells, n_cells)
    geometry: torch.Tensor,  # (n_cells,) exposed-surface fraction
    R: torch.Tensor | float,
    hA: torch.Tensor | float,
    k: torch.Tensor | float,
) -> torch.Tensor:
    """Heat input [W] per cell from the known physics."""
    if current.dim() < dT.dim():
        current = current.unsqueeze(-1)
    joule = current**2 * R
    cooling = hA * geometry * dT
    conduction = k * (dT @ adjacency.T - adjacency.sum(-1) * dT)
    return joule - cooling + conduction


def known_dTdt(dT, current, adjacency, geometry, p: ThermalParams) -> torch.Tensor:
    """d(dT)/dt [K/s] from the known physics with fixed parameters."""
    return known_heat(dT, current, adjacency, geometry, p.R, p.hA, p.k) / p.m_cp
