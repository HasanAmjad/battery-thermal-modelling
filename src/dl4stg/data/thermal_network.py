"""Module thermal network: the "true" simulator (our own code).

Cells are coupled by conduction and cooled through their exposed surfaces. Each cell takes its
heat from a PyBaMM single-cell run (simulate_cell.py).

Known physics (also used by the model, see models/physics.py), per cell i, with dT = T - T_amb:
    m c_p d(dT_i)/dt = I^2 R  -  hA * g_i * dT_i  +  k * sum_{j in N(i)} (dT_j - dT_i)
where g_i = cooling_geometry(layout) is the exposed-surface fraction (known geometry, a single
cooling coefficient hA). Without g_i every cell in stage 1 would have the same temperature.

Hidden effects (truth only), switched on in stages:
  reversible_heat       Q_rev from PyBaMM, scaled by T_i / T_pybamm (stage 1)
  temp_dependent_R      R(T) = R_25 exp(B (1/T - 1/T_25)), B fitted from PyBaMM at 15 and 35 C
  uneven_cooling        coolant gradient along the module: hA_i *= 1 + a * (0.5 - col_i/(cols-1))
  contact_resistance    k_ij = k * lognormal(0, sigma), fixed per layout
The true missing heat per cell is (true heat input) - (known heat input), computed along the
true trajectory, so the learned term can be compared with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from dl4stg.data.layouts import Layout


@dataclass
class ModuleParams:
    m_cp: float  # J/K
    R: float  # Ohm, effective resistance at 25 C
    hA: float  # W/K, cooling conductance of a fully exposed cell
    k: float  # W/K, conductance between touching cells
    hidden: list[str] = field(default_factory=lambda: ["reversible_heat"])
    R_arrhenius_B: float = 0.0  # K, for temp_dependent_R
    cooling_gradient: float = 0.6  # for uneven_cooling
    contact_sigma: float = 0.4  # for contact_resistance


def cooling_geometry(layout: Layout, base: float = 0.5) -> np.ndarray:
    """Exposed-surface fraction: top/bottom faces (base) plus free lateral sides out of 4."""
    free_sides = 4.0 - layout.degree()
    return base + (1.0 - base) * free_sides / 4.0


def conductance_matrix(layout: Layout, p: ModuleParams, seed: int = 0) -> np.ndarray:
    K = p.k * layout.adjacency()
    if "contact_resistance" in p.hidden:
        rng = np.random.default_rng(seed + 1000 * layout.n_cells)
        for i, j in layout.edges:
            K[i, j] = K[j, i] = p.k * rng.lognormal(0.0, p.contact_sigma)
    return K


def known_heat(dT, I, T_amb_c, layout: Layout, p: ModuleParams) -> np.ndarray:
    """Right-hand side heat (W) of the known physics."""
    A = layout.adjacency()
    g = cooling_geometry(layout)
    return I**2 * p.R - p.hA * g * dT + p.k * (A @ dT - A.sum(1) * dT)


def simulate_module(layout: Layout, cell: dict, p: ModuleParams, seed: int = 0) -> dict:
    """Integrate the true module model. Returns dT (time x cells) and the true missing heat."""
    t, I, T_amb = cell["t"], cell["I"], cell["meta"]["t_amb_c"]
    dt = t[1] - t[0]
    K = conductance_matrix(layout, p, seed)
    g = cooling_geometry(layout)
    hA_true = p.hA * g
    if "uneven_cooling" in p.hidden:
        cols = layout.positions[:, 1]
        span = max(cols.max(), 1)
        hA_true = hA_true * (1.0 + p.cooling_gradient * (0.5 - cols / span))

    def current(tt):
        return I[min(int(tt // dt), len(I) - 1)]

    def true_heat(tt, dT):
        Ti = dT + T_amb + 273.15
        R = p.R
        if "temp_dependent_R" in p.hidden:
            R = p.R * np.exp(p.R_arrhenius_B * (1.0 / Ti - 1.0 / 298.15))
        q = current(tt) ** 2 * R - hA_true * dT + (K @ dT - K.sum(1) * dT)
        if "reversible_heat" in p.hidden:
            q_rev = np.interp(tt, t, cell["Q_rev"])
            T_ref = np.interp(tt, t, cell["T_c"]) + 273.15
            q = q + q_rev * Ti / T_ref
        return q

    sol = solve_ivp(
        lambda tt, y: true_heat(tt, y) / p.m_cp,
        (t[0], t[-1]),
        np.zeros(layout.n_cells),
        t_eval=t,
        max_step=dt,
        rtol=1e-7,
        atol=1e-9,
    )
    dT = sol.y.T  # (time, cells)
    q_true = np.stack([true_heat(tt, y) for tt, y in zip(t, dT)])
    q_known = np.stack([known_heat(y, Ik, T_amb, layout, p) for y, Ik in zip(dT, I)])
    return {"dT": dT, "Q_missing": q_true - q_known}
