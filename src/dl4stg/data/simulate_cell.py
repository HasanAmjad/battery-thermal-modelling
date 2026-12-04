"""Single-cell simulation with PyBaMM (SPMe + lumped thermal, O'Regan 2022 = LG M50 21700, NMC811).

Each run returns a dict of time series on a uniform grid (step dt_s):
  t [s], I [A] (positive = discharge), V [V], soc [-], T_c [C] (PyBaMM lumped cell temperature),
  Q_ohm, Q_irr_ec, Q_rev, Q_total [W].
The module thermal network (thermal_network.py) uses these as per-cell heat sources.
"""

from __future__ import annotations

import warnings

import numpy as np

PARAM_SET = "ORegan2022"
CAPACITY_AH = 5.0


def _pybamm():
    import pybamm

    pybamm.set_logging_level("ERROR")
    return pybamm


def cell_parameters(t_amb_c: float):
    pybamm = _pybamm()
    p = pybamm.ParameterValues(PARAM_SET)
    p["Ambient temperature [K]"] = 273.15 + t_amb_c
    p["Initial temperature [K]"] = 273.15 + t_amb_c
    return p


def cooling_conductance() -> float:
    """hA [W/K] of one cell in the PyBaMM lumped model."""
    p = cell_parameters(25.0)
    return float(p["Total heat transfer coefficient [W.m-2.K-1]"] * p["Cell cooling surface area [m2]"])


def _experiment_steps(kind: str, c_rate: float, seed: int = 0) -> tuple[list[str], float]:
    """Experiment steps and initial SOC for a condition."""
    if kind == "discharge":
        return [f"Discharge at {c_rate}C until 2.5 V"], 1.0
    if kind == "charge":
        return [f"Charge at {c_rate}C until 4.2 V"], 0.05
    if kind == "drive":
        return synthetic_drive_cycle(seed=seed), 0.95
    raise ValueError(f"Unknown kind '{kind}'")


def synthetic_drive_cycle(seed: int = 0, total_s: float = 3000.0, peak_c: float = 3.0) -> list[str]:
    """A synthetic drive-like profile: random discharge pulses (up to peak_c), regen pulses and
    rests. Not a standard cycle; it gives dynamic current that the training data never sees."""
    rng = np.random.default_rng(seed)
    steps, t = [], 0.0
    while t < total_s:
        r = rng.random()
        dur = int(rng.integers(10, 60))
        if r < 0.6:
            amps = CAPACITY_AH * rng.uniform(0.3, peak_c)
            steps.append(f"Discharge at {amps:.2f} A for {dur} seconds or until 2.5 V")
        elif r < 0.85:
            amps = CAPACITY_AH * rng.uniform(0.2, 1.0)
            steps.append(f"Charge at {amps:.2f} A for {dur} seconds or until 4.2 V")
        else:
            steps.append(f"Rest for {dur} seconds")
        t += dur
    return steps


def run_cell(kind: str, c_rate: float, t_amb_c: float, dt_s: float = 10.0, seed: int = 0) -> dict:
    """Run one PyBaMM simulation and resample it onto a uniform grid."""
    pybamm = _pybamm()
    steps, soc0 = _experiment_steps(kind, c_rate, seed)
    model = pybamm.lithium_ion.SPMe(options={"thermal": "lumped"})
    exp = pybamm.Experiment(steps, period=f"{dt_s} seconds")
    sim = pybamm.Simulation(model, parameter_values=cell_parameters(t_amb_c), experiment=exp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = sim.solve(initial_soc=soc0)

    t_raw = sol["Time [s]"].entries
    keep = np.concatenate([[True], np.diff(t_raw) > 1e-9])  # drop duplicate step boundaries
    t_raw = t_raw[keep]
    grab = lambda name: sol[name].entries[keep]  # noqa: E731
    t = np.arange(0.0, t_raw[-1] + 1e-9, dt_s)

    def resample(x):
        return np.interp(t, t_raw, x)

    I = grab("Current [A]")
    # Step changes in current: use the value held over each interval, not a linear blend.
    idx = np.clip(np.searchsorted(t_raw, t, side="right") - 1, 0, len(t_raw) - 1)
    out = {
        "t": t,
        "I": I[idx],
        "V": resample(grab("Voltage [V]")),
        "soc": soc0 - resample(grab("Discharge capacity [A.h]")) / CAPACITY_AH,
        "T_c": resample(grab("Volume-averaged cell temperature [C]")),
        "Q_ohm": resample(grab("Ohmic heating [W]")),
        "Q_irr_ec": resample(grab("Irreversible electrochemical heating [W]")),
        "Q_rev": resample(grab("Reversible heating [W]")),
        "Q_total": resample(grab("Total heating [W]")),
    }
    out["meta"] = {"kind": kind, "c_rate": c_rate, "t_amb_c": t_amb_c, "dt_s": dt_s, "seed": seed}
    return out


def fit_effective_resistance(run: dict) -> float:
    """R such that I^2 R best matches the irreversible (ohmic + electrochemical) heat."""
    I2 = run["I"] ** 2
    q_irr = run["Q_ohm"] + run["Q_irr_ec"]
    return float(np.sum(I2 * q_irr) / np.sum(I2 * I2))


def fit_heat_capacity(run: dict, hA: float) -> float:
    """m c_p [J/K] from the lumped energy balance m c_p dT/dt = Q_total - hA (T - T_amb)."""
    T, t = run["T_c"], run["t"]
    dTdt = np.gradient(T, t)
    rhs = run["Q_total"] - hA * (T - run["meta"]["t_amb_c"])
    return float(np.sum(dTdt * rhs) / np.sum(dTdt * dTdt))
