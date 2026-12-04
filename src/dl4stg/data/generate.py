"""Single-cell calibration and module dataset generation (used by the scripts and the notebook)."""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from dl4stg.data.layouts import get_layout
from dl4stg.data.sensors import add_noise
from dl4stg.data.simulate_cell import (
    cooling_conductance,
    fit_effective_resistance,
    fit_heat_capacity,
    run_cell,
)
from dl4stg.data.thermal_network import ModuleParams, simulate_module


def calibrate_cell(out_path: str | Path | None = "data/processed/calibration.json") -> tuple[dict, dict]:
    """PyBaMM 1C discharge at 15, 25, 35 C -> calibration (hA, m c_p, R_eff, R vs ambient).

    Returns (calibration dict, reference 25 C run). Saves the calibration if out_path is given.
    """
    hA = cooling_conductance()
    ref = run_cell("discharge", 1.0, 25.0)
    r_by_temp = {}
    for t_amb in [15.0, 25.0, 35.0]:
        run = ref if t_amb == 25.0 else run_cell("discharge", 1.0, t_amb)
        r_by_temp[t_amb] = fit_effective_resistance(run)
    calib = {
        "hA_W_per_K": hA,
        "m_cp_J_per_K": fit_heat_capacity(ref, hA),
        "R_eff_ohm": r_by_temp[25.0],
        "R_eff_by_ambient_ohm": {str(k): v for k, v in r_by_temp.items()},
        "warming_1C_25C": float(ref["T_c"].max() - ref["T_c"][0]),
        "reversible_share_1C_25C": float(ref["Q_rev"].mean() / ref["Q_total"].mean()),
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(calib, indent=2))
    return calib, ref


def _conditions(spec_list):
    for spec in spec_list:
        for kind, c, t_amb in itertools.product(spec["kinds"], spec["c_rates"], spec["t_amb_c"]):
            yield kind, float(c), float(t_amb)


def cond_name(kind: str, c: float, t_amb: float) -> str:
    return f"drive_{t_amb:g}C" if kind == "drive" else f"{kind}_{c:g}C_{t_amb:g}C"


def module_params_from(calib: dict, cfg: dict) -> ModuleParams:
    rb = calib["R_eff_by_ambient_ohm"]
    B = float(np.log(rb["15.0"] / rb["35.0"]) / (1 / 288.15 - 1 / 308.15))
    return ModuleParams(
        m_cp=calib["m_cp_J_per_K"], R=calib["R_eff_ohm"], hA=calib["hA_W_per_K"],
        k=cfg["module"]["k_W_per_K"], hidden=list(cfg["hidden_effects"]), R_arrhenius_B=B,
    )


def generate_dataset(cfg: dict, calib: dict, verbose: bool = True) -> Path:
    """Simulate every (split, layout, condition) in the data config and save .npz files + meta.json."""
    params = module_params_from(calib, cfg)
    out_dir = Path(cfg["out_dir"])
    rng = np.random.default_rng(cfg["seed"])
    cell_cache, n, t0 = {}, 0, time.time()
    for split, spec in cfg["splits"].items():
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        for kind, c, t_amb in _conditions(spec["conditions"]):
            key = (kind, c, t_amb)
            if key not in cell_cache:
                cell_cache[key] = run_cell(kind, c, t_amb, dt_s=cfg["dt_s"], seed=cfg["seed"])
            cell = cell_cache[key]
            for lname in spec["layouts"]:
                res = simulate_module(get_layout(lname), cell, params, seed=cfg["seed"])
                np.savez_compressed(
                    out_dir / split / f"{lname}__{cond_name(kind, c, t_amb)}.npz",
                    t=cell["t"], I=cell["I"], soc=cell["soc"], T_amb=t_amb,
                    dT=res["dT"], dT_obs=add_noise(res["dT"], cfg["sensor_noise_c"], rng),
                    Q_missing=res["Q_missing"], layout=lname, kind=kind, c_rate=c,
                )
                n += 1
                if verbose:
                    print(f"[{split}] {lname:9s} {cond_name(kind, c, t_amb):20s} "
                          f"{cell['t'][-1] / 60:5.1f} min, max rise {res['dT'].max():5.2f} C")
    meta = {
        "config": cfg,
        "module_params": {"m_cp": params.m_cp, "R": params.R, "hA": params.hA, "k": params.k,
                          "hidden": params.hidden, "R_arrhenius_B": params.R_arrhenius_B},
        "calibration": calib,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    if verbose:
        print(f"Wrote {n} trajectories to {out_dir} in {time.time() - t0:.0f} s")
    return out_dir
