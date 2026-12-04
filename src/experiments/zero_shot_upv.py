"""Zero-shot test of the stage 1 hybrid on a real semi-solid-state 3s1p module (no retraining).

Data: Elkourchi and Mico (UPV), "Temperature evolution of Semi-solid state batteries under normal
operation in a battery module", Zenodo 10.5281/zenodo.17802637 (CC BY 4.0). Three cells in series
(12.6 V max), K-type thermocouples on each cell (thermal-interface side TIM and insulation side
ISS; cell 2 has four), ambient on channel 109, without and with a liquid cooling plate
(0.5, 1, 2 l/min). Tests: CC cycling at 0.33C (11.6 A) and 1C (35 A), EV and bus drive cycles.
Downloaded and converted with `python src/experiments/download_data.py upv` into data/raw/upv_sssb/*.npz.

The documentation gives no cell mass, heat capacity, resistance or cooling coefficient. What is
used from it: 3 cells in series (a row of 3 in the graph), the C-rate currents (35 A = 1C, so the
cell is about 35 Ah) and the thermocouple map.

Settings of the known physics (the network weights are never changed):
  stage1      every constant and input scaling exactly as in training (a 5 Ah LG M50 cell).
  rig_matched the 35 Ah cell treated as s = 7 LG M50 cells in parallel: m_cp x s, R / s, k x s;
              the network sees the per-5-Ah current (I / s) and its heat is multiplied by s
              (so the same C-rate gives the same temperature rise as in training). The cooling
              conductance comes from the rig's cooling time constant, fitted on rest phases that
              are never scored: no plate = the long rest at the end of the no-plate 1C test
              (after its last current); plate = the 30 min rests after each discharge of the
              0.5 l/min 1C test, which has no current log and so is not scored.

Run:  .venv/bin/python src/experiments/zero_shot_upv.py
Out:  results/zero_shot_upv/{metrics.csv, summary.md, constants.json, fig_*.png}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import curve_fit
from torchdiffeq import odeint

from dl4stg.data.layouts import row
from dl4stg.data.thermal_network import cooling_geometry
from dl4stg.models.hybrid_ode import ModuleODE

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/upv_sssb"
RUN = ROOT / "weights/hybrid"
OUT = ROOT / "results/zero_shot_upv"
CELLS = {0: [101, 102], 1: [103, 104, 105, 106], 2: [107, 108]}  # C1, C2, C3 thermocouples
AMB = 109
Q_AH = 35.0  # 1C = 35 A in the dataset
SCALE = Q_AH / 5.0  # LG M50 cells per semi-solid cell
TESTS = {  # name: (cooling, load, scored)
    "nocool_0.33C": ("no plate", "CC 0.33C"), "nocool_1C": ("no plate", "CC 1C"),
    "nocool_EV": ("no plate", "EV cycle"), "nocool_Bus": ("no plate", "Bus cycle"),
    "cool0.5_0.33C": ("plate 0.5 l/min", "CC 0.33C"), "cool1_1C": ("plate 1 l/min", "CC 1C"),
    "cool2_1C": ("plate 2 l/min", "CC 1C"), "cool0.5_EV": ("plate 0.5 l/min", "EV cycle"),
    "cool1_EV": ("plate 1 l/min", "EV cycle"), "cool0.5_Bus": ("plate 0.5 l/min", "Bus cycle"),
    "cool1_Bus": ("plate 1 l/min", "Bus cycle"),
}


class ScaledODE(ModuleODE):
    """Same current for every cell (series string). cur_scale divides the current the network
    sees; heat_scale multiplies the network's heat. y0 lets the state start off zero."""

    cur_scale = 1.0
    heat_scale = 1.0

    def _features(self, dT, current, soc):
        return super()._features(dT, current / self.cur_scale, soc)

    def learned_heat(self, t, dT):
        return super().learned_heat(t, dT) * self.heat_scale

    def simulate_from(self, y0, t_eval, step):
        return odeint(self, y0, t_eval, method="rk4", options={"step_size": step})


# ---- data ------------------------------------------------------------------------------
def load(name):
    d = dict(np.load(DATA / f"{name}.npz"))
    ch = list(d["ch"])
    ok = ~np.isnan(d["T"]).any(1)
    T, t = d["T"][ok], d["t_T"][ok]
    d["t_T"] = t
    # Thermocouple bias: each channel's offset from the median cell reading in the first 60 s
    # (the module is assumed uniform when logging starts; every record starts at rest).
    first = t < t[0] + 60
    cell_idx = [ch.index(c) for cs in CELLS.values() for c in cs]
    ref = np.median(T[first][:, cell_idx])
    for k in cell_idx:
        T[:, k] -= np.median(T[first, k]) - ref
    Tc = np.stack([T[:, [ch.index(c) for c in CELLS[i]]].mean(1) for i in range(3)], 1)
    amb = T[:, ch.index(AMB)] if AMB in ch else np.full(len(t), ref)
    d.update(Tc=Tc, amb=amb)
    return d


def find_offset(d, lo_s, hi_s):
    """Clock offset [s] of the power log relative to the thermal log: the shift that best lines
    up I^2 with the rate of change of the mean cell temperature (only a synchronisation). Used
    for the CC tests, whose power logs carry only a time of day on a clock about 2.5 h behind."""
    g = np.arange(d["t_T"][0], d["t_T"][-1], 10.0)
    Tm = np.interp(g, d["t_T"], d["Tc"].mean(1))
    Tm = np.convolve(Tm, np.ones(6) / 6, mode="same")
    dTdt = np.gradient(Tm, g)
    best, best_c = 0.0, -np.inf
    for off in np.arange(lo_s, hi_s + 1, 10.0):
        tE = d["t_E"] + off
        I2 = np.interp(g, tE, d["I"] ** 2, left=np.nan, right=np.nan)
        m = ~np.isnan(I2)
        if m.sum() < 60 or I2[m].std() == 0:
            continue
        c = np.corrcoef(I2[m], dTdt[m])[0, 1]
        if np.isfinite(c) and c > best_c:
            best, best_c = off, c
    return best, best_c


def window(d, off, dt):
    """Scored window: where both logs overlap, on a uniform grid of step dt."""
    tE = d["t_E"] + off
    t0, t1 = max(tE[0], d["t_T"][0]), min(tE[-1], d["t_T"][-1])
    g = np.arange(t0, t1, dt)
    I = -np.interp(g, tE, d["I"])  # model sign: positive = discharge
    Tc = np.stack([np.interp(g, d["t_T"], d["Tc"][:, i]) for i in range(3)], 1)
    T_amb = float(np.interp(g, d["t_T"], d["amb"]).mean())
    V0 = float(np.interp(g[0], tE, d["V"])) / 3
    soc0 = float(np.clip((V0 - 3.0) / 1.2, 0, 1))  # linear 3.0-4.2 V map (no OCV curve given)
    q = np.concatenate([[0], np.cumsum(I[:-1] * dt)]) / 3600.0
    soc = np.clip(soc0 - q / Q_AH, 0, 1)
    return {"t": g - g[0], "I": I, "soc": soc, "dT": Tc - T_amb, "T_amb": T_amb,
            "abs_t0": g[0], "soc0": soc0}


def rest_tau(t, T, amb_level=None):
    fn = lambda t, Tinf, a, tau: Tinf + a * np.exp(-t / tau)  # noqa: E731
    p, _ = curve_fit(fn, t - t[0], T, p0=[T[-1], T[0] - T[-1], 900.0], maxfev=20000)
    return p[2]


def cooling_time_constants():
    """No plate: rest after the last current of nocool_1C. Plate: 30 min rests after the
    discharge peaks of cool0.5_1C (no power log, never scored)."""
    d = load("nocool_1C")
    off, _ = find_offset(d, 0, 4 * 3600)
    t_end = d["t_E"][np.abs(d["I"]) > 1][-1] + off + 120
    m = d["t_T"] > t_end
    tau_noplate = float(np.median([rest_tau(d["t_T"][m], d["Tc"][m, i]) for i in range(3)]))

    d = load("cool0.5_1C")
    g = np.arange(d["t_T"][0], d["t_T"][-1], 10.0)
    Tm = np.interp(g, d["t_T"], d["Tc"].mean(1))
    taus = []
    # discharge peaks: local maxima above the starting level by > 5 C, followed by 30 min
    k = 0
    while k < len(g) - 180:
        w = Tm[k:k + 360]
        j = k + int(np.argmax(w))
        if Tm[j] - Tm[0] > 5 and j == k + int(np.argmax(Tm[k:min(len(g), j + 180)])) and j + 180 < len(g):
            seg = slice(j + 6, j + 180)  # skip one minute, fit 29 min
            for i in range(3):
                taus.append(rest_tau(g[seg], np.interp(g[seg], d["t_T"], d["Tc"][:, i])))
            k = j + 360
        else:
            k += 60
    return tau_noplate, float(np.median(taus)), len(taus) // 3


# ---- models ----------------------------------------------------------------------------
def build(meta, setting, hA_rig):
    p = meta["module_params"]
    if setting == "stage1":
        m_cp, R, hA, k, cs, hs = p["m_cp"], p["R"], p["hA"], p["k"], 1.0, 1.0
    else:
        m_cp, R, hA, k, cs, hs = p["m_cp"] * SCALE, p["R"] / SCALE, hA_rig, p["k"] * SCALE, SCALE, SCALE
    out = {}
    for name, learned in [("physics_only", False), ("hybrid", True)]:
        m = ScaledODE(m_cp, R, hA, k, physics=True, learned=learned, use_graph=True, hidden=32)
        if learned:
            m.load_state_dict(torch.load(RUN / "model.pt"))
        m.cur_scale, m.heat_scale = cs, hs
        out[name] = m.eval()
    return out


@torch.no_grad()
def predict(model, w, A, g, dt):
    tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)  # noqa: E731
    model.set_trajectory(tt(w["t"]), tt(w["I"]), tt(w["soc"]), w["T_amb"], A, g)
    pred = model.simulate_from(tt(w["dT"][0]), tt(w["t"]), dt)
    return pred.numpy(), model.learned_heat(tt(w["t"]), pred).numpy()


def main():
    torch.set_default_dtype(torch.float64)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ROOT / "data/processed/stage1/meta.json").read_text())
    lay = row(3)
    A, g = torch.as_tensor(lay.adjacency()), torch.as_tensor(cooling_geometry(lay))
    tau_np, tau_p, n_rests = cooling_time_constants()
    m_cp_rig = meta["module_params"]["m_cp"] * SCALE
    hA = {"no plate": m_cp_rig / tau_np / float(g.mean()), "plate": m_cp_rig / tau_p / float(g.mean())}
    consts = {"scale_cells_per_cell": SCALE, "m_cp_rig_J_per_K": m_cp_rig,
              "R_rig_ohm": meta["module_params"]["R"] / SCALE, "k_rig_W_per_K": meta["module_params"]["k"] * SCALE,
              "tau_noplate_s": tau_np, "tau_plate_s": tau_p, "plate_rests_used": n_rests,
              "hA_rig_noplate_W_per_K": hA["no plate"], "hA_rig_plate_W_per_K": hA["plate"],
              "stage1": {k: meta["module_params"][k] for k in ["m_cp", "R", "hA", "k"]}, "geometry_g": g.tolist()}

    rows, ex, offsets = [], {}, {}
    for name, (cooling, load_kind) in TESTS.items():
        d = load(name)
        drive = "cycle" in load_kind
        # Drive-cycle power logs carry full date stamps: their clocks are used as they are.
        off, c = (0.0, float("nan")) if drive else find_offset(d, 0, 4 * 3600)
        offsets[name] = {"offset_s": off, "corr": c}
        dt = 2.0 if drive else 10.0
        w = window(d, off, dt)
        ex[(name, "meas")], ex[(name, "t")], ex[(name, "I")] = w["dT"], w["t"], w["I"]
        for setting in ["stage1", "rig_matched"]:
            for mname, model in build(meta, setting, hA["plate" if "plate " in cooling else "no plate"]).items():
                pred, learned = predict(model, w, A, g, dt)
                err = (pred - w["dT"])
                # Rise-based error: both relative to the window start, as for dataset 1.
                rows.append({
                    "test": name, "cooling": cooling, "load": load_kind, "setting": setting, "model": mname,
                    "duration_min": w["t"][-1] / 60, "rms_I_A": float(np.sqrt((w["I"] ** 2).mean())),
                    "peak_I_A": float(np.abs(w["I"]).max()), "soc0": w["soc0"],
                    "meas_range_C": float(w["dT"].max() - w["dT"].min()),
                    "rmse_C": float(np.sqrt((err ** 2).mean())), "max_abs_err_C": float(np.abs(err).max()),
                    "mean_learned_heat_W": float(learned.mean()),
                })
                ex[(name, setting, mname)] = pred
    consts["clock_offsets"] = offsets
    (OUT / "constants.json").write_text(json.dumps(consts, indent=2))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)
    write_summary(df, consts)
    make_figures(df, ex)
    print(df.pivot_table(index=["load", "cooling"], columns=["setting", "model"], values="rmse_C").round(2))


def write_summary(df, c):
    piv = df.pivot_table(index=["load", "cooling"], columns=["setting", "model"], values="rmse_C").round(2)
    rng = df[(df.setting == "stage1") & (df.model == "hybrid")].set_index(["load", "cooling"])["meas_range_C"].round(1)
    piv[("measured", "range C")] = rng
    lines = ["# Zero-shot test on the UPV semi-solid 3s1p module (Zenodo 17802637)", "",
             "Temperature RMSE [C] over the 3 cells (each cell = mean of its thermocouples), whole scored window.",
             f"rig_matched: 35 Ah cell = {c['scale_cells_per_cell']:.0f} x LG M50; hA no plate "
             f"{c['hA_rig_noplate_W_per_K']:.2f} W/K (tau {c['tau_noplate_s']:.0f} s), plate "
             f"{c['hA_rig_plate_W_per_K']:.2f} W/K (tau {c['tau_plate_s']:.0f} s), from unscored rests.", "",
             piv.to_markdown(), ""]
    for st in ["stage1", "rig_matched"]:
        w = df[df.setting == st].pivot_table(index="test", columns="model", values="rmse_C")
        lines.append(f"- {st}: hybrid better than physics-only in {(w.hybrid < w.physics_only).sum()} of {len(w)} tests;"
                     f" mean RMSE hybrid {w.hybrid.mean():.2f}, physics {w.physics_only.mean():.2f}.")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


def make_figures(df, ex):
    colors = {("stage1", "physics_only"): "#f4a582", ("stage1", "hybrid"): "#92c5de",
              ("rig_matched", "physics_only"): "#d55e00", ("rig_matched", "hybrid"): "#0072b2"}
    lab = {"physics_only": "Physics only", "hybrid": "Hybrid (no retraining)"}
    slab = {"stage1": "stage 1 constants", "rig_matched": "rig-matched constants"}
    sub = df.copy()
    sub["cond"] = sub.load + "\n" + sub.cooling
    conds = list(dict.fromkeys(sub.sort_values(["load", "cooling"]).cond))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(conds))
    for k, (st, m) in enumerate(colors):
        v = sub[(sub.setting == st) & (sub.model == m)].set_index("cond").loc[conds, "rmse_C"]
        ax.bar(x + (k - 1.5) * 0.2, v, 0.2, color=colors[(st, m)], label=f"{lab[m]}, {slab[st]}")
    ax.set_xticks(x, conds, fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("Temperature RMSE [C] (log scale)")
    ax.set_title("UPV semi-solid 3s1p module: zero-shot temperature error per test", fontsize=10)
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_rmse_by_test.png", dpi=150)
    plt.close(fig)

    tests = ["nocool_1C", "cool1_1C", "nocool_EV", "cool0.5_Bus"]
    fig, axes = plt.subplots(2, len(tests), figsize=(4.2 * len(tests), 6.5), sharex="col")
    for ci, test in enumerate(tests):
        t = ex[(test, "t")] / 60
        for r, st in enumerate(["stage1", "rig_matched"]):
            ax = axes[r, ci]
            for c in range(3):
                ax.plot(t, ex[(test, "meas")][:, c], color="0.35", lw=0.8, label="Measured (3 cells)" if c == 0 else None)
                for m in lab:
                    ax.plot(t, ex[(test, st, m)][:, c], color=colors[("rig_matched", m)], lw=1.0,
                            ls="--" if m == "physics_only" else "-", label=lab[m] if c == 0 else None)
            if st == "stage1":
                ax.set_title(f"{TESTS[test][1]}, {TESTS[test][0]}", fontsize=9)
                ax.set_yscale("symlog", linthresh=10)
            if r == 1:
                ax.set_xlabel("Time [min]")
            if ci == 0:
                ax.set_ylabel(f"{slab[st]}\nT - T_amb [C]", fontsize=9)
            ax.grid(alpha=0.3)
            if r == 1:
                lo, hi = ex[(test, "meas")].min(), ex[(test, "meas")].max()
                ax.set_ylim(lo - 0.5 * (hi - lo) - 0.5, hi + 0.8 * (hi - lo) + 0.5)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_example_trajectories.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
