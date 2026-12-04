"""Zero-shot test of the stage 1 hybrid on real parallel-connected cells (no retraining).

Data: Piombo, Fasolato, ..., Onori (2024), "Full factorial design of experiments dataset for
parallel-connected lithium-ion cells imbalanced performance investigation", Data in Brief 53,
110227; Mendeley Data doi 10.17632/zh58byr53c (CC BY 4.0). Four 21700 cells in parallel (ladder),
per-cell surface thermocouples and Hall-sensor branch currents, 54 conditions:
chemistry (NMC = LG M50T, NCA = Samsung 50E, mixed) x aged/unaged x interconnect 0/1/3 mOhm x
chamber 10/25/40 C. Protocol per test: rest, C/3 CC-CV charge, rest, 0.75C CC discharge to 2.5 V,
1 h rest, C/3 CC-CV charge.

What is evaluated
  * Step 5 (0.75C CC discharge) and step 7 (C/3 CC charge), each simulated from dT = 0.
  * Inputs: measured branch current of each cell (known input), SOC from integrating that current,
    chamber set-point as T_amb feature. Target: each cell's surface temperature minus its own
    value at the start of the step (removes thermocouple offsets; the model assumes cells start
    at ambient).
  * Graph: a row of 4 (row_4), the cells' order in the ladder; k = 0.05 W/K as in stage 1.
  * Two settings of the known-physics constants (the dataset paper documents no heat capacity,
    cooling coefficient or cell spacing):
      stage1      every constant exactly as in training (PyBaMM O'Regan 2022 LG M50 calibration:
                  m_cp 63.3 J/K, R 21.8 mOhm, hA 0.053 W/K). Strict zero-shot.
      rig_cooling as stage1, but the cooling conductance is set from the rig's own cooling time
                  constant, measured in the 1 h rest after discharge (step 6, never evaluated):
                  hA * mean(g) = m_cp / tau, tau = median over all 54 tests x 4 cells.
                  This is the one physics constant taken from the real data.
  * Models: physics only, and the trained stage 1 hybrid (weights/hybrid/model.pt).
    The network is never trained, fine-tuned or rescaled on the real data.

Prepare the data once: `python src/experiments/download_data.py onori` downloads the 54 processed .mat
files and writes one .npz per test into data/raw/onori_parallel/.

Run:  .venv/bin/python src/experiments/zero_shot_onori.py
Out:  results/zero_shot_onori/{metrics.csv, summary.md, fig_*.png}
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from dl4stg.data.layouts import row
from dl4stg.data.thermal_network import cooling_geometry
from dl4stg.models.hybrid_ode import ModuleODE

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/onori_parallel"
RUN = ROOT / "weights/hybrid"
OUT = ROOT / "results/zero_shot_onori"
DT = 10.0  # s, the training grid
STEPS = {5: "discharge", 7: "charge"}


class PerCellCurrentODE(ModuleODE):
    """ModuleODE with a current per cell, I of shape (time, cells). The stage 1 model only ever
    saw one current for all cells; the network itself is applied per cell, so this is the same
    network with each cell's own current in its feature vector and Joule heat."""

    def _features(self, dT, current, soc):
        shape = dT.shape
        amb = torch.full(shape, (self._traj["T_amb"] - 25.0) / 10.0, dtype=dT.dtype)
        cur = (current / 5.0).expand(shape)
        s = soc.expand(shape)
        return torch.stack([dT / 10.0, amb, cur, s], dim=-1)

    def _inputs_at(self, t):
        tr = self._traj
        pos = ((t - tr["t0"]) / tr["dt"]).clamp(0, tr["n"] - 1)
        i0 = pos.floor().long().clamp(max=tr["n"] - 2)
        frac = (pos - i0).unsqueeze(-1) if pos.dim() else pos - i0
        current = tr["I"][i0]
        soc = tr["soc"][i0] * (1 - frac) + tr["soc"][i0 + 1] * frac
        return current, soc


def parse_name(stem: str) -> dict:
    m = re.match(r"(M\d)_(NMC|NCA|Mixed)_(Aged|Unaged)_R(\d)_T(\d+)", stem)
    return {"bench": m[1], "chemistry": m[2], "ageing": m[3], "R_ic_mohm": int(m[4]), "T_set": int(m[5])}


def segment(d: dict, step: int, cap_ah: np.ndarray | None = None) -> dict:
    """One protocol step resampled to the 10 s grid. Current positive = discharge (model sign)."""
    idx = np.where(d["Step_Index"] == step)[0]
    t_raw = d["Test_Times"][idx] - d["Test_Times"][idx[0]]
    t = np.arange(0.0, t_raw[-1], DT)
    interp = lambda x: np.interp(t, t_raw, x)  # noqa: E731
    I = np.stack([-interp(d[f"CurrentA_Cell_{i}"][idx]) for i in range(1, 5)], axis=1)
    T = np.stack([interp(d[f"TemperatureC_Cell_{i}"][idx]) for i in range(1, 5)], axis=1)
    # Charge throughput per cell [Ah] from the measured branch currents (1 s data).
    q = np.stack([np.concatenate([[0], np.cumsum(-d[f"CurrentA_Cell_{i}"][idx][:-1] * np.diff(t_raw))])
                  for i in range(1, 5)], axis=1) / 3600.0
    q = np.stack([np.interp(t, t_raw, q[:, i]) for i in range(4)], axis=1)
    if step == 5:  # from full (after CV) to 2.5 V: SOC 1 -> 0 over the cell's own capacity
        cap = q[-1]
        soc = 1.0 - q / cap
    else:  # charge from the discharged state; training charges started at SOC 0.05
        cap = cap_ah
        soc = 0.05 - q / cap
    return {"t": t, "I": I, "soc": np.clip(soc, 0, 1), "dT": T - T[0], "T0": T[0],
            "T_amb_meas": float(np.mean(d["Ambient_TemperatureC"][idx])), "cap_ah": cap}


def rest_time_constant(files) -> float:
    """Median cooling time constant [s] of the rest after discharge (step 6), all tests and cells."""
    from scipy.optimize import curve_fit

    taus = []
    for f in files:
        d = np.load(f)
        idx = np.where(d["Step_Index"] == 6)[0]
        t = d["Test_Times"][idx] - d["Test_Times"][idx[0]]
        for i in range(1, 5):
            T = d[f"TemperatureC_Cell_{i}"][idx]
            fn = lambda t, Tinf, a, tau: Tinf + a * np.exp(-t / tau)  # noqa: E731
            p, _ = curve_fit(fn, t, T, p0=[T[-1], T[0] - T[-1], 300.0], maxfev=20000)
            taus.append(p[2])
    return float(np.median(taus))


def build_models(meta: dict, hA: float) -> dict[str, PerCellCurrentODE]:
    p = meta["module_params"]
    phys = PerCellCurrentODE(p["m_cp"], p["R"], hA, p["k"], physics=True, learned=False)
    hyb = PerCellCurrentODE(p["m_cp"], p["R"], hA, p["k"], physics=True, learned=True,
                            use_graph=True, hidden=32)
    hyb.load_state_dict(torch.load(RUN / "model.pt"))
    return {"physics_only": phys.eval(), "hybrid": hyb.eval()}


@torch.no_grad()
def predict(model, seg, T_amb, A, g):
    tt = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
    model.set_trajectory(tt(seg["t"]), tt(seg["I"]), tt(seg["soc"]), T_amb, A, g)
    t = tt(seg["t"])
    pred = model.simulate(t, step=DT)
    learned = model.learned_heat(t, pred) if model.learned else torch.zeros_like(pred)
    return pred.numpy(), learned.numpy()


def main():
    torch.set_default_dtype(torch.float64)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ROOT / "data/processed/stage1/meta.json").read_text())
    lay = row(4)
    A = torch.as_tensor(lay.adjacency())
    g = torch.as_tensor(cooling_geometry(lay))
    files = sorted(DATA.glob("M*.npz"))
    tau = rest_time_constant(files)
    p = meta["module_params"]
    hA_rig = p["m_cp"] / tau / float(g.mean())
    settings = {"stage1": p["hA"], "rig_cooling": hA_rig}
    (OUT / "constants.json").write_text(json.dumps({
        "m_cp_J_per_K": p["m_cp"], "R_ohm": p["R"], "k_W_per_K": p["k"],
        "hA_stage1_W_per_K": p["hA"], "rest_tau_s": tau, "hA_rig_W_per_K": hA_rig,
        "geometry_g": g.tolist()}, indent=2))
    models = {(st, m): mod for st, hA in settings.items() for m, mod in build_models(meta, hA).items()}

    rows, examples = [], {}
    for f in files:
        d = dict(np.load(f))
        info = parse_name(f.stem)
        segs = {}
        segs[5] = segment(d, 5)
        segs[7] = segment(d, 7, cap_ah=segs[5]["cap_ah"])
        for step, kind in STEPS.items():
            s = segs[step]
            for (setting, name), model in models.items():
                pred, learned = predict(model, s, float(info["T_set"]), A, g)
                err = pred - s["dT"]
                rows.append({
                    "test": f.stem, **info, "step": kind, "setting": setting, "model": name,
                    "duration_min": s["t"][-1] / 60, "mean_I_per_cell_A": float(np.abs(s["I"]).mean()),
                    "meas_max_rise_C": float(s["dT"].max()), "pred_max_rise_C": float(pred.max()),
                    "rmse_C": float(np.sqrt((err**2).mean())), "max_abs_err_C": float(np.abs(err).max()),
                    "end_err_C": float(err[-1].mean()),
                    "mean_learned_heat_W": float(learned.mean()),
                    "T_amb_meas_C": s["T_amb_meas"],
                })
                examples[(f.stem, kind, setting, name)] = pred
            examples[(f.stem, kind, "meas")] = s["dT"]
            examples[(f.stem, kind, "t")] = s["t"]
            examples[(f.stem, kind, "I")] = s["I"]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)
    write_summary(df)
    make_figures(df, examples)
    print(df.groupby(["setting", "step", "chemistry", "model"])["rmse_C"].mean().unstack())


SETTING_LABEL = {"stage1": "stage 1 constants", "rig_cooling": "rig cooling from rest phase"}
MODEL_LABEL = {"physics_only": "Physics only", "hybrid": "Hybrid (no retraining)"}
COLORS = {("stage1", "physics_only"): "#f4a582", ("stage1", "hybrid"): "#92c5de",
          ("rig_cooling", "physics_only"): "#d55e00", ("rig_cooling", "hybrid"): "#0072b2"}


def write_summary(df: pd.DataFrame) -> None:
    c = json.loads((OUT / "constants.json").read_text())
    lines = [
        "# Zero-shot test on real parallel-cell data (Onori group, Mendeley zh58byr53c)", "",
        "Temperature RMSE [C] of each cell's rise above its start-of-step value; 4 cells per test.",
        "No network weights were trained or changed. Settings: `stage1` = all constants as trained "
        f"(hA {c['hA_stage1_W_per_K']:.3f} W/K); `rig_cooling` = hA {c['hA_rig_W_per_K']:.3f} W/K from "
        f"the rest-phase cooling time constant ({c['rest_tau_s']:.0f} s, step 6, not evaluated).", ""]
    for kind in STEPS.values():
        sub = df[df.step == kind]
        overall = sub.pivot_table(index="chemistry", columns=["setting", "model"], values="rmse_C",
                                  aggfunc="mean").round(2)
        allrow = sub.groupby(["setting", "model"])["rmse_C"].mean().round(2)
        lines += [f"## {kind}: mean RMSE [C]", "", overall.to_markdown(), "",
                  "All 54 tests: " + ", ".join(f"{s}/{m} {v:.2f}" for (s, m), v in allrow.items()), ""]
        for st in SETTING_LABEL:
            w = sub[sub.setting == st].pivot_table(index="test", columns="model", values="rmse_C")
            lines.append(f"- {st}: hybrid better than physics-only in {(w.hybrid < w.physics_only).sum()}"
                         f" of {len(w)} tests ({(w.hybrid < w.physics_only)[w.index.str.contains('NMC')].sum()}"
                         " of 18 NMC).")
        lines.append("")
        nmc = sub[sub.chemistry == "NMC"].pivot_table(
            index=["ageing", "R_ic_mohm", "T_set"], columns=["setting", "model"], values="rmse_C").round(2)
        meas = sub[(sub.chemistry == "NMC") & (sub.model == "hybrid") & (sub.setting == "stage1")] \
            .set_index(["ageing", "R_ic_mohm", "T_set"])["meas_max_rise_C"].round(1)
        nmc[("measured", "max rise C")] = meas
        lines += [f"### {kind}, NMC (LG M50T) per condition, RMSE [C]", "", nmc.to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(lines))


def make_figures(df: pd.DataFrame, ex: dict) -> None:
    combos = [(s, m) for s in SETTING_LABEL for m in MODEL_LABEL]

    # Fig A: RMSE per NMC condition, discharge and charge, 4 bars each.
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
    for ax, kind in zip(axes, STEPS.values()):
        sub = df[(df.step == kind) & (df.chemistry == "NMC")].copy()
        sub["cond"] = (sub.ageing.str[0] + " R" + sub.R_ic_mohm.astype(str) + " "
                       + sub.T_set.astype(str) + "C")
        sub = sub.sort_values(["ageing", "T_set", "R_ic_mohm"], ascending=[False, True, True])
        conds = list(dict.fromkeys(sub.cond))
        x = np.arange(len(conds))
        w = 0.2
        for k, (st, m) in enumerate(combos):
            v = sub[(sub.model == m) & (sub.setting == st)].set_index("cond").loc[conds, "rmse_C"]
            ax.bar(x + (k - 1.5) * w, v, w, color=COLORS[(st, m)],
                   label=f"{MODEL_LABEL[m]}, {SETTING_LABEL[st]}")
        ax.set_xticks(x, conds, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Temperature RMSE [C]")
        ax.set_title(f"NMC (LG M50T) modules, {'0.75C CC discharge' if kind == 'discharge' else 'C/3 CC charge'}"
                     "   (U = 4 unaged cells, A = one aged cell; R = interconnect mOhm; C = chamber)",
                     fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_rmse_nmc_by_condition.png", dpi=150)
    plt.close(fig)

    # Fig B: all 54 tests, by chemistry.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    chems = ["NMC", "NCA", "Mixed"]
    for ax, kind in zip(axes, STEPS.values()):
        sub = df[df.step == kind]
        for k, (st, m) in enumerate(combos):
            data = [sub[(sub.chemistry == c) & (sub.model == m) & (sub.setting == st)].rmse_C for c in chems]
            bp = ax.boxplot(data, positions=np.arange(3) + (k - 1.5) * 0.2, widths=0.17,
                            patch_artist=True, showfliers=False)
            for b in bp["boxes"]:
                b.set_facecolor(COLORS[(st, m)])
            for med in bp["medians"]:
                med.set_color("k")
        ax.set_xticks(range(3), [f"{c} (18 tests)" for c in chems])
        ax.set_title(f"{'0.75C discharge' if kind == 'discharge' else 'C/3 charge'}: RMSE over all 54 tests",
                     fontsize=10)
        ax.set_ylabel("Temperature RMSE [C]")
        ax.grid(axis="y", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in combos]
    fig.legend(handles, [f"{MODEL_LABEL[m]}, {SETTING_LABEL[s]}" for s, m in combos],
               loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig_rmse_all_by_chemistry.png", dpi=150)
    plt.close(fig)

    # Fig C: example discharge trajectories (NMC unaged), both settings.
    tests = ["M1_NMC_Unaged_R0_T25", "M1_NMC_Unaged_R3_T25", "M1_NMC_Unaged_R3_T10", "M2_NMC_Unaged_R1_T40"]
    fig, axes = plt.subplots(2, len(tests), figsize=(4 * len(tests), 6.5), sharex="col", sharey="col")
    for r, st in enumerate(SETTING_LABEL):
        for ci, test in enumerate(tests):
            ax = axes[r, ci]
            t = ex[(test, "discharge", "t")] / 60
            meas = ex[(test, "discharge", "meas")]
            for c in range(4):
                ax.plot(t, meas[:, c], color="0.35", lw=0.8, label="Measured (4 cells)" if c == 0 else None)
                for m in MODEL_LABEL:
                    ax.plot(t, ex[(test, "discharge", st, m)][:, c], color=COLORS[("rig_cooling", m)],
                            lw=1.1, ls="--" if m == "physics_only" else "-",
                            label=MODEL_LABEL[m] if c == 0 else None)
            if r == 0:
                ax.set_title(test.split("_", 1)[1].replace("_", " "), fontsize=9)
            if r == 1:
                ax.set_xlabel("Time in discharge [min]")
            if ci == 0:
                ax.set_ylabel(f"{SETTING_LABEL[st]}\nrise above start [C]", fontsize=9)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_example_trajectories.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
