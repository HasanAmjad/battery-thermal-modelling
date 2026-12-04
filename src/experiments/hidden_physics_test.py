"""Hidden physics the model is not given: temperature-dependent resistance and random contact resistance.

The course brief asks that the simulated data contain effects the hybrid model does not know about.
Stage 1 hid only the reversible (entropic) heat, and the uneven-cooling test hid a cooling pattern.
Here two more effects are switched on in the truth, separately and together, while the known physics
keeps a constant R and one nominal cell-to-cell conductance k:

    rt        R(T) = R_25 exp(B (1/T - 1/298.15)), B = 2378 K fitted from PyBaMM at 15 and 35 C
              (R is +30% at 15 C, -24% at 35 C). Missing heat I^2 (R(T_i) - R_25), per cell.
    contact   every touching pair has its own conductance k_ij = 0.15 W/K * lognormal(0, 0.6)
              (median 3x the assumed 0.05, 90% of pairs between 0.06 and 0.40 W/K), drawn once per
              layout, so unseen test layouts have new, unknown contacts.
              Missing heat sum_j (k_ij - k)(T_j - T_i).
    both      rt + contact.
The reversible heat stays hidden in all three, as in stage 1. Cooling pattern uniform or gradient_1.5
(known to the physics). Layouts and the 5 model families are those of graph_layouts_test.py; here:
    physics_only, self_deg (hybrid, no neighbour messages, neighbour-count feature),
    mean_deg (hybrid graph, mean messages + neighbour count: the recommended model), gru (no physics).
Training adds 0.5C runs (the graph-layouts test had only 1C, a design slip), so 0.5C tests are in range.
3 seeds. Weights: weights/hidden_physics/. Outputs: results/hidden_physics/.
Data: data/processed/hidden_physics/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/experiments"))
import baselines_test as bt  # noqa: E402
import graph_layouts_test as gl  # noqa: E402

from dl4stg.data.simulate_cell import run_cell  # noqa: E402
from dl4stg.data.thermal_network import cooling_geometry  # noqa: E402

DATA = ROOT / "data/processed/hidden_physics"
RUNS = ROOT / "weights/hidden_physics"
OUT = ROOT / "results/hidden_physics"
P, DT, STRIDE, NOISE = bt.P, bt.DT, bt.STRIDE, bt.NOISE
B = P["R_arrhenius_B"]
SEEDS = [0, 1, 2]
SCENARIOS = ["rt", "contact", "both"]
SC_LABEL = {"rt": "R(T) hidden", "contact": "random contacts hidden", "both": "both hidden"}
PATTERNS = ["uniform", "gradient_1.5"]
TRAIN_LAYOUTS, VAL_LAYOUTS, TEST_LAYOUTS = gl.TRAIN_LAYOUTS, gl.VAL_LAYOUTS, gl.TEST_LAYOUTS
TRAIN_CONDS = [("discharge", 1.0, 15.0), ("discharge", 1.0, 35.0), ("charge", 1.0, 15.0), ("charge", 1.0, 35.0),
               ("discharge", 0.5, 25.0), ("charge", 0.5, 25.0)]
VAL_CONDS = [("discharge", 1.0, 20.0)]
# in range: ambient 15-35 C and rates 0.5-1C as in training. 40 C ambient: outside the trained range.
TEST_CONDS = [("discharge", 1.0, 25.0), ("charge", 1.0, 25.0), ("discharge", 0.5, 30.0), ("discharge", 1.0, 40.0)]
MODELS = ["physics_only", "self_deg", "mean_deg", "gru"]
TRAINED = ["self_deg", "mean_deg", "gru"]
LABEL = {"physics_only": "Physics only", "self_deg": "Hybrid, no neighbours (+ neighbour count)",
         "mean_deg": "Hybrid, graph mean + neighbour count", "gru": "GRU, no physics"}
K_MED, K_SIGMA = 0.15, 0.6


def contacts(lay):
    """Per-pair conductance [W/K], fixed per layout (seeded by its name)."""
    rng = np.random.default_rng(sum(map(ord, lay.name)) * 7919)
    K = np.zeros((lay.n_cells, lay.n_cells))
    for i, j in lay.edges:
        K[i, j] = K[j, i] = K_MED * rng.lognormal(0.0, K_SIGMA)
    return K


def simulate(lay, cell, scenario, mult):
    """Truth. Returns dT and the hidden heat split into its parts (W, per cell, along the true path)."""
    from scipy.integrate import solve_ivp
    t, I, T_amb = cell["t"], cell["I"], cell["meta"]["t_amb_c"]
    A = lay.adjacency()
    hA_true = P["hA"] * cooling_geometry(lay) * mult
    use_rt = scenario in ("rt", "both")
    K = contacts(lay) if scenario in ("contact", "both") else P["k"] * A
    LapK, LapA = K - np.diag(K.sum(1)), A - np.diag(A.sum(1))

    def parts(tt, dT, Ik=None):
        Ik = I[min(int(tt // DT), len(I) - 1)] if Ik is None else Ik
        Ti = dT + T_amb + 273.15
        R = P["R"] * np.exp(B * (1.0 / Ti - 1.0 / 298.15)) if use_rt else P["R"] * np.ones_like(dT)
        q_rev = np.interp(tt, t, cell["Q_rev"]) * Ti / (np.interp(tt, t, cell["T_c"]) + 273.15)
        q = Ik**2 * R - hA_true * dT + LapK @ dT + q_rev
        return q, q_rev, Ik**2 * (R - P["R"]), (LapK - P["k"] * LapA) @ dT

    sol = solve_ivp(lambda tt, y: parts(tt, y)[0] / P["m_cp"], (t[0], t[-1]), np.zeros(lay.n_cells),
                    t_eval=t, max_step=DT, rtol=1e-7, atol=1e-9)
    dT = sol.y.T
    _, q_rev, q_r, q_c = (np.stack(x) for x in zip(*[parts(tt, y, Ik) for tt, y, Ik in zip(t, dT, I)]))
    return dT, q_rev, q_r, q_c


def make_data(verbose=True):
    rng = np.random.default_rng(0)
    cells, out = {}, {}
    plan = {"train": (TRAIN_LAYOUTS, TRAIN_CONDS), "val": (VAL_LAYOUTS, VAL_CONDS), "test": (TEST_LAYOUTS, TEST_CONDS)}
    for sc in SCENARIOS:
        for split, (lays, conds) in plan.items():
            (DATA / sc / split).mkdir(parents=True, exist_ok=True)
            recs = []
            for kind, cr, ta in conds:
                for lname in lays:
                    lay = gl.layout(lname)
                    for pat in PATTERNS:
                        f = DATA / sc / split / f"{lname}__{pat}__{kind}_{cr:g}C_{ta:g}C.npz"
                        if not f.exists():
                            if (kind, cr, ta) not in cells:
                                cells[(kind, cr, ta)] = run_cell(kind, cr, ta, dt_s=DT, seed=0)
                            c = cells[(kind, cr, ta)]
                            m = gl.multiplier(lay, pat)
                            dT, qrev, qr, qc = simulate(lay, c, sc, m)
                            np.savez_compressed(f, t=c["t"], I=c["I"], soc=c["soc"], T_amb=ta, dT=dT,
                                                dT_obs=dT + rng.normal(0, NOISE, dT.shape), Q_rev=qrev, Q_R=qr,
                                                Q_contact=qc, mult=m, kind=kind, c_rate=cr)
                        z = np.load(f)
                        recs.append(dict(name=f.stem, split=split, scenario=sc, layout=lname, pattern=pat, kind=kind,
                                         c_rate=float(z["c_rate"]), t=z["t"], I=z["I"], soc=z["soc"],
                                         T_amb=float(z["T_amb"]), dT=z["dT"], dT_obs=z["dT_obs"], Q_rev=z["Q_rev"],
                                         Q_R=z["Q_R"], Q_contact=z["Q_contact"],
                                         Q_missing=z["Q_rev"] + z["Q_R"] + z["Q_contact"], A=lay.adjacency(),
                                         c=cooling_geometry(lay) * z["mult"], deg=lay.degree(), pos=lay.positions))
            out[(sc, split)] = recs
            if verbose:
                ab = {k: np.mean([np.abs(r[k]).mean() for r in recs]) for k in ("Q_rev", "Q_R", "Q_contact")}
                print(f"{sc:8s} {split:5s}: {len(recs):3d} runs, mean |hidden heat| W: reversible {ab['Q_rev']:.3f}, "
                      f"R(T) {ab['Q_R']:.3f}, contacts {ab['Q_contact']:.3f}", flush=True)
    return out


def make_jobs(data, epochs_ode=80, epochs_gru=150, runs=None):
    runs = str(RUNS if runs is None else runs)
    jobs = [dict(tag=f"{sc}/{m}_s{s}", model=m, seed=s, runs=runs, epochs=epochs_gru if m == "gru" else epochs_ode,
                 train=data[(sc, "train")], val=data[(sc, "val")])
            for sc in SCENARIOS for s in SEEDS for m in TRAINED]
    return sorted(jobs, key=lambda j: j["model"] == "gru")


def load(kind, seed, scenario, runs=None):
    return gl.load(kind, seed, scenario, runs=RUNS if runs is None else runs)


@torch.no_grad()
def evaluate(models, data):
    """Per-trajectory metrics; for hybrids also how the learned heat lines up with each hidden part."""
    rows, heat = [], {}
    for d in data:
        truth = d["dT"][::STRIDE]
        for (kind, seed), m in models.items():
            if kind == "gru":
                tr = gl.gru_tensors(d)
                pred, learned = m(tr["drive"], tr["static"]).double().numpy(), None
            else:
                p, lh = bt.ode_rollout(m, d, stride=1)
                pred = p.numpy()[::STRIDE]
                learned = lh.numpy()[::STRIDE] if m.learned else None
            err = pred - truth
            r = {"scenario": d["scenario"], "model": kind, "seed": seed, "layout": d["layout"], "pattern": d["pattern"],
                 "kind": d["kind"], "c_rate": d["c_rate"], "T_amb": d["T_amb"], "traj": d["name"],
                 "rmse_C": float(np.sqrt((err**2).mean())), "max_err_C": float(np.abs(err).max())}
            if learned is not None:
                q = d["Q_missing"][::STRIDE]
                r["heat_corr"] = float(np.corrcoef(learned.ravel(), q.ravel())[0, 1])
                r["heat_rmse_W"] = float(np.sqrt(((learned - q) ** 2).mean()))
                r["heat_true_rms_W"] = float(np.sqrt((q**2).mean()))
                # how much of each hidden part the learned heat explains: regress learned heat on the parts
                X = np.stack([d[k][::STRIDE].ravel() for k in ("Q_rev", "Q_R", "Q_contact")], 1)
                use = X.std(0) > 1e-9
                coef = np.full(3, np.nan)
                coef[use] = np.linalg.lstsq(np.c_[X[:, use], np.ones(len(X))], learned.ravel(), rcond=None)[0][:-1]
                r.update({"gain_rev": coef[0], "gain_R": coef[1], "gain_contact": coef[2]})
                if seed == 0:
                    heat[(kind, d["name"])] = learned
            rows.append(r)
    return pd.DataFrame(rows), heat
