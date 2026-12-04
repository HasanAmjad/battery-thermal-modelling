"""Does the graph help once training layouts have interior cells and test layouts are bigger?

Follow-up to the baselines (results/baselines/): there the graph only helped when the physics got
cell-to-cell heat flow wrong, and training layouts had at most two rows (no cell with 4 neighbours).

Layouts
    train  row_6, grid_2x3, grid_3x3, grid_3x4, L_4x4 (4x4 minus a 2x2 corner)
    test   grid_5x5, grid_4x6, round_5x5 (5x5 minus the 4 corner cells), all unseen
Two scenarios where neighbours or position matter and the known physics does not know it (reversible
heat is hidden in both, as in stage 1; cooling pattern uniform or gradient_1.5, known to the physics):
    conduction  true cell-to-cell conductance 0.30 W/K, physics assumes 0.05 (6x too low)
                missing heat = Q_rev + (k_true - k) sum_j (T_j - T_i)          -> needs neighbours
    exposure    interior cells cool worse than the physics assumes: true exposed fraction
                0.15 + 0.85 * free_sides/4 instead of 0.5 + 0.5 * free_sides/4 (e.g. a potted pack)
                missing heat = Q_rev - hA m_i (g_true,i - g_i) dT_i                -> needs position
Hybrids (known physics + learned heat, same 32-unit network everywhere):
    self        each cell is its own only neighbour (no neighbour information, same size)
    self_deg    self + node feature 'number of neighbours / 4' (position, but no messages)
    mean        mean over neighbours (our stage 1 model)
    sum         summed messages (degree-aware)
    mean_deg    mean messages + the neighbour-count feature
Also physics only and a per-cell GRU without physics (inputs incl. known cooling factor and neighbour count).
3 seeds each. Weights: weights/graph_layouts/. Outputs: results/graph_layouts/.
Data: data/processed/graph_layouts/.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/experiments"))
import baselines_test as bt  # noqa: E402

from dl4stg.data.layouts import Layout, get_layout  # noqa: E402
from dl4stg.data.simulate_cell import run_cell  # noqa: E402
from dl4stg.data.thermal_network import cooling_geometry  # noqa: E402
from dl4stg.models.hybrid_ode import ModuleODE  # noqa: E402
from dl4stg.models.learned_term import MeanMessageMLP  # noqa: E402
from dl4stg.training.losses import aphynity_loss  # noqa: E402

DATA = ROOT / "data/processed/graph_layouts"
RUNS = ROOT / "weights/graph_layouts"
OUT = ROOT / "results/graph_layouts"
P, DT, STRIDE, NOISE, LAM = bt.P, bt.DT, bt.STRIDE, bt.NOISE, bt.LAM
SEEDS = [0, 1, 2]
SCENARIOS = ["conduction", "exposure"]
PATTERNS = ["uniform", "gradient_1.5"]
TRAIN_LAYOUTS = ["row_6", "grid_2x3", "grid_3x3", "grid_3x4", "L_4x4"]
VAL_LAYOUTS = ["grid_3x3", "L_4x4"]
TEST_LAYOUTS = ["grid_5x5", "grid_4x6", "round_5x5"]
TRAIN_CONDS = [("discharge", 1.0, 15.0), ("discharge", 1.0, 35.0), ("charge", 1.0, 15.0), ("charge", 1.0, 35.0)]
VAL_CONDS = [("discharge", 1.0, 20.0)]
TEST_CONDS = [("discharge", 1.0, 25.0), ("charge", 1.0, 25.0), ("discharge", 0.5, 30.0)]
HYBRIDS = ["self", "self_deg", "mean", "sum", "mean_deg"]
LABEL = {"physics_only": "Physics only", "self": "Hybrid, no neighbours", "self_deg": "Hybrid, no neighbours + neighbour count",
         "mean": "Hybrid, graph mean (stage 1 model)", "sum": "Hybrid, graph sum", "mean_deg": "Hybrid, graph mean + neighbour count",
         "gru": "GRU, no physics"}
K_TRUE = 0.30


def masked_layout(name, mask):
    mask = np.asarray(mask, bool)
    rows, cols = mask.shape
    idx = -np.ones(mask.shape, int)
    pos = np.argwhere(mask)
    idx[mask] = np.arange(len(pos))
    edges = []
    for r, c in pos:
        if c + 1 < cols and mask[r, c + 1]:
            edges.append((idx[r, c], idx[r, c + 1]))
        if r + 1 < rows and mask[r + 1, c]:
            edges.append((idx[r, c], idx[r + 1, c]))
    return Layout(name, len(pos), np.array(edges, dtype=np.int64).reshape(-1, 2), pos.astype(np.int64))


def layout(name):
    if name == "L_4x4":
        m = np.ones((4, 4), bool)
        m[:2, 2:] = False
        return masked_layout(name, m)
    if name == "round_5x5":
        m = np.ones((5, 5), bool)
        m[[0, 0, 4, 4], [0, 4, 0, 4]] = False
        return masked_layout(name, m)
    if name.startswith("grid_"):
        r, c = map(int, name[5:].split("x"))
        return masked_layout(name, np.ones((r, c), bool))
    return get_layout(name)


def multiplier(lay, pattern):
    cols = lay.positions[:, 1].astype(float)
    x = cols / max(cols.max(), 1.0)
    return np.ones_like(x) if pattern == "uniform" else 1.0 + 1.5 * (0.5 - x)


def simulate(lay, cell, scenario, mult):
    from scipy.integrate import solve_ivp
    t, I = cell["t"], cell["I"]
    A = lay.adjacency()
    Lap = A - np.diag(A.sum(1))
    g = cooling_geometry(lay)
    free = 4.0 - lay.degree()
    g_true = 0.15 + 0.85 * free / 4.0 if scenario == "exposure" else g
    k_true = K_TRUE if scenario == "conduction" else P["k"]
    hA_true = P["hA"] * g_true * mult

    def heat(tt, dT, Ik=None):
        Ik = I[min(int(tt // DT), len(I) - 1)] if Ik is None else Ik
        Ti = dT + cell["meta"]["t_amb_c"] + 273.15
        q_rev = np.interp(tt, t, cell["Q_rev"]) * Ti / (np.interp(tt, t, cell["T_c"]) + 273.15)
        return Ik**2 * P["R"] - hA_true * dT + k_true * Lap @ dT + q_rev, q_rev

    sol = solve_ivp(lambda tt, y: heat(tt, y)[0] / P["m_cp"], (t[0], t[-1]), np.zeros(lay.n_cells),
                    t_eval=t, max_step=DT, rtol=1e-7, atol=1e-9)
    dT = sol.y.T
    q_rev = np.stack([heat(tt, y, Ik)[1] for tt, y, Ik in zip(t, dT, I)])
    q_struct = (k_true - P["k"]) * dT @ Lap.T - P["hA"] * mult * (g_true - g) * dT
    return dT, q_rev, q_struct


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
                    lay = layout(lname)
                    for pat in PATTERNS:
                        f = DATA / sc / split / f"{lname}__{pat}__{kind}_{cr:g}C_{ta:g}C.npz"
                        if not f.exists():
                            if (kind, cr, ta) not in cells:
                                cells[(kind, cr, ta)] = run_cell(kind, cr, ta, dt_s=DT, seed=0)
                            c = cells[(kind, cr, ta)]
                            m = multiplier(lay, pat)
                            dT, qr, qs = simulate(lay, c, sc, m)
                            np.savez_compressed(f, t=c["t"], I=c["I"], soc=c["soc"], T_amb=ta, dT=dT,
                                                dT_obs=dT + rng.normal(0, NOISE, dT.shape), Q_rev=qr, Q_struct=qs,
                                                mult=m, kind=kind, c_rate=cr)
                        z = np.load(f)
                        A = lay.adjacency()
                        recs.append(dict(name=f.stem, split=split, scenario=sc, layout=lname, pattern=pat, kind=kind,
                                         t=z["t"], I=z["I"], soc=z["soc"], T_amb=float(z["T_amb"]), dT=z["dT"],
                                         dT_obs=z["dT_obs"], Q_rev=z["Q_rev"], Q_struct=z["Q_struct"],
                                         Q_missing=z["Q_rev"] + z["Q_struct"], A=A, c=cooling_geometry(lay) * z["mult"],
                                         deg=lay.degree(), pos=lay.positions))
            out[(sc, split)] = recs
            if verbose:
                sp = max(np.ptp(r["dT"], 1).max() for r in recs)
                qs = np.mean([np.abs(r["Q_struct"]).mean() for r in recs])
                qr = np.mean([np.abs(r["Q_rev"]).mean() for r in recs])
                print(f"{sc:10s} {split:5s}: {len(recs):3d} runs, cell spread up to {sp:4.1f} C, "
                      f"mean |structural missing heat| {qs:.3f} W vs |Q_rev| {qr:.3f} W", flush=True)
    return out


# ---- models ---------------------------------------------------------------------------------------
class SumMLP(MeanMessageMLP):
    def forward(self, x, adjacency):
        n = x.shape[-2]
        xi = x.unsqueeze(-2).expand(*x.shape[:-2], n, n, x.shape[-1])
        xj = x.unsqueeze(-3).expand(*x.shape[:-2], n, n, x.shape[-1])
        msg = self.message(torch.cat([xi, xj], dim=-1))
        return self.update(torch.cat([x, (adjacency.unsqueeze(-1) * msg).sum(-2)], dim=-1)).squeeze(-1)


class VariantODE(ModuleODE):
    """Hybrid with a choice of neighbour aggregation ('self', 'mean', 'sum') and an optional static node
    feature (number of neighbours / 4). Same 32-unit message + update network in every variant."""

    def __init__(self, variant):
        super().__init__(P["m_cp"], P["R"], P["hA"], P["k"], physics=True, learned=True, use_graph=True, hidden=32)
        self.variant = variant
        self.agg = variant.split("_")[0]
        self.deg_feat = variant.endswith("_deg")
        n_in = 5 if self.deg_feat else 4
        self.net = (SumMLP if self.agg == "sum" else MeanMessageMLP)(n_in, 32).double()

    def set_trajectory(self, t, I, soc, T_amb, adjacency, geometry):
        super().set_trajectory(t, I, soc, T_amb, adjacency, geometry)
        if self.agg == "self":
            self._traj["A_net"] = torch.eye(adjacency.shape[0], dtype=adjacency.dtype)
        self._traj["deg"] = adjacency.sum(1) / 4.0

    def _features(self, dT, current, soc):
        f = super()._features(dT, current, soc)
        if not self.deg_feat:
            return f
        return torch.cat([f, self._traj["deg"].expand(dT.shape).unsqueeze(-1)], -1)


class GRUNet(nn.Module):
    """Per-cell GRU without physics, rolled out from dT = 0 on the 30 s grid. Inputs per cell:
    [dT/10, (T_amb-25)/10, mean I/5, mean I^2/25, SOC, known cooling factor, neighbours/4]."""

    def __init__(self, hidden=64):
        super().__init__()
        self.cell, self.out, self.hidden = nn.GRUCell(7, hidden), nn.Linear(hidden, 1), hidden

    def forward(self, drive, static):
        n = static.shape[0]
        h = torch.zeros(n, self.hidden, dtype=static.dtype)
        dT = torch.zeros(n, dtype=static.dtype)
        out = [dT]
        for k in range(drive.shape[0]):
            h = self.cell(torch.cat([dT[:, None] / 10, drive[k].expand(n, 4), static], -1), h)
            dT = dT + 0.1 * self.out(h).squeeze(-1)
            out.append(dT)
        return torch.stack(out)


def gru_tensors(d):
    st = np.stack([d["c"], d["deg"] / 4.0], 1)
    return dict(drive=bt.SeqNet.drive(d), static=torch.tensor(st, dtype=torch.float32),
                y=torch.tensor(d["dT_obs"][::STRIDE], dtype=torch.float32))


def make_model(kind):
    if kind == "physics_only":
        return ModuleODE(P["m_cp"], P["R"], P["hA"], P["k"], physics=True, learned=False)
    if kind == "gru":
        return GRUNet()
    return VariantODE(kind)


def _ckpt(runs, tag):
    return Path(runs) / f"{tag}.pt", Path(runs) / f"{tag}.json"


def train_job(job):
    torch.set_num_threads(1)
    os.chdir(ROOT)
    f_pt, f_js = _ckpt(job["runs"], job["tag"])
    if f_pt.exists() and f_js.exists():
        return json.loads(f_js.read_text()) | {"cached": True}
    torch.manual_seed(job["seed"])
    rng = np.random.default_rng(job["seed"])
    if job["model"] == "gru":
        torch.set_default_dtype(torch.float32)
        model = GRUNet()
        trs, vals = [gru_tensors(d) for d in job["train"]], [gru_tensors(d) for d in job["val"]]
        params = list(model.parameters())

        def step(tr):
            return ((model(tr["drive"], tr["static"]) - tr["y"]) ** 2).mean(), None
    else:
        torch.set_default_dtype(torch.float64)
        model = make_model(job["model"])
        trs, vals = [bt.ode_tensors(d) for d in job["train"]], [bt.ode_tensors(d) for d in job["val"]]
        params = list(model.net.parameters())

        def step(tr):
            pred, learned = bt.ode_rollout(model, None, tr=tr)
            return ((pred - tr["dT_obs"][::STRIDE]) ** 2).mean(), learned

    opt = torch.optim.Adam(params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=job["epochs"], eta_min=3e-4)
    t0, hist, best = time.time(), [], float("inf")
    for ep in range(1, job["epochs"] + 1):
        model.train()
        tot = 0.0
        for i in rng.permutation(len(trs)):
            fit, learned = step(trs[i])
            loss = fit if learned is None else aphynity_loss(fit, learned, LAM)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += fit.item()
        sched.step()
        row = {"epoch": ep, "train_rmse": float(np.sqrt(tot / len(trs)))}
        if ep % 5 == 0 or ep == job["epochs"]:
            model.eval()
            with torch.no_grad():
                v = float(np.mean([step(tr)[0].item() for tr in vals]))
            row["val_rmse"] = float(np.sqrt(v))
            if v < best:
                best = v
                f_pt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), f_pt)
        hist.append(row)
    info = {"tag": job["tag"], "model": job["model"], "seed": job["seed"], "time_s": time.time() - t0,
            "best_val_rmse": float(np.sqrt(best)), "history": hist, "n_params": int(sum(p.numel() for p in params))}
    f_js.write_text(json.dumps(info))
    return info | {"cached": False}


def make_jobs(data, epochs_ode=80, epochs_gru=150, runs=None):
    runs = str(RUNS if runs is None else runs)
    jobs = []
    for sc in SCENARIOS:
        for seed in SEEDS:
            for m in HYBRIDS + ["gru"]:
                jobs.append(dict(tag=f"{sc}/{m}_s{seed}", model=m, seed=seed, runs=runs,
                                 epochs=epochs_gru if m == "gru" else epochs_ode,
                                 train=data[(sc, "train")], val=data[(sc, "val")]))
    return sorted(jobs, key=lambda j: j["model"] == "gru")  # ODE jobs (slow) first


def train_all(jobs, workers=9):
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(train_job, jobs):
            res[r["tag"]] = r
            print(f"  {r['tag']:26s} best val rmse {r['best_val_rmse']:.3f} C  "
                  + ("[cached]" if r["cached"] else f"[{r['time_s'] / 60:.1f} min]"), flush=True)
    return res


def load(kind, seed, scenario, runs=None):
    m = make_model(kind)
    if kind != "physics_only":
        m.load_state_dict(torch.load(_ckpt(RUNS if runs is None else runs, f"{scenario}/{kind}_s{seed}")[0]))
    return (m.float() if kind == "gru" else m).eval()


@torch.no_grad()
def evaluate(models, data):
    """Per trajectory and per cell metrics on the 30 s grid."""
    rows, cells = [], []
    for d in data:
        truth = d["dT"][::STRIDE]
        for (kind, seed), m in models.items():
            if kind == "gru":
                tr = gru_tensors(d)
                pred, learned = m(tr["drive"], tr["static"]).double().numpy(), None
            else:
                p, lh = bt.ode_rollout(m, d, stride=1)
                pred = p.numpy()[::STRIDE]
                learned = lh.numpy()[::STRIDE] if m.learned else None
            err = pred - truth
            pc = np.sqrt((err**2).mean(0))
            r = {"scenario": d["scenario"], "model": kind, "seed": seed, "layout": d["layout"], "pattern": d["pattern"],
                 "kind": d["kind"], "traj": d["name"], "rmse_C": float(np.sqrt((err**2).mean())),
                 "max_err_C": float(np.abs(err).max()), "true_spread_C": float(np.ptp(d["dT"], 1).max())}
            if learned is not None:
                q = d["Q_missing"][::STRIDE]
                r["heat_corr"] = float(np.corrcoef(learned.ravel(), q.ravel())[0, 1])
                r["heat_rmse_W"] = float(np.sqrt(((learned - q) ** 2).mean()))
            rows.append(r)
            for i in range(len(pc)):
                cls = {4: "interior (4 nbrs)", 3: "edge (3 nbrs)"}.get(int(d["deg"][i]), "corner (<=2 nbrs)")
                cells.append({"scenario": d["scenario"], "model": kind, "seed": seed, "layout": d["layout"],
                              "traj": d["name"], "cell": i, "row": int(d["pos"][i, 0]), "col": int(d["pos"][i, 1]),
                              "cell_class": cls, "rmse_C": float(pc[i])})
    return pd.DataFrame(rows), pd.DataFrame(cells)
