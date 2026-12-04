"""Baselines for the hybrid graph neural ODE: is the physics needed, and is the graph needed?

Models (all see the same inputs: current, SOC, ambient temperature, layout, known cooling per cell)
    physics_only        known heat balance only (lower bound: the reversible heat is left out on purpose)
    physics_entropic    known physics + an entropic heat model I * T * c(SOC), with c(SOC) fitted to the
                        hidden heat of the stage 1 training runs (what an engineer would add after
                        measuring dU/dT in the lab)
    physics_entropic2   the same with separate c(SOC) curves for charge and discharge (stronger)
    oracle              known physics + the true missing heat, replayed from the truth (upper bound;
                        only integration error is left)
    hybrid_nograph      known physics + per-cell MLP (use_graph=False: message branch zeroed, so one hidden
                        layer less than the hybrid), trained like the hybrid
    hybrid_self         the hybrid's exact network with each cell as its own only neighbour (A_net = I):
                        same size and depth, no neighbour information (the fair no-graph ablation)
    hybrid              known physics + graph MLP with mean neighbour messages (ours)
    node_mlp            neural ODE, no physics, per-cell MLP          (stage 1 run mlp_nograph)
    node_graph          neural ODE, no physics, graph MLP             (stage 1 run graph_node_nophysics)
    gru                 per-cell GRU, no physics, rolled out autoregressively from dT = 0 (30 s steps)
    gnn_gru             GRU with mean neighbour messages over hidden states (a plain recurrent GNN)
The pure networks get the known cooling factor of each cell (g_i, times m_i in the uneven test) as a
static input, so they have the same information as the physics.

Test sets
    stage 1     val (training layouts, unseen ambients), test_layout (unseen layouts row_8/2x4/3x4),
                test_full (unseen layouts, 2C and drive cycle at 5/45 C)
    uneven      the uneven-cooling test set (data/processed/uneven_cooling/test, known per-cell cooling),
                models trained on stage 1 only
    coupling    a new scenario where neighbours matter and the physics does not know it: the true
                cell-to-cell conductance is 6x the known one (k_true = 0.30 W/K, physics assumes 0.05),
                on top of known uneven cooling (so cells are several degrees apart) and the hidden
                reversible heat. Missing heat = Q_rev + (k_true - k) sum_j (dT_j - dT_i): it depends on
                the neighbours. Hybrids with and without the graph are trained on it from scratch
                (row_6, grid_2x3) and tested on row_8, grid_2x4, grid_3x4.

All errors are temperature RMSE over all cells on a 30 s grid against the noise-free truth.
Weights are cached under weights/baselines/; nothing outside results/baselines/,
data/processed/baselines_coupling/ and weights/baselines/ is written. The stage 1 seed 0
runs (hybrid, graph_node_nophysics, mlp_nograph) are only read.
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
import uneven_cooling_test as uc  # noqa: E402

from dl4stg.data.layouts import get_layout  # noqa: E402
from dl4stg.data.simulate_cell import run_cell  # noqa: E402
from dl4stg.data.thermal_network import cooling_geometry  # noqa: E402
from dl4stg.models.hybrid_ode import ModuleODE  # noqa: E402
from dl4stg.models.learned_term import MeanMessageMLP  # noqa: E402
from dl4stg.training.losses import aphynity_loss  # noqa: E402

STAGE1 = ROOT / "data/processed/stage1"
UNEVEN = ROOT / "data/processed/uneven_cooling/test"
CPDATA = ROOT / "data/processed/baselines_coupling"
RUNS = ROOT / "weights/baselines"
OUT = ROOT / "results/baselines"
STAGE1_RUNS = ROOT / "weights"
DT, STRIDE, NOISE, LAM = 10.0, 3, 0.1, 0.1
SEEDS = [0, 1, 2]
P = json.loads((STAGE1 / "meta.json").read_text())["module_params"]

K_TRUE = 0.30  # coupling scenario: true conductance (known physics keeps P["k"] = 0.05)
CP_PATTERNS = ["uniform", "gradient_0.6", "gradient_1.5", "cold_edge"]
CP_TRAIN = (["row_6", "grid_2x3"], CP_PATTERNS,
            [(kd, 1.0, ta) for kd in ("discharge", "charge") for ta in (15.0, 25.0, 35.0)])
CP_VAL = (["row_6", "grid_2x3"], ["gradient_1.5", "cold_edge"], [("discharge", 1.0, 20.0)])
CP_TEST = (["row_8", "grid_2x4", "grid_3x4"], CP_PATTERNS,
           [("discharge", 1.0, 20.0), ("discharge", 1.0, 30.0), ("charge", 1.0, 25.0), ("discharge", 0.5, 25.0)])

LABEL = {"physics_only": "Physics only", "physics_entropic": "Physics + entropic model (1 curve)",
         "physics_entropic2": "Physics + entropic model (charge/discharge curves)",
         "oracle": "Oracle (physics + true heat)", "hybrid_nograph": "Hybrid, no graph (message layer removed)",
         "hybrid_self": "Hybrid, no graph (same network, self messages)",
         "hybrid": "Hybrid, graph (ours)", "hybrid_sum": "Hybrid, graph (sum messages)",
         "node_mlp": "Neural ODE, no physics, no graph", "node_graph": "Neural ODE, no physics, graph",
         "gru": "GRU, no physics", "gnn_gru": "GNN-GRU, no physics"}


# ---- data ----------------------------------------------------------------------------------
def _rec(f, split, Q_key="Q_missing", mult=None):
    d = np.load(f)
    lay = get_layout(str(d["layout"]))
    m = d["mult"] if "mult" in d else (np.ones(lay.n_cells) if mult is None else mult)
    return dict(name=f.stem, split=split, layout=lay.name, kind=str(d["kind"]),
                pattern=str(d["pattern"]) if "pattern" in d else "uniform",
                t=d["t"], I=d["I"], soc=d["soc"], T_amb=float(d["T_amb"]), dT=d["dT"], dT_obs=d["dT_obs"],
                Q_missing=d[Q_key], A=lay.adjacency(), c=cooling_geometry(lay) * m, pos=lay.positions)


def load_stage1(split):
    return [_rec(f, split) for f in sorted((STAGE1 / split).glob("*.npz"))]


def load_uneven():
    return [_rec(f, "uneven", "Q_missing_known") for f in sorted(UNEVEN.glob("*.npz"))]


def simulate_coupling(lay, cell, mult):
    """Truth with known per-cell cooling, true conductance K_TRUE, reversible heat hidden."""
    from scipy.integrate import solve_ivp
    t, I = cell["t"], cell["I"]
    A = lay.adjacency()
    hA_i = P["hA"] * cooling_geometry(lay) * mult
    Lap = A - np.diag(A.sum(1))

    def heat(tt, dT, Ik=None):
        Ik = I[min(int(tt // DT), len(I) - 1)] if Ik is None else Ik
        Ti = dT + cell["meta"]["t_amb_c"] + 273.15
        q_rev = np.interp(tt, t, cell["Q_rev"]) * Ti / (np.interp(tt, t, cell["T_c"]) + 273.15)
        return Ik**2 * P["R"] - hA_i * dT + K_TRUE * Lap @ dT + q_rev, q_rev

    sol = solve_ivp(lambda tt, y: heat(tt, y)[0] / P["m_cp"], (t[0], t[-1]), np.zeros(lay.n_cells),
                    t_eval=t, max_step=DT, rtol=1e-7, atol=1e-9)
    dT = sol.y.T
    q_rev = np.stack([heat(tt, y, Ik)[1] for tt, y, Ik in zip(t, dT, I)])
    q_cond = (K_TRUE - P["k"]) * dT @ Lap.T
    return dT, q_rev, q_cond


def make_coupling(verbose=True):
    """Generate (or load) the coupling scenario. Returns {split: [records]}."""
    rng = np.random.default_rng(0)
    cells, out = {}, {}
    for split, (lays, pats, conds) in {"train": CP_TRAIN, "val": CP_VAL, "test": CP_TEST}.items():
        (CPDATA / split).mkdir(parents=True, exist_ok=True)
        out[split] = []
        for kind, cr, ta in conds:
            for lname in lays:
                lay = get_layout(lname)
                for pat in pats:
                    f = CPDATA / split / f"{lname}__{pat}__{kind}_{cr:g}C_{ta:g}C.npz"
                    if not f.exists():
                        if (kind, cr, ta) not in cells:
                            cells[(kind, cr, ta)] = run_cell(kind, cr, ta, dt_s=DT, seed=0)
                        cell = cells[(kind, cr, ta)]
                        m = uc.multiplier(lay, pat)
                        dT, q_rev, q_cond = simulate_coupling(lay, cell, m)
                        np.savez_compressed(f, t=cell["t"], I=cell["I"], soc=cell["soc"], T_amb=ta, dT=dT,
                                            dT_obs=dT + rng.normal(0, NOISE, dT.shape), Q_missing=q_rev + q_cond,
                                            Q_rev=q_rev, Q_cond=q_cond, mult=m, layout=lname, pattern=pat,
                                            kind=kind, c_rate=cr)
                    r = _rec(f, split)
                    z = np.load(f)
                    r["Q_rev"], r["Q_cond"] = z["Q_rev"], z["Q_cond"]
                    out[split].append(r)
        if verbose:
            sp = [np.ptp(r["dT"], 1).max() for r in out[split]]
            qc = [np.abs(r["Q_cond"]).mean() for r in out[split]]
            qr = [np.abs(r["Q_rev"]).mean() for r in out[split]]
            print(f"coupling {split:5s}: {len(out[split]):2d} trajectories, cell spread up to {max(sp):.1f} C, "
                  f"mean |missing conduction| {np.mean(qc):.3f} W vs mean |Q_rev| {np.mean(qr):.3f} W")
    return out


def _fit_curve(soc, coef, n_bins):
    edges = np.linspace(soc.min(), soc.max(), n_bins + 1)
    mid, med = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (soc >= a) & (soc <= b)
        if s.sum() > 10:
            mid.append(0.5 * (a + b))
            med.append(np.median(coef[s]))
    return np.array(mid), np.array(med)


def fit_entropic(train, n_bins=40):
    """Entropic coefficient c(SOC) [W/(A K)] such that Q_missing ~ I * T * c(SOC), 'measured' on the
    stage 1 training runs (median per SOC bin, linear interpolation). Returns
      {"one": curve}                          one curve, as a lab dU/dT(SOC) measurement would give
      {"discharge": curve, "charge": curve}   separate curves by current direction (stronger: the
                                              SPMe surface stoichiometry lags differently each way)"""
    soc, coef, sgn = [], [], []
    for d in train:
        TK = d["dT"] + d["T_amb"] + 273.15
        I = d["I"][:, None] * np.ones_like(TK)
        ok = np.abs(I) > 0.5
        soc.append((d["soc"][:, None] * np.ones_like(TK))[ok])
        coef.append((d["Q_missing"] / np.where(ok, I * TK, 1.0))[ok])
        sgn.append(np.sign(I[ok]))
    soc, coef, sgn = map(np.concatenate, (soc, coef, sgn))
    return {"one": {"one": _fit_curve(soc, coef, n_bins)},
            "two": {"discharge": _fit_curve(soc[sgn > 0], coef[sgn > 0], n_bins),
                    "charge": _fit_curve(soc[sgn < 0], coef[sgn < 0], n_bins)},
            "samples": (soc, coef, sgn)}


# ---- ODE models -------------------------------------------------------------------------------
class SumMessageMLP(MeanMessageMLP):
    """Same network as the hybrid's, but neighbour messages are summed (heat flows add up)."""

    def forward(self, x, adjacency):
        n = x.shape[-2]
        xi = x.unsqueeze(-2).expand(*x.shape[:-2], n, n, x.shape[-1])
        xj = x.unsqueeze(-3).expand(*x.shape[:-2], n, n, x.shape[-1])
        msg = self.message(torch.cat([xi, xj], dim=-1))
        agg = (adjacency.unsqueeze(-1) * msg).sum(-2)
        return self.update(torch.cat([x, agg], dim=-1)).squeeze(-1)


class PhysicsPlus(ModuleODE):
    """Known physics plus a fixed extra heat: 'oracle' (true missing heat replayed in time) or
    'entropic' (I * T_i * c(SOC))."""

    def __init__(self, mode, entropic=None):
        super().__init__(P["m_cp"], P["R"], P["hA"], P["k"], physics=True, learned=False)
        self.learned, self.mode, self.entropic = True, mode, entropic

    def set_extra(self, d):
        tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)  # noqa: E731
        if self.mode == "oracle":
            self._extra = tt(d["Q_missing"])
        else:
            if "one" in self.entropic:
                c = np.interp(d["soc"], *self.entropic["one"])
            else:  # per sample, by current direction (rests: either, I = 0 there)
                c = np.where(d["I"] >= 0, np.interp(d["soc"], *self.entropic["discharge"]),
                             np.interp(d["soc"], *self.entropic["charge"]))
            self._extra = tt(c)[:, None]  # c(SOC) per sample

    def learned_heat(self, t, dT):
        tr = self._traj
        pos = ((t - tr["t0"]) / tr["dt"]).clamp(0, tr["n"] - 1)
        i0 = pos.floor().long().clamp(max=tr["n"] - 2)
        frac = pos - i0
        if frac.dim():
            frac = frac.unsqueeze(-1)
        x = self._extra[i0] * (1 - frac) + self._extra[i0 + 1] * frac
        if self.mode == "oracle":
            return x
        current, _ = self._inputs_at(t)
        if current.dim():
            current = current.unsqueeze(-1)
        return current * x * (dT + tr["T_amb"] + 273.15)


class SelfMessageODE(ModuleODE):
    """The hybrid's exact network, but each cell's only 'neighbour' is itself (A_net = I): same depth and
    parameters as the graph hybrid, no neighbour information. (use_graph=False instead zeroes the message
    branch, which also removes a hidden layer.)"""

    def set_trajectory(self, t, I, soc, T_amb, adjacency, geometry):
        super().set_trajectory(t, I, soc, T_amb, adjacency, geometry)
        self._traj["A_net"] = torch.eye(adjacency.shape[0], dtype=adjacency.dtype)


def make_ode(kind, entropic=None, k_known=None):
    k = P["k"] if k_known is None else k_known
    if kind == "physics_only":
        return ModuleODE(P["m_cp"], P["R"], P["hA"], k, physics=True, learned=False)
    if kind == "oracle":
        return PhysicsPlus("oracle")
    if kind in ("physics_entropic", "physics_entropic2"):
        return PhysicsPlus("entropic", entropic["one" if kind == "physics_entropic" else "two"])
    if kind == "hybrid_self":
        return SelfMessageODE(P["m_cp"], P["R"], P["hA"], k, physics=True, learned=True, use_graph=True, hidden=32)
    cfg = {"hybrid": (True, True, 32), "hybrid_sum": (True, True, 32), "hybrid_nograph": (True, False, 32),
           "node_graph": (False, True, 64), "node_mlp": (False, False, 64)}[kind]
    m = ModuleODE(P["m_cp"], P["R"], P["hA"], k, physics=cfg[0], learned=True, use_graph=cfg[1], hidden=cfg[2])
    if kind == "hybrid_sum":
        m.net = SumMessageMLP(4, 32).double()
    return m


def ode_tensors(d):
    tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)  # noqa: E731
    return dict(t=tt(d["t"]), I=tt(d["I"]), soc=tt(d["soc"]), T_amb=d["T_amb"], A=tt(d["A"]), g=tt(d["c"]),
                dT_obs=tt(d["dT_obs"]))


def ode_rollout(model, d, stride=STRIDE, tr=None):
    """Returns (pred, learned heat) on the t[::stride] grid. Integration step = stride * 10 s for
    training (as in stage 1); evaluation integrates at 10 s and subsamples (see predict)."""
    tr = tr or ode_tensors(d)
    model.set_trajectory(tr["t"], tr["I"], tr["soc"], tr["T_amb"], tr["A"], tr["g"])
    if isinstance(model, PhysicsPlus):
        model.set_extra(d)
    t = tr["t"][::stride]
    pred = model.simulate(t, step=float(t[1] - t[0]))
    learned = model.learned_heat(t, pred) if model.learned else torch.zeros_like(pred)
    return pred, learned


# ---- sequence models (no physics) ---------------------------------------------------------------
class SeqNet(nn.Module):
    """Autoregressive recurrent model rolled out from dT = 0 on the 30 s grid.
    Per-cell input: [dT/10, (T_amb-25)/10, mean I/5, mean I^2/25, SOC, cooling factor c_i].
    graph=True adds a mean over neighbours of tanh(W [z_i, z_j]), z = [input, hidden] (a recurrent GNN)."""

    def __init__(self, graph: bool, hidden: int = 64):
        super().__init__()
        self.graph, n_in = graph, 6
        if graph:
            self.msg = nn.Sequential(nn.Linear(2 * (n_in + hidden), hidden), nn.Tanh())
        self.cell = nn.GRUCell(n_in + (hidden if graph else 0), hidden)
        self.out = nn.Linear(hidden, 1)
        self.hidden = hidden

    @staticmethod
    def drive(d, stride=STRIDE):
        """Per-step exogenous inputs (steps, 4) on the coarse grid."""
        I, n = d["I"], len(d["t"][::stride])
        rows = []
        for k in range(n - 1):
            seg = I[k * stride: min((k + 1) * stride, len(I))]
            rows.append([(d["T_amb"] - 25) / 10, seg.mean() / 5, (seg**2).mean() / 25, d["soc"][k * stride]])
        return torch.tensor(rows, dtype=torch.float32)

    def forward(self, drive, c, A):
        n = c.shape[0]
        h = torch.zeros(n, self.hidden, dtype=c.dtype)
        dT = torch.zeros(n, dtype=c.dtype)
        deg = A.sum(1, keepdim=True).clamp(min=1)
        out = [dT]
        for k in range(drive.shape[0]):
            x = torch.cat([dT[:, None] / 10, drive[k].expand(n, 4), c[:, None]], -1)
            if self.graph:
                z = torch.cat([x, h], -1)
                zz = torch.cat([z.unsqueeze(1).expand(n, n, -1), z.unsqueeze(0).expand(n, n, -1)], -1)
                x = torch.cat([x, (A.unsqueeze(-1) * self.msg(zz)).sum(1) / deg], -1)
            h = self.cell(x, h)
            dT = dT + 0.1 * self.out(h).squeeze(-1)
            out.append(dT)
        return torch.stack(out)


def seq_tensors(d):
    return dict(drive=SeqNet.drive(d), c=torch.tensor(d["c"], dtype=torch.float32),
                A=torch.tensor(d["A"], dtype=torch.float32),
                y=torch.tensor(d["dT_obs"][::STRIDE], dtype=torch.float32))


# ---- training jobs -------------------------------------------------------------------------------
def _ckpt(tag, runs=None):
    runs = RUNS if runs is None else Path(runs)
    return runs / f"{tag}.pt", runs / f"{tag}.json"


def train_job(job):
    """job: tag, model, seed, epochs, train, val, (k_known). Cached by tag."""
    torch.set_num_threads(1)
    os.chdir(ROOT)
    f_pt, f_js = _ckpt(job["tag"], job["runs"])
    if f_pt.exists() and f_js.exists():
        return json.loads(f_js.read_text()) | {"cached": True}
    torch.manual_seed(job["seed"])
    rng = np.random.default_rng(job["seed"])
    seq = job["model"] in ("gru", "gnn_gru")
    if seq:
        torch.set_default_dtype(torch.float32)
        model = SeqNet(graph=job["model"] == "gnn_gru")
        trs, vals = [seq_tensors(d) for d in job["train"]], [seq_tensors(d) for d in job["val"]]
        params, lam = list(model.parameters()), 0.0

        def step(tr):
            pred = model(tr["drive"], tr["c"], tr["A"])
            return ((pred - tr["y"]) ** 2).mean(), None
    else:
        torch.set_default_dtype(torch.float64)
        model = make_ode(job["model"], k_known=job.get("k_known"))
        trs, vals = [ode_tensors(d) for d in job["train"]], [ode_tensors(d) for d in job["val"]]
        params, lam = list(model.net.parameters()), LAM

        def step(tr):
            pred, learned = ode_rollout(model, None, tr=tr)
            return ((pred - tr["dT_obs"][::STRIDE]) ** 2).mean(), learned

    opt = torch.optim.Adam(params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=job["epochs"], eta_min=3e-4)
    t0, hist, best = time.time(), [], float("inf")
    for ep in range(1, job["epochs"] + 1):
        model.train()
        tot = 0.0
        for i in rng.permutation(len(trs)):
            fit, learned = step(trs[i])
            loss = fit if learned is None else aphynity_loss(fit, learned, lam)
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
            "best_val_rmse": float(np.sqrt(best)), "history": hist,
            "n_params": int(sum(p.numel() for p in params))}
    f_js.write_text(json.dumps(info))
    return info | {"cached": False}


def make_jobs(s1_train, s1_val, cp, epochs_ode=100, epochs_seq=150):
    jobs = []
    for seed in SEEDS:
        for m in ["hybrid", "hybrid_nograph", "hybrid_self", "node_graph", "node_mlp"]:
            if seed == 0 and m not in ("hybrid_nograph", "hybrid_self"):
                continue  # stage 1 runs exist (weights/hybrid etc.), reused as seed 0
            jobs.append(dict(tag=f"stage1/{m}_s{seed}", model=m, seed=seed, epochs=epochs_ode, runs=str(RUNS),
                             train=s1_train, val=s1_val))
        for m in ["gru", "gnn_gru"]:
            jobs.append(dict(tag=f"stage1/{m}_s{seed}", model=m, seed=seed, epochs=epochs_seq, runs=str(RUNS),
                             train=s1_train, val=s1_val))
        for m in ["hybrid", "hybrid_sum", "hybrid_nograph", "hybrid_self"]:
            jobs.append(dict(tag=f"coupling/{m}_s{seed}", model=m, seed=seed, epochs=epochs_ode, runs=str(RUNS),
                             train=cp["train"], val=cp["val"]))
    # slowest first so the pool stays busy (ODE epochs cost ~3x a GRU epoch)
    return sorted(jobs, key=lambda j: -len(j["train"]) * (1 if j["model"] in ("gru", "gnn_gru") else 3))


def train_all(jobs, workers=9):
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(train_job, jobs):
            res[r["tag"]] = r
            print(f"  {r['tag']:32s} best val rmse {r['best_val_rmse']:.3f} C  "
                  + ("[cached]" if r["cached"] else f"[{r['time_s'] / 60:.1f} min]"), flush=True)
    return res


STAGE1_SEED0 = {"hybrid": "hybrid", "node_graph": "graph_node_nophysics", "node_mlp": "mlp_nograph"}


def load_model(kind, seed, scenario="stage1", entropic=None):
    if kind in ("physics_only", "oracle", "physics_entropic", "physics_entropic2"):
        return make_ode(kind, entropic).eval()
    if kind in ("gru", "gnn_gru"):
        m = SeqNet(graph=kind == "gnn_gru")
        m.load_state_dict(torch.load(_ckpt(f"{scenario}/{kind}_s{seed}")[0]))
        return m.float().eval()
    m = make_ode(kind)
    if scenario == "stage1" and seed == 0 and kind in STAGE1_SEED0:
        f = STAGE1_RUNS / STAGE1_SEED0[kind] / "model.pt"
    else:
        f = _ckpt(f"{scenario}/{kind}_s{seed}")[0]
    m.load_state_dict(torch.load(f))
    return m.eval()


# ---- evaluation ---------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, d):
    """Prediction (and learned heat for ODE models, else None) on the 30 s grid."""
    if isinstance(model, SeqNet):
        tr = seq_tensors(d)
        return model(tr["drive"], tr["c"], tr["A"]).double().numpy(), None
    pred, learned = ode_rollout(model, d, stride=1)  # integrate at 10 s, as in all earlier results
    return pred.numpy()[::STRIDE], (learned.numpy()[::STRIDE] if model.learned else None)


def evaluate(models, data, seed_of=None):
    """models: {(kind, seed): model}; data: list of records. Returns per-trajectory metrics."""
    rows, preds = [], {}
    for d in data:
        truth = d["dT"][::STRIDE]
        for (kind, seed), model in models.items():
            pred, learned = predict(model, d)
            err = pred - truth
            r = {"model": kind, "seed": seed, "split": d["split"], "layout": d["layout"], "pattern": d["pattern"],
                 "kind": d["kind"], "traj": d["name"], "rmse_C": float(np.sqrt((err**2).mean())),
                 "max_err_C": float(np.abs(err).max()), "worst_cell_rmse_C": float(np.sqrt((err**2).mean(0)).max())}
            if learned is not None and np.abs(learned).max() > 0:
                q = d["Q_missing"][::STRIDE]
                r["heat_corr"] = float(np.corrcoef(learned.ravel(), q.ravel())[0, 1])
                r["heat_rmse_W"] = float(np.sqrt(((learned - q) ** 2).mean()))
            rows.append(r)
            preds[(d["split"], d["name"], kind, seed)] = pred
    return pd.DataFrame(rows), preds


def seed_table(df, by="split", value="rmse_C", order=None):
    """Mean over trajectories per seed, then mean +- std over seeds, as 'm ± s' strings."""
    per = df.groupby(["model", by, "seed"])[value].mean().reset_index()
    agg = per.groupby(["model", by])[value].agg(["mean", "std", "count"]).reset_index()
    agg["cell"] = [f"{m:.3f}" if (c == 1 or np.isnan(s)) else f"{m:.3f} ± {s:.3f}"
                   for m, s, c in zip(agg["mean"], agg["std"], agg["count"])]
    tab = agg.pivot(index="model", columns=by, values="cell")
    num = agg.pivot(index="model", columns=by, values="mean")
    if order:
        idx = [m for m in order if m in tab.index]
        tab, num = tab.loc[idx], num.loc[idx]
    return tab, num


# ---- timing ----------------------------------------------------------------------------------------
@torch.no_grad()
def time_models(models, d, repeats=7):
    """Wall time of one full rollout on CPU, one thread, median of `repeats` after a warm-up."""
    torch.set_num_threads(1)
    rows = []
    for (kind, label, step_s), model in models.items():
        if isinstance(model, SeqNet):
            tr = seq_tensors(d)
            fn = lambda: model(tr["drive"], tr["c"], tr["A"])  # noqa: E731
            n_steps, n_eval = tr["drive"].shape[0], 1
        else:
            stride = int(step_s / DT)
            tr = ode_tensors(d)

            def fn():
                return ode_rollout(model, d, stride=stride, tr=tr)[0]
            n_steps, n_eval = len(d["t"][::stride]) - 1, 4  # RK4: 4 right-hand-side calls per step
        fn()
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            pred = fn()
            ts.append(time.perf_counter() - t0)
        ms = 1000 * float(np.median(ts))
        pred = pred.double().numpy() if isinstance(pred, torch.Tensor) else pred
        truth = d["dT"][::int(step_s / DT)] if not isinstance(model, SeqNet) else d["dT"][::STRIDE]
        rows.append({"model": label, "step_s": step_s, "steps": n_steps, "net_calls_per_step": n_eval,
                     "rollout_ms": ms, "ms_per_step": ms / n_steps,
                     "ms_per_simulated_hour": ms * 3600 / (d["t"][-1] - d["t"][0]),
                     "rmse_C_this_traj": float(np.sqrt(((pred - truth) ** 2).mean()))})
    return pd.DataFrame(rows)
