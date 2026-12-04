"""Stress test: does the stage 1 hybrid (shared per-cell MLP + mean neighbour messages) still work
when cooling is uneven across cells, so cells end up several degrees apart?

Truth = the stage 1 module network (reversible heat hidden) with a per-cell cooling multiplier
m_i on top of the geometry fraction g_i:  hA_i = hA * g_i * m_i.
Cooling patterns (col = grid column, 0 .. cols-1):
    uniform        m = 1                                  (control, = stage 1)
    gradient_0.6   m = 1 + 0.6 (0.5 - col/(cols-1))       (stage 2 plan: 1.3 -> 0.7)
    gradient_1.5   m = 1 + 1.5 (0.5 - col/(cols-1))       (strong: 1.75 -> 0.25)
    cold_edge      m = 5 on column 0, 1 elsewhere          (cold plate on one end)
Layouts: grid_2x3 (training layout), grid_3x4 (unseen). Conditions: discharge 1C at 15/25/35 C,
charge 1C at 25 C, discharge 0.5C at 25 C (all inside the stage 1 training range).

Settings evaluated (stage 1 weights, no retraining):
    known_cooling   the known physics is given the true per-cell cooling (g_i m_i); the missing
                    heat is still only the reversible heat, but cells are now far apart, so the
                    network sees per-cell and neighbour inputs it never saw in training.
    assumed_uniform the known physics keeps the stage 1 geometry-only cooling (g_i); the cooling
                    error becomes extra missing heat that the network would have to supply.
Models: physics only, hybrid, and hybrid with self-messages (each cell's neighbour mean replaced
by the cell itself, A_net = I) to see whether real neighbour information matters. (Zeroing A_net
instead removes half the network's computation, so it is not a fair test of neighbour effects.)

With --retrain: fine-tune the stage 1 hybrid for a few epochs on uneven cases (row_6 and grid_2x3,
three uneven patterns, discharge/charge 1C at 20 and 30 C, conditions not in the test set), in both
settings, then evaluate on the same test set.

Run:  .venv/bin/python src/experiments/uneven_cooling_test.py [--retrain]
Out:  data/processed/uneven_cooling/ (trajectories), results/uneven_cooling/ (metrics, figures,
      summary.md), weights/uneven_finetune_*/ (only with --retrain).
Stage 1 data, runs and figures are only read, never written.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp

from dl4stg.data.layouts import get_layout
from dl4stg.data.simulate_cell import run_cell
from dl4stg.data.thermal_network import cooling_geometry
from dl4stg.models.hybrid_ode import ModuleODE
from dl4stg.training.losses import aphynity_loss

ROOT = Path(__file__).resolve().parents[2]
STAGE1 = ROOT / "data/processed/stage1"
RUN = ROOT / "weights/hybrid"
DATA = ROOT / "data/processed/uneven_cooling"
OUT = ROOT / "results/uneven_cooling"
DT = 10.0
NOISE = 0.1

PATTERNS = ["uniform", "gradient_0.6", "gradient_1.5", "cold_edge"]
TEST_LAYOUTS = ["grid_2x3", "grid_3x4"]
TEST_CONDS = [("discharge", 1.0, 15.0), ("discharge", 1.0, 25.0), ("discharge", 1.0, 35.0),
              ("charge", 1.0, 25.0), ("discharge", 0.5, 25.0)]
FT_LAYOUTS = ["row_6", "grid_2x3"]
FT_PATTERNS = ["gradient_0.6", "gradient_1.5", "cold_edge"]
FT_CONDS = [("discharge", 1.0, 20.0), ("discharge", 1.0, 30.0), ("charge", 1.0, 20.0), ("charge", 1.0, 30.0)]


def multiplier(layout, pattern: str) -> np.ndarray:
    cols = layout.positions[:, 1].astype(float)
    x = cols / max(cols.max(), 1.0)
    if pattern == "uniform":
        return np.ones_like(x)
    if pattern.startswith("gradient_"):
        a = float(pattern.split("_")[1])
        return 1.0 + a * (0.5 - x)
    if pattern == "cold_edge":
        return np.where(cols == 0, 5.0, 1.0)
    raise ValueError(pattern)


def simulate(layout, cell, p, mult):
    """Stage 1 truth (reversible heat hidden) with per-cell cooling hA g_i m_i."""
    t, I = cell["t"], cell["I"]
    A = layout.adjacency()
    g = cooling_geometry(layout)
    hA_true = p["hA"] * g * mult
    L = p["k"] * (A - np.diag(A.sum(1)))

    def heat(tt, dT, Ik=None):
        Ik = I[min(int(tt // DT), len(I) - 1)] if Ik is None else Ik
        Ti = dT + cell["meta"]["t_amb_c"] + 273.15
        q_rev = np.interp(tt, t, cell["Q_rev"]) * Ti / (np.interp(tt, t, cell["T_c"]) + 273.15)
        return Ik**2 * p["R"] - hA_true * dT + L @ dT + q_rev, q_rev

    sol = solve_ivp(lambda tt, y: heat(tt, y)[0] / p["m_cp"], (t[0], t[-1]), np.zeros(layout.n_cells),
                    t_eval=t, max_step=DT, rtol=1e-7, atol=1e-9)
    dT = sol.y.T
    q_rev = np.stack([heat(tt, y, Ik)[1] for tt, y, Ik in zip(t, dT, I)])
    # Missing heat w.r.t. each setting's known physics.
    miss_known = q_rev
    miss_uniform = q_rev - p["hA"] * g * (mult - 1.0) * dT
    return dT, miss_known, miss_uniform


def generate(p, conds, layouts, patterns, split, rng, cells):
    out = []
    (DATA / split).mkdir(parents=True, exist_ok=True)
    for kind, c, t_amb in conds:
        key = (kind, c, t_amb)
        if key not in cells:
            cells[key] = run_cell(kind, c, t_amb, dt_s=DT, seed=0)
        cell = cells[key]
        for lname in layouts:
            lay = get_layout(lname)
            for pat in patterns:
                m = multiplier(lay, pat)
                dT, mk, mu = simulate(lay, cell, p, m)
                name = f"{lname}__{pat}__{kind}_{c:g}C_{t_amb:g}C"
                d = dict(t=cell["t"], I=cell["I"], soc=cell["soc"], T_amb=t_amb, dT=dT,
                         dT_obs=dT + rng.normal(0, NOISE, dT.shape), Q_missing_known=mk,
                         Q_missing_uniform=mu, mult=m, layout=lname, pattern=pat, kind=kind, c_rate=c)
                np.savez_compressed(DATA / split / f"{name}.npz", **d)
                d.update(name=name, lay=lay)
                out.append(d)
                print(f"[{split}] {name:45s} spread {np.ptp(dT, axis=1).max():5.2f} C, "
                      f"max rise {dT.max():5.2f} C", flush=True)
    return out


def tensors(d, setting):
    tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)  # noqa: E731
    g = cooling_geometry(d["lay"]) * (d["mult"] if setting == "known_cooling" else 1.0)
    return dict(t=tt(d["t"]), I=tt(d["I"]), soc=tt(d["soc"]), T_amb=float(d["T_amb"]),
                A=tt(d["lay"].adjacency()), g=tt(g), dT_obs=tt(d["dT_obs"]))


def run(model, tr, messages=True, stride=1):
    model.set_trajectory(tr["t"], tr["I"], tr["soc"], tr["T_amb"], tr["A"], tr["g"])
    if not messages:  # each cell's only "neighbour" is itself: same network, no real neighbour info
        model._traj["A_net"] = torch.eye(tr["A"].shape[0], dtype=tr["A"].dtype)
    t = tr["t"][::stride]
    pred = model.simulate(t, step=float(t[1] - t[0]))
    learned = model.learned_heat(t, pred) if model.learned else torch.zeros_like(pred)
    return pred, learned


def make_model(p, learned=True):
    m = ModuleODE(p["m_cp"], p["R"], p["hA"], p["k"], physics=True, learned=learned, use_graph=True, hidden=32)
    if learned:
        m.load_state_dict(torch.load(RUN / "model.pt"))
    return m.eval()


def finetune(p, train_data, setting, epochs, lam=0.1, lr=1e-3, stride=3):
    torch.manual_seed(0)
    model = make_model(p)
    model.train()
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(0)
    trs = [tensors(d, setting) for d in train_data]
    run_dir = ROOT / f"weights/uneven_finetune_{setting}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        tot = 0.0
        for i in rng.permutation(len(trs)):
            pred, learned = run(model, trs[i], stride=stride)
            fit = ((pred - trs[i]["dT_obs"][::stride]) ** 2).mean()
            loss = aphynity_loss(fit, learned, lam)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += fit.item()
        log.append({"epoch": ep, "train_rmse": float(np.sqrt(tot / len(trs))), "time_s": time.time() - t0})
        print(f"finetune {setting} ep {ep:2d} train_rmse {log[-1]['train_rmse']:.3f} C "
              f"[{log[-1]['time_s']:.0f} s]", flush=True)
    torch.save(model.state_dict(), run_dir / "model.pt")
    pd.DataFrame(log).to_csv(run_dir / "train_log.csv", index=False)
    return model.eval()


@torch.no_grad()
def evaluate(models, test):
    rows, preds = [], {}
    for d in test:
        for (setting, mname), (model, msgs) in models.items():
            tr = tensors(d, setting)
            pred, learned = run(model, tr, messages=msgs)
            pred, learned = pred.numpy(), learned.numpy()
            err = pred - d["dT"]
            target = d["Q_missing_known"] if setting == "known_cooling" else d["Q_missing_uniform"]
            per_cell = np.sqrt((err**2).mean(0))
            r = {"traj": d["name"], "layout": d["layout"], "pattern": d["pattern"], "kind": d["kind"],
                 "c_rate": d["c_rate"], "T_amb": d["T_amb"], "setting": setting, "model": mname,
                 "true_spread_C": float(np.ptp(d["dT"], axis=1).max()),
                 "true_max_rise_C": float(d["dT"].max()),
                 "rmse_C": float(np.sqrt((err**2).mean())), "worst_cell_rmse_C": float(per_cell.max()),
                 "max_err_C": float(np.abs(err).max()),
                 "spread_err_C": float(np.abs(np.ptp(pred, axis=1) - np.ptp(d["dT"], axis=1)).max())}
            if model.learned:
                r["heat_rmse_W"] = float(np.sqrt(((learned - target) ** 2).mean()))
                r["heat_corr"] = float(np.corrcoef(learned.ravel(), target.ravel())[0, 1])
            rows.append(r)
            preds[(d["name"], setting, mname)] = (pred, learned, per_cell)
    return pd.DataFrame(rows), preds


LABEL = {"physics_only": "Physics only", "hybrid": "Hybrid (stage 1)", "hybrid_nomsg": "Hybrid, neighbours = self",
         "hybrid_ft": "Hybrid, fine-tuned"}
COLOR = {"physics_only": "#d55e00", "hybrid": "#0072b2", "hybrid_nomsg": "#56b4e9", "hybrid_ft": "#009e73"}


def figures(df, preds, test):
    settings = list(dict.fromkeys(df.setting))
    models = list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(len(settings), 2, figsize=(12, 3.6 * len(settings)), squeeze=False)
    for r, st in enumerate(settings):
        for c, lay in enumerate(TEST_LAYOUTS):
            ax = axes[r, c]
            sub = df[(df.setting == st) & (df.layout == lay)]
            x = np.arange(len(PATTERNS))
            w = 0.8 / len(models)
            for k, m in enumerate(models):
                v = sub[sub.model == m].groupby("pattern").rmse_C.mean().reindex(PATTERNS)
                ax.bar(x + (k - (len(models) - 1) / 2) * w, v, w, color=COLOR[m], label=LABEL[m])
            ax.set_xticks(x, PATTERNS)
            ax.set_ylabel("Mean temperature RMSE [C]")
            ax.set_title(f"{lay}{' (unseen layout)' if lay == 'grid_3x4' else ''}, physics: {st}", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(models), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "fig_rmse_by_pattern.png", dpi=150)
    plt.close(fig)

    # Per-cell trajectories, grid_3x4 strong gradient, 1C discharge 25 C.
    name = "grid_3x4__gradient_1.5__discharge_1C_25C"
    d = next(x for x in test if x["name"] == name)
    t = d["t"] / 60
    fig, axes = plt.subplots(len(settings), 2, figsize=(15, 3.8 * len(settings)), squeeze=False)
    cols = d["lay"].positions[:, 1]
    cmap = plt.get_cmap("coolwarm")
    for r, st in enumerate(settings):
        ax = axes[r, 0]
        for i in range(d["lay"].n_cells):
            col = cmap(cols[i] / cols.max())
            ax.plot(t, d["dT"][:, i], color=col, lw=1.6, label="Truth" if i == 0 else None)
            ax.plot(t, preds[(name, st, "physics_only")][0][:, i], color=col, lw=0.9, ls=":",
                    label="Physics only" if i == 0 else None)
            ax.plot(t, preds[(name, st, "hybrid")][0][:, i], color=col, lw=0.9, ls="--",
                    label="Hybrid (stage 1)" if i == 0 else None)
        ax.set_title(f"{name}\nphysics: {st}; colour = column (blue strong cooling, red weak)", fontsize=9)
        ax.set_xlabel("Time [min]")
        ax.set_ylabel("Rise above ambient [C]")
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.grid(alpha=0.3)
        ax = axes[r, 1]
        x = np.arange(d["lay"].n_cells)
        w = 0.8 / len(models)
        for k, m in enumerate(models):
            ax.bar(x + (k - (len(models) - 1) / 2) * w, preds[(name, st, m)][2], w, color=COLOR[m], label=LABEL[m])
        ax.set_xticks(x, [f"r{p[0]}c{p[1]}" for p in d["lay"].positions], fontsize=8)
        ax.set_ylabel("Per-cell RMSE [C]")
        ax.set_title("Per-cell error (c0 = most cooled column)", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0, 1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "fig_per_cell_gradient_3x4.png", dpi=150)
    plt.close(fig)

    # Learned vs true missing heat, stage 1 hybrid, known cooling.
    fig, axes = plt.subplots(1, len(settings), figsize=(5.5 * len(settings), 4.5), squeeze=False)
    for ax, st in zip(axes[0], settings):
        for pat, colr in zip(PATTERNS, ["0.5", "#e69f00", "#cc79a7", "#009e73"]):
            for d in test:
                if d["pattern"] != pat or d["layout"] != "grid_3x4":
                    continue
                target = d["Q_missing_known"] if st == "known_cooling" else d["Q_missing_uniform"]
                ax.scatter(target[::6].ravel(), preds[(d["name"], st, "hybrid")][1][::6].ravel(), s=3,
                           color=colr, alpha=0.5, label=pat if d["kind"] == "discharge" and d["T_amb"] == 15 else None)
        lim = ax.get_xlim()
        ax.plot(lim, lim, "k-", lw=0.7)
        ax.set_xlabel("True missing heat [W]")
        ax.set_ylabel("Learned heat, stage 1 hybrid [W]")
        ax.set_title(f"grid_3x4, physics: {st}", fontsize=10)
        ax.legend(frameon=False, fontsize=8, markerscale=4, loc="upper left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_learned_heat.png", dpi=150)
    plt.close(fig)


def summary(df):
    lines = ["# Uneven cooling stress test of the stage 1 hybrid", "",
             "Mean temperature RMSE [C] over 5 conditions per cell (layout x pattern). "
             "`true spread` = largest temperature difference between cells in the truth.", ""]
    spread = df[df.model == "physics_only"].groupby(["layout", "pattern"]).true_spread_C.mean().round(2)
    for st in dict.fromkeys(df.setting):
        sub = df[df.setting == st]
        tab = sub.pivot_table(index=["layout", "pattern"], columns="model", values="rmse_C").round(3)
        tab["true spread C"] = spread
        lines += [f"## Physics: {st}", "", tab.to_markdown(), ""]
        h = sub[sub.model == "hybrid"].pivot_table(index=["layout", "pattern"], values=["heat_corr", "heat_rmse_W"]).round(3)
        lines += ["Stage 1 hybrid learned heat vs true missing heat:", "", h.to_markdown(), ""]
        w = sub.pivot_table(index="traj", columns="model", values="rmse_C")
        lines.append(f"Hybrid better than physics only in {(w.hybrid < w.physics_only).sum()} of {len(w)} trajectories.")
        if "hybrid_ft" in w:
            lines.append(f"Fine-tuned hybrid better than physics only in {(w.hybrid_ft < w.physics_only).sum()} of {len(w)}.")
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    OUT.mkdir(parents=True, exist_ok=True)
    p = json.loads((STAGE1 / "meta.json").read_text())["module_params"]
    rng = np.random.default_rng(0)
    cells = {}
    test = generate(p, TEST_CONDS, TEST_LAYOUTS, PATTERNS, "test", rng, cells)

    models = {}
    for st in ["known_cooling", "assumed_uniform"]:
        hyb = make_model(p)
        models[(st, "physics_only")] = (make_model(p, learned=False), True)
        models[(st, "hybrid")] = (hyb, True)
        models[(st, "hybrid_nomsg")] = (hyb, False)
    if args.retrain:
        ft = generate(p, FT_CONDS, FT_LAYOUTS, FT_PATTERNS, "finetune", rng, cells)
        for st in ["known_cooling", "assumed_uniform"]:
            models[(st, "hybrid_ft")] = (finetune(p, ft, st, args.epochs), True)

    df, preds = evaluate(models, test)
    df.to_csv(OUT / "metrics.csv", index=False)
    summary(df)
    figures(df, preds, test)
    pd.set_option("display.width", 200)
    print(df.pivot_table(index=["setting", "layout", "pattern"], columns="model", values="rmse_C").round(3))


if __name__ == "__main__":
    main()
