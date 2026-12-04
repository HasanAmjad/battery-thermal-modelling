"""All figures and results tables, shared by the scripts and the notebook.

Every plot function returns a matplotlib Figure and saves nothing; callers decide where to save
(the scripts write to results/figures/, the notebook shows figures inline and saves a copy).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

DATA = Path("data/processed/stage1")
SPLITS = ["val", "test_layout", "test_full"]
VAL_TRAJ = ("val", "row_6__discharge_1C_20C")
TEST_TRAJ = ("test_layout", "grid_3x4__discharge_1C_25C")


# ---- loading ----------------------------------------------------------------------------

def load_run(run) -> dict:
    """An evaluated run: its metrics, saved predictions and folder."""
    run = Path(run)
    return {"name": run.name, "metrics": pd.read_csv(run / "metrics.csv"),
            "pred": np.load(run / "predictions.npz"), "dir": run}


def truth(split: str, name: str, data_dir: Path = DATA):
    return np.load(Path(data_dir) / split / f"{name}.npz")


# ---- step 1: single cell ----------------------------------------------------------------

def plot_single_cell(ref: dict, r_by_temp: dict, R_eff: float):
    """ref: run_cell output for 1C discharge at 25 C; r_by_temp: {ambient C: R_eff [Ohm]}."""
    warming = ref["T_c"].max() - ref["T_c"][0]
    tm = ref["t"] / 60
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(tm, ref["T_c"], color="tab:red")
    ax[0].set(xlabel="time [min]", ylabel="cell temperature [C]", title=f"1C discharge, 25 C (+{warming:.1f} C)")
    for name, lab in [("Q_ohm", "ohmic"), ("Q_irr_ec", "irreversible electrochemical"),
                      ("Q_rev", "reversible (hidden in stage 1)"), ("Q_total", "total")]:
        ax[1].plot(tm, ref[name], label=lab, lw=2.2 if name == "Q_rev" else 1.4)
    ax[1].plot(tm, ref["I"] ** 2 * R_eff, "k--", lw=1, label="I²R (known model)")
    ax[1].axhline(0, color="grey", lw=0.5)
    ax[1].set(xlabel="time [min]", ylabel="heat [W]", title="Heat terms")
    ax[1].legend(fontsize=7)
    temps = list(r_by_temp)
    ax[2].bar([f"{t:.0f} C" for t in temps], [1000 * r_by_temp[t] for t in temps], color="tab:blue")
    ax[2].set(ylabel="effective R [mOhm]", title="Resistance vs ambient")
    fig.tight_layout()
    return fig


# ---- step 2: module ground truth --------------------------------------------------------

def plot_ground_truth(data_dir: Path = DATA):
    fig, ax = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    for col, lname in enumerate(["row_6", "grid_2x3"]):
        d = truth("train", f"{lname}__discharge_1C_25C", data_dir)
        tm = d["t"] / 60
        for i in range(d["dT"].shape[1]):
            ax[0, col].plot(tm, d["T_amb"] + d["dT"][:, i], label=f"cell {i}")
            ax[1, col].plot(tm, d["dT"][:, i] - d["dT"].mean(1), lw=1)
            ax[2, col].plot(tm, d["Q_missing"][:, i], lw=1)
        ax[0, col].set(title=f"{lname}: 1C discharge, 25 C ambient", ylabel="temperature [C]")
        ax[0, col].legend(fontsize=7, ncol=2)
        ax[1, col].set(ylabel="T_i - module mean [C]", title="Spread across cells (edges run cooler)")
        ax[2, col].set(xlabel="time [min]", ylabel="true missing heat [W]",
                       title="Heat the known model leaves out (reversible heat)")
        ax[2, col].axhline(0, color="grey", lw=0.5)
    fig.tight_layout()
    return fig


# ---- steps 3-5: models ------------------------------------------------------------------

def plot_physics_gap(phys: dict, data_dir: Path = DATA):
    split, name = VAL_TRAJ
    d = truth(split, name, data_dir)
    p = phys["pred"][f"{split}/{name}/dT_pred"]
    tm = d["t"] / 60
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for i, lab in [(0, "edge cell 0"), (2, "middle cell 2")]:
        ax[0].plot(tm, d["T_amb"] + d["dT"][:, i], label=f"truth, {lab}")
        ax[0].plot(tm, d["T_amb"] + p[:, i], "--", label=f"physics only, {lab}")
    ax[0].set(xlabel="time [min]", ylabel="temperature [C]", title=f"{name} (unseen 20 C ambient)")
    ax[0].legend(fontsize=7)
    ax[1].plot(tm, p - d["dT"])
    ax[1].axhline(0, color="grey", lw=0.5)
    ax[1].set(xlabel="time [min]", ylabel="error [C]", title="Physics-only error, every cell")
    ax[2].plot(tm, d["Q_missing"].mean(1), color="tab:green")
    ax[2].axhline(0, color="grey", lw=0.5)
    ax[2].set(xlabel="time [min]", ylabel="heat [W]", title="True missing heat (what f_theta must find)")
    fig.tight_layout()
    return fig


def plot_learned_heat(phys: dict, heat_runs: list[dict], data_dir: Path = DATA,
                      trajs=(VAL_TRAJ, TEST_TRAJ), cell: int = 0):
    fig, ax = plt.subplots(2, len(trajs), figsize=(6.5 * len(trajs), 7), squeeze=False)
    styles = ["-", "--", ":", "-."]
    for col, (split, name) in enumerate(trajs):
        d = truth(split, name, data_dir)
        tm = d["t"] / 60
        ax[0, col].plot(tm, d["Q_missing"][:, cell], "k", lw=2.5, label="true missing heat")
        for r, st in zip(heat_runs, styles):
            ax[0, col].plot(tm, r["pred"][f"{split}/{name}/heat_learned"][:, cell], st, label=r["name"])
        ax[0, col].axhline(0, color="grey", lw=0.5)
        ax[0, col].set(xlabel="time [min]", ylabel="heat [W]", title=f"Learned vs true heat, cell {cell}: {name}")
        ax[0, col].legend(fontsize=8)
        for r, st in zip([phys, *heat_runs], ["k-", *styles]):
            err = r["pred"][f"{split}/{name}/dT_pred"] - d["dT"]
            ax[1, col].plot(tm, np.sqrt((err**2).mean(1)), st, label=r["name"])
        ax[1, col].set(xlabel="time [min]", ylabel="RMSE over cells [C]", title="Temperature error")
        ax[1, col].legend(fontsize=8)
    fig.tight_layout()
    return fig


def results_tables(runs: list[dict]) -> tuple[dict, str]:
    """Pivot tables of the metrics, and the same as markdown text."""
    df = pd.concat([r["metrics"] for r in runs])
    df["condition"] = df["trajectory"].str.split("__").str[1]
    order = [r["name"] for r in runs]

    def piv(frame, index, value):
        return frame.pivot_table(index=index, columns="run", values=value, aggfunc="mean").reindex(columns=order)

    t = {
        "by_split": piv(df, "split", "rmse_T").reindex(SPLITS),
        "by_layout": piv(df[df.split != "val"], ["split", "layout"], "rmse_T"),
        "by_condition": piv(df[df.split == "test_full"], "condition", "rmse_T"),
        "heat_rmse": piv(df, "split", "rmse_heat_W").reindex(SPLITS),
        "heat_corr": piv(df, "split", "corr_heat").reindex(SPLITS),
    }
    md = lambda x: x.round(3).to_markdown()  # noqa: E731
    lines = [
        "# Initial results (stage 1: reversible heat hidden)", "",
        "Splits: val = training layouts at unseen ambient temperatures; test_layout = unseen layouts "
        "(row of 8, 2x4, 3x4) at training-like conditions; test_full = unseen layouts at 2C and a "
        "drive cycle, at 5 and 45 C.", "",
        "## Temperature RMSE [C], all cells, mean over trajectories", "", md(t["by_split"]), "",
        "## Temperature RMSE [C] by unseen layout", "", md(t["by_layout"]), "",
        "## Temperature RMSE [C] by test_full condition", "", md(t["by_condition"]), "",
        "## Learned heat vs true missing heat: RMSE [W]", "",
        "(physics only: this is the size of the missing heat; no-physics models: not comparable)", "",
        md(t["heat_rmse"]), "",
        "## Learned heat vs true missing heat: correlation", "", md(t["heat_corr"]), "",
        "## Physics parameters after training (runs that learn them)", "",
    ]
    true = None
    for r in runs:
        f = r["dir"] / "physics_params_true.json"
        if f.exists():
            true = json.loads(f.read_text())
    if true:
        lines.append(f"- known values: R = {1000 * true['R']:.2f} mOhm, hA = {true['hA']:.4f} W/K, k = {true['k']:.4f} W/K")
    for r in runs:
        log = r["dir"] / "train_log.csv"
        cfg = (r["dir"] / "config.yaml").read_text()
        if log.exists() and "learn_physics_params: true" in cfg:
            last = pd.read_csv(log).iloc[-1]
            lines.append(f"- {r['name']}: R = {1000 * last['R']:.2f} mOhm, hA = {last['hA']:.4f} W/K, k = {last['k']:.4f} W/K")
    return t, "\n".join(lines) + "\n"


def plot_transfer(by_layout: pd.DataFrame):
    ax = by_layout.plot.bar(figsize=(12, 4.5), rot=20, logy=True)
    ax.set(ylabel="temperature RMSE [C] (log)", xlabel="", title="Transfer to unseen layouts (and conditions)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.figure.tight_layout()
    return ax.figure


def plot_by_condition(by_condition: pd.DataFrame):
    """Unseen layouts at unseen conditions (2C, drive cycle at 5 and 45 C), per model."""
    ax = by_condition.plot.bar(figsize=(12, 4.5), rot=0, logy=True)
    ax.set(ylabel="temperature RMSE [C] (log)", xlabel="",
           title="Unseen layouts at unseen conditions: 2C discharge and drive cycle")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.figure.tight_layout()
    return ax.figure


def plot_drive_cycle(runs: list[dict], layout: str = "row_8", t_amb: str = "45C",
                     data_dir: Path = DATA, cell: int = 0):
    """Current, temperature and learned heat on one drive-cycle trajectory."""
    name = f"{layout}__drive_{t_amb}"
    d = truth("test_full", name, data_dir)
    tm = d["t"] / 60
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(tm, d["I"], color="grey", lw=0.8)
    ax[0].set(ylabel="current [A] (+ discharge)", title=f"{name}: synthetic drive cycle (training used at most 5 A)")
    ax[1].plot(tm, d["T_amb"] + d["dT"][:, cell], "k", lw=2, label="truth")
    for r in runs:
        ax[1].plot(tm, d["T_amb"] + r["pred"][f"test_full/{name}/dT_pred"][:, cell], label=r["name"])
    ax[1].set(ylabel=f"temperature, cell {cell} [C]")
    ax[1].legend(fontsize=8)
    ax[2].plot(tm, d["Q_missing"][:, cell], "k", lw=2, label="true missing heat")
    for r in runs:
        ax[2].plot(tm, r["pred"][f"test_full/{name}/heat_learned"][:, cell], lw=1, label=r["name"])
    ax[2].set(xlabel="time [min]", ylabel="heat [W]")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---- penalty sweep (R unknown) ----------------------------------------------------------

def summarise_penalty_run(run) -> dict:
    run = Path(run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    true = json.loads((run / "physics_params_true.json").read_text())
    log = pd.read_csv(run / "train_log.csv")
    g = pd.read_csv(run / "metrics.csv").groupby("split")
    R_learned = log["R"].iloc[-1]
    return {
        "run": run.name, "lambda": cfg["train"]["lambda"],
        "R_true_mOhm": 1000 * true["R"],
        "R_start_mOhm": 1000 * true["R"] * cfg["model"].get("R_init_factor", 1.0),
        "R_learned_mOhm": 1000 * R_learned,
        "R_error_pct": 100 * (R_learned - true["R"]) / true["R"],
        "corr_heat_val": g["corr_heat"].mean()["val"],
        "corr_heat_test_layout": g["corr_heat"].mean()["test_layout"],
        "rmse_heat_val_W": g["rmse_heat_W"].mean()["val"],
        "rmse_heat_test_layout_W": g["rmse_heat_W"].mean()["test_layout"],
        "rmse_T_val": g["rmse_T"].mean()["val"],
        "rmse_T_test_layout": g["rmse_T"].mean()["test_layout"],
        "rmse_T_test_full": g["rmse_T"].mean()["test_full"],
    }


PENALTY_COLS = ["lambda", "R_learned_mOhm", "R_error_pct", "corr_heat_val", "corr_heat_test_layout",
                "rmse_heat_val_W", "rmse_T_val", "rmse_T_test_layout", "rmse_T_test_full"]


def penalty_table(runs, physics_run) -> tuple[pd.DataFrame, pd.Series, list[Path], str]:
    """Summary per lambda (sorted), physics-only RMSE per split, runs in lambda order, markdown."""
    runs = [Path(r) for r in runs]
    df = pd.DataFrame([summarise_penalty_run(r) for r in runs]).sort_values("lambda").reset_index(drop=True)
    by_name = {r.name: r for r in runs}
    runs = [by_name[n] for n in df["run"]]
    phys = pd.read_csv(Path(physics_run) / "metrics.csv").groupby("split")["rmse_T"].mean()
    text = ("# Penalty sweep: R unknown (starts 30% high)\n\n"
            f"True R = {df['R_true_mOhm'].iloc[0]:.2f} mOhm, start = {df['R_start_mOhm'].iloc[0]:.2f} mOhm. "
            f"Physics only (true R) temperature RMSE: val {phys['val']:.3f} C, unseen layouts "
            f"{phys['test_layout']:.3f} C, unseen layouts + conditions {phys['test_full']:.3f} C.\n\n"
            + df[PENALTY_COLS].round(3).to_markdown(index=False) + "\n")
    return df, phys, runs, text


def plot_penalty_sweep(df: pd.DataFrame, phys: pd.Series, runs: list[Path], data_dir: Path = DATA):
    lam = df["lambda"].to_numpy()
    nonzero = lam[lam > 0]
    x0 = nonzero.min() / 10 if len(nonzero) else 1e-3  # plot lambda = 0 on the log axis
    x = np.where(lam > 0, lam, x0)
    ticks, labels = [x0, *nonzero], ["0", *[f"{v:g}" for v in nonzero]]

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    a0 = ax[0, 0]
    a0.plot(x, df["R_learned_mOhm"], "o-", label="learned R")
    a0.axhline(df["R_true_mOhm"].iloc[0], color="k", ls="--", label="true R")
    a0.axhline(df["R_start_mOhm"].iloc[0], color="grey", ls=":", label="starting R (30% high)")
    a0.set(ylabel="R [mOhm]", title="(a) Does R return to its true value?")
    a0.legend(fontsize=8)

    a1 = ax[0, 1]
    a1.plot(x, df["corr_heat_val"], "o-", label="correlation, val")
    a1.plot(x, df["corr_heat_test_layout"], "s-", label="correlation, unseen layouts")
    a1.set(ylabel="correlation with true missing heat", title="(b) Does f_theta match the missing heat?")
    a1b = a1.twinx()
    a1b.plot(x, df["rmse_heat_val_W"], "o--", color="tab:red")
    a1b.set_ylabel("heat RMSE [W], val (dashed)", color="tab:red")
    a1.legend(fontsize=8, loc="lower left")

    a2 = ax[1, 0]
    for col, lab in [("rmse_T_val", "val"), ("rmse_T_test_layout", "unseen layouts"),
                     ("rmse_T_test_full", "unseen layouts + conditions")]:
        a2.plot(x, df[col], "o-", label=f"hybrid, {lab}")
    a2.axhline(phys["val"], color="k", ls="--", lw=1, label="physics only, val")
    a2.axhline(phys["test_full"], color="tab:green", ls=":", lw=1, label="physics only, unseen + conditions")
    a2.set(ylabel="temperature RMSE [C]", title="(c) Temperature error")
    a2.legend(fontsize=7, loc="center left")

    for axis in (a0, a1, a2):
        axis.set_xscale("log")
        axis.set_xticks(ticks)
        axis.set_xticklabels(labels)
        axis.set_xlabel("penalty weight lambda")

    a3 = ax[1, 1]
    split, name = VAL_TRAJ
    d = truth(split, name, data_dir)
    tm = d["t"] / 60
    a3.plot(tm, d["Q_missing"][:, 0], "k", lw=2.5, label="true missing heat")
    for r, lam_v in zip(runs, df["lambda"]):
        pred = np.load(Path(r) / "predictions.npz")[f"{split}/{name}/heat_learned"][:, 0]
        a3.plot(tm, pred, lw=1.2, label=f"lambda = {lam_v:g}")
    a3.axhline(0, color="grey", lw=0.5)
    a3.set(xlabel="time [min]", ylabel="heat [W]", title=f"(d) Learned heat, cell 0: {name}")
    a3.legend(fontsize=8)

    fig.suptitle("R unknown (starts 30% high): effect of the APHYNITY penalty", fontsize=12)
    fig.tight_layout()
    return fig
