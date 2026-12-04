"""Evaluate a trained run on val, test_layout and test_full.

For every trajectory: temperature RMSE and max error over all cells (vs the noise-free truth),
and how well the learned term matches the true missing heat (RMSE in W, correlation).
For physics-only the learned term is zero, so its heat RMSE is the size of the missing heat.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dl4stg.data.dataset import load_meta, load_split
from dl4stg.models.hybrid_ode import build_model
from dl4stg.training.train import run_trajectory
from dl4stg.utils.config import load_config

SPLITS = ["val", "test_layout", "test_full"]


@torch.no_grad()
def evaluate_run(run: str | Path) -> pd.DataFrame:
    torch.set_default_dtype(torch.float64)
    run = Path(run)
    cfg = load_config(run / "config.yaml")
    meta = load_meta(cfg["data_dir"])
    model = build_model(cfg["model"], meta["module_params"])
    model.load_state_dict(torch.load(run / "model.pt"))
    model.eval()

    rows, preds = [], {}
    for split in SPLITS:
        for traj in load_split(cfg["data_dir"], split):
            _, pred, learned = run_trajectory(model, traj)
            err = pred - traj["dT"]
            q_true = traj["Q_missing"]
            q_err = learned - q_true
            corr, heat_rmse = np.nan, float(q_err.pow(2).mean().sqrt())
            if not model.physics:  # no-physics models learn all the heat: not comparable
                heat_rmse = np.nan
            elif learned.abs().max() > 0:
                corr = float(np.corrcoef(learned.flatten(), q_true.flatten())[0, 1])
            rows.append({
                "run": cfg["name"], "split": split, "layout": traj["layout"], "trajectory": traj["name"],
                "kind": traj["kind"], "rmse_T": float(err.pow(2).mean().sqrt()),
                "max_err_T": float(err.abs().max()), "rmse_heat_W": heat_rmse,
                "corr_heat": corr,
            })
            preds[f"{split}/{traj['name']}/dT_pred"] = pred.numpy()
            preds[f"{split}/{traj['name']}/heat_learned"] = learned.numpy()
    df = pd.DataFrame(rows)
    df.to_csv(run / "metrics.csv", index=False)
    np.savez_compressed(run / "predictions.npz", **preds)
    return df
