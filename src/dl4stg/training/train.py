"""Training: fit temperature trajectories with an APHYNITY-style penalty on the learned term.

    loss = mean over observed cells of (dT_pred - dT_obs)^2  +  lambda * mean(f_theta^2)
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from dl4stg.data.dataset import load_meta, load_split
from dl4stg.models.hybrid_ode import build_model
from dl4stg.training.losses import aphynity_loss, masked_mse
from dl4stg.utils.config import set_seed


def run_trajectory(model, traj, stride: int = 1):
    """Integrate one trajectory; returns predicted dT and learned heat on the (strided) grid."""
    t = traj["t"][::stride]
    model.set_trajectory(traj["t"], traj["I"], traj["soc"], traj["T_amb"], traj["A"], traj["g"])
    pred = model.simulate(t, step=float(t[1] - t[0]))
    learned = model.learned_heat(t, pred)
    return t, pred, learned


@torch.no_grad()
def evaluate_loss(model, data, lam):
    tot = 0.0
    for traj in data:
        _, pred, learned = run_trajectory(model, traj)
        mask = torch.ones(pred.shape[1], dtype=torch.bool)
        tot += float(aphynity_loss(masked_mse(pred, traj["dT_obs"], mask), learned, lam))
    return tot / len(data)


def train(data_cfg_dir: str, model_cfg: dict, train_cfg: dict, name: str) -> Path:
    set_seed(train_cfg["seed"])
    torch.set_default_dtype(torch.float64)
    meta = load_meta(data_cfg_dir)
    model = build_model(model_cfg, meta["module_params"])

    run = Path(train_cfg["run_dir"]) / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(
        {"name": name, "data_dir": data_cfg_dir, "model": model_cfg, "train": train_cfg}))

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        torch.save(model.state_dict(), run / "model.pt")
        print(f"{name}: no trainable parameters, saved as is.")
        return run

    train_data = load_split(data_cfg_dir, "train")
    val_data = load_split(data_cfg_dir, "val")
    lam, stride = train_cfg["lambda"], train_cfg["train_stride"]
    opt = torch.optim.Adam(params, lr=train_cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=train_cfg["epochs"], eta_min=train_cfg["lr_final"])
    rng = np.random.default_rng(train_cfg["seed"])

    log = []
    best = float("inf")
    t0 = time.time()
    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        ep_fit, ep_pen = 0.0, 0.0
        for idx in rng.permutation(len(train_data)):
            traj = train_data[idx]
            _, pred, learned = run_trajectory(model, traj, stride)
            target = traj["dT_obs"][::stride]
            mask = torch.ones(pred.shape[1], dtype=torch.bool)  # all cells observed (stage 1)
            fit = masked_mse(pred, target, mask)
            loss = aphynity_loss(fit, learned, lam)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, train_cfg["grad_clip"])
            opt.step()
            ep_fit += fit.item()
            ep_pen += (learned.detach()**2).mean().item()
        sched.step()
        n = len(train_data)
        row = {"epoch": epoch, "train_mse": ep_fit / n, "learned_sq": ep_pen / n,
               "time_s": round(time.time() - t0, 1), **model.physics_params()}
        if epoch % train_cfg["val_every"] == 0 or epoch == train_cfg["epochs"]:
            model.eval()
            row["val_loss"] = evaluate_loss(model, val_data, lam)
            if row["val_loss"] < best:
                best = row["val_loss"]
                torch.save(model.state_dict(), run / "model.pt")
        log.append(row)
        print(f"{name} ep {epoch:3d} train_rmse {np.sqrt(row['train_mse']):.3f} C  "
              f"|f| {np.sqrt(row['learned_sq']):.3f} W  "
              + (f"val_loss {row['val_loss']:.4f}  " if "val_loss" in row else "")
              + f"R {1000 * row['R']:.2f} mOhm hA {row['hA']:.4f} k {row['k']:.4f}  "
              f"[{row['time_s']:.0f} s]", flush=True)

    with open(run / "train_log.csv", "w", newline="") as f:
        keys = sorted({k for r in log for k in r}, key=lambda k: list(log[-1]).index(k) if k in log[-1] else 99)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log)
    (run / "physics_params_true.json").write_text(json.dumps(meta["module_params"], indent=2))
    return run


def train_and_evaluate(name: str, model_cfg_path: str, lam: float, train_cfg_path: str = "src/configs/train/default.yaml",
                       epochs: int | None = None, run_dir: str | None = None) -> str:
    """Train one model from config files and evaluate it. Module-level so it can run in a
    process pool (the notebook trains several models in parallel). Returns the run folder."""
    import contextlib
    import io

    from dl4stg.evaluation.evaluate import evaluate_run
    from dl4stg.utils.config import load_config

    torch.set_num_threads(1)
    cfg = load_config(train_cfg_path)
    cfg["lambda"] = lam
    if epochs is not None:
        cfg["epochs"] = epochs
        cfg["val_every"] = min(cfg["val_every"], epochs)
    if run_dir is not None:
        cfg["run_dir"] = run_dir
    run = Path(cfg["run_dir"]) / name
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "train_stdout.log", "w") as log, contextlib.redirect_stdout(log):
        train(cfg["data_dir"], load_config(model_cfg_path), cfg, name)
    with contextlib.redirect_stdout(io.StringIO()):
        evaluate_run(run)
    return str(run)
