"""Load generated trajectories as float64 tensors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from dl4stg.data.layouts import get_layout
from dl4stg.data.thermal_network import cooling_geometry


def _t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def load_meta(data_dir: str | Path) -> dict:
    return json.loads((Path(data_dir) / "meta.json").read_text())


def load_split(data_dir: str | Path, split: str) -> list[dict]:
    files = sorted((Path(data_dir) / split).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No data in {Path(data_dir) / split}. Run notebooks/01_stage1.ipynb (data section).")
    out = []
    for f in files:
        d = np.load(f)
        layout = get_layout(str(d["layout"]))
        out.append({
            "name": f.stem, "split": split, "layout": layout.name, "kind": str(d["kind"]),
            "t": _t(d["t"]), "I": _t(d["I"]), "soc": _t(d["soc"]), "T_amb": float(d["T_amb"]),
            "dT": _t(d["dT"]), "dT_obs": _t(d["dT_obs"]), "Q_missing": _t(d["Q_missing"]),
            "A": _t(layout.adjacency()), "g": _t(cooling_geometry(layout)),
        })
    return out
