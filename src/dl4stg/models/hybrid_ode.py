"""Module ODE models: hybrid (known physics + learned term) and the baselines.

State is dT = T - T_amb per cell (starts at 0: cells begin at ambient, which is known even
with sparse sensors). One class covers every variant via flags:

  physics  learned  use_graph   model
  True     False    -           physics only (baseline)
  True     True     True        hybrid graph neural ODE (ours)
  False    True     True        graph neural ODE without physics (baseline)
  False    True     False       per-cell MLP ODE without graph or physics (baseline)

Per-cell features for the learned term: [dT/10, (T_amb-25)/10, I/5, SOC].
With learn_params=True the physics parameters (R, hA, k) are trained too (APHYNITY setting),
initialised at the known values; the penalty on the learned term keeps physics in charge.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torchdiffeq import odeint

from dl4stg.models.learned_term import MeanMessageMLP
from dl4stg.models.physics import known_heat

N_FEATURES = 4


class ModuleODE(nn.Module):
    def __init__(
        self,
        m_cp: float,
        R: float,
        hA: float,
        k: float,
        physics: bool = True,
        learned: bool = True,
        use_graph: bool = True,
        learn_params: bool | list[str] = False,
        hidden: int = 32,
        R_init_factor: float = 1.0,
    ):
        super().__init__()
        if not (physics or learned):
            raise ValueError("Model needs physics, a learned term, or both.")
        self.physics, self.learned, self.use_graph = physics, learned, use_graph
        self.m_cp = m_cp
        # R_init_factor != 1 starts R off its true value (an "unknown R" from a datasheet).
        logs = torch.tensor([math.log(R * R_init_factor), math.log(hA), math.log(k)], dtype=torch.float64)
        names = ["R", "hA", "k"]
        if learn_params is True:
            learn_params = names
        learn = [n in (learn_params or []) for n in names]
        # Only the parameters named in learn_params are trained; the others stay fixed.
        self.register_buffer("learn_mask", torch.tensor(learn), persistent=False)
        self.register_buffer("log_params_fixed", logs.clone(), persistent=False)
        if any(learn):
            self.log_params = nn.Parameter(logs)
        else:
            self.register_buffer("log_params", logs)
        self.net = MeanMessageMLP(N_FEATURES, hidden).double() if learned else None
        self._traj = None

    # ---- physics parameters -------------------------------------------------------------
    def _logp(self):
        return torch.where(self.learn_mask, self.log_params, self.log_params_fixed)

    @property
    def R(self):
        return self._logp()[0].exp()

    @property
    def hA(self):
        return self._logp()[1].exp()

    @property
    def k(self):
        return self._logp()[2].exp()

    def physics_params(self) -> dict:
        return {"R": self.R.item(), "hA": self.hA.item(), "k": self.k.item()}

    # ---- inputs -------------------------------------------------------------------------
    def set_trajectory(self, t, I, soc, T_amb, adjacency, geometry):
        """Inputs of one trajectory on a uniform time grid (tensors, float64)."""
        self._traj = {
            "t0": t[0], "dt": t[1] - t[0], "n": len(t),
            "I": I, "soc": soc, "T_amb": float(T_amb),
            "A": adjacency, "g": geometry,
            "A_net": adjacency if self.use_graph else torch.zeros_like(adjacency),
        }

    def _inputs_at(self, t):
        tr = self._traj
        pos = ((t - tr["t0"]) / tr["dt"]).clamp(0, tr["n"] - 1)
        i0 = pos.floor().long().clamp(max=tr["n"] - 2)
        frac = pos - i0
        current = tr["I"][i0]  # current is piecewise constant over each interval
        soc = tr["soc"][i0] * (1 - frac) + tr["soc"][i0 + 1] * frac
        return current, soc

    def _features(self, dT, current, soc):
        tr = self._traj
        shape = dT.shape
        amb = torch.full(shape, (tr["T_amb"] - 25.0) / 10.0, dtype=dT.dtype)
        cur = (current / 5.0).unsqueeze(-1).expand(shape) if current.dim() else torch.full(
            shape, float(current) / 5.0, dtype=dT.dtype)
        s = soc.unsqueeze(-1).expand(shape) if soc.dim() else torch.full(shape, float(soc), dtype=dT.dtype)
        return torch.stack([dT / 10.0, amb, cur, s], dim=-1)

    # ---- dynamics -----------------------------------------------------------------------
    def learned_heat(self, t, dT):
        """Learned heat [W] per cell; t may be a scalar or a vector matching dT's time axis."""
        if self.net is None:
            return torch.zeros_like(dT)
        current, soc = self._inputs_at(t)
        return self.net(self._features(dT, current, soc), self._traj["A_net"])

    def heat(self, t, dT):
        tr = self._traj
        q = torch.zeros_like(dT)
        if self.physics:
            current, _ = self._inputs_at(t)
            q = q + known_heat(dT, current, tr["A"], tr["g"], self.R, self.hA, self.k)
        if self.learned:
            q = q + self.learned_heat(t, dT)
        return q

    def forward(self, t, dT):
        return self.heat(t, dT) / self.m_cp

    def simulate(self, t_eval: torch.Tensor, step: float) -> torch.Tensor:
        """Integrate from dT = 0 with fixed-step RK4. Returns (time, cells)."""
        y0 = torch.zeros(self._traj["A"].shape[0], dtype=torch.float64)
        return odeint(self, y0, t_eval, method="rk4", options={"step_size": step})


def build_model(model_cfg: dict, module_params: dict) -> ModuleODE:
    return ModuleODE(
        m_cp=module_params["m_cp"],
        R=module_params["R"],
        hA=module_params["hA"],
        k=module_params["k"],
        physics=model_cfg.get("physics", True),
        learned=model_cfg.get("learned", True),
        use_graph=model_cfg.get("use_graph", True),
        learn_params=model_cfg.get("learn_physics_params", False),
        hidden=model_cfg.get("hidden", 32),
        R_init_factor=model_cfg.get("R_init_factor", 1.0),
    )
