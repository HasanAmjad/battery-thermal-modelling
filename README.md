# Battery thermal modelling with a physics-embedded graph neural ODE

Hasan Amjad and Abdul Sammad. AI 651, Deep Learning for Space, Time and Graphs, LUMS.

A battery module is modelled as a graph: cells are nodes, conduction between neighbouring cells
forms the edges. Each cell follows a known heat balance plus a learned term for the heat it
leaves out:

```
m c_p dT_i/dt = I^2 R - hA g_i (T_i - T_amb) + sum_j k (T_j - T_i) + f_theta(x_i, {x_j})
```

`f_theta` is a small MLP shared by all cells that reads the mean of its neighbours' states, so one
model runs on any layout. Training data is simulated (PyBaMM, O'Regan 2022 LG M50 cell, coupled by
our module thermal network) with effects hidden from the known physics.

## Layout

```
notebooks/   the six experiments, executed, numbered in run order
results/     figures and tables of each experiment
src/         model code (dl4stg/), experiment code (experiments/), configs (configs/)
weights/     trained models, so notebooks 02-06 run without retraining
data/        download script for the two real datasets
```

## Setup and run

Python 3.12, CPU only.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python data/download_data.py     # real datasets, only for notebook 06
```

Run the notebooks in order. `01_stage1` also generates the simulated data the others use.

## Results

Temperature RMSE [°C], physics only vs hybrid.

| Experiment | Physics | Hybrid |
|:--|--:|--:|
| Stage 1, unseen layouts | 1.51 | 0.17 |
| Stage 1, unseen layouts and currents (2C, drive cycle) | 1.62 | 1.56 |
| Uneven cooling, known per-cell cooling | 1.42 | 0.31 |
| Bigger packs, interior cells cool worse than assumed | 2.65 | 0.35 |
| R(T) + random contacts hidden, in range / 40 °C ambient | 1.42 / 3.81 | 0.64 / 0.30 |
| Real parallel cells, 54 discharges (zero-shot) | 0.97 | 0.75 |
| Real 3s1p module, drive cycles (zero-shot) | 0.46 | 0.27 |

A GRU without physics matches the hybrid in range but fails outside it (unseen currents: 8.9 vs 1.61).

## Data

- G. Piombo et al., parallel-connected Li-ion cells dataset, Mendeley Data,
  [doi:10.17632/zh58byr53c.2](https://doi.org/10.17632/zh58byr53c.2), CC BY 4.0.
- I. Elkourchi, C. Micó, semi-solid-state battery module dataset, Zenodo,
  [doi:10.5281/zenodo.17802637](https://doi.org/10.5281/zenodo.17802637), CC BY 4.0.

Only converted to `.npz`; values unchanged.
