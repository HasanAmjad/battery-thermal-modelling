"""Sensor placements and observation masks."""

from __future__ import annotations

from itertools import combinations

import numpy as np


def all_placements(n_cells: int, max_sensors: int = 4, min_sensors: int = 1) -> list[tuple[int, ...]]:
    """Every placement of min..max sensors. For 8 cells and 1-4 sensors this is 162."""
    out: list[tuple[int, ...]] = []
    for k in range(min_sensors, max_sensors + 1):
        out.extend(combinations(range(n_cells), k))
    return out


def random_mask(n_cells: int, n_observed: int, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask of observed cells, used to hide cells during training."""
    mask = np.zeros(n_cells, dtype=bool)
    mask[rng.choice(n_cells, size=n_observed, replace=False)] = True
    return mask


def add_noise(T: np.ndarray, sigma: float = 0.1, rng: np.random.Generator | None = None) -> np.ndarray:
    """Gaussian sensor noise in degrees C (default about 0.1 C)."""
    rng = rng or np.random.default_rng()
    return T + rng.normal(0.0, sigma, size=T.shape)
