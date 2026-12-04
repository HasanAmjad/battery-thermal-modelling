"""Module layouts as graphs. Cells are nodes; edges join cells that touch (conduct heat).

Train layouts: row of 6, 2x3 grid. Test layouts: row of 8, 2x4 grid, 3x4 grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Layout:
    name: str
    n_cells: int
    edges: np.ndarray  # shape (n_edges, 2), undirected, each pair listed once (i < j)
    positions: np.ndarray  # shape (n_cells, 2), (row, col) grid coordinates

    def adjacency(self) -> np.ndarray:
        A = np.zeros((self.n_cells, self.n_cells), dtype=np.float64)
        A[self.edges[:, 0], self.edges[:, 1]] = 1.0
        A[self.edges[:, 1], self.edges[:, 0]] = 1.0
        return A

    def degree(self) -> np.ndarray:
        return self.adjacency().sum(axis=1)


def grid(rows: int, cols: int, name: str | None = None) -> Layout:
    """A rows x cols grid with 4-neighbour contact. A row of n is grid(1, n)."""
    idx = lambda r, c: r * cols + c  # noqa: E731
    edges = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((idx(r, c), idx(r, c + 1)))
            if r + 1 < rows:
                edges.append((idx(r, c), idx(r + 1, c)))
    positions = np.array([(r, c) for r in range(rows) for c in range(cols)], dtype=np.int64)
    edges_arr = np.array(edges, dtype=np.int64).reshape(-1, 2)
    return Layout(name or f"grid_{rows}x{cols}", rows * cols, edges_arr, positions)


def row(n: int) -> Layout:
    return grid(1, n, name=f"row_{n}")


LAYOUTS = {
    "row_6": lambda: row(6),
    "grid_2x3": lambda: grid(2, 3),
    "row_8": lambda: row(8),
    "grid_2x4": lambda: grid(2, 4),
    "grid_3x4": lambda: grid(3, 4),
}

TRAIN_LAYOUTS = ["row_6", "grid_2x3"]
TEST_LAYOUTS = ["row_8", "grid_2x4", "grid_3x4"]


def get_layout(name: str) -> Layout:
    if name not in LAYOUTS:
        raise KeyError(f"Unknown layout '{name}'. Options: {sorted(LAYOUTS)}")
    return LAYOUTS[name]()
