"""Linear fPCA definite integrals from tabulated basis antiderivatives."""

import numpy as np


def integral(scores, phi_antideriv_table, z_grid, z0, z1):
    """Integrate a score-weighted basis using linearly interpolated antiderivatives.

    A reconstruction mean function is represented as another table row whose
    corresponding score is 1; no unintegrated scalar mean is added.
    """
    scores = np.asarray(scores, dtype=float)
    table = np.asarray(phi_antideriv_table, dtype=float)
    grid = np.asarray(z_grid, dtype=float)
    if grid.ndim != 1 or len(grid) < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("z_grid must be a strictly increasing 1D grid")
    if table.shape != (scores.size, grid.size):
        raise ValueError("antiderivative table must have shape (len(scores), len(z_grid))")
    if not (grid[0] <= z0 <= grid[-1] and grid[0] <= z1 <= grid[-1]):
        raise ValueError("integration endpoints must lie within z_grid")

    at_endpoints = np.stack(
        [np.interp([z0, z1], grid, row) for row in table], axis=0
    )
    return float(scores @ (at_endpoints[:, 1] - at_endpoints[:, 0]))
