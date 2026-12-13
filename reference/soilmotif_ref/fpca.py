"""Linear fPCA definite integrals from tabulated basis antiderivatives."""

import numpy as np
from soilmotif_ref.golden import write_golden


def integral(scores, phi_antideriv_table, z_grid, z0, z1):
    """Integrate a score-weighted basis using linearly interpolated antiderivatives.

    A reconstruction mean function is represented as another table row whose
    corresponding score is 1; no unintegrated scalar mean is added.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1:
        raise ValueError("scores must be a 1D array")
    table = np.asarray(phi_antideriv_table, dtype=float)
    grid = np.asarray(z_grid, dtype=float)
    if grid.ndim != 1 or len(grid) < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("z_grid must be a strictly increasing 1D grid")
    if table.shape != (scores.size, grid.size):
        raise ValueError("antiderivative table must have shape (len(scores), len(z_grid))")
    if not (grid[0] <= z0 <= grid[-1] and grid[0] <= z1 <= grid[-1]):
        raise ValueError("integration endpoints must lie within z_grid")
    if scores.size == 0:
        return 0.0

    at_endpoints = np.stack(
        [np.interp([z0, z1], grid, row) for row in table], axis=0
    )
    return float(scores @ (at_endpoints[:, 1] - at_endpoints[:, 0]))


def golden_cases():
    """Return the cases shared by the generator and golden-current test."""
    cases = []
    for name, scores, table, grid, z0, z1 in (
        ("linear_antiderivatives", [2.0, -0.5], [[0.0, 1.0], [0.0, 0.5]], [0.0, 1.0], 0.2, 0.8),
        ("zero_length", [1.0], [[0.0, 1.0]], [0.0, 1.0], 0.4, 0.4),
    ):
        inputs = {
            "scores": scores,
            "phi_antideriv_table": table,
            "z_grid": grid,
            "z0": z0,
            "z1": z1,
        }
        cases.append(
            {
                "name": name,
                "spec_ref": "planning/SPEC.md:129",
                "function": "integral",
                "inputs": inputs,
                "expected": integral(**inputs),
                "rtol": 1e-12,
                "atol": 1e-14,
            }
        )
    return cases


if __name__ == "__main__":
    write_golden("fpca", golden_cases())
