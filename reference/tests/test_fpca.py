import numpy as np
import pytest

from soilmotif_ref import golden
from soilmotif_ref.fpca import golden_cases, integral


def _cumulative_trapezoid(values, grid):
    return np.concatenate(([0.0], np.cumsum((values[:-1] + values[1:]) * np.diff(grid) / 2)))


def test_integral_matches_independent_quadrature_with_mean_row():
    grid = np.linspace(0, 1, 32769)
    basis = np.polynomial.legendre.legvander(2 * grid - 1, 2) * np.sqrt(
        2 * np.arange(3) + 1
    )
    mean = 1.25 + 0.5 * grid
    functions = np.vstack((mean, basis.T))
    table = np.vstack([_cumulative_trapezoid(row, grid) for row in functions])
    scores = np.array([1.0, 0.4, -0.2, 0.1])
    z0, z1 = 0.13, 0.87

    actual = integral(scores, table, grid, z0, z1)
    dense = np.linspace(z0, z1, 200001)
    reconstructed = scores[0] * (1.25 + 0.5 * dense)
    reconstructed += scores[1:] @ (
        np.polynomial.legendre.legvander(2 * dense - 1, 2).T
        * np.sqrt(2 * np.arange(3) + 1)[:, None]
    )
    expected = np.trapezoid(reconstructed, dense)
    assert abs(actual - expected) <= 1e-9
    assert abs(integral(scores, table, grid, z1, z0) + actual) <= 1e-12
    assert integral(scores, table, grid, z0, z0) == 0.0


def test_golden_current():
    cases = golden_cases()
    assert golden.load_golden("fpca")["cases"] == cases
    for case in cases:
        actual = integral(**case["inputs"])
        np.testing.assert_allclose(actual, case["expected"], rtol=case["rtol"], atol=case["atol"])


def test_empty_scores_and_non_1d_scores():
    grid = [0.0, 1.0]
    assert integral([], np.empty((0, 2)), grid, 0.2, 0.8) == 0.0
    with pytest.raises(ValueError, match="1D"):
        integral([[1.0]], [[0.0, 1.0]], grid, 0.2, 0.8)
