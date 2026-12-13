import numpy as np

from soilmotif_ref import golden
from soilmotif_ref import motif


def test_evaluate_scalar_and_array():
    assert motif.evaluate(2.0, [1.0], [], []) == 1.0
    np.testing.assert_allclose(
        motif.evaluate(np.array([-100.0, 0.0, 100.0]), [2.0, 8.0], [0.0], [0.5]),
        [2.0 + 6.0 * motif._sigmoid(-50.0),
         5.0,
         2.0 + 6.0 * motif._sigmoid(50.0)],
        rtol=0.0,
        atol=1e-15,
    )


def test_large_inverse_width_approaches_step_means():
    z = np.array([0.0, 3.99, 4.01, 8.0, 10.01, 12.0])
    actual = motif.evaluate(z, [2.0, 7.0, 3.0], [4.0, 10.0], [1e6, 1e6])
    np.testing.assert_allclose(actual, [2.0, 2.0, 7.0, 7.0, 3.0, 3.0], atol=1e-12)


def test_softplus_integral_matches_finely_subdivided_gl3():
    vals, bounds, widths = [1.5, 5.0, 2.0], [3.0, 8.0], [0.35, 0.25]
    z0, z1 = 0.0, 11.0
    # Keep all arguments in the unclipped range, and subdivide each GL3 piece
    # in the test rather than adding a subdivision option to the implementation.
    assert np.max(np.abs((np.linspace(z0, z1, 1001)[:, None] - bounds) * widths)) < 20.0
    edges = np.unique(np.concatenate(([z0, z1], bounds)))
    edges = edges[(edges >= z0) & (edges <= z1)]
    numerical = 0.0
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        subdivisions = np.linspace(left, right, 101)
        numerical += sum(
            motif.integral_split_gl3(a, b, vals, bounds, widths)
            for a, b in zip(subdivisions[:-1], subdivisions[1:], strict=True)
        )
    exact = motif.integral(z0, z1, vals, bounds, widths)
    assert abs(exact - numerical) / abs(exact) <= 1e-9


def test_clamped_constant_tail_integral_is_analytic():
    boundary, width = 2.0, 0.5
    vals, bounds, widths = [0.0, 1.0], [boundary], [width]
    lower, upper = boundary - 20.0 / width, boundary + 20.0 / width
    low_rate = float(motif._sigmoid(-20.0))
    high_rate = float(motif._sigmoid(20.0))

    # Entirely in each constant tail.
    np.testing.assert_allclose(
        motif.integral(lower - 8.0, lower - 2.0, vals, bounds, widths),
        low_rate * 6.0,
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        motif.integral(upper + 2.0, upper + 8.0, vals, bounds, widths),
        high_rate * 6.0,
        rtol=1e-14,
    )
    # Crossing a clamp point combines the softplus section and linear tail.
    crossing = motif.integral(upper - 4.0, upper + 6.0, vals, bounds, widths)
    expected = (
        np.logaddexp(0.0, 20.0) - np.logaddexp(0.0, 18.0)
        + high_rate * 3.0
    ) / width
    np.testing.assert_allclose(crossing, expected, rtol=1e-14, atol=1e-14)


def test_extreme_depth_and_step_width_are_finite():
    z = np.array([-1e100, -1e6, 1e6, 1e100])
    values = motif.evaluate(z, [1.0, 4.0, 2.0], [0.0, 10.0], [1e6, 1e6])
    area = motif.integral(-1e100, 1e100, [1.0, 4.0, 2.0], [0.0, 10.0], [1e6, 1e6])
    assert np.all(np.isfinite(values))
    assert np.isfinite(area)


def test_golden_current(tmp_path, monkeypatch):
    data = motif._golden_cases()
    committed = golden.load_golden("motif")
    monkeypatch.setattr(golden, "_GOLDEN_DIR", tmp_path)
    assert golden.write_golden("motif", data) == committed
