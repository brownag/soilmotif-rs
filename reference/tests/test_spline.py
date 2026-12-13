import numpy as np
import pytest

from soilmotif_ref.golden import load_golden, write_golden
from soilmotif_ref.spline import _golden_cases, evaluate, fit, segment_integral


TOPS = [0, 4, 10]
BOTTOMS = [2, 8, 16]
MEANS = [3, 7, 2]
WIDTHS = np.subtract(BOTTOMS, TOPS)
GAP_INDICES = [1, 3]
HORIZON_INDICES = [0, 2, 4]


def _join_residuals(segments, bounds):
    c0, c1, c2 = segments[:-1].T
    widths = np.diff(bounds)[:-1]
    value_residuals = c0 + widths * (c1 + widths * c2) - segments[1:, 0]
    slope_residuals = c1 + 2 * widths * c2 - segments[1:, 1]
    return value_residuals, slope_residuals


def _sampled_means(segments):
    return np.array(
        [
            segment_integral(segments[index], 0, width) / width
            for index, width in zip(HORIZON_INDICES, WIDTHS)
        ]
    )


@pytest.mark.parametrize(
    "case", load_golden("mpspline_parity")["cases"], ids=lambda case: case["name"]
)
def test_unweighted_matches_py_mpspline(case):
    # py-mpspline uses R_py = 6*R_gap: the geometric diagonal is /3
    # (not the printed /2 in SPEC.md:67,95), and lambda is unchanged.
    inputs = case["inputs"]
    horizons = inputs["horizons"]
    segments, bounds, means = fit(
        [horizon["top_cm"] for horizon in horizons],
        [horizon["bottom_cm"] for horizon in horizons],
        [horizon["mean"] for horizon in horizons],
        inputs["lam"],
        "unweighted",
    )
    expected = case["expected"]
    tolerances = {"rtol": case["rtol"], "atol": case["atol"]}
    np.testing.assert_allclose(means, expected["fitted_horizon_means"], **tolerances)
    np.testing.assert_allclose(
        evaluate(segments, bounds, expected["midpoint_depths_cm"]),
        expected["predictions_at_midpoints"],
        **tolerances,
    )
    assert len(segments) == len(horizons)
    for residuals in _join_residuals(segments, bounds):
        np.testing.assert_allclose(residuals, 0, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("fidelity", "weights"), [("unweighted", None), ("mass_weighted", [1, 3, 8])]
)
def test_linear_gaps_and_natural_endpoints(fidelity, weights):
    segments, bounds, means = fit(TOPS, BOTTOMS, MEANS, 0.1, fidelity, weights)
    np.testing.assert_array_equal(bounds, [0, 2, 4, 8, 10, 16])
    assert segments.shape == (5, 3)
    np.testing.assert_array_equal(segments[GAP_INDICES, 2], 0)
    assert segments[0, 1] == 0
    assert abs(segments[-1, 1] + 2 * WIDTHS[-1] * segments[-1, 2]) <= 1e-12
    for residuals in _join_residuals(segments, bounds):
        np.testing.assert_allclose(residuals, 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_sampled_means(segments), means, rtol=0, atol=1e-12)
    if weights is not None:
        np.testing.assert_allclose(weights @ means, np.dot(weights, MEANS), rtol=1e-12, atol=0)


def test_spec_claim_gap_residuals():
    """SPEC.md:70: “verified to C^0 error 3.55e-15 and exact machine-zero C^1 and
    horizon-mean residuals”.
    """
    segments, bounds, means = fit(TOPS, BOTTOMS, MEANS, 0, "unweighted")
    value_residuals, slope_residuals = _join_residuals(segments, bounds)
    eps = np.finfo(np.float64).eps
    np.testing.assert_allclose(value_residuals, 0, rtol=0, atol=3.55e-15)
    np.testing.assert_allclose(slope_residuals, 0, rtol=0, atol=eps)
    np.testing.assert_array_equal(means, MEANS)
    # Allow roundoff from evaluating the cubic primitive and dividing by width.
    np.testing.assert_allclose(_sampled_means(segments), MEANS, rtol=4 * eps, atol=0)


@pytest.mark.parametrize("lam", [0.0, 0.1, 1.0, 10.0])
def test_mass_weighted_stock_conservation(lam):
    observed_stock = WIDTHS @ MEANS
    segments, _, means = fit(TOPS, BOTTOMS, MEANS, lam, "mass_weighted", WIDTHS)
    np.testing.assert_allclose(WIDTHS @ means, observed_stock, rtol=1e-12, atol=0)
    np.testing.assert_allclose(WIDTHS @ _sampled_means(segments), observed_stock, rtol=1e-12, atol=0)


@pytest.mark.parametrize("lam", [0.0, 0.1, 1.0])
def test_spec_claim_mass_weighted_stock_drift(lam):
    """SPEC.md:95: “verified to ≤ 2.84e-14 across λ = 0.0, 0.1, and 1.0”."""
    segments, _, means = fit(TOPS, BOTTOMS, MEANS, lam, "mass_weighted", WIDTHS)
    observed_stock = WIDTHS @ MEANS
    assert abs(WIDTHS @ means - observed_stock) <= 2.84e-14
    assert abs(WIDTHS @ _sampled_means(segments) - observed_stock) <= 2.84e-14


def test_spec_claim_unweighted_stock_drift():
    """SPEC.md:72: “leaking total profile mass whenever horizon thicknesses differ”."""
    _, _, means = fit(TOPS, BOTTOMS, MEANS, 0.1, "unweighted")
    np.testing.assert_allclose(means.sum(), sum(MEANS), rtol=1e-12, atol=0)
    assert not np.isclose(WIDTHS @ means, WIDTHS @ MEANS, rtol=1e-12, atol=0)


def test_single_horizon_and_evaluation_endpoints():
    segments, bounds, means = fit([2], [8], [4], 0.1, "mass_weighted", [5])
    np.testing.assert_array_equal(segments, [[4, 0, 0]])
    np.testing.assert_array_equal(bounds, [2, 8])
    np.testing.assert_array_equal(means, [4])
    np.testing.assert_array_equal(evaluate(segments, bounds, [[2, 3], [7, 8]]), [[4, 4], [4, 4]])
    assert evaluate(segments, bounds, 8) == 4
    with pytest.raises(ValueError, match="within the fitted bounds"):
        evaluate(segments, bounds, 9)


def test_segment_integral_uses_local_offsets():
    assert segment_integral([1, 2, 3], 1, 2) == 11


@pytest.mark.parametrize(
    "overrides",
    [
        {"bottoms": [2, 8]},
        {"bottoms": [2, 4, 16]},
        {"bottoms": [5, 8, 16]},
        {"means": [3, np.nan, 2]},
        {"lam": -1},
        {"fidelity": "unknown"},
        {"fidelity": "mass_weighted"},
        {"fidelity": "mass_weighted", "weights": [2, 0, 6]},
    ],
)
def test_fit_rejects_invalid_inputs(overrides):
    inputs = dict(tops=TOPS, bottoms=BOTTOMS, means=MEANS, lam=0, fidelity="unweighted")
    with pytest.raises(ValueError):
        fit(**(inputs | overrides))


def test_golden_current(tmp_path):
    regenerated = write_golden("spline", _golden_cases(), path=tmp_path / "spline.json")
    assert regenerated == load_golden("spline")
