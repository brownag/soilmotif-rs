"""Analytic and numerical checks for SOC stock integration."""

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from soilmotif_ref.golden import load_golden, write_golden
from soilmotif_ref.integrate import (
    _golden_cases,
    _integral_gl4,
    integral_gl4_z,
    stock_fixed_depth_from_mass,
    stock_mass_space,
)
from soilmotif_ref.mapping import horizon_mass
from soilmotif_ref.spline import evaluate, fit


@pytest.mark.parametrize("degree", range(8))
def test_gl4_integrates_monomials_exactly(degree):
    lower, upper = 0.25, 1.75
    expected = (upper ** (degree + 1) - lower ** (degree + 1)) / (degree + 1)
    actual = _integral_gl4(lambda points: points**degree, lower, upper)
    assert actual == pytest.approx(expected, rel=1e-14, abs=0.0)


def test_gl4_stock_splits_at_knot_and_uses_segment_local_offsets():
    bounds = [0, 2, 6]
    soc = [[5, 2, 0.25], [12, -1, 0.5]]
    bd = [[1, 0.2, 0.03], [1.5, 0.1, 0.1]]
    rf = [[0.05, 0.05, 0.01], [0.15, 0.02, 0.01]]
    expected = 0.0
    for segment, (a, b) in enumerate([(0.5, 2.0), (0.0, 3.0)]):
        carbon, density, rock = map(Polynomial, (soc[segment], bd[segment], rf[segment]))
        primitive = (carbon * density * (1.0 - rock)).integ()
        expected += primitive(b) - primitive(a)

    actual = integral_gl4_z(soc, bd, rf, bounds, 0.5, 5.0)
    assert actual == pytest.approx(0.1 * expected, rel=1e-13, abs=0.0)


def test_gl4_stock_clips_fine_earth_fraction_at_nodes():
    soc = [[10, 0, 0], [10, 0, 0]]
    bd = [[1, 0, 0], [1, 0, 0]]
    rf = [[-0.5, 0, 0], [1.5, 0, 0]]
    assert integral_gl4_z(soc, bd, rf, [0, 2, 4], 0, 4) == pytest.approx(2.0)


def test_mass_stock_matches_fine_midpoint_integration():
    segments, bounds, _ = fit([0, 4, 10], [2, 8, 16], [3, 7, 2], 0.1, "unweighted")
    m_a, m_b = 0.7, 14.1
    integral = 0.0
    for left, right in zip(bounds[:-1], bounds[1:], strict=True):
        a, b = max(left, m_a), min(right, m_b)
        edges = np.linspace(a, b, 50_001)
        midpoints = (edges[1:] + edges[:-1]) / 2
        integral += np.dot(evaluate(segments, bounds, midpoints), np.diff(edges))

    assert stock_mass_space(segments, bounds, m_a, m_b) == pytest.approx(
        0.1 * integral, rel=1e-9, abs=0.0,
    )


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [(-5, 2, 2.0), (8, 20, 2.0), (10, 20, 0.0), (5, 5, 0.0), (8, 2, 0.0), (-5, -2, 0.0)],
)
def test_stock_limits_and_padding(a, b, expected):
    padding = [np.nan, np.nan, np.nan]
    soc = [[10, 0, 0], padding]
    bd = [[2, 0, 0], padding]
    rf = [[0.5, 0, 0], padding]
    edges = [0, 10, 10]
    mapping_bounds = [[0, 10], [10, 10]]
    dm = [10, 0]

    actual = [
        stock_mass_space(soc, edges, a, b),
        stock_fixed_depth_from_mass(soc, edges, mapping_bounds, dm, a, b),
        integral_gl4_z(soc, bd, rf, edges, a, b),
    ]
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)


def test_spec_claim_fixed_depth_stock_at_rock_barrier():
    """SPEC.md:108: “an interior 10 cm pure-rock layer” at mass 24 g/cm²."""
    bounds_z = [[0, 10], [10, 20], [20, 30], [30, 40], [40, 50], [50, 60], [60, 60]]
    dm = [12, 12, 0, 15, 15, 15, 0]
    segments_m = [[10, 0, 0], [20, 0, 0]]
    bounds_m = [0, 33, 69]

    assert stock_fixed_depth_from_mass(segments_m, bounds_m, bounds_z, dm, 20, 30) == 0.0
    assert stock_fixed_depth_from_mass(segments_m, bounds_m, bounds_z, dm, 21, 29) == 0.0
    # Depths 15 and 40 map to masses 18 and 39, crossing the independent knot at 33.
    assert stock_fixed_depth_from_mass(
        segments_m, bounds_m, bounds_z, dm, 15, 40,
    ) == pytest.approx(0.1 * (15 * 10 + 6 * 20), rel=1e-14, abs=0.0)


def test_all_rock_profile_has_zero_stock():
    soc = [[10, 0, 0]]
    bd = [[2, 0, 0]]
    rf = [[1, 0, 0]]
    dm = [0]
    assert stock_mass_space(soc, [0, 0], 0, 10) == 0.0
    assert stock_fixed_depth_from_mass(soc, [0, 0], [[0, 10]], dm, 0, 20) == 0.0
    assert integral_gl4_z(soc, bd, rf, [0, 10], 0, 20) == 0.0


@pytest.mark.parametrize(
    ("space", "fidelity", "lam", "drift_direction"),
    [
        ("depth", "unweighted", 0.0, -1),
        ("mass", "unweighted", 0.0, 0),
        ("mass", "unweighted", 0.1, 1),
        ("mass", "mass_weighted", 0.1, 0),
        ("mass", "mass_weighted", 1.0, 0),
    ],
)
def test_spec_claim_figure_51_stock_drift(space, fidelity, lam, drift_direction):
    """SPEC.md:91: “mass-weighted m-space splines conserve total stock to machine precision”.

    Use aqp::jacobs2000 pedon 92-1's seven horizons down to 213 cm. Synthetic
    SOC declines as bulk density and rock fragments increase with depth.
    """
    depth = np.array([0, 18, 43, 79, 130, 153, 156, 213], dtype=np.float64)
    soc = [30, 20, 12, 8, 5, 4, 3]
    bd = [1.10, 1.25, 1.35, 1.45, 1.55, 1.60, 1.65]
    rf = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14]
    dm = horizon_mass(depth[:-1], depth[1:], bd, rf)
    observed = 0.1 * np.dot(dm, soc)
    assert observed == pytest.approx(269.457, rel=1e-14, abs=0.0)

    if space == "depth":
        soc_segments, bd_segments, rf_segments = (
            fit(depth[:-1], depth[1:], means, lam, fidelity)[0] for means in (soc, bd, rf)
        )
        actual = integral_gl4_z(soc_segments, bd_segments, rf_segments, depth, depth[0], depth[-1])
    else:
        mass = np.r_[0.0, np.cumsum(dm)]
        weights = dm if fidelity == "mass_weighted" else None
        segments, bounds, _ = fit(mass[:-1], mass[1:], soc, lam, fidelity, weights=weights)
        actual = stock_mass_space(segments, bounds, mass[0], mass[-1])

    if drift_direction:
        assert drift_direction * (actual - observed) > 0.5
    else:
        assert actual == pytest.approx(observed, rel=1e-12, abs=0.0)


def test_golden_current(tmp_path):
    generated = write_golden("integrate", _golden_cases(), path=tmp_path / "integrate.json")
    assert generated == load_golden("integrate")
