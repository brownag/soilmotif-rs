"""Tests for depth↔mass coordinate mapping."""

import numpy as np

from soilmotif_ref.golden import load_golden, write_golden
from soilmotif_ref.mapping import (
    _golden_cases,
    depth_to_mass,
    horizon_mass,
    mass_to_depth,
)


BOUNDS_Z = np.array(
    [[0, 10], [10, 20], [20, 30], [30, 40], [40, 50], [50, 60], [60, 60]],
    dtype=np.float64,
)
DM = np.array([12, 12, 0, 15, 15, 15, 0], dtype=np.float64)


def test_horizon_mass_uses_documented_units():
    """Depth is cm, bd is g/cm³, rf is unitless, and output is g/cm²."""
    np.testing.assert_array_equal(
        horizon_mass([0, 10, 20], [10, 20, 30], [1.2, 1.2, 1.5], [0, 0, 1]),
        [12, 12, 0],
    )


def test_depth_mass_round_trip_and_monotonicity():
    depths = np.array([0, 5, 10, 15, 20, 30, 35, 45, 60], dtype=np.float64)
    masses = depth_to_mass(depths, BOUNDS_Z, DM)
    assert np.all(np.diff(masses) >= 0)
    non_rock = np.array([0, 5, 10, 15, 20, 35, 45, 60], dtype=np.float64)
    np.testing.assert_allclose(
        depth_to_mass(mass_to_depth(depth_to_mass(non_rock, BOUNDS_Z, DM), BOUNDS_Z, DM), BOUNDS_Z, DM),
        depth_to_mass(non_rock, BOUNDS_Z, DM),
        rtol=0,
        atol=1e-12,
    )


def test_spec_claim_rock_barrier_and_padded_bedrock():
    """SPEC.md:108: a 20–30 cm pure-rock horizon jumps at mass 24; total mass is 69."""
    np.testing.assert_allclose(mass_to_depth([24.0, 24.01], BOUNDS_Z, DM), [20.0, 30.006666666666668], rtol=0, atol=1e-12)
    np.testing.assert_allclose(mass_to_depth(69.0, BOUNDS_Z, DM), 60.0)
    np.testing.assert_allclose(mass_to_depth(70.0, BOUNDS_Z, DM), 60.0)
    np.testing.assert_allclose(depth_to_mass([20, 25, 30, 60], BOUNDS_Z, DM), [24, 24, 24, 69])


def test_all_rock_all_padding_and_shallow_bedrock_are_finite():
    all_rock_bounds = [[0, 10], [10, 20]]
    all_rock_dm = [0, 0]
    all_padding_bounds = [[0, 0], [0, 0]]
    all_padding_dm = [0, 0]
    shallow_bounds = [[0, 10], [10, 10], [10, 10]]
    shallow_dm = [12, 0, 0]
    for bounds, dm in (
        (all_rock_bounds, all_rock_dm),
        (all_padding_bounds, all_padding_dm),
        (shallow_bounds, shallow_dm),
    ):
        mapped_mass = depth_to_mass([-10, 0, 5, 100], bounds, dm)
        mapped_depth = mass_to_depth([-1, 0, 1, 100], bounds, dm)
        assert np.all(np.isfinite(mapped_mass))
        assert np.all(np.isfinite(mapped_depth))


def test_empty_horizon_profile_maps_to_zero():
    bounds = np.empty((0, 2), dtype=np.float64)
    dm = np.empty(0, dtype=np.float64)
    np.testing.assert_array_equal(depth_to_mass([0, 1], bounds, dm), [0, 0])
    np.testing.assert_array_equal(mass_to_depth([0, 1], bounds, dm), [0, 0])


def test_golden_current(tmp_path):
    generated = write_golden("mapping", _golden_cases(), path=tmp_path / "mapping.json")
    assert generated == load_golden("mapping")
