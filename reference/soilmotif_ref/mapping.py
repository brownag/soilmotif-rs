"""Piecewise-linear mapping between soil depth and fine-earth mass."""

import numpy as np

from soilmotif_ref.golden import write_golden


def horizon_mass(tops, bottoms, bd, rf):
    """Return horizon fine-earth mass thicknesses in g/cm².

    Depths are in cm, bulk density ``bd`` in g/cm³, and ``rf`` is the
    unitless rock-fragment fraction. No unit conversion is performed.
    """
    thickness = np.asarray(bottoms, dtype=np.float64) - np.asarray(
        tops, dtype=np.float64
    )
    bd = np.asarray(bd, dtype=np.float64)
    rf = np.asarray(rf, dtype=np.float64)
    return thickness * bd * (1.0 - rf)


def _horizons(bounds_z, dm):
    bounds_z = np.asarray(bounds_z, dtype=np.float64)
    dm = np.asarray(dm, dtype=np.float64)
    if bounds_z.ndim != 2 or bounds_z.shape[1] != 2:
        raise ValueError("bounds_z must have shape (horizons, 2)")
    if dm.ndim != 1 or dm.shape[0] != bounds_z.shape[0]:
        raise ValueError("dm must have one value per horizon")
    return bounds_z[:, 0], bounds_z[:, 1], dm


def depth_to_mass(z, bounds_z, dm):
    """Map depth(s) in cm to cumulative mass thickness in g/cm²."""
    tops, bottoms, dm = _horizons(bounds_z, dm)
    thickness = bottoms - tops
    z = np.asarray(z, dtype=np.float64)
    z_max = np.max(bottoms, initial=0.0)
    z_clamped = np.clip(z, 0.0, z_max)
    safe_thickness = np.where(thickness > 0.0, thickness, 1.0)
    fraction = np.clip(
        (z_clamped[..., np.newaxis] - tops) / safe_thickness, 0.0, 1.0
    )
    fraction = np.where(thickness > 0.0, fraction, 0.0)
    return np.sum(fraction * dm, axis=-1)


def mass_to_depth(m, bounds_z, dm, eps=0.0):
    """Map cumulative mass thickness in g/cm² to depth in cm.

    Zero-mass horizons are crossed only when the query is strictly greater
    than their cumulative top mass, matching the SPEC's boundary convention.
    """
    tops, bottoms, dm = _horizons(bounds_z, dm)
    thickness = bottoms - tops
    m = np.asarray(m, dtype=np.float64)
    cumulative_mass = np.concatenate(([0.0], np.cumsum(dm)))
    mass_tops = cumulative_mass[:-1]
    mass_max = cumulative_mass[-1]
    m_clamped = np.clip(m, 0.0, mass_max)
    positive = dm > eps
    safe_dm = np.where(positive, dm, 1.0)
    fraction = np.clip(
        (m_clamped[..., np.newaxis] - mass_tops) / safe_dm, 0.0, 1.0
    )
    fraction = np.where(
        positive,
        fraction,
        (m_clamped[..., np.newaxis] > mass_tops).astype(np.float64),
    )
    return np.sum(thickness * fraction, axis=-1)


def _golden_cases():
    bounds_z = [[0, 10], [10, 20], [20, 30], [30, 40], [40, 50], [50, 60], [60, 60]]
    dm = [12, 12, 0, 15, 15, 15, 0]
    depths = [0, 10, 20, 25, 30, 60, 70]
    masses = [0, 12, 24, 24.01, 39, 69, 70]
    return [
        {
            "name": "rock_layer_depth_mass",
            "spec_ref": "SPEC.md:108",
            "function": "depth_to_mass",
            "inputs": {"z": depths, "bounds_z": bounds_z, "dm": dm},
            "expected": [0, 12, 24, 24, 24, 69, 69],
            "rtol": 1e-12,
            "atol": 0.0,
        },
        {
            "name": "rock_layer_mass_depth",
            "spec_ref": "SPEC.md:108",
            "function": "mass_to_depth",
            "inputs": {"m": masses, "bounds_z": bounds_z, "dm": dm},
            "expected": [0, 10, 20, 30 + 10 * 0.01 / 15, 40, 60, 60],
            "rtol": 1e-12,
            "atol": 0.0,
        },
        {
            "name": "horizon_mass_units",
            "spec_ref": "SPEC.md:105",
            "function": "horizon_mass",
            "inputs": {
                "tops": [0, 10, 20],
                "bottoms": [10, 20, 30],
                "bd": [1.2, 1.2, 1.5],
                "rf": [0, 0, 1],
            },
            "expected": [12, 12, 0],
            "rtol": 1e-12,
            "atol": 0.0,
        },
    ]


if __name__ == "__main__":
    write_golden("mapping", _golden_cases())
