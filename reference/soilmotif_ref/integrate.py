"""Float64 SOC stock integration over piecewise-quadratic soil profiles."""

from collections.abc import Callable

import numpy as np
from numpy.polynomial.polynomial import polyval
from numpy.typing import ArrayLike, NDArray

from .golden import write_golden
from .mapping import depth_to_mass
from .spline import segment_integral

_STOCK_SCALE = 0.1
_GL4_NODES = np.array([
    -0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526,
])
_GL4_WEIGHTS = np.array([
    0.3478548451374539, 0.6521451548625461, 0.6521451548625461, 0.3478548451374539,
])


def _local_intersections(bounds, a, b):
    bounds = np.asarray(bounds, dtype=np.float64)
    if bounds.ndim != 1 or bounds.size == 0 or not np.all(np.isfinite(bounds)):
        raise ValueError("bounds must be a nonempty vector of finite segment edges")
    widths = np.diff(bounds)
    if np.any(widths < 0):
        raise ValueError("segment edges must be nondecreasing")
    tops = bounds[:-1]
    lower = np.clip(a - tops, 0.0, widths)
    upper = np.maximum(lower, np.clip(b - tops, 0.0, widths))
    return lower, upper


def _coefficients(segments, count):
    segments = np.asarray(segments, dtype=np.float64)
    if segments.shape != (count, 3):
        raise ValueError("expected one (c0, c1, c2) coefficient row per segment")
    return segments


def _integral_gl4(
    integrand: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    lower: float,
    upper: float,
) -> np.float64:
    half_width = (upper - lower) / 2
    nodes = lower + half_width * (1.0 + _GL4_NODES)
    return half_width * np.dot(_GL4_WEIGHTS, integrand(nodes))


def stock_mass_space(
    segments_m: ArrayLike, bounds_m: ArrayLike, m_a: float, m_b: float,
) -> np.float64:
    """Integrate SOC (g C/kg) over cumulative fine-earth mass (g/cm²).

    Coefficients are local to each segment's top, with both end edges included
    in ``bounds_m``. Repeated edges and intervals outside the domain add no
    stock. Multiply the raw integral by 0.1 to return Mg C/ha.
    """
    lower, upper = _local_intersections(bounds_m, m_a, m_b)
    segments = _coefficients(segments_m, lower.size)
    active = upper > lower
    total = np.float64(0.0)
    for segment, a, b in zip(segments[active], lower[active], upper[active], strict=True):
        total += segment_integral(segment, a, b)
    return _STOCK_SCALE * total


def stock_fixed_depth_from_mass(
    segments_m: ArrayLike,
    bounds_m: ArrayLike,
    bounds_z: ArrayLike,
    dm: ArrayLike,
    z_a: float,
    z_b: float,
) -> np.float64:
    """Return Mg C/ha for a depth interval in cm using a mass-space SOC spline.

    ``bounds_z`` contains one top/bottom pair per mapping horizon, with its
    mass thickness ``dm`` in g/cm². The mapped interval uses ``bounds_m`` in
    g/cm² and local SOC coefficients in g C/kg at each mass segment's top.
    The mass-space integration applies the 0.1 unit conversion.
    """
    m_a, m_b = depth_to_mass([z_a, z_b], bounds_z, dm)
    return stock_mass_space(segments_m, bounds_m, m_a, m_b)


def integral_gl4_z(
    soc_segments_z: ArrayLike,
    bd_segments_z: ArrayLike,
    rf_segments_z: ArrayLike,
    bounds_z: ArrayLike,
    z_a: float,
    z_b: float,
) -> np.float64:
    """Integrate SOC × BD × clipped(1 − RF) by GL4 on each depth segment.

    SOC is in g C/kg, BD in g/cm³, and RF is a fraction. Depths are in cm.
    Each property has one coefficient row per interval of the shared edges
    ``bounds_z``, using offsets from the original segment top. Repeated edges
    and intervals outside the domain add no stock. Multiply the raw integral
    by 0.1 to return Mg C/ha.
    """
    lower, upper = _local_intersections(bounds_z, z_a, z_b)
    coefficients = np.stack([
        _coefficients(segments, lower.size)
        for segments in (soc_segments_z, bd_segments_z, rf_segments_z)
    ], axis=-1)
    active = upper > lower
    total = np.float64(0.0)
    for segment, a, b in zip(coefficients[active], lower[active], upper[active], strict=True):
        def product(local_depth):
            soc, bd, rf = polyval(local_depth, segment)
            return soc * bd * np.clip(1.0 - rf, 0.0, 1.0)

        total += _integral_gl4(product, a, b)
    return _STOCK_SCALE * total


def _golden_cases():
    mass_spline = {
        "segments_m": [[12, -1, 0.1], [8, 0.5, -0.04], [99, 99, 99]],
        "bounds_m": [0, 5, 12, 12],
    }
    depth_mapping = {
        **mass_spline,
        "bounds_z": [[0, 5], [5, 8], [8, 14], [14, 14]],
        "dm": [4, 0, 8, 0],
    }
    depth_splines = {
        "soc_segments_z": [[12, -1, 0.1], [8, 0.5, -0.04], [99, 99, 99]],
        "bd_segments_z": [[1, 0.04, 0.002], [1.5, 0.03, 0.001], [99, 99, 99]],
        "rf_segments_z": [[0.1, 0.02, 0.001], [0.2, 0.01, -0.001], [99, 99, 99]],
        "bounds_z": [0, 5, 14, 14],
    }
    cases = []
    for name, spec_ref, function, inputs in (
        ("mass_partial", "SPEC.md:55", stock_mass_space, {**mass_spline, "m_a": 2, "m_b": 10}),
        ("mass_below_bedrock", "SPEC.md:203", stock_mass_space,
         {**mass_spline, "m_a": 12, "m_b": 20}),
        ("fixed_depth_partial", "SPEC.md:101", stock_fixed_depth_from_mass,
         {**depth_mapping, "z_a": 2, "z_b": 12}),
        ("fixed_depth_pure_rock", "SPEC.md:108", stock_fixed_depth_from_mass,
         {**depth_mapping, "z_a": 5, "z_b": 8}),
        ("gl4_partial", "SPEC.md:56", integral_gl4_z, {**depth_splines, "z_a": 2, "z_b": 12}),
        ("gl4_below_bedrock", "SPEC.md:203", integral_gl4_z,
         {**depth_splines, "z_a": 14, "z_b": 20}),
    ):
        cases.append({
            "name": name,
            "spec_ref": spec_ref,
            "function": function.__name__,
            "inputs": inputs,
            "expected": function(**inputs),
            "rtol": 1e-12,
            "atol": 1e-12,
        })
    return cases


if __name__ == "__main__":
    write_golden("integrate", _golden_cases())
