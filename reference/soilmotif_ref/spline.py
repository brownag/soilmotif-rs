"""Float64 equal-area quadratic splines with linear bridges across gaps."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .golden import write_golden


def fit(
    tops: ArrayLike,
    bottoms: ArrayLike,
    means: ArrayLike,
    lam: float,
    fidelity: str,
    weights: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return local quadratic coefficients, all segment edges, and sampled-horizon means.

    Tops and bottoms use the fitting coordinate (depth or cumulative mass).
    MassWeighted requires positive sampled-horizon mass thicknesses (use
    horizon widths for thickness weighting in depth space). Gaps affect the
    geometry but have no observed mean or fidelity weight.
    """
    tops = np.asarray(tops, dtype=np.float64)
    bottoms = np.asarray(bottoms, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    if tops.ndim != 1 or tops.size == 0 or bottoms.shape != tops.shape or means.shape != tops.shape:
        raise ValueError("tops, bottoms, and means must be nonempty matching vectors")
    if not all(np.isfinite(values).all() for values in (tops, bottoms, means)):
        raise ValueError("tops, bottoms, and means must be finite")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and nonnegative")

    widths = bottoms - tops
    gaps = tops[1:] - bottoms[:-1]
    if np.any(widths <= 0) or np.any(gaps < 0):
        raise ValueError("horizons must have positive widths and be ordered without overlap")

    n = tops.size
    if fidelity == "unweighted":
        alpha = np.full(n, lam * n, dtype=np.float64)
    elif fidelity == "mass_weighted":
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != tops.shape or not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("mass_weighted requires one finite positive weight per horizon")
        alpha = lam * weights.sum() / weights
    else:
        raise ValueError(f"unknown spline fidelity: {fidelity!r}")

    slopes = np.zeros(n + 1, dtype=np.float64)
    if n > 1:
        # Match f(v_k) + gap[k]*s[k+1] to f(u_{k+1}) using SPEC.md:69.
        # Continuity gives /3 in both modes; the printed diagonals in
        # SPEC.md:67,95 give /2. py-mpspline's R is six times this geometric
        # matrix and its lambda uses the same scaling as this fit.
        diagonal = (widths[:-1] + widths[1:]) / 3 + gaps + alpha[:-1] + alpha[1:]
        off_diagonal = widths[1:-1] / 6 - alpha[1:-1]
        rhs = np.diff(means)

        for row, off in enumerate(off_diagonal):
            factor = off / diagonal[row]
            diagonal[row + 1] -= factor * off
            rhs[row + 1] -= factor * rhs[row]
        slopes[n - 1] = rhs[-1] / diagonal[-1]
        for row in range(n - 3, -1, -1):
            slopes[row + 1] = (rhs[row] - off_diagonal[row] * slopes[row + 2]) / diagonal[row]

    slope_changes = np.diff(slopes)
    smoothed_means = means + alpha * slope_changes
    horizon_intercepts = smoothed_means - widths / 6 * (2 * slopes[:-1] + slopes[1:])
    horizon_quadratics = slope_changes / (2 * widths)

    segments = []
    bounds = [tops[0]]
    for i, width in enumerate(widths):
        segments.append((horizon_intercepts[i], slopes[i], horizon_quadratics[i]))
        bounds.append(bottoms[i])
        if i < n - 1 and gaps[i] > 0:
            # The bridge starts at v_i, so its intercept is the value of
            # the left horizon at its bottom (f(v_i) in original image 42).
            bridge_start = horizon_intercepts[i] + width * (
                slopes[i] + width * horizon_quadratics[i]
            )
            segments.append((bridge_start, slopes[i + 1], 0.0))
            bounds.append(tops[i + 1])
    return np.asarray(segments), np.asarray(bounds), smoothed_means


def evaluate(
    segments: ArrayLike, bounds: ArrayLike, z: ArrayLike
) -> np.float64 | NDArray[np.float64]:
    """Evaluate a fit at scalar or array coordinates within its closed domain."""
    segments = np.asarray(segments, dtype=np.float64)
    bounds = np.asarray(bounds, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if np.any(~np.isfinite(z) | (z < bounds[0]) | (z > bounds[-1])):
        raise ValueError("evaluation coordinates must be finite and within the fitted bounds")
    indices = np.searchsorted(bounds[1:-1], z, side="right")
    local_depth = z - bounds[indices]
    c0, c1, c2 = np.moveaxis(segments[indices], -1, 0)
    return c0 + local_depth * (c1 + local_depth * c2)


def segment_integral(segment: ArrayLike, d0: float, d1: float) -> np.float64:
    """Integrate one quadratic between offsets from that segment's top."""
    c0, c1, c2 = np.asarray(segment, dtype=np.float64)
    upper = d1 * (c0 + d1 * (c1 / 2 + d1 * c2 / 3))
    lower = d0 * (c0 + d0 * (c1 / 2 + d0 * c2 / 3))
    return upper - lower


def _golden_cases():
    cases = []
    for name, spec_ref, tops, lam, fidelity, weights in (
        ("contiguous_unweighted", "SPEC.md:66", [0, 2, 8], 0.1, "unweighted", None),
        ("gapped_unweighted", "SPEC.md:70", [0, 4, 10], 0.0, "unweighted", None),
        ("gapped_mass_weighted", "SPEC.md:95", [0, 4, 10], 1.0, "mass_weighted", [2, 4, 6]),
    ):
        inputs = {
            "tops": tops,
            "bottoms": [2, 8, 16],
            "means": [3, 7, 2],
            "lam": lam,
            "fidelity": fidelity,
            "weights": weights,
        }
        segments, bounds, means = fit(**inputs)
        cases.append(
            {
                "name": name,
                "spec_ref": spec_ref,
                "function": "fit",
                "inputs": inputs,
                "expected": {"segments": segments, "bounds": bounds, "smoothed_means": means},
                "rtol": 1e-12,
                "atol": 1e-12,
            }
        )
    return cases


if __name__ == "__main__":
    write_golden("spline", _golden_cases())
