"""Sigmoid-staircase motif reference functions."""

import numpy as np

from soilmotif_ref.golden import write_golden

_GL3_NODES = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)])
_GL3_WEIGHTS = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])


def _parameters(vals, bounds, inv_sigma):
    vals = np.asarray(vals, dtype=np.float64)
    bounds = np.asarray(bounds, dtype=np.float64)
    inv_sigma = np.asarray(inv_sigma, dtype=np.float64)
    if vals.ndim != 1 or bounds.ndim != 1 or inv_sigma.ndim != 1:
        raise ValueError("vals, bounds, and inv_sigma must be one-dimensional")
    if vals.size != bounds.size + 1 or bounds.size != inv_sigma.size:
        raise ValueError("expected one more value than boundaries and inverse widths")
    if (not np.all(np.isfinite(vals)) or not np.all(np.isfinite(bounds))
            or not np.all(np.isfinite(inv_sigma)) or np.any(inv_sigma < 0)):
        raise ValueError("motif parameters must be finite and inv_sigma nonnegative")
    if np.any(np.diff(bounds) < 0):
        raise ValueError("bounds must be nondecreasing")
    return vals, bounds, inv_sigma


def _sigmoid(x):
    x = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x))


def evaluate(z, vals, bounds, inv_sigma):
    """Evaluate the shared-boundary sigmoid staircase."""
    vals, bounds, inv_sigma = _parameters(vals, bounds, inv_sigma)
    z = np.asarray(z, dtype=np.float64)
    if not np.all(np.isfinite(z)):
        raise ValueError("z must contain only finite values")
    result = np.full_like(z, vals[0], dtype=np.float64)
    for k, (boundary, width) in enumerate(zip(bounds, inv_sigma, strict=True)):
        result += (vals[k + 1] - vals[k]) * _sigmoid((z - boundary) * width)
    return result.item() if result.ndim == 0 else result


def _clamped_sigmoid_primitive(x):
    """Primitive in x-space, with constant sigmoid tails beyond ±20."""
    lower = np.logaddexp(0.0, -20.0)
    upper = np.logaddexp(0.0, 20.0)
    return np.where(
        x < -20.0,
        lower + _sigmoid(-20.0) * (x + 20.0),
        np.where(
            x > 20.0,
            upper + _sigmoid(20.0) * (x - 20.0),
            np.logaddexp(0.0, x),
        ),
    )


def _sigmoid_integral(z0, z1, boundary, inv_sigma):
    if inv_sigma == 0.0:
        return 0.5 * (z1 - z0)
    x0 = (z0 - boundary) * inv_sigma
    x1 = (z1 - boundary) * inv_sigma
    return (_clamped_sigmoid_primitive(x1) - _clamped_sigmoid_primitive(x0)) / inv_sigma


def integral(z0, z1, vals, bounds, inv_sigma):
    """Integrate the staircase exactly, including its clamped constant tails."""
    vals, bounds, inv_sigma = _parameters(vals, bounds, inv_sigma)
    z0, z1 = np.broadcast_arrays(np.asarray(z0, dtype=np.float64),
                                 np.asarray(z1, dtype=np.float64))
    if not np.all(np.isfinite(z0)) or not np.all(np.isfinite(z1)):
        raise ValueError("integration limits must be finite")
    result = vals[0] * (z1 - z0)
    for k, (boundary, width) in enumerate(zip(bounds, inv_sigma, strict=True)):
        result += (vals[k + 1] - vals[k]) * _sigmoid_integral(
            z0, z1, boundary, width
        )
    return result.item() if result.ndim == 0 else result


def integral_split_gl3(z0, z1, vals, bounds, inv_sigma):
    """Integrate by splitting at motif boundaries and applying GL3 per piece."""
    vals, bounds, inv_sigma = _parameters(vals, bounds, inv_sigma)
    z0, z1 = np.broadcast_arrays(np.asarray(z0, dtype=np.float64),
                                 np.asarray(z1, dtype=np.float64))
    if not np.all(np.isfinite(z0)) or not np.all(np.isfinite(z1)):
        raise ValueError("integration limits must be finite")
    lo, hi = np.minimum(z0, z1), np.maximum(z0, z1)
    cuts = [np.broadcast_to(lo, lo.shape)]
    cuts.extend(np.clip(boundary, lo, hi) for boundary in bounds)
    cuts.append(np.broadcast_to(hi, hi.shape))
    cuts = np.sort(np.stack(cuts), axis=0)
    result = np.zeros_like(lo)
    direction = np.where(z1 >= z0, 1.0, -1.0)
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        half = 0.5 * (right - left)
        mid = 0.5 * (right + left)
        points = mid[..., None] + half[..., None] * _GL3_NODES
        result += half * np.sum(
            evaluate(points, vals, bounds, inv_sigma) * _GL3_WEIGHTS, axis=-1
        )
    result *= direction
    return result.item() if result.ndim == 0 else result


def _golden_cases():
    vals = [2.0, 7.0, 3.0]
    bounds = [4.0, 11.0]
    inv_sigma = [0.4, 0.25]
    return [
        {
            "name": "smooth_staircase_evaluate",
            "spec_ref": "SPEC.md:114",
            "function": "evaluate",
            "inputs": {"z": [0.0, 4.0, 8.0, 15.0], "vals": vals,
                       "bounds": bounds, "inv_sigma": inv_sigma},
            "expected": evaluate(
                np.array([0.0, 4.0, 8.0, 15.0]), vals, bounds, inv_sigma
            ).tolist(),
            "rtol": 1e-12,
            "atol": 1e-12,
        },
        {
            "name": "smooth_staircase_integral",
            "spec_ref": "SPEC.md:117-119",
            "function": "integral",
            "inputs": {"z0": 0.0, "z1": 15.0, "vals": vals,
                       "bounds": bounds, "inv_sigma": inv_sigma},
            "expected": float(integral(0.0, 15.0, vals, bounds, inv_sigma)),
            "rtol": 1e-12,
            "atol": 1e-12,
        },
    ]


if __name__ == "__main__":
    write_golden("motif", _golden_cases())
