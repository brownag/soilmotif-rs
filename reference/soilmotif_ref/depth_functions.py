"""Quadrature reference for physical depth functions.

Exponential and Gaussian means are integrated with 20-point Gauss-Legendre panels on
truncated ranges. The reference uses no special-function closed forms, so it stays
independent of the closed forms in the Rust core.
"""

import math

import numpy as np

from soilmotif_ref.golden import write_golden

SPEC_REF = "doi:10.1007/978-3-319-28295-4_14 section 14.2.8"
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(20)
_PARAM_COUNTS = {"constant": 1, "linear": 2, "exponential": 3, "gaussian": 4}
_NAN = float("nan")


def _params(kind, params, tops=None, bottoms=None):
    if kind not in _PARAM_COUNTS:
        raise ValueError(f"unknown depth function kind: {kind!r}")
    params = [float(value) for value in params]
    if len(params) != _PARAM_COUNTS[kind]:
        raise ValueError(f"{kind} takes {_PARAM_COUNTS[kind]} parameters, got {len(params)}")
    if tops is not None and len(tops) != len(bottoms):
        raise ValueError("tops and bottoms differ in length")
    if not all(math.isfinite(value) for value in params):
        raise ValueError("parameters must be finite")
    if kind == "exponential" and params[2] <= 0:
        raise ValueError("length must be greater than 0")
    if kind == "gaussian" and params[3] <= 0:
        raise ValueError("width must be greater than 0")
    return params


def _panels(lo, hi, step):
    """Gauss-Legendre nodes and weights on at least one panel of width <= step."""
    count = max(1, math.ceil((hi - lo) / step))
    edges = np.linspace(lo, hi, count + 1)
    half = (edges[1:] - edges[:-1]) / 2
    mid = (edges[1:] + edges[:-1]) / 2
    x = (mid[:, None] + half[:, None] * _NODES).ravel()
    weights = (half[:, None] * _WEIGHTS).ravel()
    return x, weights


def _mean(kind, top, bottom, p):
    """Mean over a finite interval with top < bottom."""
    if kind == "constant":
        return p[0]
    if kind == "linear":
        return p[0] + p[1] * (0.5 * top + 0.5 * bottom)
    height = bottom - top
    if kind == "exponential":
        baseline, amplitude, length = p
        if amplitude == 0:
            return baseline
        x, weights = _panels(top, min(bottom, top + 40 * length), length)
        total = float(np.sum(weights * np.exp(-(x - top) / length)))
        return baseline + amplitude * float(np.exp(-top / length)) * total / height
    baseline, amplitude, center, width = p
    if amplitude == 0:
        return baseline
    lo, hi = max(top, center - 40 * width), min(bottom, center + 40 * width)
    total = 0.0
    if hi > lo:
        x, weights = _panels(lo, hi, width)
        total = float(np.sum(weights * np.exp(-0.5 * ((x - center) / width) ** 2)))
    return baseline + amplitude * total / height


def _interval_row(kind, top, bottom, p, integral):
    if not (math.isfinite(top) and math.isfinite(bottom)) or top > bottom:
        return _NAN
    if top == bottom:
        return 0.0 if integral else _NAN
    mean = _mean(kind, top, bottom, p)
    return mean * (bottom - top) if integral else mean


def _point(kind, depth, p):
    if not math.isfinite(depth):
        return _NAN
    if kind == "constant":
        return p[0]
    if kind == "linear":
        return p[0] + p[1] * depth
    if kind == "exponential":
        baseline, amplitude, length = p
        if amplitude == 0:
            return baseline
        return baseline + amplitude * float(np.exp(-depth / length))
    baseline, amplitude, center, width = p
    if amplitude == 0:
        return baseline
    z = (depth - center) / width
    return baseline + amplitude * math.exp(-0.5 * z * z)


def evaluate(kind, depths, params):
    """Point values at each depth; non-finite depths give NaN for that row only."""
    p = _params(kind, params)
    return np.array([_point(kind, float(d), p) for d in depths], dtype=np.float64)


def interval_mean(kind, tops, bottoms, params):
    """Mean over each interval; missing or reversed rows give NaN for that row only."""
    p = _params(kind, params, tops, bottoms)
    return np.array(
        [
            _interval_row(kind, float(a), float(b), p, False)
            for a, b in zip(tops, bottoms, strict=True)
        ],
        dtype=np.float64,
    )


def interval_integral(kind, tops, bottoms, params):
    """Integral over each interval, computed as mean * (bottom - top)."""
    p = _params(kind, params, tops, bottoms)
    return np.array(
        [
            _interval_row(kind, float(a), float(b), p, True)
            for a, b in zip(tops, bottoms, strict=True)
        ],
        dtype=np.float64,
    )


_STANDARD = {"rtol": 1e-12, "atol": 1e-12}
_TAIL = {"rtol": 1e-10, "atol": 0.0}

# (label, kind, params, intervals, depths, tolerance)
_TABLE = [
    ("uniform", "constant", [30],
     [(0, 120), (40, 40.000001)], [0, 40, 120], _STANDARD),
    ("long_length", "exponential", [5, 40, 1e6],
     [(0, 120), (40, 40.000001)], [0, 40, 120], _STANDARD),
    ("short_length", "exponential", [5, 40, 0.01],
     [(0, 120), (0, 0.005), (60, 120)], [0, 0.005, 30, 60, 120], _STANDARD),
    ("negative_amplitude", "exponential", [50, -40, 30],
     [(0, 120), (40, 40.000001)], [0, 40, 120], _STANDARD),
    ("above_surface", "exponential", [5, 40, 30],
     [(-10, 20)], [-10, 0, 20], _STANDARD),
    ("narrow", "gaussian", [10, 40, 60, 0.01],
     [(0, 120), (59.99, 60.01), (0, 30)], [0, 59.99, 60, 60.01, 120], _STANDARD),
    ("wide", "gaussian", [10, 40, 60, 1e6],
     [(0, 120)], [0, 60, 120], _STANDARD),
    ("center_below", "gaussian", [10, 40, 150, 10],
     [(0, 120), (100, 120)], [0, 100, 120, 150], _STANDARD),
    ("center_above", "gaussian", [10, -5, -20, 15],
     [(0, 120)], [0, 60, 120], _STANDARD),
    ("thin_formula_switch", "gaussian", [10, 40, 60, 10],
     [(60, 60.099), (60, 60.101), (90, 90.099), (90, 90.101)], [60, 60.099, 60.101, 90],
     _STANDARD),
    ("negative_line", "linear", [-3, -0.25],
     [(-10, 20), (0, 120)], [-10, 0, 20, 120], _STANDARD),
    ("gaussian_tails", "gaussian", [0, 1, 0, 1],
     [(6, 7), (-7, -6), (20, 21), (6, 6.00011), (6, 6.011)], [0, 6, 7, 20], _TAIL),
    ("exponential_tail", "exponential", [0, 1, 1],
     [(50, 60), (300, 301)], [50, 60, 300, 301], _TAIL),
]


def _golden_cases():
    cases = []
    for label, kind, params, intervals, depths, tolerance in _TABLE:
        tops = [top for top, _ in intervals]
        bottoms = [bottom for _, bottom in intervals]
        inputs = {"kind": kind, "params": params}
        for function, expected in (
            ("interval_mean", interval_mean(kind, tops, bottoms, params)),
            ("interval_integral", interval_integral(kind, tops, bottoms, params)),
        ):
            cases.append({
                "name": f"{label}_{function}",
                "spec_ref": SPEC_REF,
                "function": function,
                "inputs": {**inputs, "tops": tops, "bottoms": bottoms},
                "expected": expected.tolist(),
                **tolerance,
            })
        cases.append({
            "name": f"{label}_evaluate",
            "spec_ref": SPEC_REF,
            "function": "evaluate",
            "inputs": {**inputs, "depths": depths},
            "expected": evaluate(kind, depths, params).tolist(),
            **tolerance,
        })
    return cases


if __name__ == "__main__":
    write_golden("depth_functions", _golden_cases())
