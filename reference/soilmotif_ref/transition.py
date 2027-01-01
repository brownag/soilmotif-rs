"""Plateau-and-transition profiles for bounded and compositional properties.

Each horizon has a flat middle (the plateau). Across a boundary between touching
horizons, two quadratic ramps meet with equal value and slope. Plateaus are solved
so that every horizon average is matched in the original units.
"""

import numpy as np
from soilmotif_ref.golden import write_golden

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)
_NODES, _WEIGHTS = (_NODES + 1) / 2, _WEIGHTS / 2
MAX_HALVINGS = 10


def close_rows(rows, total=100.0, tolerance=2.0, replacement=None):
    """Return (closed rows, status). Unusable rows are NaN."""
    rows = np.asarray(rows, dtype=float)
    out, status = np.full(rows.shape, np.nan), []
    for k, row in enumerate(rows):
        if not np.isfinite(row).all():
            status.append("missing")
        elif (row < 0).any():
            status.append("negative")
        elif not abs(row.sum() - total) <= tolerance + 1e-9 * total or row.sum() == 0:
            status.append("sum_out_of_range")
        else:
            x = row * total / row.sum()
            if replacement is not None:
                zero = x == 0
                delta = np.asarray(replacement, dtype=float)
                x = np.where(zero, delta, x * (1 - delta[zero].sum() / total))
            out[k] = x
            status.append("usable")
    return out, status


def _forward(x, domain):
    if domain[0] == "composition":
        return np.log(x)
    return np.log((x - domain[1]) / (domain[2] - x))


def _inverse(z, domain):
    if domain[0] == "composition":
        e = np.exp(z - z.max(axis=-1, keepdims=True))
        return domain[1] * e / e.sum(axis=-1, keepdims=True)
    return domain[1] + (domain[2] - domain[1]) / (1 + np.exp(-z))


def _fractions(top, bottom, relative, widths):
    h, n = bottom - top, len(top)
    upper, lower = np.zeros(n), np.zeros(n)
    for k in range(n - 1):
        if bottom[k] != top[k + 1]:
            continue
        if widths is None or np.isnan(widths[k]):
            lower[k], upper[k + 1] = relative / 2, relative / 2
        else:
            lower[k] = min(widths[k] / h[k], 1) / 2
            upper[k + 1] = min(widths[k] / h[k + 1], 1) / 2
    return upper, lower


def _joins(h, p, upper, lower):
    """Value where the two ramps of each boundary meet."""
    v = np.zeros((max(len(h) - 1, 0), p.shape[1]))
    for k in range(len(h) - 1):
        a, b = lower[k] * h[k], upper[k + 1] * h[k + 1]
        if a + b > 0:
            v[k] = (p[k] * b + p[k + 1] * a) / (a + b)
    return v


def _solve(h, target, upper, lower):
    n = len(h)
    a = np.eye(n)
    for k in range(n - 1):
        wa, wb = lower[k] * h[k], upper[k + 1] * h[k + 1]
        if wa + wb > 0:
            up = lower[k] / 3 * wa / (wa + wb)
            down = upper[k + 1] / 3 * wb / (wa + wb)
            a[k, k] -= up
            a[k, k + 1] += up
            a[k + 1, k + 1] -= down
            a[k + 1, k] += down
    return np.linalg.solve(a, target)


def _full_means(h, p, upper, lower, domain):
    v = _joins(h, p, upper, lower)
    out = _inverse(p, domain) * (1 - upper - lower)[:, None]
    for k in range(len(h)):
        for f, j in ((upper[k], k - 1), (lower[k], k)):
            if f > 0:
                ramp = _inverse(p[k] + (v[j] - p[k]) * (_NODES**2)[:, None], domain)
                out[k] += f * (_WEIGHTS @ ramp)
    return out


def fit(top, bottom, means, domain, scale="original", relative=0.5, widths=None):
    """Return plateaus (original units) and upper and lower ramp fractions."""
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    means = np.asarray(means, float)
    h = bottom - top
    low, high = (0.0, domain[1]) if domain[0] == "composition" else domain[1:]
    upper, lower = _fractions(top, bottom, relative, widths)
    halvings = np.zeros(len(h), int)
    if scale != "original" and ((means <= low).any() or (means >= high).any()):
        raise ValueError("a log-ratio fit needs averages strictly inside the limits")
    while True:
        if scale == "original":
            tol = 1e-12 * (high - low)
            p = _solve(h, means, upper, lower)
            bad = ((p < low - tol) | (p > high + tol)).any(axis=1)
            p = np.clip(p, low, high)
        else:
            p, bad = _solve_log_ratio(h, means, upper, lower, domain, 1e-11 * (high - low))
        if not bad.any():
            return p, upper, lower
        if not any((bad[k] or bad[k + 1]) and lower[k] + upper[k + 1] > 0 for k in range(len(h) - 1)):
            raise ValueError("averages not reached, and no transition is left to narrow")
        for k in range(len(h) - 1):
            if (bad[k] or bad[k + 1]) and lower[k] + upper[k + 1] > 0:
                halvings[k] += 1
                factor = 0.5 if halvings[k] <= MAX_HALVINGS else 0.0
                lower[k] *= factor
                upper[k + 1] *= factor


def _solve_log_ratio(h, means, upper, lower, domain, tol):
    """Move the targets until the averages match. Slow, but independent of the core."""
    z0 = _forward(means, domain)
    z = z0.copy()
    for _ in range(3000):
        p = _solve(h, z, upper, lower)
        got = _full_means(h, p, upper, lower, domain)
        miss = (np.abs(got - means) > tol).any(axis=1)
        if not miss.any():
            break
        z = z + 0.3 * (z0 - _forward(got, domain))
    p = _inverse(p, domain)
    return p, miss | (np.abs(_forward(p, domain) - z0) > np.log(1000)).any(axis=1)


def _coordinates(plateau, domain, scale):
    return plateau if scale == "original" else _forward(plateau, domain)


def evaluate(top, bottom, plateau, upper, lower, domain, scale, depths):
    """Point values; NaN where no horizon covers the depth."""
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    h, p = bottom - top, _coordinates(np.asarray(plateau, float), domain, scale)
    v = _joins(h, p, upper, lower)
    out = np.full((len(depths), p.shape[1]), np.nan)
    for i, z in enumerate(depths):
        for k in range(len(h)):
            if top[k] <= z < bottom[k] or (z == bottom[k] and not (top == z).any()):
                u, y = (z - top[k]) / h[k], p[k]
                if u < upper[k]:
                    y = p[k] + (v[k - 1] - p[k]) * (1 - u / upper[k]) ** 2
                elif 1 - u < lower[k]:
                    y = p[k] + (v[k] - p[k]) * (1 - (1 - u) / lower[k]) ** 2
                out[i] = y if scale == "original" else _inverse(y, domain)
    return out


def interval_mean(top, bottom, plateau, upper, lower, domain, scale, z0, z1, density=None):
    """Mean over [z0, z1] by dense numerical integration, weighted by density.

    NaN where the horizons do not cover the whole interval, or hold no mass.
    """
    x, w = np.polynomial.legendre.leggauss(40)
    total, weight, reached = np.zeros(np.shape(plateau)[1]), 0.0, z0
    for k in range(len(top)):
        h = bottom[k] - top[k]
        if top[k] <= reached < bottom[k]:
            reached = min(bottom[k], z1)
        cuts = [top[k], top[k] + upper[k] * h, bottom[k] - lower[k] * h, bottom[k]]
        for a, b in zip(cuts, cuts[1:]):
            a, b = max(a, z0), min(b, z1)
            if b <= a:
                continue
            d = 1.0 if density is None else density[k]
            z = a + (b - a) * (x + 1) / 2
            y = evaluate(top, bottom, plateau, upper, lower, domain, scale, z)
            total = total + d * (b - a) / 2 * (w @ y)
            weight += d * (b - a)
    if reached != z1 or z1 <= z0 or not weight > 0:
        return np.full(total.shape, np.nan)
    return total / weight


def golden_cases():
    """Return the cases shared by the generator and golden-current test."""
    comp, texture = ("composition", 100.0), [[60, 30, 10], [35, 30, 35], [80, 15, 5]]
    t3, b3 = [0, 20, 50], [20, 50, 100]
    fine = [[5, 10, 20, 15, 8, 20, 12, 10], [2, 6, 15, 12, 9, 18, 13, 25], [1, 3, 8, 10, 14, 22, 12, 30]]
    specs = [
        ("texture_original", t3, b3, texture, comp, "original", 0.5, None),
        ("texture_full_width_narrowed", [0, 5, 25], [5, 25, 60], [[1, 9, 90], [70, 25, 5], [2, 8, 90]], comp, "original", 1.0, None),
        ("texture_log_ratio", t3, b3, texture, comp, "log_ratio", 0.5, None),
        ("zero_beside_nonzero", t3, b3, [[60, 40, 0], [35, 30, 35], [80, 20, 0]], comp, "original", 0.5, None),
        ("eight_parts_original", t3, b3, fine, comp, "original", 0.5, None),
        ("eight_parts_log_ratio", t3, b3, fine, comp, "log_ratio", 1.0, None),
        ("gap_and_widths", [0, 20, 60, 90], [20, 50, 90, 120], [[60, 30, 10], [35, 30, 35], [80, 15, 5], [70, 15, 15]], comp, "original", 0.5, [4.0, 9.0, 200.0]),
        ("log_ratio_narrowed", [0, 40], [40, 46], [[97, 2.9, 0.1], [2, 18, 80]], comp, "log_ratio", 1.0, None),
        ("organic_original", [0, 10, 30], [10, 30, 100], [[88], [4], [0.5]], ("bounded", 0.0, 100.0), "original", 1.0, None),
        ("organic_log_ratio", [0, 10, 30], [10, 30, 100], [[88], [4], [0.5]], ("bounded", 0.0, 100.0), "log_ratio", 0.5, None),
        ("ph_offset_limits", [0, 10, 30], [10, 30, 100], [[4.2], [5.1], [7.9]], ("bounded", 1.8, 11.0), "original", 0.5, None),
        ("single_horizon", [0], [30], [[20, 30, 50]], comp, "log_ratio", 0.5, None),
    ]
    cases = []
    for name, top, bottom, means, domain, scale, relative, widths in specs:
        p, upper, lower = fit(top, bottom, means, domain, scale, relative, widths)
        depths = np.linspace(top[0], bottom[0], 7).tolist() + [t + 0.3 for t in top] + [bottom[-1]]
        density = [1.1 + 0.2 * k for k in range(len(top))]
        z0, z1 = 3.0, min(bottom[0] + 7.0, bottom[-1])
        args = (top, bottom, p, upper, lower, domain, scale)
        cases.append(
            {
                "name": name,
                "spec_ref": "docs/decisions/0015-plateau-transition-profiles.md",
                "function": "fit",
                "inputs": {
                    "top": top, "bottom": bottom, "means": means, "domain": list(domain),
                    "scale": scale, "relative": relative, "widths": widths,
                    "depths": depths, "interval": [z0, z1], "density": density,
                },
                "expected": {
                    "plateau": p.tolist(), "upper": upper.tolist(), "lower": lower.tolist(),
                    "values": evaluate(*args, depths).tolist(),
                    "mean_depth": interval_mean(*args, z0, z1).tolist(),
                    "mean_mass": interval_mean(*args, z0, z1, density).tolist(),
                },
                "rtol": 1e-7,
                # Steep log-ratio ramps differ by the 12-point rule.
                "atol": 2e-6 if name == "log_ratio_narrowed" else 1e-9,
            }
        )
    return cases


if __name__ == "__main__":
    write_golden("transition", golden_cases())
