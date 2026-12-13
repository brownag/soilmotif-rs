"""Three-part orthonormal Helmert isometric log-ratio transforms."""

import numpy as np
from soilmotif_ref.golden import write_golden

_SQRT2 = np.sqrt(2.0)
_SQRT6 = np.sqrt(6.0)


def forward(composition):
    """Transform positive, closed three-part compositions to ILR coordinates."""
    x = np.asarray(composition, dtype=float)
    if x.ndim == 0 or x.shape[-1] != 3 or np.any(x <= 0):
        raise ValueError("composition must end in three positive parts")
    log_x = np.log(x)
    return np.stack(
        (
            (log_x[..., 0] - log_x[..., 1]) / _SQRT2,
            (log_x[..., 0] + log_x[..., 1] - 2 * log_x[..., 2]) / _SQRT6,
        ),
        axis=-1,
    )


def inverse(coordinates):
    """Map ILR coordinates back to closed compositions using stable softmax."""
    z = np.asarray(coordinates, dtype=float)
    if z.ndim == 0 or z.shape[-1] != 2:
        raise ValueError("coordinates must end in two ILR values")
    u = np.stack(
        (
            z[..., 0] / _SQRT2 + z[..., 1] / _SQRT6,
            -z[..., 0] / _SQRT2 + z[..., 1] / _SQRT6,
            -2 * z[..., 1] / _SQRT6,
        ),
        axis=-1,
    )
    exp_u = np.exp(u - np.max(u, axis=-1, keepdims=True))
    return exp_u / np.sum(exp_u, axis=-1, keepdims=True)


def golden_cases():
    """Return the cases shared by the generator and golden-current test."""
    cases = []
    for name, composition in (
        ("balanced", [0.2, 0.3, 0.5]),
        ("extreme_part", [1e-12, 0.4, 0.6 - 1e-12]),
    ):
        cases.append(
            {
                "name": name,
                "spec_ref": "planning/SPEC.md:126-127",
                "function": "forward",
                "inputs": {"composition": composition},
                "expected": forward(composition).tolist(),
                "rtol": 1e-12,
                "atol": 1e-14,
            }
        )
    return cases


if __name__ == "__main__":
    write_golden("ilr", golden_cases())
