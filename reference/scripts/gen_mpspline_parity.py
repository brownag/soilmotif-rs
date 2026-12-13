import json
from pathlib import Path

import numpy as np
import mpspline
from mpspline.algorithm import _estimate_spline_parameters
from mpspline import mpspline_one


PROFILES = {
    "jacobs2000_92-1_clay": {
        "horizons": [
            (0, 18, 7),
            (18, 43, 6),
            (43, 79, 39),
            (79, 130, 41),
            (130, 153, 51),
            (153, 156, 50),
            (156, 213, 47),
        ],
    },
    "toy_three_horizon": {
        "horizons": [(0, 10, 2.0), (10, 30, 1.0), (30, 60, 0.5)],
    },
}


def main():
    cases = []
    for profile_name, profile in PROFILES.items():
        tops = np.array([h[0] for h in profile["horizons"]], dtype=float)
        bottoms = np.array([h[1] for h in profile["horizons"]], dtype=float)
        values = np.array([h[2] for h in profile["horizons"]], dtype=float)
        component = {
            "horizons": [
                {"upper": top, "lower": bottom, "clay": value}
                for top, bottom, value in profile["horizons"]
            ]
        }
        midpoints = np.arange(0.5, bottoms[-1], 1.0)
        midpoint_values_by_lam = {}

        for lam in (0.0, 0.1, 1.0):
            fitted = mpspline_one(
                component,
                var_name="clay",
                lam=lam,
                vlow=-1e9,
                vhigh=1e9,
                output_type="wide",
                mode="icm",
            )
            params = _estimate_spline_parameters(tops, bottoms, values, lam=lam)
            indices = np.searchsorted(tops, midpoints, side="right") - 1
            predictions = (
                params["alfa"][indices]
                + params["b0"][indices] * (midpoints - tops[indices])
                + params["gamma"][indices] * (midpoints - tops[indices]) ** 2
            )
            midpoint_values_by_lam[lam] = predictions.tolist()

            cases.append(
                {
                    "name": f"{profile_name}_lam_{lam:g}",
                    "spec_ref": "SPEC.md:37",
                    "function": "fit_unweighted_contiguous",
                    "inputs": {
                        "horizons": [
                            {"top_cm": int(top), "bottom_cm": int(bottom), "mean": value}
                            for top, bottom, value in profile["horizons"]
                        ],
                        "lam": lam,
                    },
                    "expected": {
                        "fitted_horizon_means": [
                            fitted[f"clay_{int(top)}_{int(bottom)}"]
                            for top, bottom in zip(tops, bottoms)
                        ],
                        "midpoint_depths_cm": midpoints.tolist(),
                        "predictions_at_midpoints": predictions.tolist(),
                    },
                    "rtol": 1e-9,
                    "atol": 1e-9,
                }
            )

        if len(set(tuple(values) for values in midpoint_values_by_lam.values())) != 3:
            raise AssertionError(f"{profile_name}: λ cases unexpectedly identical")

    destination = (
        Path(__file__).resolve().parents[2] / "tests" / "golden" / "mpspline_parity.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w") as output:
        json.dump(
            {
                "module": "mpspline_parity",
                "generated_by": f"mpspline {mpspline.__version__}",
                "cases": cases,
            },
            output,
            indent=2,
            allow_nan=False,
        )
        output.write("\n")


if __name__ == "__main__":
    main()
