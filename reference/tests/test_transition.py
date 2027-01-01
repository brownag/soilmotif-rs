import numpy as np
import pytest

from soilmotif_ref import golden
from soilmotif_ref.transition import close_rows, evaluate, fit, golden_cases, interval_mean


def test_golden_current():
    stored = {case["name"]: case for case in golden.load_golden("transition")["cases"]}
    cases = golden_cases()
    assert stored.keys() == {case["name"] for case in cases}
    for case in cases:
        old = stored[case["name"]]
        assert old["inputs"] == golden._json_value(case["inputs"])
        for key, value in case["expected"].items():
            np.testing.assert_allclose(value, old["expected"][key], rtol=1e-9, atol=1e-10)


def test_curves_are_possible_closed_smooth_and_match_averages():
    for case in golden_cases():
        i, e = case["inputs"], case["expected"]
        args = (i["top"], i["bottom"], e["plateau"], e["upper"], e["lower"], i["domain"], i["scale"])
        low, high = (0, 100) if i["domain"][0] == "composition" else i["domain"][1:]
        for t, b, mean in zip(i["top"], i["bottom"], i["means"]):
            np.testing.assert_allclose(interval_mean(*args, t, b), mean, atol=2e-6)
            y = evaluate(*args, np.linspace(t, b, 200, endpoint=False))
            assert y.min() >= low - 1e-12 and y.max() <= high + 1e-12
            if i["domain"][0] == "composition":
                np.testing.assert_allclose(y.sum(axis=1), 100, atol=1e-9)
        for k in range(len(i["top"]) - 1):
            if e["lower"][k] > 0:
                z, d = i["bottom"][k], 1e-5
                y = evaluate(*args, [z - 2 * d, z - d, z, z + d, z + 2 * d])
                np.testing.assert_allclose((y[1] - y[0]) / d, (y[4] - y[3]) / d, atol=0.02, rtol=1e-3)


def test_composition_rules():
    rows = [[50, 30, 20], [50, np.nan, 20], [0, 0, 0], [60, 40, 2], [60, 40, 2.1], [90, 10, 0], [101, -1, 0]]
    out, status = close_rows(rows, replacement=[0.05] * 3)
    assert status == ["usable", "missing", "sum_out_of_range", "usable", "sum_out_of_range", "usable", "negative"]
    np.testing.assert_allclose(out[[0, 3, 5]].sum(axis=1), 100)
    assert out[5, 2] == 0.05 and np.isnan(out[[1, 2, 4, 6]]).all()


def test_log_ratio_rejects_zero():
    with pytest.raises(ValueError, match="strictly inside"):
        fit([0, 10], [10, 20], [[50, 50, 0], [40, 40, 20]], ("composition", 100.0), "log_ratio")


def test_reference_stops_or_gives_nan_where_the_core_does():
    bounded = ("bounded", 0.0, 100.0)
    with pytest.raises(ValueError, match="no transition"):
        fit([0], [10], [[101]], bounded)
    _, status = close_rows([[0, 0, 0]], tolerance=100 - 1e-9)
    assert status == ["sum_out_of_range"]
    top, bottom = [0, 20], [10, 30]
    args = (top, bottom, *fit(top, bottom, [[5], [7]], bounded), bounded, "original")
    for z0, z1 in [(5, 25), (12, 18), (0, 40), (40, 50), (5, 5)]:
        assert np.isnan(interval_mean(*args, z0, z1)).all()
    assert np.isnan(interval_mean(*args, 0, 10, [0.0, 1.0])).all()
    np.testing.assert_allclose(interval_mean(*args, 2, 8), [5])
