import csv
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from soilmotif_ref import depth_functions as df
from soilmotif_ref import golden

GOLDEN_DIR = Path(__file__).resolve().parents[2] / "tests" / "golden"
CSV_PATH = GOLDEN_DIR / "motif_reference.csv"
# Reference values from a separate study, copied unmodified.
CSV_SHA256 = "7df3b29f255fbe7883b3713d5deb89f37a57b307101031460bc747e3b7cda93c"
IN_SCOPE = {"M0", "M1", "M2", "M3", "M5", "M6"}


def _scaled(actual, expected):
    return abs(actual - expected) / max(1.0, abs(expected))


def _csv_rows():
    with CSV_PATH.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _csv_model(motif, parameters):
    """Map a study parameter string to (kind, signed params), as in motif-reference.R."""
    values = {key: float(value) for key, value in (item.split("=") for item in parameters.split(";"))}
    if motif == "M0":
        return "constant", [values["B"]]
    if motif == "M1":
        return "linear", [values["B"], values["s"]]
    if motif == "M2":
        return "linear", [values["B"], -values["s"]]
    if motif == "M3":
        return "exponential", [values["B"], values["A"], values["L"]]
    if motif == "M5":
        return "gaussian", [values["B"], values["A"], values["c"], values["w"]]
    if motif == "M6":
        return "gaussian", [values["B"], -values["A"], values["c"], values["w"]]
    raise AssertionError(f"no mapping for {motif}")


def test_study_csv_checksum_and_rows():
    assert hashlib.sha256(CSV_PATH.read_bytes()).hexdigest() == CSV_SHA256
    rows = _csv_rows()
    assert len(rows) == 55
    assert sum(row["motif"] in IN_SCOPE for row in rows) == 30


@pytest.mark.parametrize(
    "row",
    [row for row in _csv_rows() if row["motif"] in IN_SCOPE],
    ids=lambda row: f"{row['motif']}-{row['row']}",
)
def test_study_csv_in_scope_rows(row):
    kind, params = _csv_model(row["motif"], row["parameters"])
    top, bottom = float(row["a"]), float(row["b"])
    depth = float(row["depth"])
    point = df.evaluate(kind, [depth], params)[0]
    mean = df.interval_mean(kind, [top], [bottom], params)[0]
    integral = df.interval_integral(kind, [top], [bottom], params)[0]
    assert _scaled(point, float(row["point"])) <= 1e-10
    assert _scaled(integral, float(row["integral"])) <= 1e-10
    assert _scaled(mean, float(row["average"])) <= 1e-10


def test_committed_golden_matches_fresh_cases():
    committed = golden.load_golden("depth_functions")
    fresh = df._golden_cases()
    assert [case["name"] for case in committed["cases"]] == [case["name"] for case in fresh]
    evaluated = {case["inputs"]["kind"] for case in committed["cases"] if case["function"] == "evaluate"}
    assert evaluated == set(df._PARAM_COUNTS)
    for stored, new in zip(committed["cases"], fresh):
        assert stored["function"] == new["function"]
        assert stored["inputs"] == new["inputs"]
        assert stored["spec_ref"] == df.SPEC_REF
        assert len(stored["expected"]) == len(new["expected"])
        for actual, expected in zip(new["expected"], stored["expected"]):
            assert _scaled(actual, expected) <= 1e-13, stored["name"]


MISSING = [math.nan, math.inf, -math.inf]
FAMILIES = [
    ("constant", [3.0]),
    ("linear", [2.0, -0.5]),
    ("exponential", [5.0, 40.0, 30.0]),
    ("gaussian", [10.0, 40.0, 60.0, 10.0]),
]


@pytest.mark.parametrize("kind,params", FAMILIES)
def test_missing_rows_are_nan_for_that_row_only(kind, params):
    # Rows: valid, NaN/+inf/-inf top, NaN/+inf/-inf bottom, reversed, zero-thickness, valid.
    tops = [10.0, math.nan, math.inf, -math.inf, 10.0, 10.0, 10.0, 20.0, 20.0, 30.0]
    bottoms = [20.0, 20.0, 20.0, 20.0, math.nan, math.inf, -math.inf, 10.0, 20.0, 40.0]
    mean = df.interval_mean(kind, tops, bottoms, params)
    integral = df.interval_integral(kind, tops, bottoms, params)
    assert np.all(np.isnan(mean[1:8]))
    assert np.all(np.isnan(integral[1:8]))
    assert math.isnan(mean[8]) and integral[8] == 0.0
    for index in (0, 9):
        alone_mean = df.interval_mean(kind, [tops[index]], [bottoms[index]], params)
        alone_integral = df.interval_integral(kind, [tops[index]], [bottoms[index]], params)
        assert mean[index].tobytes() == alone_mean[0].tobytes()
        assert integral[index].tobytes() == alone_integral[0].tobytes()


@pytest.mark.parametrize("kind,params", FAMILIES)
def test_missing_depths_are_nan_for_that_row_only(kind, params):
    depths = [0.0, *MISSING, 20.0]
    values = df.evaluate(kind, depths, params)
    assert np.all(np.isnan(values[1:4]))
    for index in (0, 4):
        alone = df.evaluate(kind, [depths[index]], params)
        assert values[index].tobytes() == alone[0].tobytes()


@pytest.mark.parametrize("kind,params", [
    ("exponential", [5.0, 40.0, 30.0]),
    ("gaussian", [10.0, 40.0, 60.0, 10.0]),
])
def test_zero_amplitude_returns_baseline(kind, params):
    params = [params[0], 0.0, *params[2:]]
    assert df.interval_mean(kind, [0.0], [120.0], params)[0] == params[0]
    assert df.evaluate(kind, [50.0], params)[0] == params[0]


@pytest.mark.parametrize("kind,params", [
    ("exponential", [5.0, 40.0, 30.0]),
    ("gaussian", [10.0, 40.0, 60.0, 10.0]),
])
def test_empty_query_checks_parameters_then_succeeds(kind, params):
    assert df.evaluate(kind, [], params).shape == (0,)
    assert df.interval_mean(kind, [], [], params).shape == (0,)
    assert df.interval_integral(kind, [], [], params).shape == (0,)
    with pytest.raises(ValueError):
        df.evaluate(kind, [], params[:-1])


@pytest.mark.parametrize("call,args", [
    (df.evaluate, ("exponential", [0.0], [5.0, 40.0])),
    (df.interval_mean, ("linear", [0.0], [1.0], [1.0])),
    (df.interval_integral, ("linear", [0.0, 1.0], [1.0], [1.0, 0.0])),
    (df.interval_mean, ("linear", [0.0], [1.0, 2.0], [1.0, 0.0])),
    (df.interval_integral, ("linear", [0.0], [1.0, 2.0], [1.0, 0.0])),
    (df.evaluate, ("linear", [0.0], [math.nan, 1.0])),
    (df.evaluate, ("gaussian", [0.0], [5.0, 40.0, 60.0, math.inf])),
    (df.evaluate, ("exponential", [0.0], [5.0, 40.0, 0.0])),
    (df.interval_mean, ("exponential", [0.0], [1.0], [5.0, 40.0, -1.0])),
    (df.interval_mean, ("gaussian", [0.0], [1.0], [5.0, 40.0, 60.0, 0.0])),
])
def test_invalid_inputs_raise_value_error(call, args):
    with pytest.raises(ValueError):
        call(*args)
