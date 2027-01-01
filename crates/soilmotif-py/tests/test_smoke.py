"""Smoke test: PyArrow call into soilmotif_py matches the Rust conservation fixture
(crates/soilmotif-core/tests/csr.rs::mass_weighted_fit_and_stock_conserve_mass)."""
import pyarrow as pa
import pytest
import soilmotif_py


def _table(**over):
    cols = {
        "id": pa.array([0, 0, 0, 1, 1], pa.int64()),
        "top": [0.0, 20.0, 50.0, 0.0, 50.0],
        "bottom": [20.0, 50.0, 100.0, 50.0, 100.0],
        "value": [30.0, 12.5, 4.0, 10.0, 10.0],
        "bd": [1.0, 1.25, 1.5, 1.0, 1.0],
        "rf": [0.0, 0.5, 0.25, 0.0, 0.0],
    }
    cols.update(over)
    return pa.table(cols)


def test_stock_batch_matches_rust():
    out = soilmotif_py.stock_batch(_table(), [(0.0, 100.0)]).to_pydict()
    assert out["id"] == [0, 1]
    # Tolerances mirror csr.rs (rel <= 1e-7 for id 0, abs < 1e-5 for id 1): the spline
    # coefficients are f32 (ADR 0002), so 1e-9 is unreachable.
    assert out["stock"][0] == pytest.approx(105.9375, rel=1e-7)
    assert abs(out["stock"][1] - 100.0) < 1e-5


def test_invalid_input_raises_value_error():
    bad = _table(id=pa.array([1, 1, 1, 0, 0], pa.int64()))  # unsorted ids
    with pytest.raises(ValueError):
        soilmotif_py.stock_batch(bad, [(0.0, 100.0)])


def test_interval_mean_weighting():
    table = pa.table(
        {
            "id": [0, 0, 1, 1],
            "top": [0.0, 10.0, 0.0, 10.0],
            "bottom": [10.0, 30.0, 10.0, 30.0],
            "value": [60.0, 2.0, 60.0, 2.0],
            "bd": [0.2, 1.5, 0.2, 1.5],
            "rf": [0.0, 0.0, 0.0, 0.5],
            "om": [50.0, 0.0, 50.0, None],
        }
    )

    def mean(t=table, **kw):
        out = soilmotif_py.interval_mean_batch(t, [(0, 30), (0, 10)], lambda_val=0.0, **kw)
        return out.to_pydict()["value"]

    # Mass per layer: 2 and 30, 2 and 15; without organic matter 1 and 30.
    assert mean() == pytest.approx([64 / 3, 60, 64 / 3, 60], abs=1e-4)
    assert mean(weighting="fine_earth") == pytest.approx([180 / 32, 60, 150 / 17, 60], abs=1e-4)
    mineral = mean(weighting="mineral")
    assert mineral[:2] == pytest.approx([120 / 31, 60], abs=1e-4)
    assert mineral[2] != mineral[2]  # no `om` in the second horizon
    assert mineral[3] == pytest.approx(60, abs=1e-4)

    # The exact bottom of a profile, which float32 rounds down.
    deep = table.set_column(2, "bottom", [[10.0, 152.4, 10.0, 152.4]])
    for weighting in ("depth", "fine_earth", "mineral"):
        out = soilmotif_py.interval_mean_batch(
            deep, [(10, 152.4)], lambda_val=0.0, weighting=weighting
        ).to_pydict()["value"]
        assert out[0] == pytest.approx(2, abs=1e-4)

    # A separate setting, which changes the smoothing only.
    assert mean(mass_weighted=True) == pytest.approx(mean(), abs=1e-4)

    with pytest.raises(ValueError, match="weighting must be"):
        mean(weighting="mass")
    with pytest.raises(ValueError, match="missing required column 'om'"):
        mean(table.drop_columns("om"), weighting="mineral")
    bad = table.set_column(5, "rf", [[0.0, 0.0, 0.0, 1.5]])
    with pytest.raises(ValueError, match="column 'rf' is out of range at row 3"):
        mean(bad, weighting="fine_earth")
