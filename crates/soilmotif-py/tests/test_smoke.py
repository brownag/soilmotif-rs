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
