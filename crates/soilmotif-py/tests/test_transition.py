import pyarrow as pa
import pytest
import soilmotif_py

PARTS = ["sand", "silt", "clay"]


def _table():
    return pa.table(
        {
            "id": ["a", "a", "a", "b"],
            "top": [0.0, 10.0, 30.0, 0.0],
            "bottom": [10.0, 30.0, 80.0, 20.0],
            "sand": [70.0, 40.0, 55.0, None],
            "silt": [20.0, 30.0, 40.0, 10.0],
            "clay": [10.0, 30.0, 5.0, 10.0],
        }
    )


@pytest.mark.parametrize("scale", ["original", "log_ratio"])
def test_fit_matches_averages_and_sums_to_total(scale):
    fit = soilmotif_py.fit_transitions(_table(), PARTS, scale=scale)
    means = fit.interval_mean([(0, 10), (10, 30), (30, 80)]).to_pydict()
    assert means["clay"][:3] == pytest.approx([10, 30, 5], abs=1e-6)
    assert means["clay"][3] != means["clay"][3]  # profile b has no usable row
    at = fit.evaluate([float(z) for z in range(81)]).to_pydict()
    for z in range(81):
        assert sum(at[p][z] for p in PARTS) == pytest.approx(100)
    assert fit.table().to_pydict()["status"] == ["usable"] * 3 + ["missing"]


def test_bounded_property_and_settings():
    t = pa.table({"id": [1, 1], "top": [0.0, 5.0], "bottom": [5.0, 50.0], "om": [80.0, 0.0]})
    fit = soilmotif_py.fit_transitions(t, ["om"], scale="log_ratio", replacement="half_step")
    out = fit.table()
    assert out.schema.metadata[b"soilmotif.replacement"] == b"om=0.5"
    with pytest.raises(ValueError, match="row 1: 'om' is 0"):
        soilmotif_py.fit_transitions(t, ["om"], scale="log_ratio")
    with pytest.raises(ValueError, match="scale must be"):
        soilmotif_py.fit_transitions(t, ["om"], scale="ilr")
    assert dict(soilmotif_py.distinctness_widths())["gradual"] == 10.0


def test_default_tolerance_follows_the_total():
    t = pa.table({"id": [1, 1], "top": [0.0, 5.0], "bottom": [5.0, 50.0], "a": [990.0, 700.0], "b": [0.0, 330.0]})
    fit = soilmotif_py.fit_transitions(t, ["a", "b"], total=1000.0)
    assert fit.table().to_pydict()["status"] == ["usable", "sum_out_of_range"]
    assert fit.table().schema.metadata[b"soilmotif.width_source"] == b"assumed"
