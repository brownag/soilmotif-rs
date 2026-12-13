import numpy as np
import pytest

from soilmotif_ref import golden


def test_golden_round_trip(tmp_path, monkeypatch):
    case = {
        "name": "smoke",
        "spec_ref": "SPEC.md:1",
        "function": "identity",
        "inputs": {
            "values": np.array([1, 2]),
            "zero_dim": np.array(1.5),
            "integer_scalar": np.int64(7),
            "longdouble_scalar": np.longdouble("1.25"),
        },
        "expected": np.float64(3),
        "rtol": 1e-12,
        "atol": 0.0,
    }
    monkeypatch.setattr(golden, "_GOLDEN_DIR", tmp_path)

    golden.write_golden("smoke", [case])
    loaded = golden.load_golden("smoke")

    assert loaded["cases"][0]["inputs"]["values"] == [1, 2]
    assert loaded["cases"][0]["inputs"]["zero_dim"] == 1.5
    assert loaded["cases"][0]["inputs"]["integer_scalar"] == 7.0
    assert loaded["cases"][0]["inputs"]["longdouble_scalar"] == 1.25
    assert isinstance(loaded["cases"][0]["inputs"]["integer_scalar"], float)
    assert loaded["cases"][0]["expected"] == 3.0


def test_write_golden_rejects_missing_case_key(tmp_path):
    with pytest.raises(ValueError, match="missing required keys"):
        golden.write_golden("smoke", [{"name": "incomplete"}], path=tmp_path / "smoke.json")
