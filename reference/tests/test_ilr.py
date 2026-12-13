import numpy as np
import pytest

from soilmotif_ref import golden
from soilmotif_ref.ilr import forward, golden_cases, inverse


def test_round_trip_closure_and_extreme_parts():
    compositions = np.array(
        [[0.2, 0.3, 0.5], [1e-12, 0.4, 0.6 - 1e-12], [0.7, 1e-12, 0.3 - 1e-12]]
    )
    recovered = inverse(forward(compositions))
    np.testing.assert_allclose(recovered, compositions, rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(recovered.sum(axis=-1), 1.0, rtol=0, atol=1e-15)


def test_golden_current():
    cases = golden_cases()
    assert golden.load_golden("ilr")["cases"] == cases
    for case in cases:
        actual = forward(case["inputs"]["composition"])
        np.testing.assert_allclose(actual, case["expected"], rtol=case["rtol"], atol=case["atol"])


def test_scalar_inputs_raise_value_error():
    for transform in (forward, inverse):
        with pytest.raises(ValueError):
            transform(1.0)
