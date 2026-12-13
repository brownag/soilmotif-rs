"""Read and write reference golden vectors."""

import json
from pathlib import Path

import numpy as np

_CASE_KEYS = {"name", "spec_ref", "function", "inputs", "expected", "rtol", "atol"}
_GOLDEN_DIR = Path(__file__).resolve().parents[2] / "tests" / "golden"


def _json_value(value):
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def write_golden(module: str, cases: list[dict], path=None) -> dict:
    """Write golden cases to the repository's ``tests/golden`` directory."""
    for index, case in enumerate(cases):
        missing = _CASE_KEYS - case.keys()
        if missing:
            raise ValueError(f"case {index} missing required keys: {sorted(missing)}")

    data = {
        "module": module,
        "generated_by": f"soilmotif_ref.{module}",
        "cases": _json_value(cases),
    }
    destination = Path(path) if path is not None else _GOLDEN_DIR / f"{module}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return data


def load_golden(module: str) -> dict:
    """Load a module's committed golden vectors."""
    return json.loads((_GOLDEN_DIR / f"{module}.json").read_text())
