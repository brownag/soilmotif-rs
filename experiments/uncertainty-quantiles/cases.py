"""Write deterministic soilmotif.draws.v1 case directories for the uncertainty-quantile experiment.

Usage: uv run --no-project --with numpy==2.5.3 python experiments/uncertainty-quantiles/cases.py --out-dir D

Writes D/{golden,edge,edge_ascending,base}/ and D/SHA256SUMS. See README.md for the file layout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
GOLDEN = HERE.parents[1] / "tests" / "golden" / "uncertainty_draws.json"
SEED = 21
EDGE_N = 13
BASE_P = 4096
BASE_N = 512

# Valid draws shared by every edge pixel (start, end); 13 draws, so N is not a multiple of 8.
EDGE_DRAWS = [
    (5.0, 25.0), (10.0, 40.0), (0.0, 60.0), (20.0, 80.0), (30.0, 95.0), (40.0, 130.0), (50.0, 70.0),
    (60.0, 110.0), (15.0, 45.0), (25.0, 35.0), (2.0, 8.0), (70.0, 90.0), (35.0, 36.0),
]
NORMAL = {"obs_min": 0.5, "obs_max": 4.0, "bd": 1.2, "rf": 0.1, "z_max": 200.0}


def _edge_pixels() -> list[dict[str, Any]]:
    """One pixel per input-contract rule (index order is documented in README.md)."""
    pixels: list[dict[str, Any]] = []

    def add(props: dict[str, Any] | None = None, draws: dict[int, tuple[float, float]] | None = None,
            mask_on: list[int] | None = None) -> None:
        d = [list(x) for x in EDGE_DRAWS]
        for i, (s, e) in (draws or {}).items():
            d[i] = [s, e]
        mask = [1] * EDGE_N if mask_on is None else [1 if i in mask_on else 0 for i in range(EDGE_N)]
        pixels.append({**NORMAL, **(props or {}), "draws": d, "mask": mask})

    add({"rf": -0.25})                                             # 0 rf_negative
    add({"rf": 1.5})                                               # 1 rf_above_one
    add({"z_max": 50.0})                                           # 2 zmax_below_zb
    add({"z_max": 5.0})                                            # 3 zmax_le_za (reversed with z_a = 10)
    add({"obs_min": 2.0, "obs_max": 2.0 + 5e-11})                  # 4 obs_range_tiny
    add(mask_on=[])                                                # 5 all_masked
    add(draws={0: (float("nan"), 25.0), 1: (40.0, float("inf"))})  # 6 nonfinite_param
    add(draws={0: (20.0, 20.0), 1: (40.0, 30.0)})                  # 7 start_ge_end
    add(mask_on=[3])                                               # 8 one_counted_draw
    add({"obs_max": float("nan")})                                 # 9 nonfinite_pixel
    add(draws={0: (-30.0, 30.0), 1: (80.0, 120.0)})                # 10 cuts_inside
    add(draws={0: (120.0, 200.0), 1: (-50.0, -35.0), 2: (150.0, 160.0)})  # 11 cuts_outside
    add()                                                          # 12 plain
    return pixels


def _write_bytes(path: Path, arr: np.ndarray) -> None:
    path.write_bytes(np.ascontiguousarray(arr).tobytes())


def _write_case(out: Path, *, params: np.ndarray, mask: np.ndarray, pixels: np.ndarray,
                z_a: float, z_b: float, ascending: bool, source: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    p, n = mask.shape
    _write_bytes(out / "params.f64", params.astype("<f8"))
    _write_bytes(out / "mask.u32", mask.astype("<u4"))
    _write_bytes(out / "pixels.f64", pixels.astype("<f8"))
    meta = {"P": int(p), "N": int(n), "z_a": float(z_a), "z_b": float(z_b),
            "ascending": bool(ascending), "source": source}
    (out / "case.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


def _golden(out: Path) -> None:
    g = json.loads(GOLDEN.read_text())
    n = len(g["valid_mask"])
    params = np.asarray(g["param_values"], dtype=np.float64).reshape(1, n, 2)
    mask = np.asarray(g["valid_mask"], dtype=np.uint32).reshape(1, n)
    pixels = np.array([[g["obs_min"], g["obs_max"], 1.3, 0.1, 200.0]], dtype=np.float64)
    _write_case(out, params=params, mask=mask, pixels=pixels, z_a=0.0, z_b=100.0,
                ascending=bool(g["ascending"]), source="tests/golden/uncertainty_draws.json")


def _edge(out: Path, *, ascending: bool, z_a: float) -> None:
    pix = _edge_pixels()
    p = len(pix)
    params = np.zeros((p, EDGE_N, 2), dtype=np.float64)
    mask = np.zeros((p, EDGE_N), dtype=np.uint32)
    pixels = np.zeros((p, 5), dtype=np.float64)
    for i, px in enumerate(pix):
        params[i] = np.asarray(px["draws"], dtype=np.float64)
        mask[i] = np.asarray(px["mask"], dtype=np.uint32)
        pixels[i] = [px["obs_min"], px["obs_max"], px["bd"], px["rf"], px["z_max"]]
    name = "edge_ascending" if ascending else "edge"
    _write_case(out, params=params, mask=mask, pixels=pixels, z_a=z_a, z_b=100.0,
                ascending=ascending, source=f"synthetic: one pixel per contract rule ({name})")


def _base(out: Path) -> None:
    rng = np.random.default_rng(SEED)
    bd = rng.uniform(0.8, 1.6, BASE_P)
    rf = rng.uniform(0.0, 0.7, BASE_P)
    obs_min = rng.uniform(0.1, 1.0, BASE_P)
    obs_max = obs_min + rng.uniform(0.5, 6.0, BASE_P)
    shallow = rng.random(BASE_P) < 0.10
    z_max = np.where(shallow, rng.uniform(3.0, 90.0, BASE_P), 200.0)
    start = rng.uniform(0.0, 80.0, (BASE_P, BASE_N))
    end = start + rng.uniform(1.0, 120.0, (BASE_P, BASE_N))
    mask = (rng.random((BASE_P, BASE_N)) >= 0.05).astype(np.uint32)
    params = np.stack([start, end], axis=-1)
    pixels = np.stack([obs_min, obs_max, bd, rf, z_max], axis=-1)
    _write_case(out, params=params, mask=mask, pixels=pixels, z_a=0.0, z_b=100.0, ascending=False,
                source=f"synthetic: numpy.random.default_rng({SEED}), 5% masked, 10% shallow z_max")


def _sha256_sums(out: Path) -> None:
    lines = []
    for f in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        lines.append(f"{digest}  {f.relative_to(out).as_posix()}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for the case directories.")
    args = ap.parse_args()
    out: Path = args.out_dir
    _golden(out / "golden")
    _edge(out / "edge", ascending=False, z_a=10.0)
    _edge(out / "edge_ascending", ascending=True, z_a=-10.0)
    _base(out / "base")
    _sha256_sums(out)
    print(f"wrote 4 cases and SHA256SUMS under {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
