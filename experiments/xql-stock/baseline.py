#!/usr/bin/env python3
"""Reproduce the XQL/CPU fixed-depth stock baseline using DuckDB read_soilmotif_zarr.

Generates (or reuses) the soilmotif-duckdb zarr_fixture store, runs the fixed-depth
stock query (`mode := 'depth'`, `property := 'soc'`) for narrow (21x21) and full (80x90)
bounding boxes, validates outputs against `expected.csv`, records first-run vs. warm
repeated wall times, and exports coordinate-aligned inputs/outputs for GPU parity work.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import duckdb
import numpy as np
import zarr

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path("/tmp/opencode/soilmotif-xql-stock")
DEFAULT_EXT = REPO_ROOT / "crates/soilmotif-duckdb/build/debug/soilmotif.duckdb_extension"
DEFAULT_FIXTURE_BIN = (
    Path(os.environ.get("CARGO_TARGET_DIR", REPO_ROOT / "target"))
    / "debug/examples/zarr_fixture"
)

# (y_min, y_max, x_min, x_max), inclusive on pixel centres.
BBOXES: dict[str, tuple[float, float, float, float]] = {
    "narrow": (44.80, 45.00, -120.00, -119.80),  # 21 x 21 = 441 pixels
    "full": (44.21, 45.00, -120.00, -119.11),    # 80 x 90 = 7200 pixels
}

TOL_REL = 1e-9


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_expected_stock_depth(expected_csv: Path) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    with expected_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (round(float(row["y"]) * 100), round(float(row["x"]) * 100))
            val = row["stock_depth"]
            out[key] = float(val) if val != "" else float("nan")
    return out


def close(a: float, b: float) -> bool:
    if np.isnan(b):
        return bool(np.isnan(a))
    if np.isnan(a):
        return False
    return abs(a - b) <= TOL_REL * max(1.0, abs(b))


def ensure_fixture(store_dir: Path | None, out_dir: Path, fixture_bin: Path) -> tuple[Path, Path | None]:
    if store_dir is not None:
        exp = store_dir.parent / "expected.csv"
        return store_dir, exp if exp.is_file() else None
    fixture_root = out_dir / "fixture"
    store = fixture_root / "store"
    exp = fixture_root / "expected.csv"
    if store.is_dir() and exp.is_file():
        return store, exp
    if not fixture_bin.is_file():
        raise FileNotFoundError(
            f"fixture binary not found: {fixture_bin} "
            "(build with `cargo build --locked --example zarr_fixture -p soilmotif-duckdb`)"
        )
    fixture_root.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(fixture_bin), str(fixture_root)], check=True)
    return store, exp


def run_query(
    con: duckdb.DuckDBPyConnection,
    store: Path,
    bbox: tuple[float, float, float, float],
    z_a: float,
    z_b: float,
) -> list[tuple[float, float, float | None, float | None, float | None]]:
    y0, y1, x0, x1 = bbox
    sql = (
        f"SELECT y, x, soc_stock_mg_ha, fine_earth_mass_g_cm2, equiv_depth_cm "
        f"FROM read_soilmotif_zarr('{store}', mode := 'depth', property := 'soc', "
        f"z_a := {z_a}, z_b := {z_b}, "
        f"y_min := {y0}, y_max := {y1}, x_min := {x0}, x_max := {x1}) "
        f"ORDER BY y DESC, x ASC"
    )
    return con.execute(sql).fetchall()


def export_bbox_npz(
    out_path: Path,
    root: zarr.Group,
    bbox: tuple[float, float, float, float],
    rows: list[tuple[float, float, float | None, float | None, float | None]],
    z_b: float,
) -> dict[str, int | list[int] | dict[str, str]]:
    y_all = np.asarray(root["y"][:], dtype=np.float64)
    x_all = np.asarray(root["x"][:], dtype=np.float64)
    y0, y1, x0, x1 = bbox

    iy = np.where((y_all >= y0) & (y_all <= y1))[0]
    ix = np.where((x_all >= x0) & (x_all <= x1))[0]
    # Order y descending, x ascending to match SQL ORDER BY y DESC, x ASC.
    iy = iy[np.argsort(y_all[iy])[::-1]]
    ix = ix[np.argsort(x_all[ix])]

    ys = y_all[iy]
    xs = x_all[ix]
    ny, nx = len(ys), len(xs)

    def sel2d(name: str, dtype: np.dtype) -> np.ndarray:
        arr = np.asarray(root[name][:], dtype=dtype)
        return arr[np.ix_(iy, ix)]

    def sel3d(name: str, dtype: np.dtype) -> np.ndarray:
        arr = np.asarray(root[name][:], dtype=dtype)
        return arr[np.ix_(np.arange(arr.shape[0]), iy, ix)]

    z_max = sel2d("z_max", np.float32)
    m_max = sel2d("m_max", np.float32)
    boundary_z = sel3d("boundary_z", np.float32)
    boundary_m = sel3d("boundary_m", np.float32)
    soc_c0 = sel3d("soc_c0", np.float64)
    soc_c1 = sel3d("soc_c1", np.float64)
    soc_c2 = sel3d("soc_c2", np.float64)
    nodata_mask = ~(np.isfinite(z_max) & np.isfinite(m_max))

    stock = np.full((ny, nx), np.nan, dtype=np.float64)
    mass = np.full((ny, nx), np.nan, dtype=np.float64)
    depth = np.full((ny, nx), np.nan, dtype=np.float64)
    y_idx = {round(float(v) * 100): i for i, v in enumerate(ys)}
    x_idx = {round(float(v) * 100): i for i, v in enumerate(xs)}
    for r_y, r_x, r_s, r_m, r_d in rows:
        i = y_idx[round(float(r_y) * 100)]
        j = x_idx[round(float(r_x) * 100)]
        if r_s is not None:
            stock[i, j] = float(r_s)
        if r_m is not None:
            mass[i, j] = float(r_m)
        if r_d is not None:
            depth[i, j] = float(r_d)

    np.savez(
        out_path,
        y=ys,
        x=xs,
        z_max=z_max,
        m_max=m_max,
        boundary_z=boundary_z,
        boundary_m=boundary_m,
        soc_c0=soc_c0,
        soc_c1=soc_c1,
        soc_c2=soc_c2,
        nodata_mask=nodata_mask,
        soc_stock_mg_ha=stock,
        fine_earth_mass_g_cm2=mass,
        equiv_depth_cm=depth,
    )

    shallow_bedrock = int(np.sum(np.isfinite(z_max) & (z_max < z_b)))
    zero_mass = int(np.sum(np.isfinite(m_max) & (m_max == 0.0)))
    nodata_count = int(np.sum(nodata_mask))
    return {
        "shape_yx": [ny, nx],
        "pixels": ny * nx,
        "shallow_bedrock_count": shallow_bedrock,
        "zero_mass_count": zero_mass,
        "nodata_count": nodata_count,
        "dtypes": {
            "y": str(ys.dtype),
            "x": str(xs.dtype),
            "z_max": str(z_max.dtype),
            "m_max": str(m_max.dtype),
            "boundary_z": str(boundary_z.dtype),
            "boundary_m": str(boundary_m.dtype),
            "soc_c0": str(soc_c0.dtype),
            "soc_c1": str(soc_c1.dtype),
            "soc_c2": str(soc_c2.dtype),
            "soc_stock_mg_ha": str(stock.dtype),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store-dir", type=Path, default=None, help="Existing Zarr v3 store directory.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output/scratch directory.")
    ap.add_argument("--extension", type=Path, default=DEFAULT_EXT, help="Path to soilmotif.duckdb_extension.")
    ap.add_argument("--fixture-bin", type=Path, default=DEFAULT_FIXTURE_BIN, help="Path to zarr_fixture binary.")
    ap.add_argument("--z-a", type=float, default=0.0, help="Upper depth bound in cm (default: 0.0).")
    ap.add_argument("--z-b", type=float, default=30.0, help="Lower depth bound in cm (default: 30.0).")
    ap.add_argument("--repeats", type=int, default=5, help="Warm repeat count per bbox (default: 5).")
    args = ap.parse_args()

    if not args.extension.is_file():
        raise FileNotFoundError(f"extension not found: {args.extension}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    store, expected_csv = ensure_fixture(args.store_dir, args.out_dir, args.fixture_bin)
    expected = load_expected_stock_depth(expected_csv) if expected_csv is not None else None

    root = zarr.open_group(str(store), mode="r")
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{args.extension}'")

    summary: dict[str, object] = {
        "host": {
            "node": platform.node(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "numpy": np.__version__,
            "zarr": zarr.__version__,
        },
        "query": {
            "table_function": "read_soilmotif_zarr",
            "mode": "depth",
            "property": "soc",
            "z_a_cm": args.z_a,
            "z_b_cm": args.z_b,
            "tolerance": "abs(a - b) <= 1e-9 * max(1.0, abs(b)); exact NaN/NULL match",
            "cache_note": (
                "OS page cache is not dropped (unprivileged user); "
                "first_run_s measures the initial DuckDB execution, not a guaranteed cold-disk read."
            ),
        },
        "fixture": {
            "store": str(store),
            "expected_csv": str(expected_csv) if expected_csv else None,
            "expected_csv_sha256": sha256_file(expected_csv) if expected_csv else None,
            "zarr_json_sha256": sha256_file(store / "zarr.json") if (store / "zarr.json").is_file() else None,
            "arrays": sorted(root.array_keys()),
        },
        "bboxes": {},
    }

    bboxes_out: dict[str, object] = {}
    for name, bbox in BBOXES.items():
        t0 = time.perf_counter()
        rows = run_query(con, store, bbox, args.z_a, args.z_b)
        first_run_s = time.perf_counter() - t0

        warm_s: list[float] = []
        for _ in range(args.repeats):
            t1 = time.perf_counter()
            _ = run_query(con, store, bbox, args.z_a, args.z_b)
            warm_s.append(time.perf_counter() - t1)

        mismatches = 0
        nan_count = 0
        if expected is not None and args.z_a == 0.0 and args.z_b == 30.0:
            for r_y, r_x, r_s, _r_m, _r_d in rows:
                a = float("nan") if r_s is None else float(r_s)
                b = expected[(round(float(r_y) * 100), round(float(r_x) * 100))]
                if np.isnan(a):
                    nan_count += 1
                if not close(a, b):
                    mismatches += 1
            if mismatches > 0:
                raise RuntimeError(f"{name}: {mismatches} mismatches vs expected.csv stock_depth")

        npz_path = args.out_dir / f"{name}.npz"
        export_info = export_bbox_npz(npz_path, root, bbox, rows, args.z_b)
        bboxes_out[name] = {
            "bbox_yx": list(bbox),
            "export_npz": str(npz_path),
            "first_run_s": first_run_s,
            "warm_runs_s": warm_s,
            "warm_median_s": statistics.median(warm_s),
            "warm_min_s": min(warm_s),
            "warm_max_s": max(warm_s),
            "row_count": len(rows),
            "nan_count": nan_count,
            "mismatches_vs_expected": mismatches if expected is not None else None,
            **export_info,
        }

    summary["bboxes"] = bboxes_out
    meta_path = args.out_dir / "metadata.json"
    meta_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"OK: wrote {meta_path}")
    for name, info in bboxes_out.items():
        print(
            f"  {name}: shape={info['shape_yx']} rows={info['row_count']} "
            f"nan={info['nan_count']} shallow_bedrock={info['shallow_bedrock_count']} "
            f"first_run={info['first_run_s']*1000:.2f}ms warm_median={info['warm_median_s']*1000:.2f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
