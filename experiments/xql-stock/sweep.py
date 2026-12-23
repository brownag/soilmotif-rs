#!/usr/bin/env python3
"""Large-scale CPU SIMD vs R9700 Vulkan sweep and NVMe Zarr v3 scan benchmark."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu import VulkanStockRunner, compile_shader  # noqa: E402

H = 4
Z_A = 0.0
Z_B = 30.0
DEFAULT_SIZES = [441, 7200, 65536, 262144, 1048576, 4194304, 16777216]


def build_synthetic_gpu_arrays(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic h=4 SoA arrays matching cpu-bench."""
    p = np.arange(n, dtype=np.uint64)
    jitter = ((p * np.uint64(2654435761)) & np.uint64(0xFF)).astype(np.float64) / 255.0
    scale = 0.90 + 0.20 * jitter

    z_edges = np.array([0.0, 15.0, 40.0, 75.0, 100.0], dtype=np.float64)
    bd = np.array([1.20, 1.35, 1.48, 1.55], dtype=np.float64)

    bz = np.empty((H + 1, n), dtype=np.float64)
    bm = np.empty((H + 1, n), dtype=np.float64)
    c0 = np.empty((H, n), dtype=np.float64)
    c1 = np.empty((H, n), dtype=np.float64)
    c2 = np.empty((H, n), dtype=np.float64)

    bz[0, :] = 0.0
    bm[0, :] = 0.0
    m_cum = np.zeros(n, dtype=np.float64)
    for j in range(H):
        bz[j + 1, :] = z_edges[j + 1]
        d_m = (z_edges[j + 1] - z_edges[j]) * bd[j] * scale
        m_cum = m_cum + d_m
        bm[j + 1, :] = m_cum.astype(np.float32).astype(np.float64)
        c0[j, :] = (18.0 - 3.5 * j + 2.0 * jitter).astype(np.float32).astype(np.float64)
        c1[j, :] = np.float32(-0.08 + 0.01 * j).astype(np.float64)
        c2[j, :] = np.float32(0.0005).astype(np.float64)

    return bz, bm, c0, c1, c2


def run_gpu_sweep(
    sizes: list[int],
    repeats: int,
    spv_path: Path,
) -> dict[str, Any]:
    runner = VulkanStockRunner(spv_path)
    results = []
    try:
        for n in sizes:
            bz, bm, c0, c1, c2 = build_synthetic_gpu_arrays(n)
            # First run
            _, _, _, t_first = runner.run_batch(bz, bm, c0, c1, c2, Z_A, Z_B)
            # Warm repeats
            ups, disps, downs, totals = [], [], [], []
            for _ in range(repeats):
                _, _, _, t = runner.run_batch(bz, bm, c0, c1, c2, Z_A, Z_B)
                ups.append(t["upload_s"] * 1e3)
                disps.append(t["dispatch_s"] * 1e3)
                downs.append(t["download_s"] * 1e3)
                totals.append((t["upload_s"] + t["dispatch_s"] + t["download_s"]) * 1e3)
            results.append(
                {
                    "n": n,
                    "gpu_first_total_ms": (t_first["upload_s"] + t_first["dispatch_s"] + t_first["download_s"]) * 1e3,
                    "gpu_warm_med_upload_ms": statistics.median(ups),
                    "gpu_warm_med_dispatch_ms": statistics.median(disps),
                    "gpu_warm_med_download_ms": statistics.median(downs),
                    "gpu_warm_med_total_ms": statistics.median(totals),
                }
            )
            print(
                f"  GPU n={n:>10d}: up={results[-1]['gpu_warm_med_upload_ms']:7.3f}ms "
                f"disp={results[-1]['gpu_warm_med_dispatch_ms']:7.3f}ms "
                f"down={results[-1]['gpu_warm_med_download_ms']:7.3f}ms "
                f"total={results[-1]['gpu_warm_med_total_ms']:7.3f}ms",
                flush=True,
            )
        device_info = runner.device_info
    finally:
        runner.close()
    return {"device": device_info, "results": results}


def run_duckdb_nvme(store_dir: Path, ext_path: Path, repeats: int) -> dict[str, Any]:
    con = duckdb.connect(":memory:", config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{ext_path}'")
    sql = (
        f"SELECT count(*), avg(soc_stock_mg_ha) FROM read_soilmotif_zarr("
        f"'{store_dir}', mode := 'depth', property := 'soc', z_a := {Z_A}, z_b := {Z_B}, "
        f"y_min := 43.0, y_max := 46.0, x_min := -121.0, x_max := -118.0)"
    )
    t0 = time.perf_counter()
    row = con.execute(sql).fetchone()
    first_ms = (time.perf_counter() - t0) * 1e3
    warm = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        con.execute(sql).fetchone()
        warm.append((time.perf_counter() - t0) * 1e3)
    con.close()
    return {
        "rows": int(row[0]),
        "avg_stock": float(row[1]),
        "duckdb_first_ms": first_ms,
        "duckdb_warm_med_ms": statistics.median(warm),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Large-scale CPU SIMD vs R9700 Vulkan sweep + NVMe Zarr scan")
    parser.add_argument("--sizes", default=",".join(map(str, DEFAULT_SIZES)))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--nvme-dir", type=Path, default=Path("/var/tmp/soilmotif-xql-stock/nvme_1024x1024.zarr"))
    parser.add_argument("--nvme-ny", type=int, default=1024)
    parser.add_argument("--nvme-nx", type=int, default=1024)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/opencode/soilmotif-xql-stock"))
    parser.add_argument(
        "--cpu-bench-bin",
        type=Path,
        default=Path("/tmp/opencode/soilmotif-xql-stock/cpu-bench-target/release/xql-stock-cpu-bench"),
    )
    parser.add_argument(
        "--extension",
        type=Path,
        default=Path("crates/soilmotif-duckdb/build/debug/soilmotif.duckdb_extension"),
    )
    args = parser.parse_args()

    sizes = [int(x) for x in args.sizes.split(",")]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    spv_path = compile_shader(
        Path(__file__).resolve().parent / "stock.comp",
        args.out_dir / "stock.spv",
    )

    print("1) Running Rust soilmotif-simd sweep (1T and 16T)...", flush=True)
    cpu_proc = subprocess.run(
        [str(args.cpu_bench_bin), "simd-sweep", args.sizes, str(args.repeats), str(args.threads)],
        check=True,
        capture_output=True,
        text=True,
    )
    cpu_data = json.loads(cpu_proc.stdout)

    print("2) Running R9700 Vulkan sweep...", flush=True)
    gpu_data = run_gpu_sweep(sizes, args.repeats, spv_path)

    print(f"3) Running NVMe Zarr v3 sharded scan ({args.nvme_ny}x{args.nvme_nx}) at {args.nvme_dir}...", flush=True)
    zarr_proc = subprocess.run(
        [
            str(args.cpu_bench_bin),
            "zarr-nvme",
            str(args.nvme_dir),
            str(args.nvme_ny),
            str(args.nvme_nx),
            str(args.repeats),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    zarr_data = json.loads(zarr_proc.stdout)

    print("4) Running DuckDB read_soilmotif_zarr on NVMe store...", flush=True)
    duckdb_data = run_duckdb_nvme(args.nvme_dir, args.extension.resolve(), args.repeats)

    out_path = args.out_dir / "large_sweep.json"
    summary = {
        "sizes": sizes,
        "repeats": args.repeats,
        "cpu_simd": cpu_data,
        "gpu_vulkan": gpu_data,
        "nvme_zarr": zarr_data,
        "nvme_duckdb": duckdb_data,
    }
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}\n")

    print("| Pixels | CPU SIMD 1T (ms) | CPU SIMD 16T (ms) | R9700 disp (ms) | R9700 up+disp+down (ms) | Speedup vs 1T (total) | Speedup vs 16T (total) |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c, g in zip(cpu_data["results"], gpu_data["results"]):
        s1 = c["cpu_1t_warm_med_ms"] / g["gpu_warm_med_total_ms"]
        s16 = c["cpu_mt_warm_med_ms"] / g["gpu_warm_med_total_ms"]
        print(
            f"| {c['n']:,} | {c['cpu_1t_warm_med_ms']:.3f} | {c['cpu_mt_warm_med_ms']:.3f} "
            f"| {g['gpu_warm_med_dispatch_ms']:.3f} | {g['gpu_warm_med_total_ms']:.3f} "
            f"| {s1:.2f}x | {s16:.2f}x |"
        )

    print("\nNVMe Zarr v3 sharded scan (1024x1024 = 1,048,576 pixels):")
    print(json.dumps({"zarr_rust": zarr_data, "duckdb": duckdb_data}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
