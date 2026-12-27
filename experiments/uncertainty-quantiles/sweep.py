#!/usr/bin/env python3
"""CPU SIMD vs Vulkan resident-draw sweep for uncertainty stock quantiles (Plan 21, task 21.3.1).

For each (draws N, pixels P) point, in this order and one process at a time:
1. CPU: `cpu bench` at 1, physical and logical threads (one first run and 5 warm repeats each).
   The CPU subprocesses finish before any numpy replica of the point is built.
2. GPU f64 (authoritative): one first upload and query, a parity check of the first 4,096 pixels
   against the CPU oracle, 5 warm queries, a whole-output check (every 4,096-pixel block bitwise
   equal to the first block, and the first block passes the oracle), then 5 warm uploads.
3. GPU f32 (reported only, never in the verdict): same protocol, error against the oracle.

Input is the `base` case (4,096 x 512). Pixel p of a P-pixel point copies base pixel p % 4096,
the first N draws, the same as `cpu bench`. Timers: see README.md.

CLI:
  sweep.py --self-test
  sweep.py --markdown JSON
  sweep.py --base-dir D --cpu-bin BIN --device-match NAME --out JSON [--pixels L] [--draws L]
           [--repeats R] [--memory-fraction F]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu  # noqa: E402  (EXP gpu.py; loads xql-stock gpu.py by path)

BLOCK = 4096
DEFAULT_PIXELS = [4096, 65536, 262144, 1048576]
DEFAULT_DRAWS = [32, 128, 512]
TOL_ABS = 1e-12
TOL_REL = 1e-12
SPEED_RATIO = 2.0
BREAK_EVEN_MAX = 10
QUALIFY_MIN_DRAWS = 128
QUALIFY_MIN_PIXELS = 262144
VK_DEVICE_TYPE_INTEGRATED = 1
VK_MEMORY_HEAP_DEVICE_LOCAL = 0x1


# ---- G41 rule (pure) --------------------------------------------------------------------------

def break_even(upload_ms: float, cpu_ms: float, resident_ms: float) -> int | None:
    """ceil(upload / (cpu - resident)) queries when resident is faster than CPU, else None."""
    if not resident_ms < cpu_ms:
        return None
    return math.ceil(upload_ms / (cpu_ms - resident_ms))


def _judge(row: dict[str, Any]) -> tuple[bool, str, int | None]:
    if row["skipped"] is not None:
        return False, "skipped", None
    if row["draws"] < QUALIFY_MIN_DRAWS or row["pixels"] < QUALIFY_MIN_PIXELS:
        return False, "outside qualifying N or pixels", None
    cpu = row["cpu"]["query_ms"]
    res = row["f64"]["resident_query_ms"]["median"]
    up = row["f64"]["upload_ms"]["median"]
    if not res * SPEED_RATIO <= cpu:
        return False, "speed", None
    be = break_even(up, cpu, res)
    if be is None or be > BREAK_EVEN_MAX:
        return False, "break-even", be
    return True, "go", be


def g41_rule(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """GO if some measured row with N >= 128 and pixels >= 262144 has resident query at least 2x
    faster than the fastest CPU query and break-even <= 10 queries. NO-GO if such rows were measured
    and none passes. UNDETERMINED if no row is measured in that scope (nothing was measured)."""
    judged = []
    for r in rows:
        ok, why, be = _judge(r)
        entry: dict[str, Any] = {"draws": r["draws"], "pixels": r["pixels"], "qualifies": ok,
                                 "reason": why, "break_even": be}
        if r["skipped"] is None:
            cpu = r["cpu"]["query_ms"]
            res = r["f64"]["resident_query_ms"]["median"]
            entry.update({"cpu_ms": cpu, "resident_ms": res,
                          "upload_ms": r["f64"]["upload_ms"]["median"],
                          "speed_ratio_cpu_over_resident": cpu / res if res > 0 else None})
        judged.append(entry)
    in_scope = [j for j in judged if j["reason"] in ("go", "speed", "break-even")]
    if not in_scope:
        return {"verdict": "UNDETERMINED", "deciding": [], "rows": judged}
    hits = [j for j in judged if j["qualifies"]]
    if hits:
        return {"verdict": "GO", "deciding": hits, "rows": judged}
    return {"verdict": "NO-GO", "deciding": in_scope, "rows": judged}


def self_test() -> int:
    def mk(draws, pixels, cpu, res, up, skipped=None):
        return {
            "draws": draws, "pixels": pixels, "skipped": skipped,
            "cpu": {"query_ms": cpu},
            "f64": {"resident_query_ms": {"median": res}, "upload_ms": {"median": up}},
        }

    big = 1048576
    assert break_even(10, 5, 3) == 5
    assert break_even(8, 10, 10) is None
    assert break_even(8, 10, 12) is None
    assert g41_rule([mk(512, big, 10, 4, 8)])["verdict"] == "GO"                          # go
    assert g41_rule([mk(512, big, 10, 6, 8)])["verdict"] == "NO-GO"                       # no-go on speed
    assert g41_rule([mk(512, big, 10, 4, 100)])["verdict"] == "NO-GO"                     # no-go on break-even
    assert g41_rule([mk(32, big, 10, 4, 8)])["verdict"] == "UNDETERMINED"                 # only N=32
    assert g41_rule([mk(128, 65536, 10, 4, 8)])["verdict"] == "UNDETERMINED"              # only below 262144 px
    assert g41_rule([mk(512, big, 10, 4, 8, skipped={"reason": "x"})])["verdict"] == "UNDETERMINED"  # skipped only
    assert g41_rule([mk(32, big, 10, 4, 8), mk(512, big, 10, 6, 8)])["verdict"] == "NO-GO"  # fast N=32 beside slow qualifying
    assert g41_rule([mk(32, big, 10, 4, 8), mk(512, 262144, 10, 4, 8)])["verdict"] == "GO"  # second row qualifies
    # boundaries at N=128, 262144 px: exactly 2.0x and break-even exactly 10 is GO; 11 is NO-GO
    assert g41_rule([mk(128, 262144, 10, 5, 50)])["verdict"] == "GO"
    assert g41_rule([mk(128, 262144, 10, 5, 55)])["verdict"] == "NO-GO"
    d = g41_rule([mk(512, big, 10, 4, 8), mk(128, 262144, 10, 4, 8)])["deciding"]
    assert len(d) == 2 and all({"cpu_ms", "resident_ms", "upload_ms", "speed_ratio_cpu_over_resident"} <= set(x) for x in d)
    print("self-test ok")
    return 0


# ---- helpers ---------------------------------------------------------------------------------

def _cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def physical_cores() -> int:
    cores = set()
    phys = core = None
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("physical id"):
            phys = line.split(":", 1)[1].strip()
        elif line.startswith("core id"):
            core = line.split(":", 1)[1].strip()
        elif not line.strip() and phys is not None and core is not None:
            cores.add((phys, core))
            phys = core = None
    if phys is not None and core is not None:
        cores.add((phys, core))
    return len(cores) or (os.cpu_count() or 1)


def thread_counts() -> list[int]:
    logical = os.cpu_count() or 1
    return sorted({1, physical_cores(), logical})


def mem_available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def git_info() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "code_dirty": bool(run("status", "--porcelain", "--", str(HERE))),
        }
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "code_dirty": None}


def stats(xs: list[float]) -> dict[str, float]:
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs)}


def host_and_device_bytes(P: int, N: int, e: int) -> tuple[int, int]:
    """Conservative byte counts. host: numpy replica + CPU bench copy (not simultaneous, counted
    together) + one tile's staging + readback staging + out_host. device: resident buffers."""
    replica = P * N * 16 + P * N * 4 + P * 40
    tile = min(P, gpu.MAX_TILE)
    tile_stage = tile * (N * 16 + N * 4 + 40)
    host = 2 * replica + tile_stage + tile * 3 * 8 + P * 3 * 8
    device = P * N * (2 * e + 4) + P * 5 * e + P * 3 * e
    return host, device


def budget_reason(P: int, N: int, fraction: float, avail: int, heap: int, integrated: bool) -> tuple[str | None, dict[str, int]]:
    host64, dev64 = host_and_device_bytes(P, N, 8)
    limit_host = int(fraction * avail)
    limit_dev = int(fraction * heap)
    info = {"host_bytes": host64, "device_bytes": dev64, "limit_host": limit_host, "limit_device": limit_dev}
    if integrated:
        if host64 + dev64 > limit_host:
            return f"integrated GPU: host+device f64 {host64 + dev64} B > {fraction} x MemAvailable {limit_host} B", info
    else:
        if host64 > limit_host:
            return f"host f64 {host64} B > {fraction} x MemAvailable {limit_host} B", info
        if dev64 > limit_dev:
            return f"device-resident f64 {dev64} B > {fraction} x device-local heap {limit_dev} B", info
    return None, info


def write_truncated_oracles(base: gpu.Case, base_dir: Path, out_parent: Path, cpu_bin: Path, draws: list[int]) -> dict[int, np.ndarray]:
    """Scratch copies of base with the first N draws, one per N, oracle-computed before any timing."""
    refs: dict[int, np.ndarray] = {}
    root = out_parent / "sweep-trunc"
    for n in draws:
        d = root / f"n{n}"
        d.mkdir(parents=True, exist_ok=True)
        np.ascontiguousarray(base.params[:, :n, :]).astype("<f8").tofile(d / "params.f64")
        np.ascontiguousarray(base.mask[:, :n]).astype("<u4").tofile(d / "mask.u32")
        base.pixels.astype("<f8").tofile(d / "pixels.f64")
        meta = json.loads((base_dir / "case.json").read_text())
        meta.update({"P": base.p, "N": n})
        (d / "case.json").write_text(json.dumps(meta, indent=2))
        run([str(cpu_bin), "oracle", str(d)])
        refs[n] = np.fromfile(d / "quantiles.f64", dtype="<f8").reshape(base.p, 3)
    return refs


def run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"error: {' '.join(cmd)} exited {proc.returncode}\n{proc.stderr}")
    return proc.stdout


def replicate(base: gpu.Case, P: int, N: int) -> gpu.Case:
    reps = P // BLOCK
    return gpu.Case(
        p=P, n=N, z_a=base.z_a, z_b=base.z_b, ascending=base.ascending,
        params=np.tile(base.params[:, :N, :], (reps, 1, 1)),
        mask=np.tile(base.mask[:, :N], (reps, 1)),
        pixels=np.tile(base.pixels, (reps, 1)),
    )


# ---- measurement -----------------------------------------------------------------------------

def cpu_point(cpu_bin: Path, base_dir: Path, P: int, N: int, threads: list[int], repeats: int) -> dict[str, Any]:
    per: dict[str, Any] = {}
    level = None
    for t in threads:
        out = json.loads(run([str(cpu_bin), "bench", str(base_dir), "--pixels", str(P), "--draws", str(N),
                              "--threads", str(t), "--repeats", str(repeats)]))
        level = out["level"]
        warm = out["warm_ms"]
        per[str(t)] = {"first_run_ms": out["first_run_ms"], "warm_ms": warm,
                       "warm_median_ms": statistics.median(warm), "warm_min_ms": min(warm), "warm_max_ms": max(warm)}
    best_t = min(per, key=lambda k: per[k]["warm_median_ms"])
    return {"threads": threads, "per_thread": per, "query_ms": per[best_t]["warm_median_ms"],
            "threads_used": int(best_t), "simd_level": level}


def gpu_point(runner_args: dict[str, Any], case: gpu.Case, ref_prefix: np.ndarray, precision: str,
              repeats: int) -> dict[str, Any]:
    runner = gpu.UncertaintyRunner(**runner_args)
    try:
        first_up = runner.upload(case)["upload_s"] * 1e3
        q0 = runner.query(case.z_a, case.z_b)
        first_disp, first_read = q0["dispatch_s"] * 1e3, q0["readback_s"] * 1e3
        first_out = q0["out"].copy()
        if precision == "f64":
            res = gpu.compare(first_out[:BLOCK], ref_prefix)
            if res["mismatches"] != 0:
                raise SystemExit(f"parity failure on first {BLOCK} pixels, N={case.n}: {res['mismatches']} mismatches")
        else:
            err = gpu.error_report(first_out[:BLOCK], ref_prefix)
        ups, disps, reads, resid = [], [], [], []
        for _ in range(repeats):
            q = runner.query(case.z_a, case.z_b)
            disps.append(q["dispatch_s"] * 1e3)
            reads.append(q["readback_s"] * 1e3)
            resid.append(disps[-1] + reads[-1])
        if precision == "f64":
            out = q["out"]
            blocks = out.reshape(-1, BLOCK, 3).view(np.uint64)
            if not (blocks == blocks[0]).all():
                raise SystemExit(f"whole-output check failed: blocks differ bitwise, N={case.n} P={case.p}")
            res = gpu.compare(out[:BLOCK], ref_prefix)
            if res["mismatches"] != 0:
                raise SystemExit(f"whole-output check failed: first block oracle mismatches={res['mismatches']}")
        for _ in range(repeats):
            ups.append(runner.upload(case)["upload_s"] * 1e3)
    finally:
        runner.close()
    row = {
        "first_run_ms": {"upload": first_up, "dispatch": first_disp, "readback": first_read},
        "upload_ms": stats(ups),
        "dispatch_ms": stats(disps),
        "readback_ms": stats(reads),
        "resident_query_ms": stats(resid),
    }
    row["round_trip_ms"] = row["upload_ms"]["median"] + row["resident_query_ms"]["median"]
    if precision == "f64":
        row["parity"] = {"checked_pixels": BLOCK, "mismatches": 0}
        row["whole_output"] = {"blocks": case.p // BLOCK, "bitwise_equal_to_first_block": True}
    else:
        row["error"] = err
    return row


def main_sweep(args: argparse.Namespace) -> int:
    base_dir: Path = args.base_dir
    base = gpu.load_case(base_dir)
    if base.p != BLOCK or base.n != 512:
        raise SystemExit(f"--base-dir must be the 4096 x 512 base case, got P={base.p} N={base.n}")
    out_path: Path = args.out
    out_parent = out_path.parent
    out_parent.mkdir(parents=True, exist_ok=True)
    spv_dir = out_parent / "spv"
    for p in args.pixels:
        if p % BLOCK or p <= 0:
            raise SystemExit(f"--pixels must be positive multiples of {BLOCK}: {p}")
    for n in args.draws:
        if not 1 <= n <= gpu.MAX_N:
            raise SystemExit(f"--draws must be in [1, {gpu.MAX_N}]: {n}")

    # Probe the device once: an unmatched --device-match fails here, before any timing.
    spv64 = gpu.compile_variant("f64", spv_dir / "uncertainty.spv")
    probe = gpu.UncertaintyRunner(spv64, device_match=args.device_match)
    dev = dict(probe.device_info)
    heap = max(
        (probe.mem_props.memoryHeaps[i].size for i in range(probe.mem_props.memoryHeapCount)
         if probe.mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL),
        default=0,
    )
    probe.close()
    integrated = dev.get("device_type") == VK_DEVICE_TYPE_INTEGRATED
    avail = mem_available_bytes()
    threads = thread_counts()
    print(f"device: {dev['name']} driver={dev.get('driver_version')} api={dev.get('api_version')}")
    print(f"threads={threads} MemAvailable={avail} device-local heap={heap} integrated={integrated}")

    refs = write_truncated_oracles(base, base_dir, out_parent, args.cpu_bin, args.draws)
    spv32 = gpu.compile_variant("f32", spv_dir / "uncertainty_f32.spv")

    rows: list[dict[str, Any]] = []
    meta = {
        "tolerance": {"abs": TOL_ABS, "rel": TOL_REL},
        "timing_notes": ("f32: input narrowing happens before the upload timer (outside upload_s); "
                         "widening the readback into the f64 host array is inside readback_s. "
                         "upload_s covers staging map and memcpy, command recording, buffer copies and the fence wait; "
                         "buffer allocation, fence creation and f32 narrowing are outside it. "
                         "dispatch_s includes command recording."),
        "host": platform.node(), "cpu_model": _cpu_model(), "thread_counts": threads,
        "device": dev, "device_local_heap_bytes": heap, "mem_available_bytes": avail,
        "base_dir": str(base_dir), "cpu_bin": str(args.cpu_bin), "repeats": args.repeats,
        "memory_fraction": args.memory_fraction, "git": git_info(),
        "utc_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    def write(status_text: str) -> None:
        out_path.write_text(json.dumps({"status": status_text, **meta, "rows": rows,
                                        "g41_rule": g41_rule(rows) if rows else None,
                                        "verdict_printed": "R9700" in dev["name"]}, indent=2))

    for N in args.draws:
        for P in args.pixels:
            t_point = datetime.now()
            skip, info = budget_reason(P, N, args.memory_fraction, avail, heap, integrated)
            row: dict[str, Any] = {"draws": N, "pixels": P, "skipped": None}
            if skip:
                row["skipped"] = {"reason": skip, **info}
                rows.append(row)
                print(f"  N={N} P={P}: SKIPPED ({skip})", flush=True)
                write("running")
                continue
            # CPU subprocesses first; replicas are built only after they have exited.
            row["cpu"] = cpu_point(args.cpu_bin, base_dir, P, N, threads, args.repeats)
            gc.collect()
            case = replicate(base, P, N)
            ref = refs[N]
            row["f64"] = gpu_point({"spv_path": spv64, "device_match": args.device_match,
                                    "tile_pixels": gpu.DEFAULT_TILE, "precision": "f64"},
                                   case, ref[:BLOCK], "f64", args.repeats)
            row["f32"] = gpu_point({"spv_path": spv32, "device_match": args.device_match,
                                    "tile_pixels": gpu.DEFAULT_TILE, "precision": "f32"},
                                   case, ref[:BLOCK], "f32", args.repeats)
            del case
            gc.collect()
            res_med = row["f64"]["resident_query_ms"]["median"]
            up_med = row["f64"]["upload_ms"]["median"]
            row["f64"]["break_even_queries"] = break_even(up_med, row["cpu"]["query_ms"], res_med)
            rows.append(row)
            print(f"  N={N} P={P}: cpu={row['cpu']['query_ms']:.3f}ms "
                  f"f64 up={up_med:.3f} disp={row['f64']['dispatch_ms']['median']:.3f} "
                  f"read={row['f64']['readback_ms']['median']:.3f} resident={res_med:.3f} "
                  f"be={row['f64']['break_even_queries']} "
                  f"f32 resident={row['f32']['resident_query_ms']['median']:.3f} "
                  f"err={row['f32']['error']['max_abs_err']:.3e} "
                  f"({(datetime.now() - t_point).total_seconds():.1f}s)", flush=True)
            write("running")
    write("complete")
    rule = g41_rule(rows)
    print(f"wrote {out_path}")
    if "R9700" in dev["name"]:
        print(f"G41 verdict: {rule['verdict']}")
        for d in rule["deciding"]:
            print(f"  deciding: {d}")
    else:
        print(f"G41 rule: {rule['verdict']} -- not a verdict (device {dev['name']!r} is not R9700)")
        for d in rule["deciding"]:
            print(f"  deciding: {d}")
    return 0


def render_markdown(path: Path) -> str:
    data = json.loads(path.read_text())
    lines = [
        "| N | pixels | CPU query ms (threads) | f64 upload ms | f64 dispatch ms | f64 readback ms | "
        "f64 resident ms | f64 round trip ms | f64 break-even | f32 resident ms | f32 max abs err |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data["rows"]:
        if r["skipped"]:
            lines.append(f"| {r['draws']} | {r['pixels']:,} | skipped: {r['skipped']['reason']} |" + " |" * 9)
            continue
        f, g, c = r["f64"], r["f32"], r["cpu"]
        lines.append(
            f"| {r['draws']} | {r['pixels']:,} | {c['query_ms']:.3f} ({c['threads_used']}) | "
            f"{f['upload_ms']['median']:.3f} | {f['dispatch_ms']['median']:.3f} | {f['readback_ms']['median']:.3f} | "
            f"{f['resident_query_ms']['median']:.3f} | {f['round_trip_ms']:.3f} | "
            f"{f['break_even_queries'] if f['break_even_queries'] is not None else 'null'} | "
            f"{g['resident_query_ms']['median']:.3f} | {g['error']['max_abs_err']:.3e} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CPU SIMD vs Vulkan resident sweep for uncertainty quantiles.")
    ap.add_argument("--self-test", action="store_true", help="run the G41 rule asserts and exit")
    ap.add_argument("--markdown", type=Path, default=None, help="print the table for a sweep JSON and exit")
    ap.add_argument("--base-dir", type=Path)
    ap.add_argument("--cpu-bin", type=Path)
    ap.add_argument("--device-match")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pixels", type=lambda s: [int(x) for x in s.split(",")], default=DEFAULT_PIXELS)
    ap.add_argument("--draws", type=lambda s: [int(x) for x in s.split(",")], default=DEFAULT_DRAWS)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--memory-fraction", type=float, default=0.8)
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.markdown is not None:
        print(render_markdown(args.markdown))
        return 0
    missing = [name for name, v in (("--base-dir", args.base_dir), ("--cpu-bin", args.cpu_bin),
                                    ("--device-match", args.device_match), ("--out", args.out)) if v in (None, "")]
    if missing:
        ap.error(f"sweep requires {', '.join(missing)}")
    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    try:
        return main_sweep(args)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
