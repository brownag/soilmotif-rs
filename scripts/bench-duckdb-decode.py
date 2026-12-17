#!/usr/bin/env python3
"""Benchmark local DuckDB Zarr decode policies in one process per worker budget."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from threading import Barrier, BrokenBarrierError
from time import perf_counter


POLICIES = ("serial", "shared", "borrow")
BARRIER_TIMEOUT_SECONDS = 30


def integer_list(value):
    try:
        numbers = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if min(numbers) < 0 or len(set(numbers)) != len(numbers):
        raise argparse.ArgumentTypeError("expected distinct nonnegative integers")
    return numbers


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ny", type=int)
    parser.add_argument("--nx", type=int)
    parser.add_argument("--budgets", type=integer_list, help="worker budgets, e.g. 0,2,4")
    parser.add_argument("--cpus", type=integer_list, help="Linux CPU IDs, e.g. 0,2")
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--child-budget", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.ny is None:
        args.ny = 80 if args.smoke else 2000
    if args.nx is None:
        args.nx = 90 if args.smoke else 2000
    if args.budgets is None:
        args.budgets = (0, 2) if args.smoke else (2, 4)
    if args.repetitions is None:
        args.repetitions = 1 if args.smoke else 3
    if min(args.ny, args.nx, args.repetitions) < 1:
        parser.error("dimensions and repetitions must be positive")
    for name, variable, kind in (
        ("store", "SOILMOTIF_BENCH_STORE", Path.is_dir),
        ("extension", "SOILMOTIF_BENCH_EXTENSION", Path.is_file),
    ):
        value = os.environ.get(variable)
        if not value or not kind(Path(value)):
            parser.error(f"{variable} must point to an existing local {name}")
        setattr(args, name, str(Path(value).resolve()))
    return args


def configure_affinity(requested):
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        return {"requested": requested, "effective": None, "status": "unavailable"}
    inherited = os.sched_getaffinity(0)
    if requested is not None:
        if not set(requested) <= inherited:
            raise ValueError(f"requested CPUs {requested} outside inherited mask {sorted(inherited)}")
        os.sched_setaffinity(0, requested)
    effective = os.sched_getaffinity(0)
    if requested is not None and effective != set(requested):
        raise ValueError(f"requested CPUs {requested}, but got {sorted(effective)}")
    return {
        "requested": requested,
        "effective": sorted(effective),
        "status": "applied" if requested is not None else "inherited",
    }


def cgroup_quota():
    """Report readable CPU quota files along the process's cgroup ancestry."""
    membership = Path("/proc/self/cgroup")
    root = Path("/sys/fs/cgroup")
    checked = []
    limits = []
    try:
        groups = membership.read_text().splitlines()
    except OSError as error:
        return {"checked": checked, "limits": limits, "error": str(error)}

    for line in groups:
        _, controllers, group = line.split(":", 2)
        if controllers == "":
            mounts = (root,)
            names = ("cpu.max",)
        elif "cpu" in controllers.split(","):
            mounts = (root / controllers, root / "cpu,cpuacct", root / "cpu")
            names = ("cpu.cfs_quota_us", "cpu.cfs_period_us")
        else:
            continue
        for mount in dict.fromkeys(mounts):
            leaf = mount / group.lstrip("/")
            for directory in (leaf, *leaf.parents):
                if directory != mount and mount not in directory.parents:
                    break
                files = [directory / name for name in names]
                checked.extend(map(str, files))
                try:
                    values = [file.read_text().strip() for file in files]
                except OSError:
                    continue
                quota, period = values[0].split() if len(values) == 1 else values
                cpus = None if quota in ("max", "-1") else int(quota) / int(period)
                limits.append({"files": list(map(str, files)), "values": values, "cpus": cpus})
    return {
        "checked": checked,
        "limits": limits,
        "readable_cap_cpus": min(
            (limit["cpus"] for limit in limits if limit["cpus"] is not None),
            default=None,
        ),
    }


def query_specs(ny, nx, smoke):
    # Match the fixture grid and narrow windows in bench-zarr-layout.py.
    start, width = (60, 9) if smoke else (50, 101)
    y0, x0 = min(start, ny - 1), min(start, nx - 1)
    return {
        "full": (0, ny, 0, nx),
        "narrow": (y0, min(y0 + width, ny), x0, min(x0 + width, nx)),
    }


def scan_sql(window, policy):
    y0, y1, x0, x1 = window
    return f"""
        SELECT count(*), bit_xor(row_hash), sum(row_hash)
        FROM (
            SELECT hash(y, x, soc_stock_mg_ha, fine_earth_mass_g_cm2, equiv_depth_cm) AS row_hash
            FROM read_soilmotif_zarr(?, m_a := 5.0, m_b := 30.0,
                y_min := {(4501 - y1) / 100:.2f}, y_max := {(4500 - y0) / 100:.2f},
                x_min := {(-12000 + x0) / 100:.2f}, x_max := {(-12001 + x1) / 100:.2f},
                decode_policy := '{policy}')
        )
    """


def fingerprint(row):
    count, xor, total = row
    return {"count": count, "xor": f"{xor:016x}", "sum": str(total)}


def connect(duckdb, extension):
    connection = duckdb.connect(config={"allow_unsigned_extensions": True, "threads": 1})
    try:
        escaped = extension.replace("'", "''")
        connection.execute(f"LOAD '{escaped}'")
    except Exception:
        connection.close()
        raise
    return connection


def run_batch(duckdb, args, specs, references, policy, queries):
    released_at = None

    def release():
        nonlocal released_at
        released_at = perf_counter()

    barrier = Barrier(len(queries), action=release, timeout=BARRIER_TIMEOUT_SECONDS)

    def client(query):
        sql = scan_sql(specs[query], policy)
        try:
            connection = connect(duckdb, args.extension)
        except Exception:
            barrier.abort()
            raise
        with connection:
            barrier.wait()
            start = perf_counter()
            row = connection.execute(sql, [args.store]).fetchone()
            finished_at = perf_counter()
        result = fingerprint(row)
        if result != references[query]:
            raise ValueError(f"{policy}/{query}: expected {references[query]}, got {result}")
        return finished_at, {"query": query, "latency_ms": (finished_at - start) * 1000, **result}

    with ThreadPoolExecutor(max_workers=len(queries)) as executor:
        jobs = [executor.submit(client, query) for query in queries]
    # Prefer the originating error to a peer's broken barrier.
    for job in jobs:
        error = job.exception()
        if error is not None and not isinstance(error, BrokenBarrierError):
            raise error
    results = [job.result() for job in jobs]
    makespan_ms = (max(finished_at for finished_at, _ in results) - released_at) * 1000
    return {"makespan_ms": makespan_ms, "clients": [result for _, result in results]}


def rotate(items, offset):
    offset %= len(items)
    return items[offset:] + items[:offset]


def spread(samples):
    return {"median": statistics.median(samples), "min": min(samples), "max": max(samples)}


def summarize(batches):
    summaries = []
    for policy, workload in dict.fromkeys((row["policy"], row["workload"]) for row in batches):
        selected = [row for row in batches if (row["policy"], row["workload"]) == (policy, workload)]
        latencies = {}
        for row in selected:
            for client in row["clients"]:
                latencies.setdefault(client["query"], []).append(client["latency_ms"])
        summaries.append({
            "policy": policy,
            "workload": workload,
            "latency_ms": {query: spread(samples) for query, samples in latencies.items()},
            "makespan_ms": spread([row["makespan_ms"] for row in selected]),
        })
    return summaries


def peak_rss():
    try:
        import resource
    except ImportError:
        return {"value": None, "unit": None, "scope": "budget_process_lifetime"}
    return {
        "value": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "unit": "bytes" if sys.platform == "darwin" else "KiB",
        "scope": "budget_process_lifetime",
    }


def run_budget(args):
    affinity = configure_affinity(args.cpus)
    quota = cgroup_quota()
    import duckdb

    specs = query_specs(args.ny, args.nx, args.smoke)
    references = {}
    with connect(duckdb, args.extension) as connection:
        for query, (y0, y1, x0, x1) in specs.items():
            row = connection.execute(scan_sql(specs[query], "serial"), [args.store]).fetchone()
            expected_count = (y1 - y0) * (x1 - x0)
            if row[0] != expected_count:
                raise ValueError(f"{query}: expected {expected_count} rows, got {row[0]}")
            references[query] = fingerprint(row)

    workloads = [("full-1", ("full",)), ("full-2", ("full",) * 2)]
    if not args.smoke:
        workloads.append(("full-4", ("full",) * 4))
    workloads.append(("mixed", ("full", "narrow")))
    warmup_order = []
    if not args.smoke:
        for workload, queries in workloads:
            for policy in POLICIES:
                run_batch(duckdb, args, specs, references, policy, queries)
                warmup_order.append({"policy": policy, "workload": workload})

    batches = []
    for repetition in range(args.repetitions):
        for index, (workload, queries) in rotate(list(enumerate(workloads)), repetition):
            for policy in rotate(POLICIES, repetition + index):
                batch = run_batch(duckdb, args, specs, references, policy, queries)
                batches.append({
                    "repetition": repetition + 1,
                    "policy": policy,
                    "workload": workload,
                    **batch,
                })
    return {
        "budget": args.child_budget,
        "pid": os.getpid(),
        "duckdb_version": duckdb.__version__,
        "affinity": affinity,
        "cgroup_cpu_quota": quota,
        "references": references,
        "warmup_order": warmup_order,
        "batches": batches,
        "summaries": summarize(batches),
        "peak_rss": peak_rss(),
    }


def main():
    args = parse_args()
    if args.child_budget is not None:
        print(json.dumps(run_budget(args), allow_nan=False))
        return

    results = []
    for budget in args.budgets:
        child = subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--child-budget", str(budget)],
            env={**os.environ, "SOILMOTIF_DECODE_WORKERS": str(budget)},
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        result = json.loads(child.stdout)
        if results and result["references"] != results[0]["references"]:
            raise ValueError(f"budget {budget}: serial references differ from first child")
        results.append(result)

    report = {
        "smoke": args.smoke,
        "store": args.store,
        "extension": args.extension,
        "dimensions": [args.ny, args.nx],
        "query_index_windows": query_specs(args.ny, args.nx, args.smoke),
        "budgets": results,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
