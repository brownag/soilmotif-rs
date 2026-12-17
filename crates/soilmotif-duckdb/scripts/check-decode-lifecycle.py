#!/usr/bin/env python3
"""Exercise decode ownership through DuckDB SQL using a hook-enabled extension."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import duckdb


CRATE = Path(__file__).resolve().parents[1]
TIMEOUT = 15


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


@contextmanager
def connection(extension):
    with duckdb.connect(config={"allow_unsigned_extensions": "true", "threads": "1"}) as con:
        con.load_extension(str(extension))
        yield con


def scan(store, policy, label=None):
    hook = f", decode_test_label := {literal(label)}" if label else ""
    return (
        f"SELECT * FROM read_soilmotif_zarr({literal(store)}, "
        f"decode_policy := {literal(policy)}{hook}, "
        "m_a := 5.0, m_b := 30.0, y_min := 44.05, y_max := 45.0, "
        "x_min := -120.0, x_max := -119.05)"
    )


def expect_error(con, sql, message, prefix=()):
    visible = []
    try:
        result = con.execute(sql)
        while (row := result.fetchone()) is not None:
            visible.append(row)
    except duckdb.Error as error:
        assert message.lower() in str(error).lower(), (message, str(error))
        assert visible == list(prefix[:len(visible)]), (len(visible), len(prefix))
        return str(error)
    raise AssertionError(f"expected SQL error: {message}")


def events(execution):
    return [path.name.split("-", 1)[1] for path in sorted(execution.iterdir())]


def executions(trace, label):
    return sorted(path for path in (trace / label).glob("*") if path.is_dir())


def check(trace, label, policy, admitted, count=1):
    runs = executions(trace, label)
    assert len(runs) == count, (label, runs)
    for run in runs:
        actual = [
            event
            for event in events(run)
            if not event.startswith(("chunk-", "decode-", "compute-")) and event != "arrived"
        ]
        expected = [policy, "acquire", "release"] if admitted else [policy, "fallback"]
        assert actual == expected, (run, actual, expected)
    return runs[0]


def mark(trace, label, event):
    directory = trace / label
    directory.mkdir(exist_ok=True)
    (directory / event).touch()


@contextmanager
def held_scan(extension, trace, label, policy, run):
    mark(trace, label, "hold")
    with connection(extension) as holder, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run, holder, policy, label)
        try:
            deadline = time.monotonic() + TIMEOUT
            while time.monotonic() < deadline:
                if future.done():
                    raise AssertionError(f"{label} finished before barrier: {future.exception()}")
                runs = executions(trace, label)
                if runs and "arrived" in events(runs[0]):
                    assert events(runs[0]) == [policy, "acquire", "arrived"]
                    break
                time.sleep(0.005)
            else:
                raise AssertionError(f"{label} did not reach barrier")
            yield holder, future
        finally:
            mark(trace, label, "resume")
            future.result(timeout=TIMEOUT)


def run_cases(extension, store, trace, budget):
    with connection(extension) as con:
        expected = con.execute(scan(store, "serial")).fetchall()
        assert len(expected) == 96 * 96
        if budget == 0:
            for policy in ("shared", "borrow"):
                assert con.execute(scan(store, policy, policy)).fetchall() == expected
                check(trace, policy, policy, admitted=False)
            print("budget 0: shared and borrow match 9216 serial rows; no acquisition")
            return

        def borrow_after(label):
            assert con.execute(scan(store, "borrow", label)).fetchall() == expected
            check(trace, label, "borrow", admitted=True)

        con.execute("PREPARE rerun AS " + scan(store, "borrow", "prepared"))
        for _ in range(2):
            assert con.execute("EXECUTE rerun").fetchall() == expected
        con.execute("DEALLOCATE rerun")
        check(trace, "prepared", "borrow", admitted=True, count=2)

        def complete(holder, policy, label):
            assert holder.execute(scan(store, policy, label)).fetchall() == expected

        for holding_policy in ("shared", "borrow"):
            label = f"hold-{holding_policy}"
            with held_scan(extension, trace, label, holding_policy, complete):
                for competing in ("shared", "borrow"):
                    peer = f"{label}-{competing}"
                    assert con.execute(scan(store, competing, peer)).fetchall() == expected
                    check(trace, peer, competing, admitted=holding_policy == competing == "shared")
                assert "release" not in events(executions(trace, label)[0])
            check(trace, label, holding_policy, admitted=True)
            borrow_after(f"after-{label}")

        limited = scan(store, "borrow", "limit") + " LIMIT 5"
        assert con.execute(limited).fetchall() == expected[:5]
        limit_events = events(check(trace, "limit", "borrow", admitted=True))
        assert limit_events.count("chunk-2048") == 1, limit_events
        borrow_after("after-limit")

        def interrupted(holder, policy, label):
            expect_error(holder, scan(store, policy, label), "interrupt")

        with held_scan(extension, trace, "cancel", "borrow", interrupted) as (holder, _):
            holder.interrupt()
        check(trace, "cancel", "borrow", admitted=True)
        borrow_after("after-cancel")

        mark(trace, "decode-error", "decode-1")
        expect_error(con, scan(store, "borrow", "decode-error"), "injected decode test fault: decode-1")
        assert "decode-1" in events(check(trace, "decode-error", "borrow", admitted=True))
        borrow_after("after-decode-error")

        mark(trace, "ordered-error", "compute-2")
        mark(trace, "ordered-error", "decode-3")
        error = expect_error(
            con, scan(store, "borrow", "ordered-error"), "injected decode test fault: compute-2",
            prefix=expected[:2048],
        )
        assert "decode-3" not in error, error
        assert events(check(trace, "ordered-error", "borrow", admitted=True)) == [
            "borrow", "acquire", "decode-3", "chunk-2048", "compute-2", "release"
        ]
        borrow_after("after-ordered-error")
        print("budget 2: prepared reruns, overlap, LIMIT, interrupt and both fault paths passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("--normal-extension", type=Path, help="also verify absence of the hook parameter")
    parser.add_argument("--child-store", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    extension = args.extension.resolve(strict=True)
    if args.child_store:
        run_cases(
            extension, args.child_store, Path(os.environ["SOILMOTIF_DECODE_TEST_DIR"]),
            int(os.environ["SOILMOTIF_DECODE_WORKERS"]),
        )
        return

    target = Path(os.environ.get("CARGO_TARGET_DIR", CRATE.parents[1] / "target")).resolve()
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    subprocess.run(
        ["cargo", "+stable", "build", "--offline", "--locked", "-p", "soilmotif-duckdb",
         "--example", "zarr_fixture"],
        cwd=CRATE, env=env, check=True,
    )
    with tempfile.TemporaryDirectory(prefix="soilmotif-decode-lifecycle-", dir="/tmp/opencode") as tmp:
        root = Path(tmp)
        subprocess.run([target / "debug/examples/zarr_fixture", root, "96", "96"], check=True)
        store = root / "store"
        for budget in (0, 2):
            trace = root / f"trace-{budget}"
            trace.mkdir()
            subprocess.run(
                [sys.executable, __file__, extension, "--child-store", store],
                env=dict(env, SOILMOTIF_DECODE_WORKERS=str(budget), SOILMOTIF_DECODE_TEST_DIR=str(trace)),
                check=True, timeout=90,
            )
        if args.normal_extension:
            with connection(args.normal_extension.resolve(strict=True)) as con:
                expect_error(con, scan(store, "borrow", "absent"), "invalid named parameter")
            print("normal extension: decode_test_label rejected")


if __name__ == "__main__":
    main()
