#!/usr/bin/env python3
"""Minimal SQLLogicTest runner: run-slt.py <extension-file> <test-file>.

Supports `statement ok|error`, `query <types>` with `----` results, `#` comments.
`statement error` may carry `----` lines: each must be a substring of the error message.
`${VAR}` is replaced from the environment. If `tests/support/<stem or first word of stem>/setup.py` exists it is started first: it prints `KEY=VALUE` lines (exported for substitution)
then `READY`, and stays running. After the test the runner writes `teardown` to its stdin;
it must run its checks and exit 0. The child is always killed on exit.
"""
import os
import re
import subprocess
import sys

import duckdb

ext, test = sys.argv[1], sys.argv[2]
stem = os.path.splitext(os.path.basename(test))[0]
support = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(test))), "support")
setup = next(
    (p for d in (stem, stem.split("_")[0]) if os.path.exists(p := os.path.join(support, d, "setup.py"))),
    "",
)
env = dict(os.environ)
child = None


def finish(rc):
    if child is not None:
        if rc == 0:
            try:
                child.stdin.write("teardown\n")
                child.stdin.flush()
                out = child.stdout.read()
                if out:
                    print(out, end="")
                if child.wait(timeout=60) != 0:
                    print(f"{setup}: teardown failed")
                    rc = 1
            except Exception as e:  # noqa: BLE001
                print(f"{setup}: teardown error {e}")
                rc = 1
        if child.poll() is None:
            child.kill()
            child.wait()
    sys.exit(rc)


try:
    if setup:
        child = subprocess.Popen(
            [sys.executable, setup, "setup"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        for line in child.stdout:
            line = line.strip()
            if line == "READY":
                break
            k, _, v = line.partition("=")
            env[k] = v
        else:
            print(f"{setup}: exited before READY")
            finish(1)
    text = re.sub(r"\$\{(\w+)\}", lambda m: env[m.group(1)], open(test).read())
    con = duckdb.connect(config={"allow_unsigned_extensions": True})
    con.execute(f"LOAD '{ext}'")
except BaseException as e:  # noqa: BLE001
    print("ERROR", repr(e))
    finish(1)

blocks = [b.strip("\n") for b in text.split("\n\n")]
ran = failed = 0
for blk in blocks:
    lines = [l for l in blk.split("\n") if l.strip() and not l.startswith("#")]
    if not lines:
        continue
    head, rest = lines[0].split(), lines[1:]
    sql_lines = []
    expected = None
    for i, l in enumerate(rest):
        if l.strip() == "----":
            expected = rest[i + 1:]
            break
        sql_lines.append(l)
    sql = "\n".join(sql_lines)
    ran += 1
    try:
        if head[0] == "statement":
            try:
                con.execute(sql)
                ok = head[1] == "ok"
            except duckdb.Error as e:
                ok = head[1] == "error" and all(m in str(e) for m in (expected or []))
                if not ok:
                    print("ERROR", e)
        elif head[0] == "query":
            rows = con.execute(sql).fetchall()
            got = ["\t".join("NULL" if v is None else str(v) for v in r) for r in rows]
            ok = got == [e.replace(" ", "\t") if "\t" not in e else e for e in expected]
        else:
            raise ValueError(f"unknown record {head[0]}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print("ERROR", e)
    if not ok:
        failed += 1
        print(f"FAIL: {sql}")
print(f"{test}: {ran} records, {failed} failed")
finish(1 if failed or ran == 0 else 0)
