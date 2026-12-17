#!/usr/bin/env python3
"""Minimal SQLLogicTest runner: run-slt.py <extension-file> <test-file>.

Supports `statement ok|error`, `query <types>` with `----` results, `#` comments.
"""
import sys

import duckdb

ext, test = sys.argv[1], sys.argv[2]
con = duckdb.connect(config={"allow_unsigned_extensions": True})
con.execute(f"LOAD '{ext}'")

blocks = [b.strip("\n") for b in open(test).read().split("\n\n")]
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
            except duckdb.Error:
                ok = head[1] == "error"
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
sys.exit(1 if failed or ran == 0 else 0)
