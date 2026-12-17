#!/usr/bin/env python3
"""Append the DuckDB extension metadata footer to a shared library.

Format follows duckdb/extension-ci-tools scripts/append_extension_metadata.py
(rev b8d325c37e82160886579880707493bd358c0e62, MIT licence).
"""
import argparse
import shutil


def pad(s: str) -> bytes:
    b = s.encode("ascii")
    assert len(b) <= 32, s
    return b + b"\x00" * (32 - len(b))


p = argparse.ArgumentParser()
p.add_argument("-l", "--library-file", required=True)
p.add_argument("-n", "--extension-name", required=True)
p.add_argument("-o", "--out-file", default="")
p.add_argument("-p", "--duckdb-platform", required=True)
p.add_argument("-dv", "--duckdb-version", required=True)
p.add_argument("-ev", "--extension-version", required=True)
p.add_argument("--abi-type", default="C_STRUCT")
a = p.parse_args()
out = a.out_file or a.extension_name + ".duckdb_extension"
shutil.copyfile(a.library_file, out)
with open(out, "ab") as f:
    f.write(b"\x00\x93\x04\x10duckdb_signature\x80\x04")
    for field in ("", "", "", a.abi_type, a.extension_version, a.duckdb_version, a.duckdb_platform, "4"):
        f.write(pad(field))
    f.write(b"\x00" * 256)
print(f"stamped {out}")
