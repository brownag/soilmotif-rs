#!/usr/bin/env python3
"""Fixture for tests/sql/transition.test, started by scripts/run-slt.py.

Builds the stores with the prebuilt `transition_fixture` example. In `denied`, only tile
(0,0) can be read, so a query fails if it reads a tile outside its bbox.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

crate = Path(__file__).resolve().parents[3]
target = Path(os.environ.get("CARGO_TARGET_DIR", crate.parents[1] / "target"))
root = Path(tempfile.mkdtemp(prefix="transition-fixture-"))
try:
    subprocess.run([str(target / "debug/examples/transition_fixture"), str(root)], check=True)
    shutil.copytree(root / "original", root / "denied")
    shards = [
        p
        for p in (root / "denied").glob("*/c/**/*")
        if p.is_file() and p.parent.name != "c"  # not a coordinate
    ]
    denied = [p for p in shards if p.parts[-2:] != ("0", "0")]
    assert denied and len(denied) < len(shards)
    for p in denied:
        p.chmod(0)
    for name in ("original", "log_ratio", "no_mass", "denied"):
        print(f"{name.upper()}={root / name}")
    print(f"PROFILES={root / 'profiles.csv'}")
    print("READY", flush=True)
    sys.stdin.readline()
finally:
    shutil.rmtree(root, ignore_errors=True)
