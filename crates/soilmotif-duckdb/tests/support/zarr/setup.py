#!/usr/bin/env python3
"""Fixture and read-counting loopback HTTP server for tests/sql/zarr_scan.test.

`setup.py setup` (started by scripts/run-slt.py): builds the fixture with the prebuilt
`zarr_fixture` example, prints `KEY=VALUE` lines and `READY`, serves until it reads
`teardown` on stdin, then asserts the request counters and exits 0 on success.

Store layout: 3x3 tiles (32x32 px), one shard file per tile. The partial bbox used by the
tests covers tiles (0,0) and (0,1) only; the other seven tiles are "denied":
  * `store_denied` (HTTP and local): denied tile files return 403 / are chmod 000, so any
    read of an out-of-bbox tile fails the query. HTTP requests to it are counted.
  * `store_ctl` (HTTP alias of the same files): the control query must hit a denied key.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

KEEP = {(0, 0), (0, 1)}
ALL = {(a, b) for a in range(3) for b in range(3)}
ARR2 = ["z_max", "m_max"]
ARR3 = ["soc_c0", "soc_c1", "soc_c2", "boundary_m", "boundary_z"]


def tile_keys(tiles):
    ks = set()
    for ty, tx in tiles:
        ks.update(f"{a}/c/{ty}/{tx}" for a in ARR2)
        ks.update(f"{a}/c/0/{ty}/{tx}" for a in ARR3)
    return ks


count = Counter()  # (alias, key) -> requests
lock = threading.Lock()
ALIAS = {"store": "store", "store_denied": "store_denied", "store_ctl": "store_denied"}
DENIED = tile_keys(ALL - KEEP)


def make_handler(root):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.serve(False)

        def do_GET(self):
            self.serve(True)

        def reply(self, code, body=b"", headers=()):
            self.send_response(code)
            for k, v in headers:
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def serve(self, with_body):
            parts = self.path.split("?")[0].lstrip("/").split("/", 1)
            if len(parts) != 2 or parts[0] not in ALIAS or ".." in parts[1]:
                return self.reply(404)
            alias, key = parts
            with lock:
                count[(alias, key)] += 1
            if alias != "store" and any(key.startswith(d) for d in DENIED):
                return self.reply(403)
            f = root / ALIAS[alias] / key
            if not f.is_file():
                return self.reply(404)
            data = f.read_bytes()
            rng = self.headers.get("Range")
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip()) if rng else None
            if m:
                a, b = m.groups()
                if a == "":
                    s, e = max(len(data) - int(b), 0), len(data) - 1
                else:
                    s, e = int(a), min(int(b or len(data) - 1), len(data) - 1)
                if s >= len(data):
                    return self.reply(416, headers=[("Content-Range", f"bytes */{len(data)}")])
                return self.reply(
                    206, data[s : e + 1],
                    [("Content-Range", f"bytes {s}-{e}/{len(data)}"), ("Accept-Ranges", "bytes")],
                )
            self.reply(200, data, [("Accept-Ranges", "bytes")])

    return H


def check():
    def hits(alias, keys):
        return sum(count[(alias, k)] for k in keys)

    keep, denied = tile_keys(KEEP), DENIED
    errs = []
    if not all(count[("store", k)] > 0 for k in tile_keys(ALL)):
        errs.append("full-bbox query did not fetch every tile of store (counter control)")
    if hits("store_denied", denied) != 0:
        errs.append(f"partial query fetched out-of-bbox tiles: {hits('store_denied', denied)} requests")
    if not all(count[("store_denied", k)] > 0 for k in keep):
        errs.append("partial query did not fetch the intersecting tiles")
    if hits("store_ctl", denied) < 1:
        errs.append("control query made no request for denied keys (403 not attributable)")
    for e in errs:
        print("teardown:", e)
    return not errs


def main():
    crate = Path(__file__).resolve().parents[3]
    target = Path(os.environ.get("CARGO_TARGET_DIR", crate.parents[1] / "target"))
    binary = target / "debug" / "examples" / "zarr_fixture"
    root = Path(tempfile.mkdtemp(prefix="zarr-fixture-"))
    try:
        subprocess.run([str(binary), str(root)], check=True)
        shutil.copytree(root / "store", root / "store_denied")
        for k in DENIED:
            (root / "store_denied" / k).chmod(0)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(root))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        for k, v in {
            "LOCAL": root / "store",
            "LOCAL_DENIED": root / "store_denied",
            "LOCAL_NOZ": root / "store_noz",
            "URL": f"{url}/store",
            "URL_DENIED": f"{url}/store_denied",
            "URL_CTL": f"{url}/store_ctl",
            "EXPECTED": root / "expected.csv",
        }.items():
            print(f"{k}={v}")
        print("READY", flush=True)
        sys.stdin.readline()
        srv.shutdown()
        sys.exit(0 if check() else 1)
    finally:
        for p in (root / "store_denied").rglob("*"):
            p.chmod(0o755 if p.is_dir() else 0o644)
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
