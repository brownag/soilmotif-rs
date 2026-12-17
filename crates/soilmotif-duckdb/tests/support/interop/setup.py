#!/usr/bin/env python3
"""Fixtures and loopback HTTP server for tests/sql/interop.test (started by scripts/run-slt.py).

Emits the unmodified `emit_interop_stores` output (soilmotif-zarr example) and the native
`zarr_fixture` store (plus expected.csv) into a temp dir, serves it with Range support, prints
`KEY=VALUE` lines and `READY`, and on `teardown` (stdin) asserts that the interop store files are
byte-identical to the emitted ones and that both stores were requested over HTTP.
"""
import hashlib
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

count = Counter()
lock = threading.Lock()


def make_handler(root):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, code, body=b"", headers=()):
            self.send_response(code)
            for k, v in headers:
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_HEAD(self):
            self.serve()

        def do_GET(self):
            self.serve()

        def serve(self):
            key = self.path.split("?")[0].lstrip("/")
            f = (root / key).resolve()
            if ".." in key or root.resolve() not in f.parents or not f.is_file():
                return self.reply(404)
            with lock:
                count[key.split("/")[0] if key.startswith("store") else "interop"] += 1
            data = f.read_bytes()
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
            if m:
                a, b = m.groups()
                s, e = (max(len(data) - int(b), 0), len(data) - 1) if a == "" else (
                    int(a), min(int(b or len(data) - 1), len(data) - 1))
                if s >= len(data):
                    return self.reply(416, headers=[("Content-Range", f"bytes */{len(data)}")])
                return self.reply(206, data[s:e + 1], [
                    ("Content-Range", f"bytes {s}-{e}/{len(data)}"), ("Accept-Ranges", "bytes")])
            self.reply(200, data, [("Accept-Ranges", "bytes")])

    return H


def digest(d):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


def main():
    crate = Path(__file__).resolve().parents[3]
    repo = crate.parents[1]
    target = Path(os.environ.get("CARGO_TARGET_DIR", repo / "target")) / "debug" / "examples"
    subprocess.run(["cargo", "build", "--locked", "-q", "-p", "soilmotif-zarr", "--example",
                    "emit_interop_stores"], check=True, cwd=repo, stdout=sys.stderr)
    root = Path(tempfile.mkdtemp(prefix="interop-fixture-"))
    try:
        subprocess.run([str(target / "zarr_fixture"), str(root)], check=True, stdout=sys.stderr)
        subprocess.run([str(target / "emit_interop_stores"), str(root / "interop")],
                       check=True, stdout=sys.stderr)
        store = root / "interop" / "unsharded_f32.zarr"
        before = digest(store)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(root))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        for k, v in {
            "ILOCAL": store,
            "IURL": f"{url}/interop/unsharded_f32.zarr",
            "LOCAL": root / "store",
            "URL": f"{url}/store",
            "EXPECTED": root / "expected.csv",
            "EXT_DIR": os.environ.get("DUCKDB_EXT_DIR", os.path.expanduser("~/.duckdb/extensions")),
        }.items():
            print(f"{k}={v}")
        print("READY", flush=True)
        sys.stdin.readline()
        srv.shutdown()
        errs = []
        if digest(store) != before:
            errs.append("interop store was modified")
        for k in ("interop", "store"):
            if count[k] == 0:
                errs.append(f"no HTTP request for {k}")
        for e in errs:
            print("teardown:", e)
        sys.exit(1 if errs else 0)
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
