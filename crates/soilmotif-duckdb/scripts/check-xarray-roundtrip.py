#!/usr/bin/env python3
"""Opt-in G15 check: read_soilmotif_zarr -> Arrow -> xarray-sql `to_dataset` -> labeled (y, x) grids.

Builds nothing itself: needs `make -C crates/soilmotif-duckdb debug` (extension) and
`cargo build --locked --example zarr_fixture -p soilmotif-duckdb`. Optional Python deps:
duckdb==2.0.1, xarray-sql==0.8.0, xarray, zarr, pyarrow, numpy. Anything missing prints
`SKIP: <reason>` and exits 0; a failed assertion exits non-zero; success prints `OK: ...`.
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1]
REPO = CRATE.parents[1]
COLS = {"soc_stock_mg_ha": "stock_esm", "fine_earth_mass_g_cm2": "mass_esm", "equiv_depth_cm": "depth_esm"}
BOXES = {  # name -> (y_min, y_max, x_min, x_max); partial holds the nodata pixel (44.95, -119.95)
    "partial": (44.80, 45.00, -120.00, -119.80),
    "full": (44.21, 45.00, -120.00, -119.11),
}


def skip(msg):
    print(f"SKIP: {msg}")
    sys.exit(0)


def serve(root):
    """Loopback HTTP server with Range support over `root`."""

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.go(False)

        def do_GET(self):
            self.go(True)

        def go(self, body):
            f = root / self.path.split("?")[0].lstrip("/")
            if ".." in self.path or not f.is_file():
                code, data, hdr = 404, b"", []
            else:
                data, code, hdr = f.read_bytes(), 200, [("Accept-Ranges", "bytes")]
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
                if m:
                    a, b = m.groups()
                    n = len(data)
                    s, e = (max(n - int(b), 0), n - 1) if a == "" else (int(a), min(int(b or n - 1), n - 1))
                    if s >= n:
                        code, data, hdr = 416, b"", [("Content-Range", f"bytes */{n}")]
                    else:
                        code, hdr = 206, [("Content-Range", f"bytes {s}-{e}/{n}"), ("Accept-Ranges", "bytes")]
                        data = data[s : e + 1]
            self.send_response(code)
            for k, v in hdr:
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            if body:
                self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def close(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extension", default=str(CRATE / "build/debug/soilmotif.duckdb_extension"))
    ap.add_argument("--fixture-bin", default=str(Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target")) / "debug/examples/zarr_fixture"))
    args = ap.parse_args()
    try:
        import duckdb
        import numpy as np
        import xarray as xr
        import xarray_sql as xql
        import zarr  # noqa: F401  (xarray's zarr backend)
        import pyarrow  # noqa: F401
    except ImportError as e:
        skip(f"missing Python dependency ({e.name}); see crates/soilmotif-duckdb/README.md")
    if not Path(args.extension).is_file():
        skip(f"extension not found: {args.extension} (run `make -C crates/soilmotif-duckdb debug`)")
    if not Path(args.fixture_bin).is_file():
        skip(f"fixture binary not found: {args.fixture_bin} (cargo build --locked --example zarr_fixture -p soilmotif-duckdb)")

    with tempfile.TemporaryDirectory(prefix="xarray-roundtrip-") as tmp:
        root = Path(tmp)
        subprocess.run([args.fixture_bin, str(root)], check=True)
        srv = serve(root)
        try:
            exp = {}
            with open(root / "expected.csv") as f:
                for r in csv.DictReader(f):
                    exp[(round(float(r["y"]) * 100), round(float(r["x"]) * 100))] = {
                        k: float(r[v]) if r[v] != "" else float("nan") for k, v in COLS.items()
                    }
            tmpl = xr.open_zarr(root / "store", consolidated=None)[["z_max"]]  # (y, x) template
            con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
            con.execute(f"LOAD '{args.extension}'")
            paths = {"local": str(root / "store"), "http": f"http://127.0.0.1:{srv.server_address[1]}/store"}
            n_nan = 0
            for box, (y0, y1, x0, x1) in BOXES.items():
                res = {}
                for kind, p in paths.items():
                    rel = con.sql(
                        f"SELECT * FROM read_soilmotif_zarr('{p}', m_a := 5.0, m_b := 30.0, "
                        f"y_min := {y0}, y_max := {y1}, x_min := {x0}, x_max := {x1})"
                    )
                    ds = xql.to_dataset(rel, template=tmpl)
                    assert set(ds.dims) == {"y", "x"}, f"{box}/{kind}: dims {dict(ds.sizes)}"
                    ny, nx = round((y1 - y0) * 100) + 1, round((x1 - x0) * 100) + 1
                    assert (ds.sizes["y"], ds.sizes["x"]) == (ny, nx), f"{box}/{kind}: shape {dict(ds.sizes)}"
                    ys = sorted(ds.y.values, reverse=True)
                    xs = sorted(ds.x.values)
                    assert np.allclose(ys, [(round(y1 * 100) - i) / 100 for i in range(ny)], rtol=0, atol=1e-12), f"{box}/{kind}: y coords"
                    assert np.allclose(xs, [(round(x0 * 100) + i) / 100 for i in range(nx)], rtol=0, atol=1e-12), f"{box}/{kind}: x coords"
                    nan = 0
                    for v in COLS:
                        da = ds[v].transpose("y", "x").load()
                        for iy, y in enumerate(da.y.values):
                            for ix, x in enumerate(da.x.values):
                                a, b = float(da.values[iy, ix]), exp[(round(y * 100), round(x * 100))][v]
                                if b != b:
                                    assert a != a, f"{box}/{kind}/{v}: expected NaN at ({y}, {x}), got {a}"
                                    nan += v == "soc_stock_mg_ha"
                                else:
                                    assert close(a, b), f"{box}/{kind}/{v}: ({y}, {x}) {a} != {b}"
                    res[kind] = (ds[list(COLS)].sortby(["y", "x"]).load(), nan)
                assert res["local"][0].equals(res["http"][0]), f"{box}: local and http datasets differ"
                want = {"partial": 1, "full": 2}[box]
                assert res["local"][1] == want, f"{box}: {res['local'][1]} NaN pixels, expected {want}"
                n_nan = res["local"][1]
        finally:
            srv.shutdown()
    print(f"OK: partial 21x21 and full 80x90 grids via xarray-sql to_dataset, local+http, {n_nan} nodata pixels NaN in full")


if __name__ == "__main__":
    main()
