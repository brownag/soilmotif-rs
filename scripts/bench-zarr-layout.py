#!/usr/bin/env python3
"""Compare identical DuckDB scans over local Zarr stores and loopback HTTP."""

import argparse
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
from threading import Lock, Thread
from time import perf_counter, sleep
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

import duckdb


def store_metadata(root):
    arrays = {}
    for path in sorted(root.glob("*/zarr.json")):
        array = json.loads(path.read_text())
        shard = next(
            (codec for codec in array["codecs"] if codec["name"] == "sharding_indexed"),
            None,
        )
        if shard is not None:
            arrays[path.parent.name] = {
                "shape": array["shape"],
                "shard_shape": array["chunk_grid"]["configuration"]["chunk_shape"],
                "subchunk_shape": shard["configuration"]["chunk_shape"],
            }

    files = apparent = allocated = 0
    for path in root.rglob("*"):
        if path.is_file():
            stat = path.stat()
            files += 1
            apparent += stat.st_size
            allocated += stat.st_blocks * 512
    return {
        "path": str(root),
        "file_count": files,
        "apparent_bytes": apparent,
        "allocated_bytes": allocated,
        "sharded_arrays": arrays,
    }


def byte_range(header, size):
    """Return the inclusive endpoints of a satisfiable single byte range."""
    match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", header)
    if match is None or size == 0:
        return None
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(int(last), size - 1) if last else size - 1
        return (start, end) if start <= end else None
    if last and int(last) > 0:
        return max(0, size - int(last)), size - 1
    return None


@contextmanager
def serve(root, delay_ms):
    lock = Lock()
    counts = Counter(requests=0, partial_responses=0, returned_bytes=0)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *_args):
            pass

        def respond(self, status, length=0, content_range=None, body=b""):
            self.send_response(status)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if content_range is not None:
                self.send_header("Content-Range", content_range)
            with lock:
                self.end_headers()
                self.wfile.write(body)
                counts["requests"] += 1
                counts["partial_responses"] += status == 206
                counts["returned_bytes"] += len(body)

        def do_GET(self):
            if delay_ms:
                sleep(delay_ms / 1000)
            key = unquote(urlsplit(self.path).path).lstrip("/")
            path = (root / key).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                self.respond(404)
                return
            size = path.stat().st_size
            if self.command == "HEAD":
                self.respond(200, size)
                return
            header = self.headers.get("Range")
            # Like the Rust test server, return the whole file for multi-range GETs.
            if not header or "," in header:
                self.respond(200, size, body=path.read_bytes())
                return
            bounds = byte_range(header, size)
            if bounds is None:
                self.respond(416, content_range=f"bytes */{size}")
                return
            first, last = bounds
            with path.open("rb") as stream:
                stream.seek(first)
                body = stream.read(last - first + 1)
            self.respond(206, len(body), f"bytes {first}-{last}/{size}", body)

        do_HEAD = do_GET

    def snapshot():
        with lock:
            return counts.copy()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", snapshot
        finally:
            server.shutdown()
            thread.join()


def verify_ranges(url, root):
    metadata = (root / "zarr.json").read_bytes()
    resource = f"{url}/zarr.json"
    with urlopen(Request(resource, method="HEAD"), timeout=10) as response:
        assert response.status == 200
        assert response.headers["Content-Length"] == str(len(metadata))
        assert response.read() == b""
    for spec, start, end in [("bytes=1-3", 1, 3), ("bytes=-3", len(metadata) - 3, len(metadata) - 1)]:
        with urlopen(Request(resource, headers={"Range": spec}), timeout=10) as response:
            assert response.status == 206
            assert response.headers["Content-Range"] == f"bytes {start}-{end}/{len(metadata)}"
            assert response.read() == metadata[start : end + 1]
    try:
        request = Request(resource, headers={"Range": f"bytes={len(metadata)}-"})
        with urlopen(request, timeout=10) as response:
            raise AssertionError(f"Out-of-bounds range returned HTTP {response.status}")
    except HTTPError as error:
        with error:
            assert error.code == 416
            assert error.headers["Content-Range"] == f"bytes */{len(metadata)}"


def queries(ny, nx, smoke):
    full = {
        "y_min": (4501 - ny) / 100,
        "y_max": 45.0,
        "x_min": -120.0,
        "x_max": (-12001 + nx) / 100,
    }
    # The smoke window crosses the 64-pixel tile boundary on both axes.
    start, width = (60, 9) if smoke else (50, 101)
    y0, x0 = min(start, ny - 1), min(start, nx - 1)
    y1, x1 = min(y0 + width, ny), min(x0 + width, nx)
    bbox = {
        "y_min": (4501 - y1) / 100,
        "y_max": (4500 - y0) / 100,
        "x_min": (-12000 + x0) / 100,
        "x_max": (-12001 + x1) / 100,
    }
    return [("full", full, ny * nx), ("narrow", bbox, (y1 - y0) * (x1 - x0))]


def scan(connection, source, bbox):
    bounds = "".join(f", {key} := {value:.2f}" for key, value in bbox.items())
    return connection.execute(
        f"""
        SELECT count(*), bit_xor(row_hash), sum(row_hash)
        FROM (
            SELECT hash(y, x, soc_stock_mg_ha, fine_earth_mass_g_cm2, equiv_depth_cm) AS row_hash
            FROM read_soilmotif_zarr(?, m_a := 5.0, m_b := 30.0{bounds})
        )
        """,
        [source],
    ).fetchall()[0]


def measure(connection, args, layout, source, delay_ms, snapshot, references):
    for query, bbox, expected_count in queries(args.ny, args.nx, args.smoke):
        if not args.smoke:
            scan(connection, source, bbox)
        for repetition in range(1, (1 if args.smoke else args.repetitions) + 1):
            before = snapshot()
            start = perf_counter()
            result = scan(connection, source, bbox)
            elapsed_ms = (perf_counter() - start) * 1000
            after = snapshot()
            http = {key: after[key] - before[key] for key in after}
            if result[0] != expected_count or result != references.setdefault(query, result):
                raise ValueError(f"{layout}/{delay_ms}/{query}: unexpected scan result {result}")
            if delay_ms is not None and (not http["partial_responses"] or not http["returned_bytes"]):
                raise ValueError(f"{layout}/{delay_ms}/{query}: scan did not return range data")
            yield {
                "layout": layout,
                "transport": "local" if delay_ms is None else "http",
                "delay_ms": delay_ms,
                "query": query,
                "bbox": bbox,
                "repetition": repetition,
                "query_latency_ms": elapsed_ms,
                "row_count": result[0],
                "digest": {"xor": f"{result[1]:016x}", "sum": str(result[2])},
                "http": http if delay_ms is not None else None,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--ny", type=int, required=True)
    parser.add_argument("--nx", type=int, required=True)
    parser.add_argument("--store", metavar="NAME=PATH", action="append", required=True)
    parser.add_argument("--delay-ms", type=float, default=2)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.ny, args.nx, args.repetitions) <= 0:
        parser.error("dimensions and repetitions must be positive")
    if not math.isfinite(args.delay_ms) or args.delay_ms <= 0:
        parser.error("--delay-ms must be finite and positive")

    stores = {}
    for spec in args.store:
        name, _, path = spec.partition("=")
        if not name or not path or name in stores:
            parser.error("--store requires a unique NAME=PATH")
        root = Path(path).resolve()
        stores[name] = store_metadata(root)
        soc = stores[name]["sharded_arrays"].get("soc_c0")
        if soc is None or soc["shape"][-2:] != [args.ny, args.nx]:
            parser.error(f"{root}: expected sharded SOC data with the specified dimensions")

    extension = str(args.extension.resolve())
    references = {}
    runs = []
    with duckdb.connect(config={"allow_unsigned_extensions": True, "threads": 1}) as connection:
        connection.load_extension(extension)
        for name, store in stores.items():
            runs.extend(measure(connection, args, name, store["path"], None, dict, references))
            for delay in (0, args.delay_ms):
                root = Path(store["path"])
                with serve(root, delay) as (url, snapshot):
                    if args.smoke:
                        verify_ranges(url, root)
                    runs.extend(measure(connection, args, name, url, delay, snapshot, references))
    output = {
        "duckdb_version": duckdb.__version__,
        "extension": extension,
        "dimensions": [args.ny, args.nx],
        "smoke": args.smoke,
        "stores": stores,
        "runs": runs,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
