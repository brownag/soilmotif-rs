#!/usr/bin/env python3
"""Attribute loopback DuckDB reads to chunks in the writer-default Zarr fixture."""

import argparse
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import product
import json
from math import prod
from pathlib import Path
import re
import struct
from threading import Lock, Thread
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

import duckdb


MISSING = (1 << 64) - 1


def crc32c(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


def shard_intervals(path, coordinates, slots, location, endian):
    """Return half-open index and payload intervals for one shard file."""
    size = path.stat().st_size
    index_size = 16 * prod(slots) + 4
    if size < index_size:
        raise ValueError(f"{path}: truncated shard index")
    start = size - index_size if location == "end" else 0
    index_end = start + index_size
    with path.open("rb") as stream:
        stream.seek(start)
        encoded = stream.read(index_size)
    data, checksum = encoded[:-4], encoded[-4:]
    if crc32c(data) != int.from_bytes(checksum, "little"):
        raise ValueError(f"{path}: shard index CRC32C mismatch")

    intervals = [(start, index_end, None)]
    payload_start, payload_end = (0, start) if location == "end" else (index_end, size)
    entries = struct.iter_unpack(f"{endian}QQ", data)
    for local, (offset, length) in zip(product(*(range(n) for n in slots)), entries):
        if (offset, length) == (MISSING, MISSING):
            continue
        if not payload_start <= offset < offset + length <= payload_end:
            raise ValueError(f"{path}: invalid payload at slot {local}: {offset}, {length}")
        chunk = tuple(shard * n + inner for shard, n, inner in zip(coordinates, slots, local))
        intervals.append((offset, offset + length, chunk))
    intervals.sort()
    if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError(f"{path}: overlapping shard intervals")
    return intervals


def inspect_store(root):
    arrays, shards = {}, {}
    for metadata_path in sorted(root.glob("*/zarr.json")):
        metadata = json.loads(metadata_path.read_text())
        name = metadata_path.parent.name
        if name in {"x", "y", "horizon"}:
            continue
        grid = metadata["chunk_grid"]
        codecs = metadata["codecs"]
        keys = metadata["chunk_key_encoding"]
        if (grid["name"] != "regular" or [c["name"] for c in codecs] != ["sharding_indexed"]
                or keys["name"] != "default"):
            raise ValueError(f"{metadata_path}: unsupported shard layout")
        sharding = codecs[0]["configuration"]
        index_codecs = sharding["index_codecs"]
        location = sharding["index_location"]
        separator = keys["configuration"]["separator"]
        if ([c["name"] for c in index_codecs] != ["bytes", "crc32c"]
                or location not in {"start", "end"} or separator not in {"/", "."}):
            raise ValueError(f"{metadata_path}: unsupported shard index or key encoding")
        endian = {"little": "<", "big": ">"}.get(index_codecs[0]["configuration"]["endian"])
        dims, shape = metadata["dimension_names"], metadata["shape"]
        inner, outer = sharding["chunk_shape"], grid["configuration"]["chunk_shape"]
        if (endian is None or len(dims) != len(shape) or len(inner) != len(shape)
                or len(outer) != len(shape) or any(i <= 0 or o < i or o % i for o, i in zip(outer, inner))
                or [shape[dims.index(axis)] for axis in ("y", "x")] != [130, 135]
                or [inner[dims.index(axis)] for axis in ("y", "x")] != [64, 64]
                or [outer[dims.index(axis)] for axis in ("y", "x")] != [512, 512]):
            raise ValueError(f"{metadata_path}: expected the writer-default 130×135 fixture")
        arrays[name] = (dims, shape, inner)
        slots = [o // i for o, i in zip(outer, inner)]
        for path in metadata_path.parent.rglob("*"):
            if not path.is_file() or path == metadata_path:
                continue
            key = path.relative_to(metadata_path.parent).as_posix()
            prefix, *parts = key.split(separator)
            if prefix != "c" or len(parts) != len(shape) or not all(p.isdecimal() for p in parts):
                raise ValueError(f"{path}: unexpected shard key")
            coordinates = tuple(map(int, parts))
            shards[path.relative_to(root).as_posix()] = shard_intervals(
                path, coordinates, slots, location, endian
            )
    if not arrays or not shards:
        raise ValueError(f"{root}: no fixture data shards")
    return arrays, shards


def cases():
    # The fixture generator defines descending y and ascending x in hundredths.
    y = [(4500 - i) / 100 for i in range(130)]
    x = [(-12000 + i) / 100 for i in range(135)]
    for name, yr, xr in (
        ("cross_chunk", (60, 69), (60, 69)),
        ("aligned", (0, 64), (0, 64)),
        ("ragged", (128, 130), (128, 135)),
        ("empty", (0, 0), (0, 0)),
    ):
        y0, y1 = yr
        x0, x1 = xr
        bbox = ((y[y1 - 1], y[y0], x[x0], x[x1 - 1]) if y1
                else (y[0] + 1, y[0] + 2, x[-1] + 1, x[-1] + 2))
        ymin, ymax, xmin, xmax = bbox
        if ([i for i, v in enumerate(y) if ymin <= v <= ymax] != list(range(*yr))
                or [i for i, v in enumerate(x) if xmin <= v <= xmax] != list(range(*xr))):
            raise ValueError(f"{name}: bbox does not select its fixture window")
        yield name, {"y": yr, "x": xr}, dict(zip(("y_min", "y_max", "x_min", "x_max"), bbox))


def expected_chunks(array, window):
    dims, shape, inner = array
    axes = []
    for dim, length, step in zip(dims, shape, inner):
        start, end = window.get(dim, (0, length))
        if start >= end:
            return set()
        axes.append(range(start // step, (min(end, length) - 1) // step + 1))
    return set(product(*axes))


def response_range(header, size):
    if not header or "," in header:
        return 200, (0, size)
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if match and size:
        first, last = match.groups()
        if first:
            start, end = int(first), min(size, int(last) + 1) if last else size
            if start < end:
                return 206, (start, end)
        elif last and int(last):
            return 206, (max(0, size - int(last)), size)
    return 416, None


@contextmanager
def serve(root):
    events = []
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_GET(self):
            key = unquote(urlsplit(self.path).path).lstrip("/")
            path = (root / key).resolve()
            size, status, interval, body = 0, 404, None, b""
            if path.is_relative_to(root) and path.is_file():
                size = path.stat().st_size
                if self.command == "HEAD":
                    status = 200
                else:
                    status, interval = response_range(self.headers.get("Range"), size)
                    if interval:
                        start, end = interval
                        with path.open("rb") as stream:
                            stream.seek(start)
                            body = stream.read(end - start)
                        if len(body) != end - start:
                            raise ValueError(f"{path}: short read for {interval}")
            self.send_response(status)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size if self.command == "HEAD" else len(body)))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end - 1}/{size}")
            elif status == 416:
                self.send_header("Content-Range", f"bytes */{size}")
            # Hold the lock until the response is sent so the query snapshot sees it.
            with lock:
                self.end_headers()
                self.wfile.write(body)
                events.append({
                    "method": self.command, "key": key, "status": status,
                    "request_range": self.headers.get("Range"), "range": interval,
                })

        do_HEAD = do_GET

    def drain():
        with lock:
            result = events.copy()
            events.clear()
            return result

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", drain
        finally:
            server.shutdown()
            thread.join()


def attribute(interval, intervals):
    start, end = interval
    parts = []
    covered = start
    for lo, hi, chunk in intervals:
        left, right = max(start, lo), min(end, hi)
        if left < right:
            if left != covered:
                break
            parts.append(((left, right), chunk))
            covered = right
    if covered != end:
        raise ValueError(f"unattributable shard bytes at offset {covered} in response {interval}")
    return parts


def classify(events, shards):
    groups = {"coordinate_metadata": [], "shard_index": [], "payload": [], "shard_no_body": []}
    hits = {}
    for event in events:
        key, interval = event["key"], event["range"]
        if key not in shards and not (
            key.endswith("zarr.json") or key.split("/", 1)[0] in {"x", "y", "horizon"}
        ) and interval and interval[0] != interval[1]:
            raise ValueError(f"{key}: response bytes have no known shard or metadata mapping")
        if key not in shards:
            groups["coordinate_metadata"].append(event)
            continue
        if interval is None:
            groups["shard_no_body"].append(event)
            continue
        try:
            parts = attribute(interval, shards[key])
        except ValueError as error:
            raise ValueError(f"{key}: {error}") from error
        array = key.split("/", 1)[0]
        for subrange, chunk in parts:
            if chunk is None:
                groups["shard_index"].append({**event, "attributed_range": subrange})
            else:
                hits.setdefault(array, Counter())[chunk] += 1
                groups["payload"].append({
                    **event, "attributed_range": subrange, "array": array, "chunk": chunk,
                })
    return groups, hits


def self_check(url, drain, root, shards):
    known = [(0, 4, (0,)), (4, 8, (1,)), (9, 13, None)]
    for interval, expected in (
        ((0, 4), [((0, 4), (0,))]),
        ((2, 6), [((2, 4), (0,)), ((4, 6), (1,))]),
        ((9, 13), [((9, 13), None)]),
    ):
        if attribute(interval, known) != expected:
            raise ValueError(f"incorrect attribution for known interval {interval}")
    try:
        attribute((7, 10), known)
    except ValueError:
        pass
    else:
        raise ValueError("attribution accepted uncovered bytes")

    # Control the real path with the first logical SOC chunk, known to exist.
    key = "soc_c0/c/0/0/0"
    chunk = (0, 0, 0)
    start, end = next((lo, hi) for lo, hi, identity in shards[key] if identity == chunk)
    with (root / key).open("rb") as stream:
        stream.seek(start)
        expected_body = stream.read(end - start)
    request = Request(f"{url}/{key}", headers={"Range": f"bytes={start}-{end - 1}"})
    with urlopen(request, timeout=10) as response:
        if response.status != 206 or response.read() != expected_body:
            raise ValueError("fixture positive control returned the wrong range")
    groups, hits = classify(drain(), shards)
    if hits != {"soc_c0": Counter({chunk: 1})} or len(groups["payload"]) != 1:
        raise ValueError("fixture positive control did not identify the known chunk")
    return groups["payload"][0]


def scan(extension, url, bbox):
    bounds = ", ".join(f"{key} := {value:.2f}" for key, value in bbox.items())
    with duckdb.connect(config={"allow_unsigned_extensions": True, "threads": 1}) as connection:
        connection.load_extension(str(extension))
        return connection.execute(
            f"""
            SELECT count(*), bit_xor(row_hash), sum(row_hash)
            FROM (
                SELECT hash(y, x, soc_stock_mg_ha, fine_earth_mass_g_cm2, equiv_depth_cm) AS row_hash
                FROM read_soilmotif_zarr(?, m_a := 5.0, m_b := 30.0, {bounds})
            )
            """,
            [url],
        ).fetchone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("extension", "store", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    root, extension = args.store.resolve(), args.extension.resolve()
    arrays, shards = inspect_store(root)
    results = []
    with serve(root) as (url, drain):
        control = self_check(url, drain, root, shards)
        for name, window, bbox in cases():
            rows, xor, total = scan(extension, url, bbox)
            groups, hits = classify(drain(), shards)
            summaries = {}
            for array, metadata in arrays.items():
                expected = expected_chunks(metadata, window)
                observed = hits.get(array, Counter())
                summaries[array] = {
                    "expected": sorted(expected), "observed": sorted(observed),
                    "missing": sorted(expected - observed.keys()),
                    "unexpected": sorted(observed.keys() - expected),
                    "duplicates": [
                        {"chunk": chunk, "hits": count}
                        for chunk, count in sorted(observed.items()) if count > 1
                    ],
                }
            results.append({
                "case": name, "window": window, "bbox": bbox, "rows": rows,
                "row_hash_xor": xor, "row_hash_sum": total, "arrays": summaries, "events": groups,
            })
    args.output.write_text(json.dumps({
        "duckdb_version": duckdb.__version__, "extension": str(extension), "store": str(root),
        "positive_control": control, "cases": results,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
