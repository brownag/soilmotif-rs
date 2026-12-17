#!/usr/bin/env python3
"""Compare narrow scan results and independently witness compressed chunk decode."""

import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile

import duckdb


WINDOWS = {
    "cross": (60, 69, 60, 69),
    "aligned": (0, 64, 0, 64),
    "ragged": (128, 130, 128, 135),
    "empty": (130, 132, 135, 137),
}
COUNTS = {"cross": 81, "aligned": 4096, "ragged": 14, "empty": 0}
COLUMNS = "y, x, soc_stock_mg_ha, fine_earth_mass_g_cm2, equiv_depth_cm"


def bbox(window):
    y0, y1, x0, x1 = window
    return {
        "y_min": (4501 - y1) / 100,
        "y_max": (4500 - y0) / 100,
        "x_min": (x0 - 12000) / 100,
        "x_max": (x1 - 12001) / 100,
    }


def scan_sql(window, policy):
    bounds = "".join(f", {key} := {value:.2f}" for key, value in bbox(window).items())
    return (
        "SELECT * FROM read_soilmotif_zarr(?, m_a := 5.0, m_b := 30.0, "
        f"decode_policy := '{policy}'{bounds})"
    )


def fingerprint(connection, query, params=None):
    return connection.execute(
        f"SELECT count(*), bit_xor(h), sum(h) "
        f"FROM (SELECT hash({COLUMNS}) AS h FROM ({query}))",
        params,
    ).fetchone()


def scan_cases(connection, source, policy):
    return {
        case: fingerprint(connection, scan_sql(window, policy), [str(source)])
        for case, window in WINDOWS.items()
    }


def oracle(connection, store):
    connection.execute(
        "CREATE TEMP TABLE full_scan AS " + scan_sql((0, 130, 0, 135), "serial"),
        [str(store)],
    )
    result = {}
    for case, window in WINDOWS.items():
        bounds = bbox(window)
        result[case] = fingerprint(
            connection,
            "SELECT * FROM full_scan WHERE y BETWEEN ? AND ? AND x BETWEEN ? AND ?",
            list(bounds.values()),
        )
        if result[case][0] != COUNTS[case]:
            raise ValueError(f"{case}: unexpected full-scan reference count {result[case][0]}")
    return result


def connect(extension):
    connection = duckdb.connect(config={"allow_unsigned_extensions": True, "threads": 1})
    connection.load_extension(str(extension))
    return connection


def invalidate_chunk(store, array):
    root = store / array
    metadata = json.loads((root / "zarr.json").read_text())
    codecs = metadata["codecs"]
    if len(codecs) != 1 or codecs[0]["name"] != "sharding_indexed":
        raise ValueError(f"{array}: expected a sharding_indexed codec")
    shard = codecs[0]["configuration"]
    if (
        shard["codecs"][-1]["name"] != "zstd"
        or shard["index_codecs"] != [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "crc32c"},
        ]
        or shard.get("index_location", "end") != "end"
        or metadata["chunk_key_encoding"]
        != {"name": "default", "configuration": {"separator": "/"}}
    ):
        raise ValueError(f"{array}: unsupported shard codec or key layout")
    inner = shard["chunk_shape"]
    outer = metadata["chunk_grid"]["configuration"]["chunk_shape"]
    if metadata["shape"][-2:] != [130, 135] or inner[-2:] != [64, 64]:
        raise ValueError(f"{array}: expected the 130×135 writer-default fixture")
    chunk = (0,) * (len(inner) - 2) + (1, 1)
    shard_coords = []
    entry = 0
    entries = 1
    for index, shard_size, chunk_size in zip(chunk, outer, inner, strict=True):
        per_shard, remainder = divmod(shard_size, chunk_size)
        if per_shard < 1 or remainder:
            raise ValueError(f"{array}: nonintegral shard grid")
        shard_coord, position = divmod(index, per_shard)
        shard_coords.append(shard_coord)
        entry = entry * per_shard + position
        entries *= per_shard
    path = root.joinpath("c", *map(str, shard_coords))
    data = path.read_bytes()
    index_start = len(data) - entries * 16 - 4  # u64 offset/length pairs plus CRC32C
    if index_start < 0:
        raise ValueError(f"{array}: truncated shard index")
    offset, length = struct.unpack_from("<QQ", data, index_start + entry * 16)
    end = offset + length
    if length < 4 or end > index_start or data[offset : offset + 4] != b"\x28\xb5\x2f\xfd":
        raise ValueError(f"{array}: indexed payload is not a complete Zstd frame candidate")
    with path.open("r+b") as stream:
        stream.seek(offset)
        stream.write(bytes(length))
    if path.read_bytes() != data[:offset] + bytes(length) + data[end:]:
        raise ValueError(f"{array}: unexpected shard bytes after payload replacement")
    return chunk


def decode_control(extension, store, array, references):
    with tempfile.TemporaryDirectory(prefix=f"{array}-") as temporary:
        copied = Path(temporary) / "store"
        shutil.copytree(store, copied)
        chunk = invalidate_chunk(copied, array)
        outcomes = []
        for case, control in (("cross", "required"), ("aligned", "unneeded")):
            with connect(extension) as connection:
                try:
                    result = fingerprint(
                        connection, scan_sql(WINDOWS[case], "serial"), [str(copied)]
                    )
                except duckdb.Error as error:
                    message = str(error).replace(str(copied), "<fixture>")
                    codec_error = any(
                        marker in message.lower()
                        for marker in ("zstd", "decompress", "unknown frame descriptor")
                    )
                    status = "decode_error" if codec_error else "other_error"
                    detail = {"error": message}
                else:
                    status = "matching_rows" if result == references[case] else "row_mismatch"
                    detail = {"fingerprint": result}
            outcomes.append(
                {
                    "array": array,
                    "chunk": chunk,
                    "case": case,
                    "control": control,
                    "status": status,
                    **detail,
                }
            )
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--child-policy", choices=("shared", "borrow"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    extension, store = args.extension.resolve(), args.store.resolve()

    with connect(extension) as connection:
        if args.child_policy:
            print(json.dumps(scan_cases(connection, store, args.child_policy)))
            return 0
        references = oracle(connection, store)
        scans = {"local_serial": scan_cases(connection, store, "serial")}
        harness = Path(__file__).resolve().parents[3] / "scripts/bench-zarr-layout.py"
        serve = runpy.run_path(str(harness))["serve"]
        with serve(store, 0) as (url, _snapshot):
            scans["http_serial"] = scan_cases(connection, url, "serial")

    for policy in ("shared", "borrow"):
        child = subprocess.run(
            [sys.executable, __file__, str(extension), str(store), "--child-policy", policy],
            env=dict(os.environ, SOILMOTIF_DECODE_WORKERS="2"),
            check=True,
            capture_output=True,
            text=True,
        )
        scans[f"local_{policy}"] = {
            case: tuple(result) for case, result in json.loads(child.stdout).items()
        }

    comparisons = [
        {"mode": mode, "case": case, "fingerprint": result, "matches": result == references[case]}
        for mode, cases in scans.items()
        for case, result in cases.items()
    ]
    controls = []
    for array in ("m_max", "soc_c0"):
        try:
            controls.extend(decode_control(extension, store, array, references))
        except (OSError, ValueError) as error:
            controls.append({"array": array, "control": "setup", "status": "gap", "error": str(error)})
    print(json.dumps({"references": references, "sql": comparisons, "decode": controls}, indent=2))
    positive = [item for item in controls if item["control"] == "required"]
    return int(
        not all(item["matches"] for item in comparisons)
        or len(positive) != 2
        or any(item["status"] != "decode_error" for item in positive)
    )


if __name__ == "__main__":
    sys.exit(main())
