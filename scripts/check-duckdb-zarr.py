#!/usr/bin/env python3
"""Opt-in verification that xqlsystems/duckdb-zarr opens local and loopback-HTTP soilmotif.v1 stores.

Exits 0 with a clear skip message if neither the Python `duckdb` module nor the
`duckdb` CLI is installed, or if the `zarr` community extension is not installed
locally (unless `--install` is passed).
"""

from __future__ import annotations

import argparse
import functools
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Any


def _array_meta(
    shape: list[int],
    chunk_shape: list[int],
    data_type: str,
    fill_value: Any,
    dimension_names: list[str],
) -> dict[str, Any]:
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": data_type,
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": chunk_shape},
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"},
        },
        "fill_value": fill_value,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": dimension_names,
    }


def build_minimal_soilmotif_v1_store(root: Path) -> None:
    """Create a minimal consolidated soilmotif.v1 Zarr v3 store for duckdb-zarr checks."""
    arrays_spec: dict[str, tuple[dict[str, Any], str, bytes]] = {
        "y": (
            _array_meta([2], [2], "float64", "NaN", ["y"]),
            "c/0",
            struct.pack("<2d", 45.0, 44.99),
        ),
        "x": (
            _array_meta([2], [2], "float64", "NaN", ["x"]),
            "c/0",
            struct.pack("<2d", -120.0, -119.99),
        ),
        "horizon": (
            _array_meta([2], [2], "int32", 0, ["horizon"]),
            "c/0",
            struct.pack("<2i", 0, 1),
        ),
        "z_max": (
            _array_meta([2, 2], [2, 2], "float32", "NaN", ["y", "x"]),
            "c/0/0",
            struct.pack("<4f", 30.0, 32.0, 28.0, 35.0),
        ),
        "m_max": (
            _array_meta([2, 2], [2, 2], "float32", "NaN", ["y", "x"]),
            "c/0/0",
            struct.pack("<4f", 36.0, 38.4, 33.6, 42.0),
        ),
        "soc_c0": (
            _array_meta([2, 2, 2], [2, 2, 2], "float32", "NaN", ["horizon", "y", "x"]),
            "c/0/0/0",
            struct.pack("<8f", 32.0, 34.0, 30.0, 29.0, 18.0, 19.0, 16.0, 15.0),
        ),
        "soc_c1": (
            _array_meta([2, 2, 2], [2, 2, 2], "float32", "NaN", ["horizon", "y", "x"]),
            "c/0/0/0",
            struct.pack("<8f", -0.2, -0.25, -0.18, -0.15, -0.1, -0.12, -0.09, -0.08),
        ),
        "soc_c2": (
            _array_meta([2, 2, 2], [2, 2, 2], "float32", "NaN", ["horizon", "y", "x"]),
            "c/0/0/0",
            struct.pack("<8f", 0.01, 0.012, 0.008, 0.009, 0.004, 0.005, 0.003, 0.003),
        ),
    }

    consolidated: dict[str, Any] = {}
    for name, (meta, chunk_rel, payload) in arrays_spec.items():
        arr_dir = root / name
        arr_dir.mkdir(parents=True, exist_ok=True)
        (arr_dir / "zarr.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        chunk_file = arr_dir / chunk_rel
        chunk_file.parent.mkdir(parents=True, exist_ok=True)
        chunk_file.write_bytes(payload)
        consolidated[name] = meta

    root_meta = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "soilmotif": {
                "schema_version": "1.0",
                "encoding": "piecewise_quad_mass_space",
                "coordinate_space": "fine_earth_mass_g_cm2",
                "max_horizons": 2,
                "padding_rule": "zero_thickness_at_max",
                "lambda": 0.1,
                "fidelity": "mass_weighted",
                "properties": {
                    "soc": {
                        "units": "g kg-1",
                        "vlow": 0.0,
                        "vhigh": 600.0,
                        "arrays": ["soc_c0", "soc_c1", "soc_c2"],
                    }
                },
                "basis_tables": None,
            }
        },
        "consolidated_metadata": {
            "kind": "inline",
            "must_understand": False,
            "metadata": consolidated,
        },
    }
    (root / "zarr.json").write_text(json.dumps(root_meta, indent=2), encoding="utf-8")


class _RangeRequestHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, store_root: Path, **kwargs: Any) -> None:
        self.store_root = store_root
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _resolve(self) -> Path | None:
        raw = self.path.split("?", 1)[0].lstrip("/")
        if not raw or "\x00" in raw or "\\" in raw:
            return None
        candidate = (self.store_root / raw).resolve()
        root_resolved = self.store_root.resolve()
        if candidate != root_resolved and root_resolved not in candidate.parents:
            return None
        return candidate

    def do_HEAD(self) -> None:  # noqa: N802
        target = self._resolve()
        if target is None or not target.is_file():
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        size = target.stat().st_size
        self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        target = self._resolve()
        if target is None or not target.is_file():
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        data = target.read_bytes()
        total = len(data)
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[len("bytes=") :].strip()
            if "," not in spec and "-" in spec and total > 0:
                start_s, end_s = spec.split("-", 1)
                start_s = start_s.strip()
                end_s = end_s.strip()
                try:
                    if not start_s:
                        suffix = int(end_s)
                        if suffix <= 0:
                            raise ValueError
                        start = max(0, total - suffix)
                        end = total - 1
                    else:
                        start = int(start_s)
                        end = total - 1 if not end_s else min(int(end_s), total - 1)
                    if start < 0 or start >= total or end < start:
                        raise ValueError
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                chunk = data[start : end + 1]
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return

        self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total))
        self.end_headers()
        self.wfile.write(data)


class _LoopbackServer:
    def __init__(self, store_root: Path) -> None:
        handler = functools.partial(_RangeRequestHandler, store_root=store_root)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        host, port = self._server.server_address
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_LoopbackServer":
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _verify_via_python_duckdb(
    duckdb_mod: Any, local_path: str, http_url: str, allow_install: bool
) -> int:
    con = duckdb_mod.connect(":memory:")
    try:
        try:
            con.execute("LOAD zarr;")
        except Exception as exc:
            if not allow_install:
                print(
                    "SKIP: duckdb Python module found, but duckdb-zarr ('zarr' extension) "
                    f"is not installed locally ({exc}). Pass --install to attempt installation."
                )
                return 0
            con.execute("INSTALL zarr FROM community;")
            con.execute("LOAD zarr;")

        local_meta = con.execute(
            f"SELECT COUNT(*) FROM read_zarr_metadata({_sql_quote(local_path)})"
        ).fetchone()[0]
        http_meta = con.execute(
            f"SELECT COUNT(*) FROM read_zarr_metadata({_sql_quote(http_url)})"
        ).fetchone()[0]
        assert local_meta > 0, f"expected metadata rows from local store, got {local_meta}"
        assert http_meta == local_meta, (
            f"HTTP metadata count ({http_meta}) != local ({local_meta})"
        )

        local_rows = con.execute(
            f"SELECT COUNT(*) FROM read_zarr({_sql_quote(local_path)}, array_path='soc_c0')"
        ).fetchone()[0]
        http_rows = con.execute(
            f"SELECT COUNT(*) FROM read_zarr({_sql_quote(http_url)}, array_path='soc_c0')"
        ).fetchone()[0]
        assert local_rows > 0, f"expected soc_c0 rows from local store, got {local_rows}"
        assert http_rows == local_rows, (
            f"HTTP soc_c0 row count ({http_rows}) != local ({local_rows})"
        )
        print(
            f"OK: duckdb-zarr (Python) verified local + HTTP soilmotif.v1 store "
            f"(metadata_rows={local_meta}, soc_c0_rows={local_rows})"
        )
        return 0
    finally:
        con.close()


def _run_cli_sql(cli_path: str, sql: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [cli_path, "-json", "-c", sql],
        check=False,
        capture_output=True,
        text=True,
    )


def _verify_via_cli_duckdb(
    cli_path: str, local_path: str, http_url: str, allow_install: bool
) -> int:
    probe = _run_cli_sql(cli_path, "LOAD zarr;")
    load_prefix = "LOAD zarr;"
    if probe.returncode != 0:
        if not allow_install:
            err = (probe.stderr or probe.stdout).strip()
            print(
                "SKIP: duckdb CLI found, but duckdb-zarr ('zarr' extension) "
                f"is not installed locally ({err}). Pass --install to attempt installation."
            )
            return 0
        load_prefix = "INSTALL zarr FROM community; LOAD zarr;"

    query = (
        f"{load_prefix} "
        f"SELECT "
        f"(SELECT COUNT(*) FROM read_zarr_metadata({_sql_quote(local_path)})) AS local_meta, "
        f"(SELECT COUNT(*) FROM read_zarr_metadata({_sql_quote(http_url)})) AS http_meta, "
        f"(SELECT COUNT(*) FROM read_zarr({_sql_quote(local_path)}, array_path='soc_c0')) "
        "AS local_rows, "
        f"(SELECT COUNT(*) FROM read_zarr({_sql_quote(http_url)}, array_path='soc_c0')) "
        "AS http_rows;"
    )
    res = _run_cli_sql(cli_path, query)
    if res.returncode != 0:
        print(f"FAIL: duckdb CLI query failed:\n{res.stderr}", file=sys.stderr)
        return res.returncode

    rows = json.loads(res.stdout)
    row = rows[0]
    assert row["local_meta"] > 0 and row["http_meta"] == row["local_meta"], row
    assert row["local_rows"] > 0 and row["http_rows"] == row["local_rows"], row
    print(
        f"OK: duckdb-zarr (CLI) verified local + HTTP soilmotif.v1 store "
        f"(metadata_rows={row['local_meta']}, soc_c0_rows={row['local_rows']})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--store",
        type=Path,
        default=None,
        help="Optional path to an existing soilmotif.v1 Zarr store (default: generate a temporary one).",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Attempt `INSTALL zarr FROM community` (requires network) if not locally installed.",
    )
    args = parser.parse_args()

    duckdb_mod = None
    try:
        import duckdb  # type: ignore[import-not-found]

        duckdb_mod = duckdb
    except ImportError:
        duckdb_mod = None

    cli_path = shutil.which("duckdb")
    if duckdb_mod is None and cli_path is None:
        print("SKIP: duckdb (Python module or CLI) not found; skipping duckdb-zarr check.")
        return 0

    with tempfile.TemporaryDirectory() as tmpdir:
        store_dir = args.store if args.store is not None else Path(tmpdir) / "soilmotif_v1.zarr"
        if args.store is None:
            build_minimal_soilmotif_v1_store(store_dir)

        with _LoopbackServer(store_dir) as srv:
            if duckdb_mod is not None:
                return _verify_via_python_duckdb(
                    duckdb_mod, str(store_dir), srv.base_url, args.install
                )
            assert cli_path is not None
            return _verify_via_cli_duckdb(cli_path, str(store_dir), srv.base_url, args.install)


if __name__ == "__main__":
    raise SystemExit(main())
