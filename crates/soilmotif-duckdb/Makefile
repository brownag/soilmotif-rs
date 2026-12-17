# Worker commands: make debug | release | test TEST=tests/sql/load.test
PYTHON ?= python3
PLATFORM ?= linux_amd64
C_API_VERSION ?= v1.2.0
EXT_VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
export DUCKDB_EXTENSION_NAME := soilmotif
export DUCKDB_EXTENSION_MIN_DUCKDB_VERSION := $(C_API_VERSION)
LIB = ../../target/$(1)/libsoilmotif_duckdb.so

.PHONY: debug release test clean
debug:
	cargo build --locked --features extension
	mkdir -p build/debug
	$(PYTHON) scripts/stamp-extension.py -l $(call LIB,debug) -n soilmotif -o build/debug/soilmotif.duckdb_extension -p $(PLATFORM) -dv $(C_API_VERSION) -ev $(EXT_VERSION)

release:
	cargo build --locked --release --features extension
	mkdir -p build/release
	$(PYTHON) scripts/stamp-extension.py -l $(call LIB,release) -n soilmotif -o build/release/soilmotif.duckdb_extension -p $(PLATFORM) -dv $(C_API_VERSION) -ev $(EXT_VERSION)

test: debug
	$(if $(wildcard tests/support/*/setup.py),cargo build --locked --examples)
	$(PYTHON) scripts/run-slt.py $(CURDIR)/build/debug/soilmotif.duckdb_extension $(TEST)

clean:
	rm -rf build
