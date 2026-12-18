# `make test`: build soilmotif-py into an isolated venv and run the smoke test.
VENV ?= $(or $(TMPDIR),/tmp)/soilmotif-py-venv
RUSTUP_TOOLCHAIN ?= 1.89.0

.PHONY: test
test:
	@if ! command -v uv >/dev/null 2>&1; then echo "SKIP: uv not found"; exit 0; fi; \
	set -e; \
	[ -d "$(VENV)" ] || uv venv -q "$(VENV)"; \
	if ! uv pip install -q --python "$(VENV)/bin/python" maturin pytest pyarrow; then \
		echo "SKIP: could not install maturin into $(VENV)"; exit 0; fi; \
	export VIRTUAL_ENV="$(VENV)" PATH="$(VENV)/bin:$$PATH"; \
	RUSTUP_TOOLCHAIN="$(RUSTUP_TOOLCHAIN)" maturin develop --locked -q; \
	python -m pytest tests -q
