# Duplex — single entry point for humans, agents and CI.
# Compatible with GNU Make 3.81 (macOS /usr/bin/make) and newer GNU make on Linux.

UV ?= uv

.DEFAULT_GOAL := setup

.PHONY: setup lint test test-mlx

# Install the Python workspace. The web install step is added once web/ exists.
setup:
	$(UV) sync --all-packages
	@echo "setup: Python workspace ready"

# Lint and type-check the Python workspace.
lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy

# Unit tests. Fake/mocked engines only: no MLX models needed, safe on CI.
test:
	$(UV) run pytest -q -m "not mlx"

# Tests that need the real MLX models (Apple Silicon only; serialized via ~/.cache/duplex/gpu.lock).
test-mlx:
	$(UV) run pytest -q -m mlx
