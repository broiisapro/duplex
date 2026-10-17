# Duplex — single entry point for humans, agents and CI.
# Compatible with GNU Make 3.81 (macOS /usr/bin/make) and newer GNU make on Linux.

UV ?= uv

.DEFAULT_GOAL := setup

.PHONY: setup lint test test-mlx infra-up infra-down ports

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

# Start the LiveKit + Jaeger stack for DUPLEX_PORT_BASE (default ports when unset)
# and wait for both healthchecks (90 s). Prints exactly:
#   infra: livekit healthy, jaeger healthy
infra-up:
	@sh infra/stack.sh up

# Remove this project's containers, networks and volumes (no orphans).
infra-down:
	@sh infra/stack.sh down

# Print the resolved host ports for DUPLEX_PORT_BASE.
ports:
	@sh infra/ports.sh
