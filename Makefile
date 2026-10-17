# Duplex — single entry point for humans, agents and CI.
# Compatible with GNU Make 3.81 (macOS /usr/bin/make) and newer GNU make on Linux.

UV ?= uv
PNPM ?= pnpm

.DEFAULT_GOAL := setup

.PHONY: setup lint test test-mlx web infra-up infra-down ports

# Install the Python workspace and the web app.
setup:
	$(UV) sync --all-packages
	@command -v corepack >/dev/null 2>&1 || { echo "setup: corepack not found on PATH - install Node 22 via fnm (see .node-version)"; exit 1; }
	corepack enable
	$(PNPM) -C web install --frozen-lockfile
	@echo "setup: Python workspace and web app ready"

# Lint and type-check the Python workspace and the web app.
lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy
	@if [ ! -d web/node_modules ]; then echo "lint: web dependencies are missing - run 'make setup' first"; exit 1; fi
	$(PNPM) -C web typecheck
	$(PNPM) -C web lint

# Unit tests. Fake/mocked engines only: no MLX models needed, safe on CI.
test:
	$(UV) run pytest -q -m "not mlx"

# Tests that need the real MLX models (Apple Silicon only; serialized via ~/.cache/duplex/gpu.lock).
test-mlx:
	$(UV) run pytest -q -m mlx

# Type-check, lint, test and build the web app.
web:
	$(PNPM) -C web typecheck
	$(PNPM) -C web lint
	$(PNPM) -C web test
	$(PNPM) -C web build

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
