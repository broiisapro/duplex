# Duplex — single entry point for humans, agents and CI.
# Compatible with GNU Make 3.81 (macOS /usr/bin/make) and newer GNU make on Linux.

UV ?= uv
PNPM ?= pnpm

# Banner for the generated web types. json-schema-to-typescript's default
# banner names its own generator, which the attribution audit flags; this one
# is also the marker the files carry for readers.
SCHEMA_BANNER = /* This file is produced by make schemas from schemas/*.json; do not edit. */

.DEFAULT_GOAL := setup

.PHONY: setup lint test test-mlx web infra-up infra-down ports dev dev-fake e2e-fake models-smoke eval-ci eval-full schemas schemas-check

# Install the Python workspace and the web app.
setup:
	$(UV) sync --all-packages
	@command -v corepack >/dev/null 2>&1 || { echo "setup: corepack not found on PATH - install Node 22 via fnm (see .node-version)"; exit 1; }
	corepack enable
	$(PNPM) -C web install --frozen-lockfile
	@echo "setup: Python workspace and web app ready"

# Lint and type-check the Python workspace and the web app, and fail when the
# committed JSON schemas or generated web types have drifted from the models.
lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy
	@if [ ! -d web/node_modules ]; then echo "lint: web dependencies are missing - run 'make setup' first"; exit 1; fi
	$(PNPM) -C web typecheck
	$(PNPM) -C web lint
	$(MAKE) --no-print-directory schemas-check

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

# Local development stack: clinic + agent + web. Needs `make infra-up` first.
# `dev` uses the real MLX engines (takes the GPU lock); `dev-fake` uses the
# fake engines (real Silero + Smart Turn only) for a fast, model-light loop.
dev:
	$(UV) run duplex dev --engines real

dev-fake:
	$(UV) run duplex dev --engines fake

# Fake-engine end-to-end suite (mirrors the e2e-fake CI job): start the stack,
# run the LiveKit integration tests, smoke the fake-engine agent API, then always
# stop the server and the stack. The eval suite line is the placeholder agent k
# replaces when the eval runner lands.
e2e-fake:
	@sh -c 'set -eu; \
	  trap "sh infra/stack.sh down >/dev/null 2>&1 || true" EXIT; \
	  sh infra/stack.sh up; \
	  DUPLEX_REQUIRE_LIVEKIT=1 $(UV) run pytest -q -m livekit; \
	  eval "$$(sh infra/ports.sh)"; \
	  $(UV) run duplex serve --engines fake > "$${TMPDIR:-/tmp}/duplex-e2e-agent.log" 2>&1 & server=$$!; \
	  trap "kill $$server 2>/dev/null || true; wait $$server 2>/dev/null || true; sh infra/stack.sh down >/dev/null 2>&1 || true" EXIT INT TERM; \
	  i=0; \
	  until curl -sf "http://127.0.0.1:$$AGENT_PORT/api/health" | grep -q "\"ok\":true"; do \
	    i=$$((i+1)); \
	    if [ $$i -gt 90 ]; then echo "e2e-fake: the agent did not become healthy" >&2; cat "$${TMPDIR:-/tmp}/duplex-e2e-agent.log" >&2; exit 1; fi; \
	    sleep 1; \
	  done; \
	  curl -sf -X POST "http://127.0.0.1:$$AGENT_PORT/api/session" -H "content-type: application/json" -d "{}" | grep -q "\"token\""; \
	  echo "e2e-fake: livekit tests and the fake-engine agent smoke passed"; \
	  echo "e2e-fake: suite not implemented yet (Epic 04)"'

# Export schemas/*.json from the pydantic contracts and regenerate the web
# TypeScript types (deterministic; see src/duplex/schemas/export.py).
schemas:
	@mkdir -p web/src/gen
	$(UV) run python -m duplex.schemas.export
	$(PNPM) -C web exec json2ts -i ../schemas/events.v1.json -o src/gen/events.ts --bannerComment "$(SCHEMA_BANNER)"
	$(PNPM) -C web exec json2ts -i ../schemas/trace.v1.json -o src/gen/trace.ts --bannerComment "$(SCHEMA_BANNER)"
	$(PNPM) -C web exec json2ts -i ../schemas/eval-summary.v1.json -o src/gen/eval-summary.ts --bannerComment "$(SCHEMA_BANNER)"

# Fail when schemas/*.json or web/src/gen/ differ from a fresh `make schemas`.
# Part of `make lint`, so CI's lint job fails on drift.
schemas-check:
	@$(MAKE) --no-print-directory schemas >/dev/null
	@if ! git diff --exit-code -- schemas web/src/gen >/dev/null; then \
		echo "schemas-check: drift detected; run 'make schemas' and commit the result"; \
		git diff --stat -- schemas web/src/gen; \
		exit 1; \
	fi
	@echo "schemas-check: no drift"

# Real-model smoke tests (Apple Silicon only; never a required check). Until
# MLX tests exist, "no tests collected" (pytest exit 5) is success.
models-smoke:
	@uv run pytest -q -m mlx; code=$$?; \
	if [ $$code -eq 5 ]; then echo "models-smoke: no mlx tests collected yet (pytest exit 5 treated as success)"; exit 0; fi; \
	exit $$code

# Evaluation harness entry points; implemented in Epic 04/05.
eval-ci:
	@echo "eval-ci: not implemented yet (Epic 04)"
	@exit 2

eval-full:
	@echo "eval-full: not implemented yet (Epic 05)"
	@exit 2
