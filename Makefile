# Duplex — single entry point for humans, agents and CI.
# Compatible with GNU Make 3.81 (macOS /usr/bin/make) and newer GNU make on Linux.

UV ?= uv
PNPM ?= pnpm

# Banner for the generated web types. json-schema-to-typescript's default
# banner names its own generator, which the attribution audit flags; this one
# is also the marker the files carry for readers.
SCHEMA_BANNER = /* This file is produced by make schemas from schemas/*.json; do not edit. */

.DEFAULT_GOAL := setup

.PHONY: demo-video setup lint test test-mlx web worker infra-up infra-down ports dev dev-fake e2e-fake ci-suite models-smoke eval-ci eval-full eval-concurrency eval-sip eval-fr eval-aec eval-netem bench-s2s bench-lk-agents bench-speculative _eval-run schemas schemas-check

# Install the Python workspace and the web app.
setup:
	$(UV) sync --all-packages
	@command -v corepack >/dev/null 2>&1 || { echo "setup: corepack not found on PATH - install Node 22 via fnm (see .node-version)"; exit 1; }
	corepack enable
	cd web && $(PNPM) install --frozen-lockfile
	@echo "setup: Python workspace and web app ready"

# Lint and type-check the Python workspace and the web app, and fail when the
# committed JSON schemas or generated web types have drifted from the models.
# mypy checks for macOS everywhere, because that is where the agent runs: on
# Linux it would call the Apple-only branches unreachable.
lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy --platform darwin
	$(UV) run python scripts/source_rules.py
	@if [ ! -d web/node_modules ]; then echo "lint: web dependencies are missing - run 'make setup' first"; exit 1; fi
	cd web && $(PNPM) typecheck
	cd web && $(PNPM) lint
	$(MAKE) --no-print-directory schemas-check

# Unit tests. Fake/mocked engines only: no MLX models needed, safe on CI.
test:
	$(UV) run pytest -q -m "not mlx"

# Tests that need the real MLX models (Apple Silicon only; serialized via
# ~/.cache/duplex/gpu.lock). Each file runs in a process of its own, so that the
# models of one are gone before the next starts. Doesn't start with less than
# 8 GB of memory available, unless ANYWAY=1.
test-mlx:
	@$(UV) run python scripts/test_mlx.py $(if $(ANYWAY),--anyway)

# Type-check, lint, test and build the web app.
web:
	cd web && $(PNPM) typecheck
	cd web && $(PNPM) lint
	cd web && $(PNPM) test
	cd web && $(PNPM) build

# The public demo's Worker. Its tests need no account and no network.
worker:
	cd infra/worker && $(PNPM) install --frozen-lockfile
	cd infra/worker && $(PNPM) typecheck
	cd infra/worker && $(PNPM) test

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

# Fake-engine end-to-end suite (mirrors the e2e-fake CI job): clear the results
# an earlier run left in evals/results/ci (never in git), start the stack, run
# the LiveKit integration tests, smoke the fake-engine agent API, then always
# stop the server and the stack. The `ci` eval suite isn't part of it yet.
e2e-fake:
	@sh -c 'set -eu; \
	  rm -rf evals/results/ci; \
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
	  echo "e2e-fake: livekit tests and the fake-engine agent smoke passed"'
	@$(MAKE) --no-print-directory ci-suite

# The `ci` suite in one process, with recorded answers of the language model and
# the real voice and end-of-turn detection. Needs no server and no Docker.
ci-suite:
	@DUPLEX_EVAL_DETERMINISTIC_IDS=1 $(UV) run duplex-eval run --suite ci --engines fake \
	  --llm recorded --llm-fixtures-dir evals/fixtures/llm/ci/recorded.jsonl \
	  --transport loopback --seed 1234 --out evals/results/ci
	@$(UV) run duplex-eval check evals/results/ci/summary.json --thresholds evals/thresholds/ci.toml

# Export schemas/*.json from the pydantic contracts and regenerate the web
# TypeScript types (deterministic; see src/duplex/schemas/export.py).
schemas:
	@mkdir -p web/src/gen
	$(UV) run python -m duplex.schemas.export
	cd web && $(PNPM) exec json2ts -i ../schemas/events.v1.json -o src/gen/events.ts --bannerComment "$(SCHEMA_BANNER)"
	cd web && $(PNPM) exec json2ts -i ../schemas/trace.v1.json -o src/gen/trace.ts --bannerComment "$(SCHEMA_BANNER)"
	cd web && $(PNPM) exec json2ts -i ../schemas/eval-summary.v1.json -o src/gen/eval-summary.ts --bannerComment "$(SCHEMA_BANNER)"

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

# The same under its older name; never a required check.
models-smoke: test-mlx

# Real-engine evaluation. Both targets refuse to start (exit 3) while another
# process holds ~/.cache/duplex/gpu.lock, start the seeded clinic and a
# real-engine agent server (which then takes the lock), run the suite, and stop
# only the processes they started. The LiveKit/Jaeger stack must already be up
# (`make infra-up`); official numbers are taken on an idle machine (P7).
eval-full:
	@$(MAKE) --no-print-directory _eval-run SUITE=full SESSIONS=1 OUT=evals/results/p1

# Needs a quiet Mac and `make infra-up`: it doesn't start when the load is above
# 4 or less than 12 GB of memory is available, and stops when memory runs short.
eval-concurrency:
	@$(UV) run python scripts/calls_at_once.py --out "$${OUT:-evals/results/p1-conc}"

# The same test callers call another agent, one call at a time, for `duplex-eval
# compare`: Moshi, the LiveKit Agents version, and Duplex with early replies.
# They need a quiet Mac and `make infra-up`, like `eval-concurrency`.
bench-s2s bench-lk-agents bench-speculative:
	@$(UV) run python scripts/comparisons.py $(@:bench-%=%)

eval-ci: ci-suite

# A suite's calls from a container with a bad network (no loss, 2 % and 5 % loss,
# 80 ms delay), with the fake engines: make eval-netem, or with SUITE=ci. Needs
# Docker; see infra/netem/README.md. The script reads SUITE and OUT itself.
eval-netem:
	@sh infra/netem/run.sh

# The phone suite over a phone line, then the same calls over WebRTC to compare.
# Needs `SIP_ADDRESS=127.0.0.1 make infra-up`. ENGINES=fake checks the line
# only: its calls complete, but the fake agent has no answers.
eval-sip:
	@failed=0; \
	$(MAKE) --no-print-directory _eval-run SUITE=sip-core SESSIONS=1 TRANSPORT=sip SERVE=--phone OUT=evals/results/sip || failed=1; \
	$(UV) run duplex-eval check evals/results/sip/summary.json --thresholds evals/thresholds/phase5-sip.toml || failed=1; \
	$(MAKE) --no-print-directory _eval-run SUITE=sip-core SESSIONS=1 OUT=evals/results/sip-webrtc || failed=1; \
	exit $$failed

# The French suite, and then its limits. Needs `make infra-up`.
eval-fr:
	@failed=0; \
	$(MAKE) --no-print-directory _eval-run SUITE=fr SESSIONS=1 OUT=evals/results/fr || failed=1; \
	$(UV) run duplex-eval check evals/results/fr/summary.json --thresholds evals/thresholds/phase4-fr.toml || failed=1; \
	exit $$failed

# The echo scenarios with callers whose device leaves the echo in and an agent
# that cancels it, and then their limits. Needs `make infra-up`.
eval-aec:
	@failed=0; \
	DUPLEX_AGENT_CONFIG=scripts/server-aec.toml $(MAKE) --no-print-directory _eval-run SUITE=full SESSIONS=1 OUT=evals/results/aec \
	  OPTIONS="--only echo_leak_booking_flow,echo_leak_faq_flow --client-aec off --server-aec on" || failed=1; \
	$(UV) run duplex-eval check evals/results/aec/summary.json --thresholds evals/thresholds/phase4-aec.toml || failed=1; \
	exit $$failed

# Internal: one suite run. `SUITE`, `SESSIONS`, `OUT` and further `OPTIONS` of
# `duplex-eval run` are set by the targets above.
ENGINES ?= real
TRANSPORT ?= livekit
SERVE ?=
OPTIONS ?=
_eval-run:
	@sh -c 'set -eu; \
	  eval "$$(sh infra/ports.sh)"; \
	  [ $(ENGINES) = fake ] || $(UV) run python -c "import sys; from duplex_eval.runner import gpu_lock_holder; p = gpu_lock_holder(); print(\"eval: ~/.cache/duplex/gpu.lock is held by pid %s; refusing to start\" % p, file=sys.stderr) if p is not None else None; sys.exit(3 if p is not None else 0)"; \
	  export CLINIC_TODAY=2026-11-02; \
	  clinic_log="$${TMPDIR:-/tmp}/duplex-eval-clinic.log"; \
	  server_log="$${TMPDIR:-/tmp}/duplex-eval-agent.log"; \
	  clinic_pid=""; server_pid=""; \
	  teardown() { \
	    if [ -n "$$server_pid" ]; then kill "$$server_pid" 2>/dev/null || true; wait "$$server_pid" 2>/dev/null || true; fi; \
	    if [ -n "$$clinic_pid" ]; then kill "$$clinic_pid" 2>/dev/null || true; wait "$$clinic_pid" 2>/dev/null || true; fi; \
	  }; \
	  trap teardown EXIT INT TERM; \
	  wait_for() { \
	    url="$$1"; name="$$2"; i=0; \
	    until curl -sf "$$url" >/dev/null 2>&1; do \
	      i=$$((i + 1)); \
	      if [ "$$i" -gt 120 ]; then echo "eval: $$name did not become ready" >&2; \
	        cat "$$clinic_log" >&2 || true; cat "$$server_log" >&2 || true; exit 1; fi; \
	      sleep 1; \
	    done; \
	  }; \
	  if ! curl -sf "http://127.0.0.1:$$CLINIC_PORT/health" >/dev/null 2>&1; then \
	    CLINIC_ADMIN=1 $(UV) run clinic serve --seed 1234 > "$$clinic_log" 2>&1 & clinic_pid=$$!; \
	    wait_for "http://127.0.0.1:$$CLINIC_PORT/health" "the clinic"; \
	  fi; \
	  $(UV) run duplex serve --engines $(ENGINES) $(SERVE) > "$$server_log" 2>&1 & server_pid=$$!; \
	  wait_for "http://127.0.0.1:$$AGENT_PORT/api/health" "the agent"; \
	  $(UV) run duplex-eval run --suite $(SUITE) --engines $(ENGINES) --llm mlx --transport $(TRANSPORT) \
	    --sessions $(SESSIONS) --seed 1234 --out $(OUT) $(OPTIONS)'

# Put a screen recording and the sound of a recorded call together:
#   make demo-video SCREEN="$HOME/Desktop/Screen Recording.mov" CALL=recordings/<call> SOUND_AT=4.5
# SOUND_AT is the second in the screen recording at which the call starts.
# Writes demo.mp4 (at most 10 MB) and demo.gif (6 seconds, silent, repeats) into
# the call's folder. GIF_FROM=12 starts the GIF 12 seconds into the video, and
# OUT=<folder> writes somewhere else. Needs ffmpeg (brew install ffmpeg).
demo-video:
	@sh scripts/demo-video.sh
