# Epic 01 — Foundation

Status: complete. This record documents what Epic 01 delivered, how it works and
what later epics may rely on.

## Goal

A fresh clone installs pinned toolchains, passes lint and the unit tests in CI,
brings up LiveKit and Jaeger locally with one command, and exposes the frozen
interfaces, fakes, schemas, model registry and CLI surface that every later
epic builds on.

## How it works

### Workspace and packages

The repository is a [uv](https://docs.astral.sh/uv/) workspace rooted at
`pyproject.toml` with three importable packages under `src/`:

| Package | Path | Role |
|---|---|---|
| `duplex` | `src/duplex` | the voice agent: contracts, engines, session, transport, CLI |
| `clinic` | `src/clinic` | the mock clinic backend (FastAPI, deterministic seed) |
| `duplex_eval` | `src/duplex_eval` | the evaluation harness (simulated callers, metrics, reports) |

Each member has its own `pyproject.toml`; all three install editable from one
`uv sync --all-packages`. `make setup` is the single install entry point. The
console scripts are `duplex`, `clinic` and `duplex-eval` (registered on Typer).

### Pins and Linux resolution

Every runtime dependency is pinned with `==` in each member's
`pyproject.toml`, and `uv.lock` is committed. The MLX-family packages
(`mlx`, `mlx-audio`, `mlx-lm`, `mlx-whisper`, `parakeet-mlx`) carry a
`sys_platform == 'darwin' and platform_machine == 'arm64'` marker, so one
lockfile resolves on both macOS and Linux CI; the Linux resolution contains no
MLX entries. `.python-version` pins Python 3.12 and `.node-version` pins Node 22;
Node is installed with `fnm` (see `Makefile` and
`.github/workflows/ci.yml`), pnpm through `packageManager` + corepack.

### Port scheme

All host ports derive from `DUPLEX_PORT_BASE` through two implementations kept
in parity by tests: `infra/ports.sh` (shell) and `src/duplex/config_ports.py`
(Python, also mirrored to the web app in `web/src/ports.ts`).

| Service | Default | With base `B` |
|---|---|---|
| LiveKit signal | 7880 | B+880 |
| LiveKit ICE TCP | 7881 | B+881 |
| LiveKit ICE UDP | 7882 | B+882 |
| Agent HTTP API | 8080 | B+80 |
| Clinic API | 8100 | B+100 |
| Web dev server | 5173 | B+173 |
| Jaeger OTLP gRPC | 4317 | B+317 |
| Jaeger UI | 16686 | B+686 |

The highest derived port is `B+882`, so the maximum base is **64653**. Parallel
worktrees use spaced bases (10000, 11000, …); CI derives a **per-runner** base
from `RUNNER_NAME` (`duplex-mac-<N>` → `20000 + N*1000`; other runners →
`30000 + (GITHUB_RUN_ID % 30) * 1000`) in `infra/ci-port-base.sh`, so two jobs
can never collide on derived ports.

### Infrastructure stack

`infra/compose.yml` starts exactly two services, both pinned by tag + digest:
LiveKit server `v1.13.10` and Jaeger `2.22.0` (both `linux/arm64` compatible).
LiveKit runs from `infra/livekit.yaml` (development keys, `node_ip 127.0.0.1`,
single-port UDP mux); Jaeger runs from `infra/jaeger/config.yaml` with an
explicit `healthcheckv2` endpoint. `sh infra/stack.sh up` waits up to 90 s for
both healthchecks and prints exactly
`infra: livekit healthy, jaeger healthy`; `down` removes this project's
containers, networks and volumes. Docker Compose project names are
`duplex-<base>` so parallel worktrees and CI jobs never share a stack.

### `duplex doctor`

`duplex doctor` (`src/duplex/cli/doctor.py`) checks the local environment in
nine steps: Python version, `uv`, Docker responsiveness (20 s timeout, one
retry, two distinct messages), free ports for the resolved base, `.env`
presence, Node, pnpm, disk space and the model directory. It prints one line
per check and ends with exactly `doctor: OK` or `doctor: FAIL (<n> problems)`.

### CI

`.github/workflows/ci.yml` defines four required jobs on the self-hosted
macOS/ARM64 runners:

| Job | What it runs |
|---|---|
| `lint` | `make lint`: ruff check + format, mypy, web `tsc` + eslint, schema drift check |
| `test-unit` | downloads the `ci` model profile (~11 MB), then `pytest -m "not mlx"` |
| `e2e-fake` | LiveKit + Jaeger stack up, fake-engine end-to-end placeholder, stack down |
| `web` | web typecheck, lint, vitest, build, Playwright Chromium e2e |

`.github/workflows/models-smoke.yml` runs the real-model tests on workflow
dispatch and nightly, serialized by a `mlx-gpu` concurrency group; it is never a
required check. CI currently runs on a single CPU-capped runner, so the four
jobs of a PR queue serially. Required checks are configured **without** the
"branches must be up to date" policy, so every pull request rebases onto the
current `main` and re-runs its checkpoint immediately before the final push.

### Core contracts

`src/duplex/core/` is the frozen contract surface (changes require an approved
`contract:` pull request):

- `types.py` — `AudioFrame` (int16 mono, rates 8/16/24/48 kHz, exact 20 ms
  frames), `Message`, `ToolSpec`, `ToolCall`, `SpeechStart`/`SpeechEnd`
  (+ `VADEvent`), `ASREvent`, `TextDelta`/`ToolCallEvent`/`Done` (+ `LLMEvent`),
  `ToolError`, `Priority` (ASR > LLM > TTS), `PlaybackStats`.
- `protocols.py` — `Transport`, `VADEngine`, `TurnDetector`, `StreamingASR`,
  `ASRStream`, `LLMProvider`, `TTSEngine`, `ToolBackend` with the frozen
  semantics spelled out in their docstrings.
- `events.py` — pydantic v2 models for the ten server→client and two
  client→server data-channel events, including the discriminated unions and
  parse helpers.
- `clock.py` — `Clock` protocol, `MonotonicClock` (the only place
  `time.monotonic_ns()` is read) and `FakeClock` for deterministic tests.
- `cancel.py` — one-shot `CancelToken` safe from any thread.
- `config.py` — typed `Settings` from environment/`.env`, secrets as
  `SecretStr`, ports single-sourced through `duplex.config_ports`.

### Fakes and contract suites

`src/duplex/testing/fakes.py` implements every protocol with deterministic,
clock-driven fakes (`FakeTransport`, `FakeVAD`, `FakeTurnDetector`, `FakeASR`,
`ScriptedProvider`, `FakeTTS`, `FakeToolBackend`);
`src/duplex/testing/fixtures.py` adds seeded audio generators and framing
helpers. `tests/contract/` holds one parameterized suite per protocol over
`IMPLEMENTATIONS` lists; every real engine appends itself to the matching list
so the same frozen-semantics assertions run against it.

### ModelHost and the GPU lock

`src/duplex/models/host.py` runs each model on its own OS thread behind an
asyncio-facing priority queue (`Priority`: ASR > LLM > TTS, FIFO within a
priority) with cooperative cancellation and `HostStats` (queue depth, wait
p95, busy ratio). `src/duplex/models/gpu_lock.py` is an exclusive
`fcntl.flock` on `~/.cache/duplex/gpu.lock`; the pytest plugin
`duplex.testing.gpu_lock_plugin` (registered in `addopts`) holds it for every
`mlx`-marked test, so real-model runs from any worktree serialize.

### Model registry and `duplex models`

`config/models.lock.toml` pins every model file by source, commit revision,
size and sha256: Silero VAD, Smart Turn v3.2, Parakeet TDT 0.6B v3,
Kokoro-82M, Qwen3-4B-Instruct-2507-4bit, Whisper large-v3-turbo and
Qwen3-1.7B. Profiles: `ci` (Silero + Smart Turn, ~11 MB), `local` (adds
Parakeet, Kokoro, Qwen3-4B, ~5.1 GB) and `full`. `src/duplex/models/registry.py`
implements verified downloads with HTTP Range resume and atomic rename;
`duplex models pull|verify|path|lock-entry` expose it to the CLI and to engine
code (engines resolve paths through `duplex models path <name>`).

### Schemas and generated TypeScript

`src/duplex/schemas/` holds the pydantic models for traces, scenarios,
eval summaries and the recorded-LLM hash rule. `make schemas` exports
`schemas/{events,trace,scenario,eval-summary}.v1.json` deterministically and
regenerates `web/src/gen/*.ts`; `make schemas-check` (part of `make lint`)
fails on drift.

### Fixtures

`fixtures/traces/sample.trace.json` is a six-turn recorded trace (one
interrupted turn, one turn with two tool calls); `evals/fixtures/llm/sample.jsonl`
holds four recorded-LLM interactions keyed by the canonical request hash.

### Required-tests registry

`tests/test_required_tests.py` lists the eleven named classic-bug tests from
the PRD, collects the suite through the pytest API and reports which exist;
until Epic 04 a missing test is reported but not fatal, and a required test
marked `skip`/`skipif`/`xfail` always fails.

## Key decisions and reasoning

| Decision | Why |
|---|---|
| Own thin asyncio pipeline on the LiveKit transport | The PRD fixes the component interfaces; a thin pipeline keeps cancellation, priority and metrics observable, while LiveKit Agents would hide them. |
| One OS thread per model behind a priority queue (`ModelHost`) | Models are synchronous and CPU/GPU-bound; an explicit thread per model makes isolation and priority (ASR > LLM > TTS) verifiable and avoids `asyncio.to_thread` per call. |
| Pause-then-decide barge-in | Pausing playback and deciding within bounded windows avoids both cutting callers off and letting the agent talk over them; implemented in Epic 02. |
| Smart Turn v3.2 for semantic endpointing | Audio-native (no transcript dependency), small (8.7 MB) and permissively licensed; combined with VAD silence and a hard cap in the endpointer. |
| Partials from a full decode of the turn so far, every 300 ms; one final from a full decode of the whole turn | The environment spike found that streaming Parakeet with wide attention context finalizes nothing for ~20 s; batch decoding the turn buffer produces exact finals. Partials first used the streaming decoder, which was slower and often empty or wrong. |
| Kokoro G2P dependency set (`misaki`, `num2words`, `spacy`, `phonemizer-fork`, `espeakng-loader`, `en_core_web_sm`) | The minimal set mlx-audio's Kokoro path actually imports; avoids a Homebrew espeak dependency. |
| `Transport.playback_stats()` method instead of a return value on `clear_playback()` | Keeps the PRD's `clear_playback() -> None` signature while making played/dropped/queued sample counts exact. |
| Per-runner CI port bases | Each self-hosted runner runs one job at a time, so a base derived from the runner name can never collide even when a job binds several derived ports. |
| Single CPU-capped CI runner | One machine, one core for CI: jobs queue serially, which is accepted as the throughput bottleneck; workflows use single-worker settings and longer timeouts. |
| Required checks without the up-to-date policy, rebase before push | The checks (`lint`, `test-unit`, `e2e-fake`, `web`) gate every merge, while parallel work converges by rebasing onto `main` immediately before the final push. |
| One lockfile for macOS and Linux | MLX packages are marker-gated so Linux CI resolves the same workspace without them. |
| `FakeClock` semantics (synchronous wake in deadline order, `settle()`) | Every timestamped decision (endpointing, playback, barge-in) is a pure function of the injected clock, so tests never depend on wall-clock or the scheduler. |

## Interfaces for future epics

The frozen modules and what consumes them — the method-by-method contract
table lives in [docs/architecture.md](architecture.md):

- `duplex.core.types` — value types used by every engine, the session and the
  eval harness.
- `duplex.core.protocols` — the engine boundaries every real engine and fake
  implements.
- `duplex.core.events` — the data-channel events the transport sends and the
  web client renders; their JSON Schema is `schemas/events.v1.json`.
- `duplex.core.clock` — the only time source; `FakeClock` drives every
  deterministic test.
- `duplex.core.cancel` — cancellation for LLM and TTS tasks.
- `duplex.core.config` — typed settings consumed by the CLI, the server and the
  engines.
- `duplex.schemas` — trace/scenario/summary models consumed by the eval
  harness and the web timeline.
- `config/models.lock.toml` + `duplex.models.registry` — the only model
  download path.

## Environment spike findings

Facts measured with throwaway scripts in `spikes/` (deleted before ship).
Latency numbers were taken on a heavily loaded machine and are deliberately
not reported; formats, signatures and error behaviour are load-independent.

| Finding | Result |
|---|---|
| LiveKit in Docker on arm64 | Real audio flows end to end (Python↔Python and browser↔Python) over the single UDP mux port with the shipped config. |
| `rtc.AudioStream(frame_size_ms=20)` | Yields exactly 320-sample 16 kHz frames (480 at 24 kHz); the default is 10 ms, and `capacity=0` is an unbounded drop-oldest ring, so an explicit capacity is passed. |
| `rtc.AudioSource.clear_queue()` | Empties the SDK queue instantly; the receiver goes silent shortly after; `capture_frame` paces at real time once the queue is full. Keep the SDK queue ≤ 100 ms. |
| Silero VAD v6.2.3 ONNX | Input is 64 samples of context + a 512-sample window (576 total), state `[2,1,128]`, `sr` as an int64 scalar. Feeding 512 samples without the context silently yields ~0 probabilities. |
| Smart Turn v3.2 ONNX | Input `input_features` `(1, 80, 800)` float32 Whisper log-mel of the last ≤ 8 s, begin-padded; the output is P(complete). Probability tracks complete vs incomplete speech as expected. |
| Qwen3-4B tool calls | The model emits `<tool_call>\n{"name": …, "arguments": {…}}\n</tool_call>`; parsing is done in-process rather than relying on the runtime's inferred parser. |
| Kokoro via mlx-audio | Output is 24 kHz float32 (converted to int16), cold load several seconds; dependencies as pinned in the lock. |
| Parakeet streaming | Streaming decode cannot finalize a normal-length turn with wide attention context; batch decode of the turn buffer is exact. Partials come from the streaming draft. |

## Deviations from the plan

- **TypeScript 5.9.3 instead of 7.x**: typescript-eslint 8.71.x peers require
  `<6.1.0`; the fallback the plan allows was taken.
- **GPU-lock pytest plugin via `addopts`**: a root `tests/conftest.py` would
  collide with the existing `tests/clinic/conftest.py` module name under mypy,
  so the plugin is registered as `-p duplex.testing.gpu_lock_plugin`.
- **`ToolCallMadeEvent` naming**: the data-channel event model is named
  `ToolCallMadeEvent` so it can never be confused on import with the LLM-stream
  `ToolCallEvent`.
- **LLM provider names**: Epic 01 shipped `Literal["mlx", "remote"]`; Epic 02
  aligned the setting with the PRD (`mlx`, `openai_compat`, `recorded`,
  `scripted`), keeping `remote` as a deprecated alias.
- **`models verify --profile`** and **`models lock-entry <repo> <revision>`**:
  the pre-registered command shapes were extended by the registry epic.

## Known limitations and deferred items

- The `spikes/` scripts are throwaway and are deleted before ship.
- The LiveKit TCP-only ICE and native-server fallbacks were not exercised
  because the Docker UDP path works; they remain documented alternatives.
- `config/agent.toml` (typed config file loading) arrives with integration in
  Epic 04; components take typed config dataclasses with PRD defaults.
- Speech audio fixtures (`fixtures/audio/`) arrive in Epic 02; Epic 01 fixtures
  are non-speech (traces and recorded LLM interactions).
- The `e2e-fake` suite and the eval CLI commands are placeholders until
  Epics 04–05; the `full` model profile is not downloaded by default.
