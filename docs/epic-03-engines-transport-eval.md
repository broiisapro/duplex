# Epic 03 — Engines, transport, telemetry and eval core

Status: complete. This record documents what Epic 03 delivered, how the pieces
fit together, and what later epics and the evaluation harness may rely on.
Component internals that landed earlier are described in
[`epic-02-components.md`](epic-02-components.md); this record covers how the
real engines, the two transports, the agent server, telemetry and the
evaluation core form one measured system.

## Goal

Epic 03 replaces the fakes with the real engines behind the same frozen
interfaces and turns the single-process session into a service that a caller
can reach over WebRTC. It delivers:

- Parakeet and Whisper speech recognition, the local Qwen3-4B provider with a
  tool-call parser and prompt cache, the optional remote OpenAI-compatible
  provider, the recorded and scripted providers, the nine clinic tools and the
  confirmation policy;
- a loopback transport and a LiveKit transport that implement the identical
  frozen semantics, so one contract suite covers both;
- the agent server (`POST /api/session`, `GET /api/health`,
  `GET /api/sessions/{id}/stats`, capacity, teardown, recording) and the
  `duplex serve` / `duplex dev` commands;
- OpenTelemetry export to Jaeger, `TurnTrace` trace files, PII masking,
  event-loop lag monitoring and a latency-budget report;
- the evaluation harness: call records, caller-clock metrics, summary/report/
  threshold checking, 48 scenarios in four suites, headless LiveKit and
  loopback callers, LLM-driven personas, a caller audio cache, the roundtrip
  check and the suite runner;
- eval-script sessions, so the `ci` suite can drive the real agent server with
  scripted ASR and recorded LLM fixtures over real WebRTC while task success is
  judged from the real clinic's state.

## How it works

### Engines behind the frozen interfaces

- **Parakeet recognition** (`src/duplex/asr/parakeet.py`). Partials come from
  a full decode of the turn so far, every 300 ms; the one **final** per turn is
  a full decode of the whole turn (capped at 15 s). Both are submitted to the
  engine's `ModelHost` at ASR priority and run on the host thread, so the event
  loop never blocks on the model. The final carries the capture time of the
  last pushed frame; the engine never invents a timestamp.
- **Whisper recognition** (`src/duplex/asr/whisper.py`). Whisper is not
  streaming: the engine re-transcribes the growing turn buffer at most every
  600 ms for partials and does one full pass for the final. It is the
  comparison engine, selected with `DUPLEX_ASR=whisper`.
- **Transcript normalisation** (`src/duplex/asr/normalize.py`) is shared by
  the WER metric, the affirm classifier and the confirmation policy, so
  "yep", "yup" and "yes" compare equal without changing what the caller heard.
- **Local LLM** (`src/duplex/llm/mlx_local.py`). Qwen3-4B-Instruct-2507-4bit
  on MLX through one process-wide `ModelHost` per model path; greedy sampling,
  a per-session prompt cache that reuses the common prefix across turns, and a
  token bridge that carries tokens from the host thread to the event loop
  through a bounded queue. The provider is created per session so no cache or
  lock is shared between calls.
- **Tool-call parser** (`src/duplex/llm/toolcall_parse.py`). Qwen3 emits
  `<tool_call>{"name": …, "arguments": {…}}</tool_call>` inside its token
  stream. The parser consumes it incrementally, never speaks a partial tag,
  re-serialises `arguments` with sorted keys (deterministic fixture hashes) and
  makes exactly one repair attempt (trailing commas, quotes, unbalanced
  braces) before raising.
- **Remote provider** (`src/duplex/llm/openai_compat.py`). SSE against
  `{LLM_BASE_URL}/chat/completions`, `User-Agent: duplex/<version>`, a stable
  per-session routing header (`LLM_SESSION_HEADER` or the documented default),
  the API key in a `SecretStr`, and error bodies scrubbed of it. The factory
  refuses to select it unless all three values are configured, and the provider
  is contract-tested against a mock server; CI never calls the real endpoint.
- **Provider selection** (`src/duplex/llm/factory.py`). `DUPLEX_LLM_PROVIDER`
  chooses `mlx` (default), `openai_compat`, `recorded` or `scripted`;
  `DUPLEX_LLM_FIXTURES` supplies the fixture directory for recorded replay and
  `DUPLEX_LLM_RECORD=1` wraps any provider in a recorder. Recorder and replayer
  share one sampling configuration, because the request hash covers sampling.
- **Recorded fixtures** (`src/duplex/llm/recorded.py`). Every interaction is
  keyed by a hash of the provider-independent request (messages, tool specs,
  sampling); replayed events preserve text, tool calls and usage. An unknown
  hash fails loudly, so a fixture miss is visible in CI instead of a silently
  generated answer.
- **Clinic tools** (`src/duplex/tools/registry.py`,
  `src/duplex/tools/clinic_client.py`). Nine tools: services, slots, booking
  and cancellation proposals, confirmations, booking lookup, FAQ and
  `end_call`. `SLOW_TOOLS` marks the calls the session prefaces with a filler;
  `end_call` is handled locally. The client speaks JSON to the FastAPI clinic,
  maps domain failures to `ToolError` codes and masks phone-like values in
  logs.
- **Confirmation policy** (`src/duplex/tools/policy.py`). A `confirm_booking`
  or `confirm_cancellation` is allowed only when the proposal id came from a
  propose result observed in this session, the previous **played** agent turn
  contained all four read-back essentials (service, practitioner, weekday,
  time, compared after normalisation), and the caller's latest turn is a clear
  yes — and never in the same response as the read-back. `classify_user_text`
  is a rule engine for emergencies, medical-advice requests and off-domain
  questions. The session adds the unconfirmed-claim output guard on top.

### Transports

- **Loopback** (`src/duplex/transport/loopback.py`). `loopback_pair(clock)`
  returns the agent end and the caller end on one event loop. Outbound frames
  are scheduled at their real play time on the injected clock with the frozen
  200 ms lookahead; `received_audio()` yields a frame only once the caller could
  hear it, and `t_mono_ns` is that time. Inbound frames keep the caller's
  capture timestamps. Both queues are bounded (50 inbound frames, 256 events),
  `clear_playback()` is synchronous and idempotent, and the epoch rule drops a
  superseded turn's frames.
- **LiveKit** (`src/duplex/transport/livekit_rt.py`). One participant per
  session: `AudioStream(sample_rate=16000, num_channels=1, frame_size_ms=20,
  capacity=50)` for the caller and `AudioSource(24000, 1, queue_size_ms=100)`
  for the agent, so the SDK queue stays short while the pacer owns the
  lookahead. Events travel as reliable JSON on the `duplex.events` topic;
  malformed payloads are logged and dropped. A caller who leaves without a
  `track_unsubscribed` event ends `incoming_audio` through
  `participant_disconnected`. `clear_playback()` clears both our schedule and
  the SDK queue.
- **Shared semantics** (`tests/contract/test_transport_contract.py`). Both
  transports run the same frozen-semantics suite: exact 20 ms frames, the 200 ms
  lookahead, epoch drops, `clear_playback()` never recalls played audio,
  bounded queues, idempotent close and JSON events both ways.
- **Frame accounting** (`src/duplex/transport/counters.py`). Each transport
  counts accepted, refused (epoch/closed/failed hand-off) and
  intentionally-cleared frames; the pacer counts frames handed over later than
  20 ms after their scheduled play slot (`src/duplex/agent/playback.py`,
  `LATE_FRAME_NS`). The agent server combines them into the per-session stats.

### Agent server and the command line

- **Tokens** (`src/duplex/server/tokens.py`). Caller and agent JWTs with
  join/publish/subscribe/data grants, a one-hour local TTL and the dev keys from
  `infra/livekit.yaml` through settings.
- **Session manager** (`src/duplex/server/session_manager.py`). A room named
  `duplex-<session_id>` and an agent identity `agent-<session_id>`; the agent
  has joined by the time `create()` returns, so the caller can connect
  immediately. At most 8 live sessions (`CapacityError` → 429), one supervised
  task per session, a two-second teardown budget before cancellation, the
  tracer closed with the end reason, and the session's runtime stats frozen at
  teardown.
- **HTTP API** (`src/duplex/server/app.py`). `POST /api/session` validates the
  voice allowlist and the optional eval script, answers
  `{session_id, room, token, livekit_url}`, `400` for an unknown voice or an
  unusable script and `429 {"error": "capacity"}`. `GET /api/health` reports
  model presence/size, session counters and the runtime block (RSS, loop-lag
  p99, active sessions). `GET /api/sessions/{id}/stats` reports the frame
  counts and rates, per-role model queue-wait p95, loop lag and RSS while the
  session runs and for ten minutes after it ends.
- **Runtime stats** (`src/duplex/server/stats.py`). Frame numbers come from the
  pacer and the transports, queue waits from each `ModelHost.stats()`, loop lag
  from the process's `LoopLagMonitor`, and RSS from the telemetry snapshot. A
  finished session's report is frozen so a caller reading it after hang-up sees
  the call's numbers, not later traffic.
- **Eval scripts** (`src/duplex/server/scripts.py`). `POST /api/session` accepts
  `eval: {scenario_id, asr_turns, llm_fixtures_dir}` only with `--engines
  fake`. `EngineSet.with_fake_scripts` (`src/duplex/agent/factory.py`) gives the
  session its own `FakeASR` over the scripted turns and, when a directory is
  given, a per-session `RecordedProvider`; the VAD, end-of-turn detector, TTS
  and the real `ClinicClient` stay shared. Real engines answer
  `400 eval_scripts_require_fake_engines`.
- **`duplex serve`** (`src/duplex/cli/serve.py`). Loads one engine set per
  process, takes `~/.cache/duplex/gpu.lock` for the real profile, warms the
  speech recogniser (Kokoro and the local LLM are warmed by the factory),
  starts one loop-lag monitor, builds one OTel provider and a `TurnTrace` per
  session, and runs uvicorn until interrupted. `--config` overlays
  `config/agent.toml` for tuning runs and prints the resolved values with their
  SHA-256; `--clinic-url` points the tools at a different clinic.
- **`duplex dev`** (`src/duplex/cli/dev.py`, `src/duplex/server/devrunner.py`).
  Starts the seeded clinic, the agent and Vite, each in its own process group,
  waits for the clinic's services, for `/api/health` to report `ok` with every
  model loaded, and for the web server, prints the three URLs, the model table
  and the agent's readiness time, then supervises until Ctrl-C. The supervisor
  signals only the groups it started: SIGTERM, then SIGKILL after the stop
  timeout.
- **Recording** (`src/duplex/server/recorder.py`,
  `src/duplex/cli/recordings.py`). Off until the caller consents. A
  `RecordingTransport` records exactly the frames the session exchanges:
  caller 16 kHz, agent 24 kHz, both on one server-clock timeline anchored at
  the first consented frame, gaps and withdrawn periods padded with silence,
  plus a 24 kHz `mix.wav`. `duplex recordings purge --older-than 7d` is
  mtime-based, never follows symlinks and refuses a symlinked root.

### Telemetry

- **OTel** (`src/duplex/telemetry/otel.py`). One tracer provider per process;
  `otlp` batch export to Jaeger at the port scheme's OTLP port, an in-memory
  exporter for tests, or no-op. Batch export runs on its own thread.
- **TurnTrace** (`src/duplex/telemetry/turn_trace.py`). The session's tracer
  records the turn marks listed in `docs/architecture.md` (`speech_start` …
  `playback_done`) with the session clock, computes the stage waterfall,
  exports one span tree per turn (`turn` root plus stage and tool children),
  and stores the result in
  `runs/<session_id>/trace.v1.json` (schema `schemas/trace.v1.json`). The same
  numbers become the `turn.metrics` data-channel event. Missing marks omit
  their stage rather than inventing zero.
- **PII masking** (`src/duplex/telemetry/pii.py`). Phone numbers become
  `***-***-1234`, emails `[email]` and the `caller_name` argument `[name]` in
  logs, `tool.call` events, span attributes and trace files.
- **Loop lag and runtime stats** (`src/duplex/telemetry/loop_lag.py`,
  `src/duplex/telemetry/runtime_stats.py`). The monitor samples the event
  loop's wake-up lateness every 100 ms on the injected clock, keeps a bounded
  window, reports nearest-rank percentiles and records an OTel histogram.
  `snapshot()` assembles loop lag, peak RSS, open sessions and model-host
  queue stats for the health and stats endpoints.
- **Budget report** (`src/duplex_eval/budget.py`). `duplex-eval report
  --budget` joins each turn's server stages (from the trace, or the call's
  `turn.metrics` when a trace is absent) to the caller-measured voice-to-voice
  latency by turn id. The residual is a difference of two durations, each on
  its own clock; no timestamp is ever subtracted across clocks.

### Evaluation core

- **Call records** (`src/duplex_eval/records.py`). One record per simulated
  call: the injected utterances with their **ground-truth** first and last
  speech samples on the caller's monotonic clock, every received agent frame
  and server event with its receipt time, the final clinic state, the end
  reason, the errors and the concurrency level. Records are deterministic JSON
  and contain no server timestamps except inside the raw `turn.metrics`
  payloads.
- **Metrics** (`src/duplex_eval/metrics.py`). Voice-to-voice is measured from
  the injected utterance's last speech sample — never a VAD boundary — to the
  first received agent frame above −45 dBFS. Barge-in reaction uses the start
  of the first ≥100 ms silent window after the interruption's first sample;
  false interruptions come from backchannel/noise turns that paused the agent;
  WER is computed after `normalize_en`; task success is judged from the final
  clinic state. Server stage percentiles and `server_pause_ms` are reported
  separately and never mixed with caller times.
- **Scenarios and suites** (`src/duplex_eval/scenarios.py`, `evals/`). 48
  scenarios in ten families, each a validated YAML file with a scripted or
  persona caller, timing directives and a clinic-state expectation; four
  suites (`ci` 12, `concurrency` 8, `smoke` 4, `full` 48) pin seed and clinic
  calendar. The loader enforces the cross-file rules (unique ids, allowlisted
  caller voice, family timing directives, real clinic ids) before a run.
- **Summary, report and gate** (`src/duplex_eval/report.py`,
  `src/duplex_eval/check.py`). `compute_summary` builds the committed
  `EvalSummary` model; `write_run` writes `summary.json`, `report.md` and one
  JSON record per call; `check` compares the summary with
  `evals/thresholds/phase1.toml` and `phase1-concurrency.toml` (flat gates and
  per-level tables), never tuning a threshold to make a run pass. The report
  also renders the README numbers table and flags per-turn latency creep.
- **Callers and driver** (`src/duplex_eval/driver.py`, `caller.py`,
  `loopback_caller.py`). The caller channel is either headless LiveKit (asks
  the agent server for a room, publishes 16 kHz audio) or in-process loopback
  (builds a real `AgentSession`). The driver owns the caller clock: it paces
  frames from a fixed start plus frame index so drift cannot accumulate,
  resolves timing directives against the received audio, and records the
  ground truth from the injected clip's own samples.
- **Personas, synthesis and roundtrip** (`src/duplex_eval/personas.py`,
  `synth.py`, `roundtrip.py`). Persona callers generate the next utterance
  from what they heard, deterministically (greedy sampling, recorded fixtures
  in CI). The caller synthesizer caches Kokoro clips by content and revision
  and mixes noise/echo variants. The roundtrip check transcribes the received
  agent audio and compares it with the text the agent says it played (WER ≤
  10 %) and compares the received duration with the server-side chunk
  durations (±2 %).
- **Runner** (`src/duplex_eval/runner.py`, `src/duplex_eval/cli/run.py`).
  `duplex-eval run --suite … --engines … --transport … --sessions 1,4,8`
  resets the clinic before every scenario with the suite's pinned calendar,
  runs the whole suite once per level, fetches each session's stats from the
  server, writes the run directory (records, `summary.json`, `report.md`,
  `concurrency.json`, `run.json` with provenance) and exits non-zero when a
  scenario fails its expectation. A missing clinic is a warning, not a crash.
- **Synthetic records and the ASR bench** (`src/duplex_eval/testing.py`,
  `asr_bench.py`, `datasets.py`). `synthetic_call_record` builds records with
  known answers for the metric/report/check tests, and the LibriSpeech bench
  measures streaming and batch WER on a seeded 200-utterance subset in
  `~/.cache/duplex/datasets/` (never committed).

### The `ci` gate over real WebRTC

The fake-engine server exists so the `ci` suite can run through **real
WebRTC**: `duplex serve --engines fake` accepts an eval script per session, so
the caller speaks real Kokoro audio, the server's real Silero VAD and Smart
Turn decide the turn, the scripted ASR returns the scenario's committed
caller turns, the recorded LLM fixtures replay the model turns, and the real
clinic records the booking. Task success is judged from clinic state. This
keeps the PRD's end-to-end requirement (real WebRTC, real clinic, real
transport) while removing model load and nondeterminism from CI.

The loopback path stays for fast in-process runs: `duplex-eval run
--transport loopback` builds the sessions in the test process with fake
engines and a real `ClinicClient`, so metrics and behaviour can be iterated on
without Docker, ports or sockets.

## Key decisions and reasoning

The K-numbers are the project's locked-in decisions. The E-numbers are
Epic 03's own design decisions, recorded here.

| # | Decision | Reasoning |
|---|---|---|
| K19 | Parakeet partials from a full decode of the turn so far, every 300 ms; one final from a full decode of the whole turn | The streaming decoder's local attention does not finalize a normal turn for ~20 s; a batch decode is fast and had 0.0 WER on the fixtures. Partials first used the streaming decoder, which was slower and often empty or wrong. |
| K21 | Qwen3-4B-4bit with our own tool-call parser and a per-session prompt cache | The `<tool_call>` block is stable; parsing it ourselves avoids the library's inferred parser, and cache reuse cut TTFT from ~1.2 s to ~0.5 s under load. |
| K27 | `DUPLEX_LLM_PROVIDER` accepts `mlx`, `openai_compat`, `recorded`, `scripted` (with `remote` as a deprecated alias) | The PRD's `openai_compat` name is the contract; the alias keeps old environments working. |
| K42 | One wall-clock read in the whole code base | OTLP timestamps need epoch time; `TurnTrace` reads `time.time_ns()` once to convert the session's monotonic start. Every duration stays monotonic. |
| K43 | The fake-engine server accepts eval scripts; the `ci` suite runs over LiveKit | The PRD requires real WebRTC end to end, but a 2.5 GB ASR and a 4B LLM cannot be deterministic in CI. Scripted ASR plus recorded LLM removes only the model calls, not the transport, the VAD/end-of-turn models or the clinic. |
| K44 | Per-session stats count frames, not samples; host queue wait per role; loop lag p99 and RSS | The concurrency gates are per-frame budgets; sample counts cannot express "a 20 ms frame missed its slot". |
| K45 | The disclosure waits for the caller, and `session.ready` is replayed on `client.hello` | The session starts before the caller joins; speaking into an empty room lost the disclosure and its first audio. |
| E1 | Caller-clock metrics, never server clocks | One clock per measurement: the caller's monotonic clock defines voice-to-voice, barge-in and dropped-audio metrics; server stages are reported separately. |
| E2 | Ground truth is the injected clip's last sample | VAD output is a detector result, not truth (PRD §5); using it would make the metric depend on the thing under test. |
| E3 | Thresholds are files, never code | `evals/thresholds/*.toml` are the maintainer's gates; a failed run is a result, not a threshold edit. |
| E4 | The loopback transport is a real transport, not a fake | It owns a clock-driven playout schedule and both bounded queues, so the shared contract suite and the eval driver exercise the same semantics as LiveKit. |
| E5 | Recording is a transport wrapper | It sees exactly the frames exchanged and needs no session surgery; consent is a session event, and the recorder stays off until it arrives. |

## Interfaces for future epics

| Interface | Owner | Consumers |
|---|---|---|
| `POST /api/session` (`voice?`, `eval?`) → `{session_id, room, token, livekit_url}` | agent server | web client, eval callers, external callers |
| `GET /api/health` → `{ok, models, sessions, runtime}` | agent server | `duplex dev`, eval runner, operators |
| `GET /api/sessions/{id}/stats` → frame, host-wait, lag and RSS numbers | agent server | eval runner, HUD, report |
| `turn.metrics` event (`stages_ms` optional, `server_pause_ms`) | frozen contract / session | web HUD, eval metrics, trace files |
| `EngineSet` / `load_engines` / `build_session` / `EngineSet.with_fake_scripts` | engine workstream | agent server, eval callers, tests |
| `Transport` plus `frame_counters()` and `Playback.frames_forwarded`/`late_frames` | transport workstream | server stats, concurrency gates |
| `CallRecord` / `ScenarioResult` (incl. `level`) and the `EvalSummary` schema | eval workstream | report, check, README table |
| `evals/thresholds/*.toml` (flat and per-level) | maintainer | `duplex-eval check`, CI and official runs |
| `evals/scenarios/*.yaml`, `evals/suites/*.yaml` | eval workstream | runner, personas, scenarios CLI |
| `duplex-eval run/report/check/roundtrip/asr-bench` | eval workstream | developers, CI, the orchestrator's official runs |
| `trace.v1.json` and `schemas/events.v1.json` | telemetry workstream | web timeline, trace explorer, report budget |
| Recording layout (`caller.wav`, `agent.wav`, `mix.wav`) and `duplex recordings purge` | agent server | evaluation review, consent flows |

## Deviations from the plan

- **Epoch offset in `TurnTrace`** (K42). `src/duplex/telemetry/turn_trace.py`
  reads `time.time_ns()` once to place spans on the OTLP timeline. It is not a
  duration and no metric uses it; `tools/src-rules.py` allowlists exactly that
  file and call.
- **Optional `stages_ms` and `server_pause_ms`** (K44/K45). Interrupted or
  audio-less turns cannot produce every stage, so each `stages_ms` field is
  optional and omitted when its marks are missing; a barge-in adds
  `server_pause_ms` (VAD SpeechStart → `clear_playback()`). The session emits
  `turn.metrics` for every turn, complete or not, so rates and percentiles do
  not silently drop turns.
- **`session.ready` replay** (K45). The session waits for the caller's first
  inbound frame or `client.hello` (5 s timeout → `caller_never_joined`) before
  speaking the disclosure, and re-sends `session.ready` on every
  `client.hello`, because LiveKit does not buffer data for a participant that
  has not joined yet.
- **`e2e-fake` over LiveKit with eval scripts** (K43). The PRD's CI gate is the
  `ci` suite over the real LiveKit transport, not an in-process loopback run,
  so the fake-engine server gained the per-session eval script: the suite keeps
  real WebRTC, the real VAD and end-of-turn models and the real clinic, and
  replaces only the ASR and LLM. Loopback remains for fast local runs.
- **Recording as a transport wrapper** (E5). The plan put recording inside the
  session; the wrapper records the frames the session actually exchanged and
  keeps consent handling in one place.

## Known limitations and deferred items

- **Official eval numbers are still pending.** The thresholds exist
  (`evals/thresholds/phase1.toml`, `phase1-concurrency.toml`) and the runner
  produces the report, but the official 40-scenario and 1/4/8 concurrency runs
  need an idle machine (P7). Numbers quoted in development were measured under
  load and are indicative.
- **The `ci` suite's CI wiring is the remaining Epic 04 item.** The server
  accepts eval scripts and the runner can execute a suite over LiveKit; the
  `make e2e-fake` target and its CI job still run the LiveKit integration
  tests plus an API smoke and print a placeholder for the suite line until the
  recorded `ci` fixtures and the suite call are wired in.
- **Parakeet batch decode on short turns.** A turn that ends about 0.3 s after
  the speech can decode to an empty transcript; the same clip padded with
  0.3 s of silence decodes correctly (`tests/integration/test_dev_real.py`
  documents the case). The turn's ASR audio also starts ~120 ms after the VAD
  declares speech, because frames are pushed only once the endpointer is in a
  turn. Both need a minimum trailing pad or a short pre-roll buffer in the ASR
  path.
- **The remote OpenAI-compatible provider is mock-only.** The provider is
  implemented and contract-tested against a local mock; using the real endpoint
  is an explicit, opt-in comparison run, never the default and never CI.
- **Real-engine runs are serialized.** `duplex serve --engines real`, `duplex
  dev`, the mlx test suite and a real-engine eval all hold
  `~/.cache/duplex/gpu.lock`; they cannot overlap.
- **LiveKit deployments are Docker-only in Phase 1.** The compose stack
  (single UDP mux port, `node_ip: 127.0.0.1`) is the supported path; the
  TCP-only ICE fallback and a native server are documented but untested.
- **`duplex dev` warns rather than fails over its 60 s readiness budget.** A
  loaded machine can take longer to load five models; the stack still works.
- **Recording purge is mtime-based.** It removes by the directory's
  modification time, which is the file system's record, not a session
  timestamp.
- **The persona path is deterministic only with recorded fixtures.** A persona
  call against a live local LLM samples greedily but is still model-dependent;
  CI uses the recorded fixtures.
- **The web HUD consumes the event stream and trace files, not the stats
  endpoint.** The per-session stats are exposed for the eval runner and the
  report; the HUD's server-side numbers come from `turn.metrics`.
