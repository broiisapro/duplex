# Architecture

## System overview

```
 Browser (Vite TS + livekit-client)            duplex-eval Caller (livekit Python SDK)
        │  Opus/WebRTC  ▲ data channel "duplex.events"        │
        ▼               │                                      ▼
 ┌──────────────── LiveKit server v1.13.10 (Docker, linux/arm64, dev keys) ────────────────┐
 └──────────────────────────────────────────────────────────────────────────────────────────┘
        │ 16 kHz mono 20 ms frames                ▲ 24 kHz mono 20 ms frames
        ▼                                         │
 ┌───────────── duplex agent process (native macOS, asyncio, one TaskGroup per session) ────┐
 │ LiveKitTransport ─► AgentSession ─► VAD (Silero ONNX) ─► Endpointer (+Smart Turn ONNX)   │
 │                         │            └► ASRStream (Parakeet, ModelHost thread)           │
 │                         ├► TurnStateMachine: LISTENING→THINKING→SPEAKING⇄PAUSED→INTERRUPTED│
 │                         ├► LLMProvider.stream (MLX Qwen3-4B, ModelHost thread) ─► ToolPolicy ─► ClinicClient ─► clinic FastAPI :8100
 │                         ├► SentenceChunker ─► TTSEngine (Kokoro, ModelHost thread) ─► Playback pacer (≤200 ms lookahead) ─► Transport.play
 │                         └► TurnTrace ─► OTel spans (Jaeger v2.22) + runs/<id>/trace.v1.json + turn.metrics event
 │ FastAPI :8080  POST /api/session (token via livekit-api), GET /api/health, GET /api/sessions/{id}/stats; SessionManager (cap 8 → 429)
 └──────────────────────────────────────────────────────────────────────────────────────────┘
```

## Data flow

1. The caller's browser (or the eval `Caller`) publishes Opus audio to LiveKit.
2. `LiveKitTransport` subscribes and yields 16 kHz mono 20 ms `AudioFrame`s on `incoming_audio()`.
3. `AgentSession` fans each frame out to `VAD` and, while a user turn is open, to the `ASRStream`; ASR partials go to the client as `transcript.partial` events.
4. On `SpeechEnd`, the `Endpointer` waits 200 ms, asks `TurnDetector` (Smart Turn) for P(complete) on the turn's audio, and either commits the turn or keeps waiting, up to a 1,500 ms cap.
5. A committed turn finalizes the ASR; the transcript goes into `History`, and `LLMProvider.stream()` starts.
6. `TextDelta`s flow into `SentenceChunker`; each chunk goes to `TTSEngine.synthesize()`. The 24 kHz frames go through `Playback`, a real-time pacer with ≤ 200 ms lookahead that tags every frame with `turn_id` and counts played samples per chunk, then to `Transport.play()`.
7. `ToolCallEvent`s go to `ToolPolicy` and then `ClinicClient`; results are appended to history and the LLM continues.
8. If the caller speaks while the agent speaks, the `TurnStateMachine` goes `SPEAKING` → `PAUSED` (`Playback.pause()`, `Transport.clear_playback()`), then either `INTERRUPTED` (cancel the LLM/TTS tasks, truncate history) or back to `SPEAKING` (resume). Words that are not a backchannel interrupt once they cover 400 ms of caller speech (`bargein_words_after_ms`). Otherwise the decision falls after 600 ms of speech (`bargein_decide_ms`), or when the sound ends if that is sooner. While the words so far could still be a backchannel, it waits for the sound to end, and one that lasted over 1.2 s interrupts too.
9. `TurnTrace` records stage timestamps, emits OTel spans, sends `turn.metrics` over the data channel (topic `duplex.events`), and writes `runs/<session>/trace.v1.json`.

## Turn latency stages

Every agent turn emits one `turn.metrics` data-channel event and one trace
turn. The stages are defined only from server monotonic timestamps on the
session's clock; a missing mark omits that stage (an interrupted or audio-less
turn), and no stage can be negative.

| Stage (`stages_ms`) | Definition |
|---|---|
| `endpoint` | `eot` − `speech_end` (silence wait + detector) |
| `eot_decision` | `eot_detector_end` − `eot_detector_start` (inside `endpoint`; 0 when no detector ran) |
| `asr_final` | `asr_final` − `eot` |
| `llm_ttft` | `llm_first_token` − `asr_final` |
| `tts_first_audio` | `tts_first_audio` − `llm_first_token` |
| `first_frame_out` | `first_frame_out` − `tts_first_audio` |
| `v2v_server_ms` | `first_frame_out` − `speech_end` = the sum of the six stages above |

Mark names, all in server monotonic nanoseconds: `speech_start`,
`speech_end`, `eot` (the endpointer's decision time), `eot_detector_start`,
`eot_detector_end`, `asr_final`, `llm_first_token`, `llm_done`,
`tts_first_audio`, `first_frame_out`, `bargein.pause`, `bargein.cancel`,
`playback_done`. The caller's voice-to-voice latency is computed only on the
caller's clock and is never mixed with these server stages (PRD §5).

## Session state

```mermaid
stateDiagram-v2
    [*] --> listening
    listening --> thinking: user_turn_committed / llm_started
    thinking --> thinking: tool_started / tool_finished
    thinking --> speaking: first_audio_out
    thinking --> listening: playback_finished
    thinking --> interrupted: bargein_confirmed
    speaking --> speaking: tool_started / tool_finished
    speaking --> paused: speech_detected_while_speaking
    speaking --> listening: playback_finished
    speaking --> interrupted: bargein_confirmed
    paused --> paused: tool_finished
    paused --> speaking: bargein_rejected
    paused --> listening: playback_finished
    paused --> interrupted: bargein_confirmed
    interrupted --> listening: playback_finished
    interrupted --> thinking: user_turn_committed
```

The diagram is exactly the transition table in `src/duplex/agent/state.py`
(`LEGAL_TRANSITIONS`); `session_closed` is legal from every state, is
idempotent and does not change the reported state (it is omitted from the
diagram for clarity).

## Frozen interfaces

Source of truth: `src/duplex/core/protocols.py` (methods and semantics), `src/duplex/core/types.py` (value types), `src/duplex/core/events.py` (data-channel events). A change to them goes through a `contract:` pull request of its own.

| Protocol | Methods | Frozen semantics |
|---|---|---|
| `Transport` | `start`, `incoming_audio`, `play`, `clear_playback`, `playback_stats`, `send_event`, `client_events`, `close` | Inbound 16 kHz/320-sample frames, tagged `turn_id=None`; inbound queue bounded at 50 frames (drop oldest). `play()` takes 24 kHz/480-sample frames and awaits while lookahead > 200 ms; frames older than the current playback epoch are dropped and counted; `turn_id=None` frames always pass. `clear_playback()` is synchronous and idempotent, drops everything unplayed including SDK-queued frames, never recalls played audio; counts live in `playback_stats()`. |
| `VADEngine` | `process`, `reset` | `process()` is synchronous, consumes one 16 kHz frame, may return zero, one or more events. `SpeechStart`/`SpeechEnd` `t_mono_ns` is the capture time of the first/last frame of the segment, never the detection time. |
| `TurnDetector` | `p_complete` | Async; input ≤ 8 s of 16 kHz mono `int16` or `float32` in [-1, 1]; returns P(complete) in [0, 1]. Thresholds and caps belong to the endpointer. |
| `StreamingASR` | `open` | Returns one `ASRStream` per session. |
| `ASRStream` | `push`, `events`, `finalize`, `aclose` | Exactly one `final` per turn; `finalize()` returns it and resets, so later partials belong to the next turn; a final's `t_mono_ns` is the capture time of the last pushed frame; `aclose()` is idempotent. |
| `LLMProvider` | `stream` | Async generator of `TextDelta | ToolCallEvent | Done`; always ends with exactly one `Done` unless cancelled; honours `cancel` within one token; tool `args_json` is always JSON-parseable. |
| `TTSEngine` | `voices`, `synthesize` | `sample_rate` is 24000; voices are preset ids from `config/voices.allowlist` (no reference audio anywhere); frames are exactly 480 samples (last zero-padded) and carry the turn id; `cancel` is checked between frames. |
| `ToolBackend` | `call` | Returns a JSON-serialisable dict; domain failures raise `ToolError(code, message)`. |
| `ModelHost` | `submit`, `stats` | One OS thread per model; never two concurrent calls into one model; priority ASR > LLM > TTS; cancelled requests not yet started are dropped; cooperative cancellation between tokens/chunks. |

Value types (`duplex.core.types`): `AudioFrame` (int16 mono; 8/16/24/48 kHz allowed; `duration_ms = 1000 * len(pcm) / sample_rate`), `Message`, `ToolCall`, `ToolSpec`, `SpeechStart`/`SpeechEnd`, `ASREvent`, `TextDelta`/`ToolCallEvent`/`Done`, `ToolError`, `Priority`, `PlaybackStats`.

Data-channel events (`schemas/events.v1.json`): every event is `{"v": 1, "type", "session_id", "seq", ...}`.
Server → client: `session.ready`, `agent.state`, `transcript.partial`, `transcript.final`, `agent.text`, `tool.call`, `tool.result`, `turn.metrics`, `guardrail`, `session.end`.
Client → server: `consent.update`, `client.hello`.

HTTP API: `POST /api/session {voice?} → {session_id, room, token, livekit_url}` (429 `{error:"capacity"}` above 8 local sessions).

`GET /api/health → {ok, profile, engines, models, sessions, runtime, config}`:

- `ok` is false while a model is missing; `models` gives each one's state.
- `profile` is the engine profile, `fake` or `real`.
- `engines` says which engine has which job, for example `{"asr": "parakeet", ...}`, or `{"s2s": "moshi"}` when one model does it all.
- `sessions` counts active, created, completed and failed sessions.
- `runtime` is `{rss_mb, open_files, tasks, loop_lag_p99_ms, sessions_active}`. `open_files` counts open files, sockets and pipes, and `tasks` unfinished asyncio tasks, both for the whole server process.
- `config` is the active agent configuration: its path and overlay, the effective values and their SHA-256. It is `null` for an engine set without one.

`GET /api/sessions/{id}/stats` answers while a session runs and for ten minutes after it ends (404 `{error:"unknown_session"}` otherwise):

- `session_id`, `ended`
- `outbound_frames`, `late_frames`, `late_frame_rate`, `dropped_frames`, `cleared_frames`
- `host_queue_wait_p95_ms`, the model queue wait per role (`asr`, `llm`, `tts`)
- `loop_lag_p99_ms`, `rss_mb`, and `open_files` and `tasks` as in `runtime`, for the whole server process
- `turns`, one entry per turn with audio: `turn_id`, `frames_out`, `played_ms` (without what an interruption cleared), `heard_ms` (also without the silence before the first and after the last audible frame) and `loud_ms` (also without the silence in between)

## Shared interfaces

These shapes are fixed: both sides implement them exactly, and the
contract suites and mypy conformance tests fail if they drift.

| Interface | Module | Implementer | Consumers |
|---|---|---|---|
| `EndpointerPort` / `EndOfTurnPort`, `Endpointer`, `EndOfTurn` | `duplex.agent.ports`, `duplex.turn.endpointer` | turn detection | session, telemetry |
| `ToolPolicyPort`, `ToolPolicy`, `TurnContext`, `PolicyDecision`, `classify_user_text` | `duplex.agent.ports`, `duplex.tools.policy` | tools | session |
| `Tracer`, `TurnMetricsData`, `NullTracer` | `duplex.agent.ports` | telemetry | session, eval |
| `EngineSet`, `load_engines`, `build_session` | `duplex.agent.factory` | session | agent server, eval callers |
| `loopback_pair`, `LoopbackTransport`, `LoopbackCallerEnd` | `duplex.transport.loopback` | transport | eval callers, session tests |
| `Transport`, `VADEngine`, `TurnDetector`, `StreamingASR`, `ASRStream`, `LLMProvider`, `TTSEngine`, `ToolBackend` | `duplex.core.protocols` | frozen contract | every component |

## Decisions

| # | Decision | Chosen | Alternatives considered |
|---|---|---|---|
| AD1 | Pipeline runtime | Own thin asyncio pipeline on the LiveKit transport | LiveKit Agents 1.8.x; Pipecat |
| AD2 | SFU placement | LiveKit server in Docker by default; native `brew install livekit` as an equally supported fallback | Native only; LiveKit Cloud for development |
| AD3 | Model execution | `ModelHost`: one OS thread per model with an asyncio-facing priority queue (ASR > LLM > TTS) and cooperative cancel | `asyncio.to_thread` per call; separate model-server process over a Unix socket |
| AD4 | Barge-in | Pause-then-decide: pause ≤ 50 ms, decide after 600 ms of caller speech (later while it could still be a backchannel), resume or cancel | Cancel immediately on VAD start; ignore speech while speaking |
| AD5 | Endpointing | VAD silence (200 ms), then Smart Turn v3.2 P(complete) ≥ 0.5, hard cap 1,500 ms | Silence-only timeout; transcript-based LLM end-of-turn classifier |
| AD6 | Outbound audio | Own real-time `Playback` pacer, ≤ 200 ms lookahead, `turn_id`-tagged frames | Push all TTS frames into the SDK queue; per-frame await on `capture_frame` only |
| AD7 | TTS chunking | Clause-first (first clause ≥ 4 words or 12 words), then sentence boundaries | Sentence-only chunking; word/token-streaming TTS |
| AD8 | Metrics clocks | Caller monotonic clock for voice-to-voice and barge-in; server monotonic clock for stage durations; ground-truth utterance end | Server-side timestamps; wall-clock joins |
| AD9 | Shared schemas | pydantic v2 models → JSON Schema in `schemas/` → generated TypeScript in `web/src/gen/` | Hand-written TypeScript mirrors; protobuf |
| AD10 | Eval caller | Headless LiveKit Python SDK participant plus an in-process loopback caller | Playwright browser caller; direct audio injection into the agent |
| AD11 | LLM default | Local MLX `Qwen3-4B-Instruct-2507-4bit`; remote OpenAI-compatible provider behind the terms gate | Remote provider by default; 8B local model |
| AD12 | CI | GitHub's hosted Linux ARM64 runners (`ubuntu-24.04-arm`); fake engines with the real Silero and Smart Turn models; a last job, `required`, is red unless every other job passed; tests with the real MLX models run by hand on a Mac (`make models-smoke`) | Self-hosted Mac runners (unsafe on a public repository); hosted macOS runners (no usable Apple GPU for the models) |
| AD13 | Session state | In memory per session; traces to gitignored `runs/` | Database-backed sessions; persistent transcripts |
| AD14 | Concurrency honesty | One shared model set; admission control at 8 sessions (429); per-stage queue wait reported | Extrapolated results; hiding the 8-session row |

## Ports

| Service | Default | With `DUPLEX_PORT_BASE=B` | Notes |
|---|---|---|---|
| LiveKit signal (TCP) | 7880 | B+880 | WebSocket signalling |
| LiveKit ICE (TCP) | 7881 | B+881 | fallback when UDP is blocked |
| LiveKit ICE (UDP) | 7882 | B+882 | single-port UDP mux |
| Agent HTTP API | 8080 | B+80 | `POST /api/session`, `GET /api/health`, `GET /api/sessions/{id}/stats` |
| Clinic API | 8100 | B+100 | mock clinic backend |
| Web dev server | 5173 | B+173 | Vite |
| Jaeger OTLP (gRPC) | 4317 | B+317 | span export |
| Jaeger UI | 16686 | B+686 | trace viewer |

- Base unset or empty → the default column; any other base shifts every port.
- Maximum base 64653, so the highest derived port (B+882) stays below 65536.
- Docker Compose project name: `duplex-default` (no base) or `duplex-B`.
- Parallel worktrees use spaced bases (10000, 11000, 12000, ...), so the full offset range never collides.
- CI uses base 20000. Every job has its own machine, and the ports stay below 32768, where Linux starts handing out ports to outgoing connections.

## Design notes

_To be written by the maintainer._
