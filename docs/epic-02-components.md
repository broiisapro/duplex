# Epic 02 — Components on fakes

## Goal

Epic 02 builds every component of the voice pipeline and proves it in
isolation, before any real model is involved: the audio front-end, turn-taking,
speech synthesis, speech recognition, the clinic backend, the session core and
the web client. The fakes in `src/duplex/testing/fakes.py` implement the same
frozen protocols as the real engines, so the session can be exercised end to
end on a `FakeClock` with no model, no network and no wall-clock waits, and
every contract test written here runs unchanged against the real engines that
landed later.

The epic closes with the components composing into one call: 16 kHz caller
audio in, a committed transcript, an LLM turn with tools and guardrails, and
paced 24 kHz agent audio out, with a browser client that shows the state,
transcript, timeline and trace.

## How it works

### Audio front-end

- `src/duplex/audio/frames.py` produces and validates the exact 20 ms frames
  the rest of the system assumes: 320 samples at 16 kHz inbound, 480 samples at
  24 kHz outbound, mono `int16`.
- `src/duplex/audio/resample.py` converts between the browser's 48 kHz and the
  pipeline's 16/24 kHz with `soxr`; the resampler is stateful so consecutive
  frames do not click at their boundaries.
- `src/duplex/audio/levels.py` computes RMS dBFS and peak levels, used by the
  fixtures, the eval metrics and the VAD tests.
- `src/duplex/audio/vad.py` is Silero VAD v6.2.3 over ONNX. Each inference takes
  a 64-sample context plus a 512-sample window and carries the recurrent state
  `[2, 1, 128]`; hysteresis starts speech at `speech_threshold` after
  `min_speech_ms` and ends it below `exit_threshold` after `min_silence_ms`.
  Event times are the capture times of the first/last frame, never detection
  times (FR-1.5). `src/duplex/audio/energy_vad.py` is the deterministic
  dBFS-threshold fallback used in tests and on machines without the ONNX model.
- `src/duplex/audio/framing.py` cuts arbitrary audio into exact 20 ms frames
  and zero-pads the tail, so every consumer sees the frozen frame size.

### Turn-taking

- `src/duplex/turn/features.py` is a numpy port of Whisper log-mel
  (`transformers` is not available on Linux CI): 80 mel bins over the last
  ≤ 8 s, begin-padded, matching the reference Smart Turn implementation.
- `src/duplex/turn/smart_turn.py` runs Smart Turn v3.2 over ONNX on a
  single-thread executor and returns P(complete) in [0, 1].
- `src/duplex/turn/endpointer.py` owns the decision. After `SpeechEnd` it waits
  `eot_silence_ms` (200 ms), asks the detector once, and commits semantically
  at `p_complete_threshold` (0.5) or at the `max_silence_ms` cap (1,500 ms); a
  newer VAD event cancels a pending decision and the turn continues. The
  `silence` mode is the baseline that never calls the detector. The endpointer
  buffers 200 ms of pre-roll, caps a turn's audio at 15 s, and reports the last
  detector call's start/end times for the latency waterfall.
- `src/duplex/turn/backchannel.py` and `src/duplex/turn/affirm.py` classify
  short caller noises ("mm-hmm", "right") and yes/no answers. They share one
  lexicon so a drawled backchannel is not mistaken for an interruption.

### Speech synthesis

- `src/duplex/tts/chunker.py` turns a token stream into speakable chunks:
  clause-first (a clause of at least four words or up to twelve), then sentence
  boundaries, so the first audio leaves early without splitting mid-phrase.
- `src/duplex/tts/textnorm.py` (with `_numwords.py`) expands numbers, times,
  dates, currency and common abbreviations for speech, because Kokoro's
  phonemizer expects spoken forms.
- `src/duplex/tts/kokoro_mlx.py` runs Kokoro on MLX through a `ModelHost` (one
  OS thread, priority TTS) and yields exactly 480-sample 24 kHz `int16` frames,
  zero-padding the last one. Voices are preset ids from
  `config/voices.allowlist`; no code path accepts reference audio (FR-1.27).
  The model is loaded and warmed once at startup.

### Speech recognition

- `src/duplex/asr/parakeet.py` makes partials from a full decode of the turn so
  far, every 300 ms; the final is a full decode of the whole turn (≤ 15 s).
  Both run on the model host at ASR priority. The final carries the capture
  time of the last pushed frame.
- `src/duplex/asr/whisper.py` is the comparison engine: Whisper is not
  streaming, so it re-transcribes the growing turn buffer at most every 600 ms
  for partials and does one full transcribe for the final.
- `src/duplex/asr/normalize.py` normalises transcripts for comparison (case,
  punctuation, number words, yep/yup → yeah) for WER and the affirm classifier.

### Clinic backend

- `src/clinic/` is the fictional Harbourview Physio service: a seeded,
  deterministic schedule of services, practitioners and slots; booking
  proposals with expiry; confirm/cancel; an FAQ; PII masking in logs; and
  `GET /admin/state` behind the admin flag for the eval's ground truth. The
  committed OpenAPI document (`schemas/clinic.openapi.json`) is the contract
  between the agent's tool client and the service.

### Session core

- `src/duplex/agent/state.py` is the turn state machine: `listening`,
  `thinking`, `speaking`, `paused`, `interrupted`, with a pure transition table,
  strict mode for tests and log-and-ignore in production.
- `src/duplex/agent/playback.py` is the real-time pacer. It forwards frames to
  `Transport.play()` with at most 200 ms of lookahead on the injected clock,
  tags every frame with its `turn_id`, and owns the stale-audio guarantee: the
  transport only drops older turns, so `Playback` checks its own cancelled flag
  immediately before every hand-off and clears the transport queue in
  `cancel()`/`pause()`. `played_text()` counts whole chunks plus the
  proportional words of a partially played chunk.
- `src/duplex/agent/history.py` keeps the conversation, records tool calls and
  results in place, and truncates an interrupted assistant turn to exactly the
  words the caller heard (FR-1.13), suffixing the last message and flagging it
  `interrupted`.
- `src/duplex/agent/session.py` is the loop: frames fan out to VAD, endpointer
  and ASR; an `EndOfTurn` commits the transcript, streams the LLM through the
  chunker, synthesizes and paces each chunk, runs tool rounds, and returns to
  listening when the audio has played. One response per committed user turn,
  bounded queues everywhere, structured concurrency with one `TaskGroup` per
  session and per turn, the AI disclosure as turn 0, recording consent off by
  default, emergency/medical/off-domain guardrails, and the unconfirmed-claim
  guard.
- `src/duplex/agent/bargein.py` implements pause-then-decide: a caller
  `SpeechStart` while speaking pauses playback immediately (target ≤ 50 ms) and
  arms a deadline (400 ms when this epic was built, 600 ms since); a
  short/backchannel segment resumes, a real interruption cancels the turn
  within 100 ms.
- `src/duplex/agent/tools_loop.py` parses tool-call arguments, masks phone-like
  values for the `tool.call` event, and builds the short result/error summaries
  and the tool message the model sees next.
- `src/duplex/tools/policy.py` gates irreversible actions: `confirm_booking`
  and `confirm_cancellation` need a proposal id the session observed, the read-
  back essentials (service, practitioner, weekday, time) in the previous played
  agent turn, and a clear yes from the caller's latest turn.
- `src/duplex/agent/claims.py` is the output guard: a chunk that claims a
  booking or cancellation is already done is replaced by a fixed clarification
  unless a `confirm_*` tool succeeded in the same turn, and a
  `guardrail{kind:"unconfirmed_claim"}` event records it.

### Web client

- `web/src/ui.ts` and `web/src/style.css` render the call page: connect button,
  agent state, live transcript, agent speech, guardrail notices and the
  recording toggle.
- `web/src/room.ts` joins the LiveKit room and handles the `duplex.events` data
  channel; `web/src/state.ts` is the client-side projection of the events;
  `web/src/api.ts` calls `POST /api/session`; `web/src/ports.ts` mirrors the
  port scheme for the dev server.
- `web/src/hud.ts` shows the per-turn latency waterfall and the rolling
  session p50; `web/src/timeline.ts` renders a whole-session `trace.v1.json` on
  a scrubbable, zoomable axis, and `web/src/trace.ts` boots the standalone
  `trace.html` explorer for that file.
- Playwright covers the UI and the mock room; the `real` project joins a live
  agent when one is running and skips otherwise.

## Key decisions and reasoning

| # | Decision | Reasoning |
|---|---|---|
| K19 | Parakeet partials from a full decode of the turn so far, every 300 ms; one final from a full decode of the whole turn | The streaming decoder's local attention does not finalize a normal turn for ~20 s; a batch decode is fast and had 0.0 WER on the fixtures. Partials first used the streaming decoder, which was slower and often empty or wrong. |
| K20 | Kokoro via `mlx-audio`, loaded and warmed at startup | Cold load is 7–9 s; warm first-audio is sub-second. No ONNX fallback was needed. |
| K21 | Qwen3-4B-4bit with our own tool-call parser and a per-session prompt cache | The model's `<tool_call>` block is stable; parsing it ourselves avoids the library's inferred parser, and cache reuse cut TTFT from ~1.2 s to ~0.5 s under load. |
| K22 | Smart Turn v3.2 with a numpy Whisper feature port | Transformers are unavailable on Linux CI; a parity test keeps the numpy port aligned with the reference. |
| K23 | Silero VAD with 64 samples of context prepended to each 512-sample window | Without the context the model silently returns ~0 probability. |
| K24 | The playback pacer, not the transport, owns the stale-audio guarantee | The transport's epoch only drops frames older than the newest turn, so the pacer must stop forwarding a cancelled turn's frames itself. |
| K28 | Frozen cross-agent interfaces for Endpointer, ToolPolicy, prompts | Three workstreams build on them in parallel; a structural port and a mypy conformance check keep the shapes aligned. |
| K32 | No absolute wall-clock latency assertions in unit tests | Timings depend on the machine and its load; latency is an eval result, not a unit-test assertion. |
| K33 | Contract suites split into invariants and per-implementation expectations | Appending an engine is a list edit again; fake-specific scripted values live in the expectation rows. |
| K34 | VAD end tolerance −40…+150 ms on the fixtures | Kokoro's soft tail is still speech to Silero and ends are never early; the eval never uses VAD output as ground truth. |
| K35 | Output guard for unconfirmed completion claims | ToolPolicy cannot block a call the model never makes. |
| K36 | Policy semantics: all four read-back essentials, previous played turn, clear yes | Paraphrases do not unlock a confirm, and the caller must answer the read-back first. |

## Interfaces for future epics

| Interface | Owner | Consumers |
|---|---|---|
| `Transport` (`duplex.core.protocols`) | frozen contract | LiveKit and loopback transports, session, server |
| `VADEngine`, `TurnDetector`, `StreamingASR`, `ASRStream`, `TTSEngine`, `LLMProvider`, `ToolBackend` | frozen contract | engines, session, contract suites |
| `Endpointer` / `EndOfTurn` (`duplex.turn.endpointer`) | turn workstream | session, tests |
| `ToolPolicy` / `TurnContext` / `PolicyDecision` (`duplex.tools.policy`) | tools workstream | session |
| `Tracer` / `TurnMetricsData` (`duplex.agent.ports`) | session workstream | telemetry workstream |
| `EngineSet` / `load_engines` / `build_session` (`duplex.agent.factory`) | session workstream | agent server, eval callers |
| `loopback_pair` / `LoopbackTransport` / `LoopbackCallerEnd` (`duplex.transport.loopback`) | transport workstream | eval callers, session tests |
| `TurnStateMachine` / `Playback` / `History` (`duplex.agent.*`) | session workstream | session, tests |

## Deviations from the plan

- **Parakeet decoding** (K19): the plan assumed a streaming finalize; the engine
  decodes the buffered audio in full, for partials and for the one final per
  turn, because the streaming decoder cannot finalize a normal-length turn
  promptly.
- **VAD end tolerance** (K34): fixture tests accept speech ends 40–150 ms after
  the labelled end; Silero's correct behaviour is never early on Kokoro's tail.
  This is not an eval threshold.
- **Contract suites** (K33): the shared contract modules were split into
  protocol invariants and per-implementation expectation rows in wave 04,
  because wave-03 had accumulated fake-specific guards.
- **CI shape** (K25, K31, K32): at the time, one self-hosted runner, one core
  per job, four serial jobs; CI has since moved to GitHub's hosted runners.
  Timing-sensitive tests were rewritten to injected clocks or relative
  measurements; the full real-model suite runs by hand with
  `make models-smoke`.
- **Playback ownership** (K24): the transport's playback epoch was insufficient
  for the stale-audio guarantee; the pacer took ownership.

## Known limitations

- Latency numbers collected so far were measured on a shared, loaded machine
  and are indicative only; official numbers require an idle machine (P7).
- The LiveKit TCP-only ICE fallback and the native (non-Docker) server are
  documented but untested; the Docker UDP-mux path is the supported one.
- A short genuine answer ("yes") in the first ~300 ms of agent speech is a
  false pause per FR-1.11c (the ASR partial cadence is 300 ms). The eval will
  show whether this matters; changing it would change FR-1.11.
- The unconfirmed-claim guard is a rule table: a sufficiently unusual
  paraphrase of "it is done" can slip through, which is why the classifier is
  biased to block and why the eval judges success from clinic state, never from
  what the agent says.
- `Playback.played_text()` uses a proportional word estimate when a chunk was
  cut mid-playback; with real engines that generate ahead of playback this is
  the rare path, and the estimate can include a boundary word.
- The Silero ONNX graph is shared across sessions through a module helper;
  a public constructor argument for a shared graph would be cleaner.
