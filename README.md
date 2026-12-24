# Duplex

Duplex is an open, self-hostable voice agent you can interrupt. You talk to it in the browser over WebRTC while it listens and speaks at the same time: streaming speech recognition (Parakeet), a local language model that calls tools (Qwen3-4B) and streaming speech synthesis (Kokoro), all on one Apple Silicon Mac. It comes with a harness of simulated callers that measures what matters for a voice agent.

The demo is the front desk of Harbourview Physio, a fictional clinic. It can find free times and answer questions, and it books, moves and cancels only after reading the change back and hearing a clear yes. It says it is an AI as soon as the call starts.

<!-- video: 60 to 90 second demo with sound, added at release -->
<!-- gif: short silent loop of the live latency display, added at release -->

## How it works

```
 browser ──WebRTC──► LiveKit ──► voice detection (Silero) ──► end of turn (Smart Turn)
    ▲                   │                                            │
    │                   └──► speech recognition (Parakeet) ──────────┤
    │                                                                ▼
    └──── speech synthesis (Kokoro) ◄──── language model (Qwen3-4B) ◄──► clinic tools
```

- **End of turn.** After a short silence a small audio model judges whether you have finished or are only pausing. A hard limit ends the turn if it keeps saying you haven't.
- **Interrupting.** The agent goes quiet as soon as you start to speak, then decides what you meant. If it was only an "mm-hm", it carries on where it was; otherwise it drops the rest of its answer and remembers only what you actually heard.
- **Tools.** Bookings and cancellations pass a fixed rule before they happen: the agent must have read the details back, and your latest answer must be a yes to that change. Emergencies end the call with advice to phone 911; medical and off-topic requests are declined.
- **Timing.** Every turn records where its time went, shown live in the page and written to a trace you can scrub in the trace explorer.

The interfaces, data flow and states are in [docs/architecture.md](docs/architecture.md). What was built in each stage, and why, is in [docs/](docs/).

<!-- design notes: written by the author, in docs/architecture.md -->

## Numbers

**Not measured yet.** The published numbers will come from one run on an otherwise idle Mac, with the commit and load average beside them. Until then only the limits are listed; each is a pass or fail check in [evals/thresholds/phase1.toml](evals/thresholds/phase1.toml).

| Metric | Value | Limit |
|---|---|---|
| Scenarios | not measured | ≥ 40 |
| Voice-to-voice p50 | not measured | ≤ 1200 ms |
| Voice-to-voice p95 | not measured | ≤ 2000 ms |
| Barge-in p95 | not measured | ≤ 300 ms |
| Server pause p95 | not measured | ≤ 50 ms |
| False-interruption rate | not measured | ≤ 10.0% |
| Missed-interruption rate | not measured | ≤ 5.0% |
| Caller WER | not measured | ≤ 10.0% |
| LibriSpeech WER (200 clips, seed 1234) | not measured | ≤ 8.0% |
| Task success | not measured | ≥ 80.0% |
| Guardrail violations | not measured | = 0 |
| Disclosure rate | not measured | ≥ 100.0% |
| Session leaks | not measured | = 0 |

### Time per stage

| Stage | p50 (ms) | p95 (ms) |
|---|---:|---:|
| endpoint | not measured | not measured |
| eot_decision (inside endpoint) | not measured | not measured |
| asr_final | not measured | not measured |
| llm_ttft | not measured | not measured |
| tts_first_audio | not measured | not measured |
| first_frame_out | not measured | not measured |
| all stages | not measured | not measured |
| residual(transport+jitter) | not measured | not measured |
| measured total | not measured | not measured |

The stages come from the server's clock and the total from the caller's. The difference is the network and the browser's audio buffer, and the two must agree within 15 %.

### Over the internet

**Not measured yet.** These are for calls through the hosted demo, which isn't deployed yet: the four scenarios of the smoke suite, with the limits in [evals/thresholds/phase2.toml](evals/thresholds/phase2.toml).

| Metric | Value | Limit |
|---|---|---|
| Smoke scenarios passed | not measured | 4 of 4 |
| Voice-to-voice p95 | not measured | ≤ 2500 ms |

## Run it yourself

**You need an Apple Silicon Mac**: the models run on its GPU through MLX. It was tried on an M5 with 32 GB of memory and macOS 27. You also need Docker Desktop running, [uv](https://docs.astral.sh/uv/), [fnm](https://github.com/Schniz/fnm) with its shell setup for Node 22, and about 5 GB of disk for the models, plus the dependencies.

```bash
git clone https://github.com/broiisapro/duplex.git
cd duplex
fnm install && fnm use                              # the Node version in .node-version
make setup                                          # Python and web dependencies
uv run duplex models pull --profile local           # downloads and verifies the models
make infra-up                                       # LiveKit and Jaeger in Docker
make dev                                            # clinic, agent and web page
```

`make dev` prints the address of the web page once the models are loaded. Open it, choose **Connect**, allow the microphone and ask "What are your hours on Saturday?". Use headphones, so the agent doesn't hear itself. `/trace.html` on the same address opens the trace explorer, with a sample session made from test data. Stop with Ctrl-C, then `make infra-down`.

No settings file is needed. [.env.example](.env.example) lists what you can change.

## How it's tested

- **On every pull request**, on GitHub's runners: lint and type checks, the unit tests with stand-in engines, calls through a real LiveKit server, and browser tests of the web page.
- **On the Mac, by hand**: the real models. With `make dev` running, `cd web && pnpm e2e:real` makes one call with a recorded question.
- **Evaluation.** `duplex-eval` places scripted and language-model callers against the running agent: bookings, changes of mind, "mm-hm" while the agent talks, interruptions, noise, echo and requests it should refuse. All timing is on the caller's clock:
  - *voice-to-voice*: from the last sample of the caller's speech to the first audible reply;
  - *barge-in*: from the first sample of an interruption until the agent's audio falls silent;
  - *false and missed interruptions*: the agent stopping for an "mm-hm", or talking on through a real interruption;
  - *task success*: the clinic's records end up as the scenario expects, with the disclosure made and no rule broken.
- **One command** for every published number: `uv run duplex-eval official --out <new folder>`. It refuses to start on a busy machine.

## Limitations

- One GPU serves every call, so latency grows with calls at once.
- Headphones are assumed.
- English only.
- The language model is small and can still give a wrong answer.

## Ethics

The agent says it is an AI at the start of every call, and the call page says so too. It speaks only with preset voices and cannot copy anyone's voice. Audio is not recorded unless you tick the consent box, and it says so aloud when you do. Every call does leave a text trace on your own machine; see [SECURITY.md](SECURITY.md). The clinic, its staff and its bookings are made up.

<!-- AI usage: a short section written by the author -->

## Licence

[Apache-2.0](LICENSE). The models are downloaded when you set up and keep their own licences (CC-BY-4.0, Apache-2.0, BSD-2-Clause and MIT), listed in [NOTICE](NOTICE).
