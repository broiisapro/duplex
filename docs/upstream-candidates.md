# Upstream candidates

Three pieces of Duplex that [Pipecat](https://github.com/pipecat-ai/pipecat) or
[LiveKit Agents](https://github.com/livekit/agents) could use. Checked on
24 December 2026 against Pipecat at
[7d96b51](https://github.com/pipecat-ai/pipecat/tree/7d96b511273d93a84ba1a1c762a89ea3a70477e1)
and LiveKit Agents at
[a1e3c41](https://github.com/livekit/agents/tree/a1e3c415fa81fb5f2dee61e68ea5eca2fa58fe61).

| Idea | For | Size |
|---|---|---|
| 1. Background noise for the simulated caller | Pipecat | small |
| 2. Read prices, times and dates aloud | LiveKit Agents | medium |
| 3. No action without a yes to what was heard | Pipecat | large |

Start with 1. It is the smallest.

## 1. Background noise for the simulated caller (Pipecat)

**What it is.** A scenario can say `noise: pink@-30dB`. The test caller then
sends that noise alone, as a one-second turn, or mixed into a spoken line. It
can be pink, brown or a synthetic crowd. The same seed gives the same samples.

**In Duplex.**

- [`src/duplex_eval/noise.py`](../src/duplex_eval/noise.py): makes and mixes the noise.
- [`src/duplex_eval/driver.py`](../src/duplex_eval/driver.py): `_inject` puts it in the call.
- [`evals/scenarios/noise_pink_minus30.yaml`](../evals/scenarios/noise_pink_minus30.yaml): one use of it.
- [`tests/eval/test_noise.py`](../tests/eval/test_noise.py): tests.

**What Pipecat has.** `pipecat eval` speaks the caller's lines with a TTS, or
plays a recording. It has no noise option
([scripted scenarios](https://docs.pipecat.ai/pipecat/evals/scripted-scenarios.md),
[configuration](https://docs.pipecat.ai/pipecat/evals/scenario-configuration.md)).
The only way is to record the noise into an audio file first. A search of its
issues and pull requests found no request for it. LiveKit has a
`--background-noise` flag, in
[simulations that run on LiveKit Cloud](https://docs.livekit.io/testing/simulations.md).

**Why it fits.** The harness already
[sends the caller's audio as a steady stream](https://github.com/pipecat-ai/pipecat/blob/7d96b511273d93a84ba1a1c762a89ea3a70477e1/src/pipecat/evals/client_transport.py),
speech or silence. Noise can be added there to every chunk. That is better than
Duplex, which has noise only during its own turn, not for the whole call.

**Work.** Small. Port the generators, add a `noise` key to the `user:` block
([parsed here](https://github.com/pipecat-ai/pipecat/blob/7d96b511273d93a84ba1a1c762a89ea3a70477e1/src/pipecat/evals/scenario_config.py)),
mix it in, and add the noise to the recording too. Add tests, a changelog
fragment and a docs change. The open
[timing pull request](https://github.com/pipecat-ai/pipecat/pull/5714) edits the
same transport, so look at it first.

**Don't port the echo yet.** Duplex can also feed the agent's audio back into
the caller's microphone. In the in-process run this only works for the agent's
first line. The driver stores received audio end to end and drops the gaps, so
later echoes are never sent. It was not checked over LiveKit. Pipecat has no
echo option either, and its steady
stream of bot audio would keep the timing right. It could be a second pull
request.

## 2. Read prices, times and dates aloud (LiveKit Agents)

**What it is.** A function that rewrites text before speech synthesis. `$95.00`
becomes "ninety-five dollars" and `3:30 pm` becomes "three thirty PM". It also
handles dates, ordinals, phone numbers, percentages and abbreviations.

**In Duplex.**

- [`src/duplex/tts/textnorm.py`](../src/duplex/tts/textnorm.py) and
  [`_numwords.py`](../src/duplex/tts/_numwords.py): the rules.
- [`src/duplex/tts/kokoro_mlx.py`](../src/duplex/tts/kokoro_mlx.py): calls them.
- [`tests/tts/test_textnorm.py`](../tests/tts/test_textnorm.py): tests.

**What LiveKit has.** Two built-in text transforms, `filter_markdown` and
`filter_emoji`, plus word replacement and your own function
([docs](https://docs.livekit.io/agents/multimodality/text.md),
[code](https://github.com/livekit/agents/blob/a1e3c415fa81fb5f2dee61e68ea5eca2fa58fe61/livekit-agents/livekit/agents/voice/transcription/text_transforms.py)).
Nothing built in reads numbers. A search of its issues and pull requests found
no request for it.

**Why it fits.** It is a new name in `tts_text_transforms`. It helps with any
TTS that reads numbers badly. Pipecat
[already has such transforms](https://github.com/pipecat-ai/pipecat/tree/7d96b511273d93a84ba1a1c762a89ea3a70477e1/src/pipecat/utils/text/transforms).

**Work.** Medium.

- LiveKit transforms take a stream of chunks. Duplex rewrites a whole piece of
  text. The port must hold back text so `$1,200` is never split.
- Fix a bug first: "You may 3 times try." becomes "You May third times try."
  The date rule takes "may" and "march" for months.
- The rules are English only, with dollars and North American phone numbers.
  Make it opt-in. LiveKit may want room for other languages from the start.

## 3. No action without a yes to what was heard (Pipecat)

**What it is.** A booking or cancellation runs only if all of this holds:

- the proposal came from an earlier tool call;
- the caller heard the details in the agent's last turn, not just what the model
  wrote;
- the caller's latest answer is a clear yes to that same change.

It is plain code, so the model cannot talk its way past it.

**In Duplex.**

- [`src/duplex/tools/policy.py`](../src/duplex/tools/policy.py): `ToolPolicy.check`.
- [`src/duplex/tools/answers.py`](../src/duplex/tools/answers.py): is it a yes to this change?
- [`src/duplex/agent/history.py`](../src/duplex/agent/history.py) and
  [`playback.py`](../src/duplex/agent/playback.py): what the caller heard. For a
  half-played sentence this is an estimate.
- [`src/duplex/agent/session.py`](../src/duplex/agent/session.py):
  `_handle_tool_call` asks before every tool.
- [`tests/agent/test_tool_policy.py`](../tests/agent/test_tool_policy.py) and
  [`test_session_consent.py`](../tests/agent/test_session_consent.py): tests.

**What Pipecat has.** No built-in confirmation before a function runs. The
[function calling docs](https://docs.pipecat.ai/pipecat/learn/function-calling.md)
describe cancellation only. Flows can give confirmation its own step, but the
model still decides when the caller has agreed. The community package
[pipecat-guardrails](https://docs.pipecat.ai/api-reference/server/extensions/pipecat-guardrails.md)
checks what the bot says, not which tools run. A search of Pipecat's issues and
pull requests found no request for it.

**Why it fits.** Pipecat bots call tools that change real records. A wrapper
around a function handler could read the conversation and refuse the call.

**Work.** Large, mostly design.

- Duplex's version knows its clinic: it expects service, practitioner, weekday
  and time. A general one needs each tool to say which words must be heard.
- The yes rules are English word lists. Let people swap them, maybe for one of
  Pipecat's
  [classifiers](https://github.com/pipecat-ai/pipecat/blob/7d96b511273d93a84ba1a1c762a89ea3a70477e1/src/pipecat/classifiers/base_classifier.py).
- Check how exactly Pipecat records an interrupted reply with each TTS service.
  This was not checked.
- Open a feature request before writing code.

## Contribution rules

### Pipecat (ideas 1 and 3)

From
[CONTRIBUTING.md](https://github.com/pipecat-ai/pipecat/blob/7d96b511273d93a84ba1a1c762a89ea3a70477e1/CONTRIBUTING.md):

- Fork, branch and open a pull request against `main`.
- Lint with Ruff. User-facing changes need a file in `changelog/`, named with
  the pull request number.
- Docstrings follow Google style.

On AI: there is a section on AI-assisted **reports**. "Using AI tools to help
write a report is fine. Submitting AI output you haven't verified is not." You
must have seen the behaviour yourself and be able to answer questions. Unverified
machine-generated reports may be closed, and repeats may get you blocked. It
says nothing about AI-assisted pull requests.

Pipecat is BSD-2-Clause and Duplex is Apache-2.0. Check you are free to offer the
code under Pipecat's licence.

### LiveKit Agents (idea 2)

From
[CONTRIBUTING.md](https://github.com/livekit/agents/blob/a1e3c415fa81fb5f2dee61e68ea5eca2fa58fe61/CONTRIBUTING.md):

- For a new feature, "open an issue first to discuss the viability and scope".
- Run `ruff check --fix` and `ruff format`, and document new code.
- Sign the Contributor License Agreement on your first pull request.
- There is no need to touch the changelog.

[AGENTS.md](https://github.com/livekit/agents/blob/a1e3c415fa81fb5f2dee61e68ea5eca2fa58fe61/AGENTS.md)
has the test rules: each test module declares a category, and unit tests use no
network.

On AI: CONTRIBUTING.md says nothing about AI-assisted contributions.

## Left out

- A confirmation step for LiveKit: there is an
  [open pull request](https://github.com/livekit/agents/pull/8927).
- A filter for "mm-hm" in LiveKit: there is an
  [open pull request](https://github.com/livekit/agents/pull/6750).
- Stopping the agent from saying "it's booked" when nothing was: LiveKit can
  already [block a sentence](https://github.com/livekit/agents/blob/a1e3c415fa81fb5f2dee61e68ea5eca2fa58fe61/livekit-agents/livekit/agents/beta/guardrail.py)
  with a decision model, and the Pipecat package above takes custom rules.
