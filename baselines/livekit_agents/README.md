# The LiveKit Agents version

The same clinic agent built with [LiveKit Agents](https://github.com/livekit/agents) 1.8, to compare
Duplex with a widely used framework. The same test callers can call both.

**The same as in Duplex:** speech recognition, language model and voice (Parakeet, Qwen3, Kokoro),
prompt, tools, the check that a caller said yes before anything is booked, the sentence for
emergencies, API and events.

**The framework's own:** voice detection, end of turn, interruptions, early replies, cutting the reply
into sentences, playback. These keep their default settings, with two changes so that nothing runs in
LiveKit's cloud: turn detection uses the small local model (`v1-mini`), and interruptions are decided
by voice detection.

It is a project of its own so that Duplex doesn't depend on the framework. 1.8.10 is pinned because it
needs the same `livekit` version as Duplex.

## Use it

```
uv run duplex models pull
sh infra/stack.sh up                            # LiveKit
CLINIC_ADMIN=1 uv run clinic serve --seed 1234  # in a second terminal
cd baselines/livekit_agents && uv run python serve.py
```

`serve.py` has the port and the API of `duplex serve`, so the test callers work as usual:

```
uv run duplex-eval run --suite full --engines real --transport livekit
```

It uses the GPU lock like every other command with real models. `serve.py --engines fake` needs no
models and only shows that a call works.

## Tests

```
cd baselines/livekit_agents
uv run pytest           # whole calls with stand-in models, about 1.5 minutes
uv run pytest -m mlx    # one short call with the real models
```

## What is different, and what it can't do

- Speech recognition starts when a piece of speech is over, because the framework cuts the sound into
  pieces for engines like ours. So there are no partial transcripts, and a turn can have several pieces.
- For the first 3 seconds that the agent speaks in a call, the caller can't interrupt it. That is the
  framework's default, meant for echo.
- It doesn't say "One moment, let me check" before a slow tool, and says nothing if the model gives
  an empty answer. Duplex does both.
- It doesn't check whether the agent says something is booked when it isn't. Use it with test callers
  only, never with the public demo or a phone number.
- There are no `turn.metrics` events. Compare the times that the caller measures.
- It never records a call.

## Licence

LiveKit Agents is under Apache 2.0. Its local voice and turn detection models come with
`livekit-local-inference` under the LiveKit Model License: they may only be used together with LiveKit
Agents. Duplex itself doesn't use them. Nothing of either is included here.
