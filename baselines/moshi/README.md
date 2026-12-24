# Moshi as the agent

[Moshi](https://github.com/kyutai-labs/moshi) is a speech-to-speech model: it listens and talks at
the same time, without separate speech recognition, language model and voice. This project runs it as
the agent of a call, so that the same test callers can call it and Duplex.

It is a project of its own because `moshi-mlx` 0.3.0 needs `mlx` below 0.27 and `numpy` below 2.3,
older than what Duplex uses. `worker.py` runs here; `duplex.s2s` starts it and does the rest (room,
tokens, API). Apple Silicon only.

## Use it

```
uv run duplex models pull --profile s2s     # 5.2 GB
docker compose -f infra/compose.yml up -d --wait livekit
uv run python -m duplex.s2s                 # same port and API as `duplex serve`
```

It uses the GPU lock like every other command with real models, and takes one call at a time.

## What it can't do

- No tools, so it can't look anything up or book. Only scenarios without tools make sense.
- It doesn't say that it is an AI or what to do in an emergency, and nothing checks what it says. Use
  it with test callers only, never with the public demo or a phone number.
- There is no transcript of the caller, because the model doesn't make one.
- It never records a call, because it can't ask for consent.
- English only. A call can last 10 minutes.

## Licence

The weights, `kyutai/moshiko-mlx-q4`, are by Kyutai under CC BY 4.0. `moshi-mlx` is under the MIT
licence. Both are downloaded, not included here.
