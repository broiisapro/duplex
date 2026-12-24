# Contributing

## Set up

You need Docker, [uv](https://docs.astral.sh/uv/) and Node 22 (the version in [.node-version](.node-version)). Most of the work needs no large models and no Apple Silicon: stand-in engines replace speech recognition, the language model and speech synthesis.

```bash
make setup                                  # Python and web dependencies
uv run duplex models pull --profile ci      # voice and end-of-turn detection, about 11 MB
make infra-up                               # LiveKit and Jaeger in Docker
make dev-fake                               # clinic, agent and web page with stand-in engines
```

Stop with Ctrl-C, then `make infra-down`. To run more than one copy side by side, give each its own `DUPLEX_PORT_BASE` (see [.env.example](.env.example)).

The real models run only on Apple Silicon: `uv run duplex models pull --profile local`, then `make dev`.

## Check your change

```bash
make lint                                   # ruff, mypy, TypeScript, eslint and the schema check
make test                                   # unit tests, no large models
make web                                    # web type check, lint, tests and build
```

- `make e2e-fake` runs the calls through a real LiveKit server with stand-in engines.
- `cd web && pnpm e2e` runs the browser tests while `make dev-fake` is running. Once, before the first time: `cd web && pnpm exec playwright install chromium`.
- Plain `pytest` leaves out the tests that need the real models. Run those with `make test-mlx`. If you pass your own `-m`, add `and not mlx` to it.

Run `pnpm` from inside `web/`; from the repository root it may pick a different version and stop.

After changing anything in `src/duplex/schemas` or the event types, run `make schemas` and commit the JSON schemas and TypeScript types it writes.

GitHub runs the lint, unit, LiveKit and browser checks on every pull request.

## Rules that keep the numbers honest

- A test is fixed or the code is; it is not skipped, loosened or retried until it passes.
- The limits in [evals/thresholds](evals/thresholds) and the existing scenarios change only with the maintainer's agreement, never to make a run pass. Add new files instead.
- A published number names the run it came from, its commit and the machine's load.
- No real people's data: the clinic, its staff and its callers are made up.

## Commits and pull requests

- Work on a branch and open a pull request against `main`.
- Commit subjects follow [Conventional Commits](https://www.conventionalcommits.org): `feat(eval): …`, `fix(web): …`, `docs: …`.
- Say what changed, why, how you checked it and how to undo it. If something was not checked, say that.

By contributing you agree that your work is released under the [Apache-2.0 licence](LICENSE).
