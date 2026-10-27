"""Eval-script sessions for the fake-engine server (interfaces §1, decision K43).

The eval harness drives real WebRTC through the real agent server, but it needs
the caller's speech to become known text: ``POST /api/session`` may carry an
``eval`` object whose ``asr_turns`` become that session's ``FakeASR`` script
(one final per committed caller turn) and whose ``llm_fixtures_dir`` selects
the ``RecordedProvider`` fixtures the session replays.

Two rules keep this a test seam and not a production feature:

* an eval script is accepted only when the server runs ``--engines fake``
  (:class:`EvalScriptsRequireFakeEngines`), and
* the request is validated before a session is built (:class:`EvalScriptError`),
  so a missing fixture directory is a ``400`` rather than a failed call.

Both are translated to their HTTP shapes by :mod:`duplex.server.app`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from duplex.agent.factory import FakeScripts

__all__ = [
    "MAX_EVAL_TURNS",
    "EvalScript",
    "EvalScriptBody",
    "EvalScriptError",
    "EvalScriptsRequireFakeEngines",
]

#: Upper bound on one session's scripted caller turns (a call has ~12).
MAX_EVAL_TURNS: Final = 64


class EvalScriptsRequireFakeEngines(RuntimeError):
    """A request carried ``eval`` while the server runs real engines."""


class EvalScriptError(ValueError):
    """The eval script is malformed; the API answers ``400`` with the detail."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class EvalScriptBody(BaseModel):
    """The ``eval`` object of ``POST /api/session`` (interfaces §1)."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str | None = None
    asr_turns: list[str] = Field(default_factory=list)
    llm_fixtures_dir: str | None = None


@dataclass(frozen=True, slots=True)
class EvalScript:
    """A validated per-session script: its scenario id and the engine input."""

    scenario_id: str | None
    scripts: FakeScripts

    @classmethod
    def from_body(cls, body: EvalScriptBody) -> EvalScript:
        """Validate ``body`` and resolve its fixture directory (raises 400-worthy errors)."""
        if len(body.asr_turns) > MAX_EVAL_TURNS:
            msg = f"asr_turns has {len(body.asr_turns)} entries (the maximum is {MAX_EVAL_TURNS})"
            raise EvalScriptError(msg)
        fixtures: Path | None = None
        if body.llm_fixtures_dir is not None:
            fixtures = _fixtures_dir(body.llm_fixtures_dir)
        return cls(
            scenario_id=body.scenario_id,
            scripts=FakeScripts(
                asr_turns=tuple(body.asr_turns),
                llm_fixtures_dir=str(fixtures) if fixtures is not None else None,
            ),
        )


def _fixtures_dir(raw: str) -> Path:
    """Resolve and check one fixture directory (or one ``.jsonl`` file)."""
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.exists():
        msg = f"llm_fixtures_dir {raw!r} does not exist ({path})"
        raise EvalScriptError(msg)
    if path.is_file():
        if path.suffix != ".jsonl":
            msg = f"llm_fixtures_dir {raw!r} is a file, not a directory of *.jsonl fixtures"
            raise EvalScriptError(msg)
        return path
    if not any(path.glob("*.jsonl")):
        msg = f"llm_fixtures_dir {raw!r} contains no *.jsonl fixture files"
        raise EvalScriptError(msg)
    return path
