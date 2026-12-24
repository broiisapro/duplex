"""Session-side structural ports for the wave-03 cross-agent interfaces (K28).

The session consumes three things implemented by other agents in the same
wave: the ``Endpointer`` (agent-a, ``duplex.turn.endpointer``), the
``ToolPolicy`` (agent-d, ``duplex.tools.policy``) and the ``Tracer`` that the
telemetry workstream implements in wave 04. Only the policy's
``ConfirmedChange`` record is imported here -- the session is built against
these ``Protocol`` shapes, and a mypy assignment test proves the real
implementations conform once they are on main.

Two typing notes, because the components live in modules that cannot be
imported from here (they land on main in the same wave):

* attribute-only protocols (``EndOfTurnPort``, ``TurnContextPort``,
  ``PolicyDecisionPort``) mirror the exact field types of the interfaces.md
  dataclasses, so the structural match is checked;
* ``ToolPolicyPort.check`` takes ``ctx: Any``: its parameter is a dataclass
  from another module, and a narrower parameter in the implementation would
  fail mypy's contravariance rule. The runtime shape is exercised by the
  session tests and the named ToolPolicy test.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from duplex.core.types import AudioFrame, ToolSpec, VADEvent
from duplex.tools.policy import ConfirmedChange

__all__ = [
    "EndOfTurnPort",
    "EndpointerPort",
    "NullTracer",
    "PolicyDecisionPort",
    "ToolPolicyPort",
    "ToolRegistryPort",
    "Tracer",
    "TurnContextPort",
    "TurnMetricsData",
]


class EndOfTurnPort(Protocol):
    """One committed user turn as the endpointer reports it (interfaces.md §1)."""

    @property
    def turn_audio(self) -> NDArray[np.int16]: ...
    @property
    def speech_start_ns(self) -> int: ...
    @property
    def speech_end_ns(self) -> int: ...
    @property
    def decided_ns(self) -> int: ...
    @property
    def detector_start_ns(self) -> int | None: ...
    @property
    def detector_end_ns(self) -> int | None: ...
    @property
    def p_complete(self) -> float | None: ...
    @property
    def reason(self) -> Literal["semantic", "cap", "silence"]: ...


class EndpointerPort(Protocol):
    """The semantic endpointer the session drives frame by frame (interfaces.md §1)."""

    def on_frame(self, frame: AudioFrame) -> None: ...
    def on_vad(self, event: VADEvent) -> None: ...
    async def next_end_of_turn(self) -> EndOfTurnPort: ...
    @property
    def in_turn(self) -> bool: ...
    def reset(self) -> None: ...


class TurnContextPort(Protocol):
    """What the policy may know about the conversation (interfaces.md §2)."""

    @property
    def previous_agent_text_played(self) -> str: ...
    @property
    def last_user_text(self) -> str: ...


class PolicyDecisionPort(Protocol):
    """The policy's verdict for one tool call (interfaces.md §2)."""

    @property
    def allowed(self) -> bool: ...
    @property
    def code(self) -> str | None: ...
    @property
    def message(self) -> str | None: ...


class ToolPolicyPort(Protocol):
    """The safety gate in front of confirm/cancel tools (interfaces.md §2)."""

    def check(self, name: str, args: Mapping[str, object], ctx: Any) -> PolicyDecisionPort: ...
    def observe(
        self, name: str, args: Mapping[str, object], result: Mapping[str, object]
    ) -> None: ...
    def reset(self) -> None: ...
    @property
    def confirmed(self) -> tuple[ConfirmedChange, ...]:
        """The changes the clinic confirmed in this call."""
        ...


class ToolRegistryPort(Protocol):
    """The tool specs and latency hints the session exposes to the LLM.

    ``duplex.tools.registry`` implements this shape (agent-d, D5); the session
    takes the list and the slow set through ``SessionConfig``-style arguments so
    it can also be driven with test doubles.
    """

    def specs(self) -> list[ToolSpec]: ...
    def is_slow(self, name: str) -> bool: ...
    def is_local(self, name: str) -> bool: ...


@dataclass(frozen=True, slots=True)
class TurnMetricsData:
    """One turn's server-side latency waterfall, as the tracer computes it.

    The fields are exactly the ``turn.metrics`` event without its envelope
    (``v``, ``type``, ``session_id``, ``seq``). ``stages_ms`` contains only the
    stages whose marks exist (an interrupted or audio-less turn has fewer), so
    the session always sends the event and lets the wire model omit the rest;
    ``v2v_server_ms`` is the server-side sum, never a caller-clock measurement,
    and ``server_pause_ms`` is the barge-in pause that touched this turn.
    """

    turn_id: int
    interrupted: bool
    stages_ms: dict[str, float]
    v2v_server_ms: float | None
    server_pause_ms: float | None = None


class Tracer(Protocol):
    """Per-turn marks and spans; wave-04's telemetry implements this (interfaces §1).

    All times are server monotonic nanoseconds on the session's clock. ``mark``
    with ``t_ns=None`` uses the tracer's own clock (the session always passes
    an explicit time, so the two clocks can never disagree). ``end_turn``
    returns the turn's latency waterfall when it is complete, and the session
    turns a non-``None`` result into a ``turn.metrics`` data-channel event.
    """

    def begin_turn(
        self,
        turn_id: int,
        *,
        user_text: str = "",
        engines: Mapping[str, str] | None = None,
    ) -> None:
        """Open the root span of one agent turn (the disclosure included)."""
        ...

    def mark(self, name: str, turn_id: int, t_ns: int | None = None) -> None:
        """Record one named mark at ``t_ns`` (or the tracer's clock now)."""
        ...

    def tool_call(
        self,
        turn_id: int,
        *,
        call_id: str,
        name: str,
        args_masked: str,
        start_ns: int,
        end_ns: int,
        ok: bool,
        error: str | None = None,
    ) -> None:
        """Record one tool call (``args_masked`` is already PII-masked JSON)."""
        ...

    def end_turn(
        self, turn_id: int, *, interrupted: bool, agent_text_played: str
    ) -> TurnMetricsData | None:
        """Close the turn's root span and return its metrics (partial if need be)."""
        ...

    def close(self, *, session_end_reason: str | None = None) -> None:
        """Flush spans and write the session trace file."""
        ...


class NullTracer:
    """Default tracer: every call is a no-op."""

    def begin_turn(
        self,
        turn_id: int,
        *,
        user_text: str = "",
        engines: Mapping[str, str] | None = None,
    ) -> None:
        """Open a turn; the null tracer ignores it."""

    def mark(self, name: str, turn_id: int, t_ns: int | None = None) -> None:
        """Record a named mark; the null tracer ignores it."""

    def tool_call(
        self,
        turn_id: int,
        *,
        call_id: str,
        name: str,
        args_masked: str,
        start_ns: int,
        end_ns: int,
        ok: bool,
        error: str | None = None,
    ) -> None:
        """Record a tool call; the null tracer ignores it."""

    def end_turn(
        self, turn_id: int, *, interrupted: bool, agent_text_played: str
    ) -> TurnMetricsData | None:
        """Close a turn; the null tracer has no metrics."""
        return None

    def close(self, *, session_end_reason: str | None = None) -> None:
        """Close the session; the null tracer ignores it."""
