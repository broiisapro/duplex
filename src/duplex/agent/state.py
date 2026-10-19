"""The turn state machine: one pure transition table for the agent's state.

FR-1.10-FR-1.13 and the PRD section 9 data flow describe one agent state per
turn: ``listening`` (no agent turn in flight), ``thinking`` (a turn is
committed and the LLM/tools are working), ``speaking`` (agent audio is
playing), ``paused`` (a caller ``SpeechStart`` arrived while speaking and the
barge-in decision is pending) and ``interrupted`` (the barge-in was confirmed;
the turn is being torn down). The values are exactly the ``agent.state`` event
enum from :mod:`duplex.core.events`.

The machine is synchronous and does no I/O and no clock reads: every input
carries the timestamp its transition happened at, and the session turns the
resulting :class:`StateChange` values into ``agent.state`` events. Illegal
transitions raise :class:`IllegalTransitionError` in strict mode (tests) and
are logged and ignored in production, so a stray event can never wedge a call.

Turn ids count *agent response turns* for the whole session. Id ``0`` belongs
to the opening disclosure (spoken before any user turn); every committed user
turn takes the next id. The session tags partials of an open user turn with
``next_turn_id`` (the id the turn will get once it commits).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, get_args

from duplex.core.events import AgentState

__all__ = [
    "LEGAL_TRANSITIONS",
    "TURN_INPUTS",
    "IllegalTransitionError",
    "StateChange",
    "TurnInput",
    "TurnStateMachine",
]

logger = logging.getLogger(__name__)

#: Every input the machine understands. These are the only events that move it.
type TurnInput = Literal[
    "user_turn_committed",
    "llm_started",
    "first_audio_out",
    "speech_detected_while_speaking",
    "bargein_confirmed",
    "bargein_rejected",
    "playback_finished",
    "tool_started",
    "tool_finished",
    "session_closed",
]

#: Every input, in declaration order; handy for tests and fuzzing. A PEP 695
#: alias wraps the ``Literal``, so its arguments come from ``__value__``.
TURN_INPUTS: Final[tuple[TurnInput, ...]] = get_args(TurnInput.__value__)

#: ``(state, input) -> next state``. ``session_closed`` is handled separately
#: because it does not change the state; it only closes the machine. The
#: mapping is read-only: the table itself is the contract.
LEGAL_TRANSITIONS: Final[Mapping[tuple[AgentState, TurnInput], AgentState]] = MappingProxyType(
    {
        # A new user turn starts: the caller's committed turn begins processing.
        ("listening", "user_turn_committed"): "thinking",
        # The opening disclosure (or any agent generation that no user turn
        # triggered, e.g. the emergency notice) starts from listening.
        ("listening", "llm_started"): "thinking",
        # Informational markers around an LLM generation or a tool call.
        ("thinking", "llm_started"): "thinking",
        ("thinking", "tool_started"): "thinking",
        ("thinking", "tool_finished"): "thinking",
        # The first audio frame of the turn leaves the agent.
        ("thinking", "first_audio_out"): "speaking",
        # A turn may produce no audio at all (empty response, tool-only turn).
        ("thinking", "playback_finished"): "listening",
        # A caller SpeechStart while the agent speaks pauses playback immediately;
        # the barge-in decision then resumes or confirms.
        ("speaking", "speech_detected_while_speaking"): "paused",
        # Tool calls can happen between TTS chunks while audio is already playing.
        ("speaking", "tool_started"): "speaking",
        ("speaking", "tool_finished"): "speaking",
        ("speaking", "playback_finished"): "listening",
        # The caller spoke while the agent was generating but before any audio
        # reached the transport (filler or first chunk not out yet).
        ("speaking", "bargein_confirmed"): "interrupted",
        ("thinking", "bargein_confirmed"): "interrupted",
        ("paused", "bargein_confirmed"): "interrupted",
        # A backchannel (or a sub-400 ms noise) does not cancel the turn: playback
        # resumes where it paused.
        ("paused", "bargein_rejected"): "speaking",
        # A tool can finish while the pause decision is pending.
        ("paused", "tool_finished"): "paused",
        # The turn's audio finished while the decision was pending (e.g. the pause
        # raced the natural end of the turn).
        ("paused", "playback_finished"): "listening",
        # After a confirmed interruption the teardown reports the turn finished and
        # the agent listens for the caller's next turn.
        ("interrupted", "playback_finished"): "listening",
        # Defensive: the caller's interrupting speech may commit before the
        # session published the teardown completion.
        ("interrupted", "user_turn_committed"): "thinking",
    }
)

#: Inputs that turn a committed user turn into a new turn id.
_TURN_COMMITTING_INPUTS: Final[frozenset[TurnInput]] = frozenset({"user_turn_committed"})


class IllegalTransitionError(RuntimeError):
    """Raised (in strict mode) when an input is not legal in the current state."""

    def __init__(self, state: AgentState, event: TurnInput) -> None:
        super().__init__(f"illegal transition: {event!r} in state {state!r}")
        self.state = state
        self.event = event


@dataclass(frozen=True, slots=True)
class StateChange:
    """One accepted transition: the new state plus everything that caused it."""

    state: AgentState
    turn_id: int
    event: TurnInput
    t_mono_ns: int


class TurnStateMachine:
    """Pure, synchronous turn-state transition table (see the module docstring).

    ``strict=True`` (tests) raises :class:`IllegalTransitionError` on an input
    that the table does not allow for the current state. In production
    (``strict=False``, the default) the input is logged at WARNING level and
    ignored: state and turn id stay unchanged and no listener fires.

    ``session_closed`` is legal from every state, is idempotent, and closes the
    machine: every later input is illegal. It does not change the reported
    state (the session sends nothing after it).
    """

    def __init__(
        self,
        *,
        strict: bool = False,
        listener: Callable[[StateChange], None] | None = None,
    ) -> None:
        self._strict = strict
        self._state: AgentState = "listening"
        self._turn_id = 0
        self._closed = False
        self._last_change: StateChange | None = None
        self._listeners: list[Callable[[StateChange], None]] = []
        if listener is not None:
            self._listeners.append(listener)

    # -- read-only view ------------------------------------------------------

    @property
    def state(self) -> AgentState:
        """The current state (always one of the five event-enum values)."""
        return self._state

    @property
    def turn_id(self) -> int:
        """The current agent turn id: 0 is the opening disclosure."""
        return self._turn_id

    @property
    def next_turn_id(self) -> int:
        """The id the next committed user turn will receive."""
        return self._turn_id + 1

    @property
    def closed(self) -> bool:
        """True once ``session_closed`` was handled."""
        return self._closed

    @property
    def last_change(self) -> StateChange | None:
        """The most recent accepted state change, if any."""
        return self._last_change

    @property
    def strict(self) -> bool:
        """Whether illegal transitions raise instead of being logged."""
        return self._strict

    def add_listener(self, listener: Callable[[StateChange], None]) -> None:
        """Register a listener called for every accepted state change."""
        self._listeners.append(listener)

    @staticmethod
    def legal_inputs(state: AgentState) -> frozenset[TurnInput]:
        """Every input the table allows in ``state`` (plus the closing input)."""
        inputs = {event for (candidate, event) in LEGAL_TRANSITIONS if candidate == state}
        inputs.add("session_closed")
        return frozenset(inputs)

    @staticmethod
    def is_legal(state: AgentState, event: TurnInput) -> bool:
        """Whether ``event`` is legal in ``state`` (closed handled by the caller)."""
        return event == "session_closed" or (state, event) in LEGAL_TRANSITIONS

    # -- transitions ---------------------------------------------------------

    def handle(self, event: TurnInput, t_mono_ns: int) -> StateChange | None:
        """Apply one input; return the change, or None if nothing changed.

        Raises :class:`IllegalTransitionError` in strict mode when the input is
        illegal for the current state or arrives after ``session_closed``.
        """
        if self._closed:
            if event == "session_closed":
                return None
            return self._illegal(event)
        if event == "session_closed":
            self._closed = True
            return None
        next_state = LEGAL_TRANSITIONS.get((self._state, event))
        if next_state is None:
            return self._illegal(event)
        if event in _TURN_COMMITTING_INPUTS:
            self._turn_id += 1
        if next_state == self._state:
            return None
        self._state = next_state
        change = StateChange(
            state=next_state,
            turn_id=self._turn_id,
            event=event,
            t_mono_ns=t_mono_ns,
        )
        self._last_change = change
        for listener in self._listeners:
            listener(change)
        return change

    def _illegal(self, event: TurnInput) -> StateChange | None:
        if self._strict:
            raise IllegalTransitionError(self._state, event)
        logger.warning(
            "ignoring illegal turn-state input %r in state %r (turn_id=%d)",
            event,
            self._state,
            self._turn_id,
        )
        return None
