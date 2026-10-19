"""Table-driven tests for the pure turn state machine."""

from __future__ import annotations

import logging
import random

import pytest

from duplex.agent.state import (
    LEGAL_TRANSITIONS,
    TURN_INPUTS,
    IllegalTransitionError,
    StateChange,
    TurnInput,
    TurnStateMachine,
)
from duplex.core.events import AgentState

#: A legal path from ``listening`` to each state (extra inputs are fine).
PATHS: dict[AgentState, tuple[TurnInput, ...]] = {
    "listening": (),
    "thinking": ("user_turn_committed",),
    "speaking": ("user_turn_committed", "first_audio_out"),
    "paused": ("user_turn_committed", "first_audio_out", "speech_detected_while_speaking"),
    "interrupted": ("user_turn_committed", "first_audio_out", "bargein_confirmed"),
}

ALL_STATES: tuple[AgentState, ...] = (
    "listening",
    "thinking",
    "speaking",
    "paused",
    "interrupted",
)


def drive(machine: TurnStateMachine, state: AgentState) -> None:
    """Drive a strict machine from listening to ``state`` via a legal path."""
    for index, event in enumerate(PATHS[state]):
        machine.handle(event, t_mono_ns=index + 1)
    assert machine.state == state


def test_initial_state_and_ids() -> None:
    machine = TurnStateMachine()
    assert machine.state == "listening"
    assert machine.turn_id == 0  # the opening disclosure's turn
    assert machine.next_turn_id == 1
    assert machine.closed is False
    assert machine.last_change is None
    assert machine.strict is False


def test_every_state_has_at_least_one_legal_input_except_closed() -> None:
    for state in ALL_STATES:
        assert TurnStateMachine.legal_inputs(state)


@pytest.mark.parametrize(("state", "event"), sorted(LEGAL_TRANSITIONS, key=str))
def test_legal_transitions_change_state(state: AgentState, event: TurnInput) -> None:
    machine = TurnStateMachine(strict=True)
    drive(machine, state)
    expected = LEGAL_TRANSITIONS[(state, event)]
    change = machine.handle(event, t_mono_ns=123)
    if expected == state:
        assert change is None  # self-transition: no state change, no listener
    else:
        assert change is not None
        assert change.state == expected
        assert machine.state == expected
        assert change.event == event
        assert change.t_mono_ns == 123


def test_turn_id_increments_only_on_committed_user_turns() -> None:
    machine = TurnStateMachine(strict=True)
    machine.handle("llm_started", 1)  # disclosure
    machine.handle("first_audio_out", 2)
    machine.handle("playback_finished", 3)
    assert machine.turn_id == 0

    machine.handle("user_turn_committed", 4)
    assert machine.turn_id == 1
    assert machine.next_turn_id == 2
    machine.handle("first_audio_out", 5)
    machine.handle("speech_detected_while_speaking", 6)
    machine.handle("bargein_confirmed", 7)
    machine.handle("playback_finished", 8)
    assert machine.turn_id == 1  # interruption does not mint a new turn id

    machine.handle("user_turn_committed", 9)
    assert machine.turn_id == 2


def test_a_change_records_the_turn_id_in_effect() -> None:
    changes: list[StateChange] = []
    machine = TurnStateMachine(strict=True, listener=changes.append)
    machine.handle("user_turn_committed", 10)
    machine.handle("first_audio_out", 20)
    assert [change.turn_id for change in changes] == [1, 1]
    assert [change.state for change in changes] == ["thinking", "speaking"]
    assert machine.last_change == changes[-1]


def test_listeners_receive_every_change_in_order() -> None:
    first: list[StateChange] = []
    second: list[StateChange] = []
    machine = TurnStateMachine(strict=True, listener=first.append)
    machine.add_listener(second.append)
    machine.handle("user_turn_committed", 1)
    machine.handle("llm_started", 2)  # self-transition: no notification
    machine.handle("first_audio_out", 3)
    assert len(first) == len(second) == 2
    assert first == second


@pytest.mark.parametrize(
    ("state", "event"),
    [
        ("listening", "first_audio_out"),
        ("listening", "bargein_confirmed"),
        ("listening", "playback_finished"),
        ("thinking", "speech_detected_while_speaking"),
        ("thinking", "bargein_rejected"),
        ("speaking", "bargein_rejected"),
        ("speaking", "user_turn_committed"),
        ("paused", "first_audio_out"),
        ("paused", "speech_detected_while_speaking"),
        ("interrupted", "first_audio_out"),
        ("interrupted", "tool_started"),
    ],
)
def test_illegal_transitions_raise_in_strict_mode(state: AgentState, event: TurnInput) -> None:
    machine = TurnStateMachine(strict=True)
    drive(machine, state)
    before = machine.state
    with pytest.raises(IllegalTransitionError, match="illegal transition") as info:
        machine.handle(event, t_mono_ns=1)
    assert info.value.state == before
    assert info.value.event == event
    assert machine.state == before


def test_illegal_transitions_are_logged_and_ignored_in_production(
    caplog: pytest.LogCaptureFixture,
) -> None:
    machine = TurnStateMachine()
    changes: list[StateChange] = []
    machine.add_listener(changes.append)
    with caplog.at_level(logging.WARNING, logger="duplex.agent.state"):
        assert machine.handle("first_audio_out", 5) is None
    assert machine.state == "listening"
    assert machine.turn_id == 0
    assert changes == []
    assert "ignoring illegal turn-state input" in caplog.text


def test_session_closed_is_legal_from_every_state_and_idempotent() -> None:
    for state in ALL_STATES:
        machine = TurnStateMachine(strict=True)
        drive(machine, state)
        machine.handle("session_closed", 100)
        assert machine.closed is True
        assert machine.state == state  # closing does not change the reported state
        machine.handle("session_closed", 101)  # idempotent
    assert TurnStateMachine.legal_inputs("interrupted") >= {"session_closed"}


def test_post_close_inputs_are_illegal() -> None:
    machine = TurnStateMachine(strict=True)
    machine.handle("session_closed", 1)
    for event in TURN_INPUTS:
        if event == "session_closed":
            continue
        with pytest.raises(IllegalTransitionError):
            machine.handle(event, 2)

    lenient = TurnStateMachine()
    lenient.handle("session_closed", 1)
    assert lenient.handle("first_audio_out", 2) is None
    assert lenient.closed is True


def test_playback_finished_from_thinking_returns_to_listening() -> None:
    machine = TurnStateMachine(strict=True)
    machine.handle("user_turn_committed", 1)
    machine.handle("playback_finished", 2)
    assert machine.state == "listening"


def test_rejection_resumes_speaking_and_keeps_the_turn_id() -> None:
    machine = TurnStateMachine(strict=True)
    drive(machine, "paused")
    change = machine.handle("bargein_rejected", 7)
    assert change is not None
    assert change.state == "speaking"
    assert machine.turn_id == 1


def test_random_sequences_never_leave_a_defined_state_and_ids_never_decrease() -> None:
    rng = random.Random(20261018)
    for _ in range(200):
        machine = TurnStateMachine()
        previous_turn_id = machine.turn_id
        for step in range(200):
            event = rng.choice(TURN_INPUTS)
            machine.handle(event, t_mono_ns=step)
            assert machine.state in ALL_STATES
            assert machine.turn_id >= previous_turn_id
            previous_turn_id = machine.turn_id


def test_strict_machine_agrees_with_the_table_on_random_sequences() -> None:
    rng = random.Random(424242)
    for _ in range(200):
        machine = TurnStateMachine(strict=True)
        reference: AgentState = "listening"
        closed = False
        for step in range(200):
            event = rng.choice(TURN_INPUTS)
            legal = event == "session_closed" or (
                not closed and TurnStateMachine.is_legal(reference, event)
            )
            if legal:
                machine.handle(event, t_mono_ns=step)
                if event == "session_closed":
                    closed = True
                else:
                    reference = LEGAL_TRANSITIONS.get((reference, event), reference)
                assert machine.state == reference
            else:
                with pytest.raises(IllegalTransitionError):
                    machine.handle(event, t_mono_ns=step)
                assert machine.state == reference


def test_legal_inputs_matches_the_table_plus_closing() -> None:
    for state in ALL_STATES:
        expected = {event for (candidate, event) in LEGAL_TRANSITIONS if candidate == state} | {
            "session_closed"
        }
        assert TurnStateMachine.legal_inputs(state) == frozenset(expected)


def test_inputs_constant_covers_the_literal() -> None:
    assert len(TURN_INPUTS) == 10
    assert len(set(TURN_INPUTS)) == 10
    listening_inputs = {
        event for event in TURN_INPUTS if TurnStateMachine.is_legal("listening", event)
    }
    assert listening_inputs == {"user_turn_committed", "llm_started", "session_closed"}


def test_timestamp_is_passed_through_unchanged() -> None:
    collected: list[StateChange] = []
    machine = TurnStateMachine(listener=collected.append)
    machine.handle("user_turn_committed", 987_654_321)
    assert collected[0].t_mono_ns == 987_654_321
