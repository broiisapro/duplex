"""The session core loop: disclosure, events, history and one response per turn."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from duplex.agent.prompts import DISCLOSURE_TEXT
from duplex.core.types import Done, TextDelta

SCRIPTS = [[TextDelta("Hi there. How can I help you today?"), Done({}, "stop")]]


async def test_disclosure_is_the_first_utterance(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=["hello"], scripts=SCRIPTS)
    await harness.start()
    ready = harness.events_of("session.ready")
    assert ready
    assert ready[0].disclosure_text == DISCLOSURE_TEXT
    assert ready[0].recording is False
    await harness.run_until(lambda: harness.session.state == "listening")
    states = [event.state for event in harness.events_of("agent.state")]
    assert states[:3] == ["thinking", "speaking", "listening"]
    spoken = harness.events_of("agent.text")
    assert spoken
    assert spoken[0].text == DISCLOSURE_TEXT
    assert spoken[0].played is True
    await harness.close()


async def test_one_committed_turn_produces_one_response(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=["hello there"], scripts=SCRIPTS)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 20)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(lambda: harness.session.state == "listening")

    assert len(harness.llm.requests) == 1
    assert harness.session.turn_id == 1
    finals = harness.events_of("transcript.final")
    assert [(event.turn_id, event.text) for event in finals] == [(1, "hello there")]
    assert [event.type for event in harness.transport.sent_events].count("agent.text") == 2

    user_messages = [
        message for message in harness.session.history.messages_for_llm() if message.role == "user"
    ]
    assert [message.content for message in user_messages] == ["hello there"]
    assert harness.session.history.previous_agent_text_played() == (
        "Hi there. How can I help you today?"
    )
    await harness.close()


async def test_partials_are_emitted_while_the_user_speaks(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=["hello there"], scripts=SCRIPTS)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(20, 0)
    partials = harness.events_of("transcript.partial")
    assert partials
    assert all(event.turn_id == 1 for event in partials)
    assert partials[-1].text.startswith("hello")
    await harness.close()


async def test_state_events_surround_the_response(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=["hello"], scripts=SCRIPTS)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(lambda: harness.session.state == "listening")
    types = harness.event_types()
    state_values = [event.state for event in harness.events_of("agent.state")]
    # disclosure: thinking -> speaking -> listening; user turn: thinking -> ...
    assert state_values[-3:] == ["thinking", "speaking", "listening"]
    # the committed transcript is published before the response text is spoken
    assert types.index("transcript.final") < len(types) - 1 - types[::-1].index("agent.text")
    await harness.close()


async def test_close_sends_session_end_and_stops(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=[], scripts=[])
    await harness.start()
    await harness.close()
    ends = harness.events_of("session.end")
    assert [event.reason for event in ends] == ["test"]
    assert harness.task is not None
    assert harness.task.done()


async def test_agent_text_marks_a_fully_played_chunk(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(transcripts=["hello"], scripts=SCRIPTS)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 10)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(lambda: harness.session.state == "listening")
    response_texts = [event.text for event in harness.events_of("agent.text")]
    assert response_texts[-1] == "Hi there. How can I help you today?"
    played_flags = [event.played for event in harness.events_of("agent.text")]
    assert played_flags[-1] is True
    await harness.close()
