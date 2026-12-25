"""The AI disclosure is the first sentence, whatever the client sends first."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from duplex.agent.prompts import DISCLOSURE_TEXT, RECORDING_NOTICE
from duplex.agent.session import introduction
from duplex.core.events import ClientHelloEvent, ConsentUpdateEvent
from duplex.core.types import Done, TextDelta


def consent(recording: bool) -> ConsentUpdateEvent:
    return ConsentUpdateEvent(session_id="test-session", seq=1, recording=recording)


def spoken(harness: Any) -> list[str]:
    return [event.text for event in harness.events_of("agent.text")]


async def test_consent_before_hello_is_announced_after_the_disclosure(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness()
    await harness.start(join=False)
    harness.transport.inject_client_event(consent(True))
    await harness.pump()

    ready = harness.events_of("session.ready")
    assert [event.recording for event in ready] == [True]
    assert harness.recording_changes == [True]

    harness.transport.inject_client_event(
        ClientHelloEvent(session_id="test-session", seq=2, ua="pytest", aec=True, headphones=False)
    )
    await harness.run_until(lambda: len(spoken(harness)) == 2)
    assert spoken(harness) == [DISCLOSURE_TEXT, RECORDING_NOTICE]
    types = harness.event_types()
    assert types.index("session.ready") < types.index("agent.text")
    await harness.close()


@pytest.mark.parametrize("recording", [True, False])
async def test_a_consent_message_alone_opens_the_call(
    make_harness: Callable[..., Any], recording: bool
) -> None:
    harness = make_harness()
    await harness.start(join=False)
    harness.transport.inject_client_event(consent(recording))
    for _ in range(300):  # past the time a session waits for a caller
        await harness.pump()
    assert spoken(harness) == [DISCLOSURE_TEXT] + [RECORDING_NOTICE] * recording
    assert harness.events_of("session.end") == []
    await harness.close()


# -- a notice the caller talks over ------------------------------------------


#: The caller cut off the greeting, so this comes first.
IT_IS_AN_AI = introduction(DISCLOSURE_TEXT)


def heard(harness: Any) -> list[str]:
    return [event.text for event in harness.events_of("agent.text") if event.played]


async def interrupt_the_disclosure(make_harness: Callable[..., Any]) -> Any:
    """Recording is switched on, and the caller cuts off the opening turn."""
    harness = make_harness(
        transcripts=["hello there", "and on friday"],
        scripts=[
            [TextDelta("We are open on Saturday."), Done({}, "stop")],
            [TextDelta("Friday too."), Done({}, "stop")],
        ],
        tts_frame_delay_ms=5.0,
    )
    await harness.start()
    harness.transport.inject_client_event(consent(True))
    await harness.run_until(lambda: harness.session.state == "speaking", max_steps=20)
    await harness.speak_then_silence(35, 0)
    assert harness.session.bargeins_confirmed == 1
    assert RECORDING_NOTICE not in heard(harness)
    return harness


async def test_an_interrupted_notice_is_spoken_before_the_next_reply(
    make_harness: Callable[..., Any],
) -> None:
    harness = await interrupt_the_disclosure(make_harness)
    await harness.run_until(lambda: len(heard(harness)) == 3)
    assert heard(harness) == [IT_IS_AN_AI, RECORDING_NOTICE, "We are open on Saturday."]

    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 0)
    await harness.run_until(lambda: len(heard(harness)) == 4)
    assert heard(harness)[-1] == "Friday too."  # said once, not in every turn
    await harness.close()


async def test_no_notice_once_recording_is_off_again(make_harness: Callable[..., Any]) -> None:
    harness = await interrupt_the_disclosure(make_harness)
    harness.transport.inject_client_event(consent(False))
    await harness.run_until(lambda: len(heard(harness)) == 2)
    assert heard(harness) == [IT_IS_AN_AI, "We are open on Saturday."]
    await harness.close()


async def test_a_notice_is_not_counted_as_the_reply(make_harness: Callable[..., Any]) -> None:
    """The history of an interrupted reply holds the words heard of that reply."""
    harness = await interrupt_the_disclosure(make_harness)
    await harness.run_until(lambda: heard(harness) == [IT_IS_AN_AI, RECORDING_NOTICE])
    for _ in range(10):  # 200 ms into "We are open on Saturday."
        harness.inject_silence()
        await harness.pump()
    await harness.speak_then_silence(35, 0)
    assert harness.session.bargeins_confirmed == 2
    reply = [m for m in harness.session.history.messages_for_llm() if m.role == "assistant"][-1]
    assert reply.interrupted is True
    assert reply.content.startswith("We are")
    await harness.close()
