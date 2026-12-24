"""The session waits for the caller before it speaks (FR-1.27, FR-1.1).

The server creates the session before the caller joins, and a LiveKit data
message to a room with no caller is dropped. So the session must not send
``session.ready`` or speak the disclosure into an empty room: it opens on the
caller's first inbound frame or ``client.hello``, replays ``session.ready`` on
every hello, and ends with ``caller_never_joined`` after 20 seconds.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from duplex.agent.prompts import DISCLOSURE_TEXT
from duplex.agent.session import CALLER_JOIN_TIMEOUT_MS
from duplex.core.events import ClientHelloEvent
from duplex.core.types import Done, TextDelta

SCRIPTS = [[TextDelta("Hi there."), Done({}, "stop")]]


def hello(seq: int) -> ClientHelloEvent:
    return ClientHelloEvent(
        session_id="test-session", seq=seq, ua="pytest", aec=True, headphones=False
    )


async def test_nothing_is_sent_or_spoken_before_the_caller_joins(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(transcripts=["hello"], scripts=SCRIPTS)
    await harness.start(join=False)
    for _ in range(50):
        await harness.pump()

    assert harness.events_of("session.ready") == []
    assert harness.events_of("agent.state") == []
    assert harness.events_of("agent.text") == []
    assert harness.transport.accepted_frames() == []
    assert harness.session.state == "listening"
    await harness.close()


async def test_the_first_inbound_frame_opens_the_session(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(transcripts=["hello"], scripts=SCRIPTS)
    await harness.start(join=False)
    assert harness.events_of("session.ready") == []

    harness.inject_silence()
    await harness.pump()
    ready = harness.events_of("session.ready")
    assert len(ready) == 1
    assert ready[0].disclosure_text == DISCLOSURE_TEXT
    assert ready[0].recording is False

    await harness.run_until(lambda: bool(harness.events_of("agent.text")))
    spoken = harness.events_of("agent.text")
    assert spoken[0].text == DISCLOSURE_TEXT
    types = harness.event_types()
    assert types.index("session.ready") < types.index("agent.text")
    assert types.index("session.ready") < types.index("agent.state")

    # Presence is not re-announced by later frames.
    harness.inject_silence()
    await harness.pump()
    assert len(harness.events_of("session.ready")) == 1
    await harness.close()


async def test_client_hello_opens_the_session_and_every_hello_replays_ready(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(transcripts=["hello"], scripts=SCRIPTS)
    await harness.start(join=False)

    harness.transport.inject_client_event(hello(1))
    await harness.pump()
    ready = harness.events_of("session.ready")
    assert len(ready) == 1
    assert ready[0].disclosure_text == DISCLOSURE_TEXT
    await harness.run_until(lambda: bool(harness.events_of("agent.text")))
    assert harness.events_of("agent.text")[0].text == DISCLOSURE_TEXT

    # A late hello gets a fresh ready, but the disclosure is not repeated.
    harness.transport.inject_client_event(hello(2))
    await harness.pump()
    ready = harness.events_of("session.ready")
    assert len(ready) == 2
    assert ready[0].seq < ready[1].seq
    assert [event.text for event in harness.events_of("agent.text")].count(DISCLOSURE_TEXT) == 1

    harness.inject_silence()
    await harness.pump()
    assert len(harness.events_of("session.ready")) == 2
    await harness.close()


async def test_caller_never_joined_ends_the_session(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(transcripts=["hello"], scripts=SCRIPTS)
    await harness.start(join=False)

    for _ in range(CALLER_JOIN_TIMEOUT_MS // 20 + 10):
        if harness.events_of("session.end"):
            break
        await harness.pump()

    ends = harness.events_of("session.end")
    assert [event.reason for event in ends] == ["caller_never_joined"]
    assert harness.events_of("session.ready") == []
    assert harness.events_of("agent.text") == []
    assert harness.task is not None
    await asyncio.wait_for(harness.task, timeout=5.0)
    assert harness.session.state == "listening"


async def test_a_caller_with_a_slow_connection_is_still_greeted(
    make_harness: Callable[..., Any],
) -> None:
    """LiveKit's browser client takes up to 15 s to connect before it gives up."""
    harness = make_harness(transcripts=["hello"], scripts=SCRIPTS)
    await harness.start(join=False)
    for _ in range(15_000 // 20):
        await harness.pump()
    harness.inject_silence()
    await harness.run_until(lambda: bool(harness.events_of("agent.text")))
    assert harness.events_of("session.end") == []
    await harness.close()


async def test_a_hello_before_the_timeout_cancels_the_end(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(transcripts=["hello"], scripts=SCRIPTS)
    await harness.start(join=False)
    for _ in range(CALLER_JOIN_TIMEOUT_MS // 20 - 20):  # just before the end
        await harness.pump()
    assert harness.events_of("session.end") == []

    harness.transport.inject_client_event(hello(3))
    await harness.run_until(lambda: bool(harness.events_of("agent.text")))
    for _ in range(20):  # past the original deadline
        await harness.pump()
    assert harness.events_of("session.end") == []
    assert harness.events_of("session.ready")
    assert harness.events_of("agent.text")
    await harness.close()
