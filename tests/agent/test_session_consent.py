"""The AI disclosure is the first sentence, whatever the client sends first."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from duplex.agent.prompts import DISCLOSURE_TEXT, RECORDING_NOTICE
from duplex.core.events import ClientHelloEvent, ConsentUpdateEvent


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
