"""After the caller talks over the agent, the next replies are heard.

A pause that outlives its decision is silent in the worst way: the state
machine, the history and the events all look right, and no audio leaves. These
tests therefore check the frames that reach the transport, not the state.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from duplex.core.types import Done, TextDelta
from duplex.turn.endpointer import EndpointerConfig

LONG_REPLY = " ".join(["word"] * 80)  # 4.8 s of FakeTTS audio


def reply(text: str) -> list[Any]:
    return [TextDelta(text), Done({}, "stop")]


def frames_for_turn(harness: Any, turn_id: int) -> list[Any]:
    return [out for out in harness.transport.accepted_frames() if out.frame.turn_id == turn_id]


def user_turns(harness: Any) -> list[str]:
    return [
        message.content
        for message in harness.session.history.messages_for_llm()
        if message.role == "user"
    ]


async def talk(harness: Any, frames: int) -> None:
    for _ in range(frames):
        harness.inject_speech()
        await harness.pump()


async def say_turn(harness: Any, turn: int) -> None:
    """The caller speaks while the agent is silent, and the turn commits."""
    await harness.run_until(lambda: harness.session.state == "listening")
    await talk(harness, 3)
    await harness.run_until(lambda: harness.session.turns_committed == turn)


async def agent_is_talking(harness: Any, turn_id: int) -> None:
    await harness.run_until(lambda: len(frames_for_turn(harness, turn_id)) >= 20)
    assert harness.session.state == "speaking"


async def test_replies_are_heard_after_an_interruption(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(
        transcripts=["hello", "actually make it wednesday", "yes please"],
        scripts=[reply(LONG_REPLY), reply("Wednesday it is."), reply("See you then.")],
        tts_frame_delay_ms=5.0,
    )
    await harness.start()
    await say_turn(harness, 1)
    await agent_is_talking(harness, 1)

    await talk(harness, 22)  # over the agent, past the decision window
    await harness.run_until(lambda: harness.session.turns_committed == 2)
    assert harness.session.bargeins_confirmed == 1
    await harness.run_until(lambda: bool(frames_for_turn(harness, 2)), max_steps=100)

    await say_turn(harness, 3)
    await harness.run_until(lambda: bool(frames_for_turn(harness, 3)), max_steps=100)
    await harness.run_until(lambda: harness.session.state == "listening")
    assert user_turns(harness) == ["hello", "actually make it wednesday", "yes please"]
    await harness.close()


async def test_a_reply_is_heard_after_interrupting_the_disclosure(
    make_harness: Callable[..., Any],
) -> None:
    harness = make_harness(
        transcripts=["hello there"], scripts=[reply("Hi, how can I help?")], tts_frame_delay_ms=5.0
    )
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "speaking", max_steps=20)
    await talk(harness, 22)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.run_until(lambda: bool(frames_for_turn(harness, 1)), max_steps=100)
    await harness.close()


async def test_a_rejected_backchannel_leaves_nothing_in_the_next_turn(
    make_harness: Callable[..., Any],
) -> None:
    """A "mm hm" over the agent is not part of what the caller says next."""
    harness = make_harness(
        transcripts=["hello", "mm hm", "yes please confirm"],
        scripts=[reply(LONG_REPLY), reply("All set.")],
        tts_frame_delay_ms=5.0,
    )
    await harness.start()
    await say_turn(harness, 1)
    await agent_is_talking(harness, 1)

    await talk(harness, 33)
    await harness.run_until(lambda: harness.session.false_pauses == 1, max_steps=40)
    assert harness.session.bargeins_confirmed == 0

    await say_turn(harness, 2)
    await harness.run_until(lambda: bool(frames_for_turn(harness, 2)), max_steps=100)
    assert user_turns(harness) == ["hello", "yes please confirm"]
    await harness.close()


async def test_backchannels_in_a_row_are_not_a_turn(make_harness: Callable[..., Any]) -> None:
    """A second "mm hm" before the first one's end of turn is decided."""
    harness = make_harness(
        transcripts=["hello", "mm hm"],
        scripts=[reply(LONG_REPLY), reply("Should not be asked for.")],
        detector_probabilities=(1.0, 0.0),  # "mm hm" never sounds complete
        endpointer_config=EndpointerConfig(max_silence_ms=1000),
        tts_frame_delay_ms=5.0,
    )
    await harness.start()
    await say_turn(harness, 1)
    await agent_is_talking(harness, 1)

    for count in (1, 2):
        await talk(harness, 33)
        await harness.run_until(
            lambda count=count: harness.session.false_pauses == count, max_steps=40
        )
        for _ in range(20):  # 400 ms: the end of turn is still undecided
            harness.inject_silence()
            await harness.pump()
    await harness.run_until(lambda: harness.session.state == "listening")
    assert harness.session.turns_committed == 1
    assert len(harness.llm.requests) == 1
    await harness.close()


async def test_words_after_a_backchannel_in_the_same_turn_still_count(
    make_harness: Callable[..., Any],
) -> None:
    """ "mm hm", a short breath, then a real sentence: the caller gets an answer."""
    harness = make_harness(
        transcripts=["hello", "mm hm mm hm actually wait"],
        scripts=[reply(LONG_REPLY), reply("Of course.")],
        detector_probabilities=(1.0, 0.0),
        endpointer_config=EndpointerConfig(max_silence_ms=1000),
        tts_frame_delay_ms=5.0,
    )
    await harness.start()
    await say_turn(harness, 1)
    await agent_is_talking(harness, 1)

    await talk(harness, 16)
    await harness.run_until(lambda: harness.session.false_pauses == 1, max_steps=40)
    for _ in range(15):
        harness.inject_silence()
        await harness.pump()
    await talk(harness, 30)
    await harness.run_until(lambda: harness.session.turns_committed == 2)
    assert harness.session.bargeins_confirmed == 1
    assert user_turns(harness) == ["hello", "mm hm mm hm actually wait"]
    await harness.run_until(lambda: bool(frames_for_turn(harness, 2)), max_steps=100)
    await harness.close()
