"""FR-1.10: exactly one agent response per committed user turn.

The PRD section 12 named test lives here:
``test_vad_flapping_never_double_responds``. It fuzzes seeded random
speech/silence sequences around endpointing (through the real endpointer) and
asserts the LLM call count equals the committed-turn count; ``--seeds``
(default 1000) sets how many seeds run; use 10000 for a longer local run.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import pytest

from duplex.agent.config import SessionConfig
from duplex.agent.session import EARLY_REPLIES_PER_TURN
from duplex.turn.endpointer import EndpointerConfig

#: Short endpointing windows keep the fuzz cheap; the semantics are the same.
FUZZ_ENDPOINTER = EndpointerConfig(eot_silence_ms=40, max_silence_ms=120)
#: Frames of random speech/silence before the trailing silence that settles turns.
FUZZ_FRAMES = 40


#: Without words the model isn't asked.
WORDS = ["one two three"] * FUZZ_FRAMES


def random_activity(rng: random.Random, frames: int) -> list[bool]:
    """A random run of frames that both flaps and contains long speech runs."""
    activity: list[bool] = []
    loud = rng.random() < 0.5
    while len(activity) < frames:
        run = rng.randint(1, 12)
        activity.extend([loud] * min(run, frames - len(activity)))
        loud = not loud
    activity[0] = True  # guarantee at least one SpeechStart
    head = [True] * 8  # ... long enough to confirm a barge-in over the disclosure
    return (head + activity)[:frames]


async def run_seed(
    seed: int, make_harness: Callable[..., Any], *, speculative: bool = False
) -> tuple[int, int, int]:
    """Run one seeded sequence; return (llm calls, committed turns, last turn id).

    With ``speculative`` an LLM call is a reply the session has used: an early
    one that was thrown away was never said.
    """
    harness = make_harness(
        endpointer_config=FUZZ_ENDPOINTER,
        transcripts=WORDS,
        config=SessionConfig(
            today_iso="2026-10-20",
            session_id=f"fuzz-{seed}",
            bargein_decide_ms=100,
            speculative=speculative,
        ),
    )
    if speculative:
        harness.asr._cadence_ns = 40_000_000  # short turns need quick partials
    await harness.start()
    rng = random.Random(seed)
    for loud in random_activity(rng, FUZZ_FRAMES):
        if loud:
            harness.inject_speech()
        else:
            harness.inject_silence()
        await harness.pump()
    for _ in range(16):  # trailing silence: every open turn settles
        harness.inject_silence()
        await harness.pump()
    calls = harness.session.llm_calls if speculative else len(harness.llm.requests)
    committed = harness.session.turns_committed
    state = harness.session.state
    await harness.close()
    if speculative:
        assert committed <= len(harness.llm.requests) <= (EARLY_REPLIES_PER_TURN + 1) * committed
    assert state == "listening"
    return calls, committed, harness.session.turn_id


async def check_seeds(make_harness: Callable[..., Any], seeds: int, *, speculative: bool) -> None:
    total_calls = 0
    total_turns = 0
    for seed in range(seeds):
        calls, committed, _last_turn = await run_seed(seed, make_harness, speculative=speculative)
        assert committed >= 1, f"seed {seed}: no turn committed"
        assert calls == committed, f"seed {seed}: {calls} LLM calls for {committed} turns"
        total_calls += calls
        total_turns += committed
    assert total_calls == total_turns


async def test_vad_flapping_never_double_responds(
    make_harness: Callable[..., Any], seeds: int
) -> None:
    """Across seeded random VAD sequences, LLM calls == committed turns."""
    await check_seeds(make_harness, seeds, speculative=False)


async def test_vad_flapping_never_double_responds_with_early_replies(
    make_harness: Callable[..., Any], seeds: int
) -> None:
    await check_seeds(make_harness, seeds, speculative=True)


async def test_committed_turn_ids_are_sequential(make_harness: Callable[..., Any]) -> None:
    harness = make_harness(endpointer_config=FUZZ_ENDPOINTER, transcripts=WORDS)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "listening")
    await harness.speak_then_silence(3, 20)
    await harness.run_until(lambda: harness.session.turns_committed == 1)
    await harness.speak_then_silence(3, 20)
    await harness.run_until(lambda: harness.session.turns_committed == 2)
    assert harness.session.turn_id == 2
    assert len(harness.llm.requests) == 2
    await harness.close()


async def test_flapping_after_speech_end_commits_once(make_harness: Callable[..., Any]) -> None:
    """A SpeechStart inside the eot-silence window cancels the pending decision."""
    flapping = EndpointerConfig(eot_silence_ms=200, max_silence_ms=400)
    harness = make_harness(endpointer_config=flapping, transcripts=WORDS)
    await harness.start()
    for _ in range(5):  # each SpeechStart lands well inside the 200 ms eot window
        harness.inject_speech()
        await harness.pump()
        harness.inject_silence()
        await harness.pump()
    for _ in range(40):
        harness.inject_silence()
        await harness.pump()
    assert harness.session.turns_committed == 1
    assert len(harness.llm.requests) == 1
    await harness.close()


@pytest.mark.parametrize("seed", [7])
async def test_one_response_for_a_single_long_turn(
    make_harness: Callable[..., Any], seed: int
) -> None:
    del seed
    harness = make_harness(endpointer_config=FUZZ_ENDPOINTER, transcripts=WORDS)
    await harness.start()
    for _ in range(20):
        harness.inject_speech()
        await harness.pump()
    for _ in range(20):
        harness.inject_silence()
        await harness.pump()
    assert harness.session.turns_committed == 1
    assert len(harness.llm.requests) == 1
    await harness.close()
