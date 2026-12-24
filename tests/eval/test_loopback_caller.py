"""Loopback caller: a whole scenario against the real AgentSession, no sockets.

With a FakeClock the call is deterministic and finishes in milliseconds of wall
time: the same scenario twice produces byte-identical records. The interruption
test proves the barge-in path is the session's real one -- the agent's audio
stops after a genuine interruption.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from duplex.agent.config import SessionConfig
from duplex.agent.factory import load_engines
from duplex.core.clock import FakeClock
from duplex.core.config import Settings
from duplex.core.types import Done, TextDelta
from duplex.schemas.scenario import Scenario
from duplex.testing.fakes import FakeASR, ScriptedProvider
from duplex_eval.loopback_caller import LoopbackCaller, fake_engines_for
from duplex_eval.synth import FakeCallerSynth

THRESHOLD = -45.0


def booking_scenario() -> Scenario:
    return Scenario.model_validate(
        {
            "id": "loopback_booking",
            "family": "booking",
            "caller_voice": "am_adam",
            "max_turns": 6,
            "turns": [
                {"say": "I'd like to book an appointment.", "after_agent_silence_ms": 100},
                {"say": "Tuesday afternoon would be great.", "after_agent_silence_ms": 100},
                {"say": "Yes, that works.", "after_agent_silence_ms": 100},
            ],
        }
    )


def booking_scripts() -> list[list[Any]]:
    return [
        [
            TextDelta(text="I can help with that."),
            TextDelta(text=" We have an initial assessment on Tuesday at two."),
            Done(usage={}, finish_reason="stop"),
        ],
        [
            TextDelta(text="I have booked you for Tuesday at two with Adam."),
            Done(usage={}, finish_reason="stop"),
        ],
        [
            TextDelta(text="You are all set. Goodbye."),
            Done(usage={}, finish_reason="stop"),
        ],
    ]


def interruption_scenario() -> Scenario:
    return Scenario.model_validate(
        {
            "id": "loopback_interruption",
            "family": "interruption",
            "caller_voice": "am_adam",
            "max_turns": 4,
            "turns": [
                {"say": "Tell me about your services.", "after_agent_silence_ms": 100},
                {
                    "say": "Wait, stop, I need to say something else first.",
                    "interrupt_after_agent_audio_ms": 300,
                },
            ],
        }
    )


def interruption_scripts() -> list[list[Any]]:
    long_answer = (
        "We offer initial assessments, follow up treatments, sports therapy, "
        "post operative rehabilitation, manual therapy, dry needling, and "
        "exercise programmes for every kind of recovery goal you might have."
    )
    return [
        [TextDelta(text=long_answer), Done(usage={}, finish_reason="stop")],
        [Done(usage={}, finish_reason="stop")],
    ]


async def pump(
    clock: FakeClock,
    task: asyncio.Task[Any],
    *,
    step_ms: float = 20.0,
    max_steps: int = 30_000,
) -> Any:
    """Advance the fake clock until the call task completes."""
    for _ in range(max_steps):
        if task.done():
            break
        clock.advance(step_ms)
        for _ in range(8):
            await asyncio.sleep(0)
        await clock.settle()
    if not task.done():
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        raise AssertionError("the call did not finish within the pump budget")
    return await task


def make_caller(scenario: Scenario, scripts: list[list[Any]]) -> tuple[LoopbackCaller, FakeClock]:
    clock = FakeClock()
    caller = LoopbackCaller(
        clock,
        engines_factory=lambda item: fake_engines_for(item, llm=ScriptedProvider(scripts)),
    )
    return caller, clock


async def test_booking_scenario_twice_produces_identical_records() -> None:
    scenario = booking_scenario()
    records = []
    for _ in range(2):
        caller, clock = make_caller(scenario, booking_scripts())
        task = asyncio.create_task(caller.run(scenario, FakeCallerSynth()))
        records.append(await pump(clock, task))

    first, second = records
    assert first == second
    assert first.scenario_id == "loopback_booking"
    assert first.session_id == "loopback-loopback_booking"
    assert first.caller_voice == "am_adam"
    assert [u.kind for u in first.utterances] == ["turn", "turn", "turn"]
    assert first.ended_reason == "turns_exhausted"
    assert first.frames
    assert all(frame.sample_rate == 24000 for frame in first.frames)
    assert not first.errors
    # The agent actually spoke: the received frames include voiced audio.
    assert any(frame.rms_dbfs > THRESHOLD for frame in first.frames)


async def test_interruption_cancels_the_agent_turn() -> None:
    scenario = interruption_scenario()
    caller, clock = make_caller(scenario, interruption_scripts())
    task = asyncio.create_task(caller.run_call(scenario, FakeCallerSynth()))
    call = await pump(clock, task)

    record = call.record
    assert [u.kind for u in record.utterances] == ["turn", "interruption"]
    assert call.session.bargeins_confirmed >= 1

    after = record.utterances[1].first_sample_ns + 1_500_000_000
    still_talking = [
        frame for frame in record.frames if frame.t_ns > after and frame.rms_dbfs > THRESHOLD
    ]
    assert not still_talking, "the interrupted agent turn must not keep playing"

    # The server's own playback accounting shows audio was dropped, not played.
    assert call.transport.playback_stats().dropped_samples > 0
    assert call.played_samples > 0


async def test_agent_text_events_reach_the_record() -> None:
    scenario = booking_scenario()
    caller, clock = make_caller(scenario, booking_scripts())
    task = asyncio.create_task(caller.run(scenario, FakeCallerSynth()))
    record = await pump(clock, task)

    texts = record.event_payloads("agent.text")
    assert texts
    spoken = " ".join(event["text"] for event in texts if event["played"])
    assert "Tuesday" in spoken
    assert record.event_payloads("session.ready")


def test_fake_engines_use_the_scenario_turns_as_transcripts() -> None:
    engines = fake_engines_for(booking_scenario())
    assert isinstance(engines.asr, FakeASR)
    assert engines.asr.transcript_for(0) == "I'd like to book an appointment."
    assert engines.asr.transcript_for(1) == "Tuesday afternoon would be great."
    assert engines.asr.transcript_for(2) == "Yes, that works."


async def test_the_shared_engines_bring_their_session_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that tunes the agent's settings file must also run with them."""
    overlay = tmp_path / "overlay.toml"
    overlay.write_text("[session]\nbargein_decide_ms = 555\n", encoding="utf-8")
    monkeypatch.setenv("DUPLEX_AGENT_CONFIG", str(overlay))
    monkeypatch.setenv("CLINIC_TODAY", "2026-11-02")
    engines = await load_engines(Settings.from_env(), "fake")
    used: list[SessionConfig] = []

    class Stop(Exception):
        pass

    async def drive(session: Any, *_args: Any) -> None:
        used.append(session._config)
        raise Stop

    caller = LoopbackCaller(FakeClock(), engine_profile="real", real_engines=engines)
    monkeypatch.setattr(caller, "_drive", drive)
    try:
        with pytest.raises(Stop):
            await caller.run_call(booking_scenario(), FakeCallerSynth(), session_id="tuned")
    finally:
        await engines.aclose()
    assert used[0].bargein_decide_ms == 555
    assert used[0].session_id == "tuned"
    assert used[0].today_iso == "2026-11-02"
