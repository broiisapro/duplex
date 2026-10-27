"""The engine set and session factory (interfaces §2; K26).

The fake profile runs everywhere (real Silero + Smart Turn over ONNX, the rest
in-memory) and is exercised end to end on an in-memory transport; the real
profile is one ``mlx``-marked load/build/close smoke test.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from duplex.agent.factory import EngineSet, build_session, load_engines
from duplex.agent.ports import NullTracer
from duplex.core.clock import FakeClock
from duplex.core.config import Settings
from duplex.llm.recorded import RecordedProvider
from duplex.testing.fakes import FakeASR, FakeTransport, FakeTTS
from duplex.testing.fixtures import silence_frames
from duplex.transport.loopback import loopback_pair

FIXTURES = Path(__file__).resolve().parents[2] / "evals" / "fixtures" / "llm"


async def drive_disclosure(session: Any, caller: Any, clock: FakeClock) -> None:
    """Run the session until its first ``agent.text`` (the disclosure) landed.

    The caller sends one silent frame first: the session only opens after the
    caller is present (K45).
    """
    caller.send_audio_nowait(silence_frames(1, start_ns=clock.now_ns())[0])
    task = asyncio.create_task(session.run())
    try:
        for _ in range(600):
            await asyncio.sleep(0)
            clock.advance(20)
            if any(event.type == "agent.text" for event in caller.transport.sent_events):
                break
        texts = [event for event in caller.transport.sent_events if event.type == "agent.text"]
        assert texts, "the disclosure was never spoken"
        await session.close("factory-test")
        await asyncio.wait_for(task, timeout=5.0)
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


async def test_fake_profile_loads_and_runs_a_session() -> None:
    engines: EngineSet = await load_engines(Settings(), "fake", env={})
    try:
        assert engines.profile == "fake"
        assert engines.names["vad"] == "silero"
        assert engines.names["eot"] == "smart-turn-v3.2"
        assert engines.names["asr"] == "fake"
        assert engines.names["tts"] == "fake"
        assert engines.names["llm"] == "scripted"
        assert isinstance(engines.asr, FakeASR)
        assert isinstance(engines.tts, FakeTTS)

        clock = FakeClock()
        transport, caller = loopback_pair(clock, session_id="factory-fake")
        session = build_session(
            engines,
            transport,
            session_id="factory-fake",
            clock=clock,
            tracer=NullTracer(),
        )
        assert session.session_id == "factory-fake"
        assert session.playback.lookahead_ms == engines.session_config.playback_lookahead_ms
        await drive_disclosure(session, caller, clock)
        await caller.close()
    finally:
        await engines.aclose()


async def test_fake_profile_uses_recorded_llm_when_fixtures_are_set() -> None:
    engines = await load_engines(Settings(), "fake", env={"DUPLEX_LLM_FIXTURES": str(FIXTURES)})
    try:
        assert engines.names["llm"] == "recorded"
        provider = engines.llm_factory()
        assert isinstance(provider, RecordedProvider)
    finally:
        await engines.aclose()


async def test_build_session_applies_the_config_override() -> None:
    engines = await load_engines(Settings(), "fake", env={})
    try:
        clock = FakeClock()
        config = replace(
            engines.session_config,
            playback_lookahead_ms=300,
            chunk_queue_max=2,
            voice="af_bella",
            today_iso="2026-10-20",
        )
        session = build_session(
            engines,
            FakeTransport(clock),
            session_id="override",
            clock=clock,
            tracer=NullTracer(),
            config=config,
        )
        assert session.session_id == "override"
        assert session.playback.lookahead_ms == 300
        assert session.history.messages_for_llm()[0].content.startswith(
            "You are the phone assistant"
        )
        await session.close("test")
    finally:
        await engines.aclose()


@pytest.mark.mlx
async def test_real_profile_loads_builds_and_closes() -> None:
    engines = await load_engines(Settings(), "real", env={})
    try:
        assert engines.names["vad"] == "silero"
        assert engines.names["eot"] == "smart-turn-v3.2"
        assert engines.names["asr"] == "parakeet"
        assert engines.names["tts"] == "kokoro"
        assert engines.names["llm"] == "mlx:qwen3-4b"

        clock = FakeClock()
        session = build_session(
            engines,
            FakeTransport(clock),
            session_id="factory-real",
            clock=clock,
            tracer=NullTracer(),
        )
        assert session.session_id == "factory-real"
        await session.close("smoke")
    finally:
        await engines.aclose()
