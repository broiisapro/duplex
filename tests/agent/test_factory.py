"""The engine set and session factory.

The fake profile runs everywhere (real Silero + Smart Turn over ONNX, the rest
in-memory) and is exercised end to end on an in-memory transport; the real
profile is one ``mlx``-marked load/build/close smoke test.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from duplex.agent import factory
from duplex.agent.factory import EngineProfile, EngineSet, build_session, load_engines
from duplex.agent.ports import NullTracer
from duplex.core.clock import FakeClock
from duplex.core.config import Settings
from duplex.core.types import ASREvent
from duplex.llm.danger import make_danger_question
from duplex.llm.recorded import RecordedProvider
from duplex.testing.fakes import FakeASR, FakeASRStream, FakeTransport, FakeTTS, ScriptedProvider
from duplex.testing.fixtures import silence_frames
from duplex.transport.loopback import loopback_pair

FIXTURES = Path(__file__).resolve().parents[2] / "evals" / "fixtures" / "llm"


async def drive_disclosure(session: Any, caller: Any, clock: FakeClock) -> None:
    """Run the session until its first ``agent.text`` (the disclosure) landed.

    The caller sends one silent frame first: the session only opens after the
    caller is present.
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


async def test_the_real_profile_has_used_every_model_before_the_first_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Models load on first use, which must not happen while a caller waits."""
    used: list[str] = []

    class Recogniser(FakeASR):
        def open(self, session_id: str) -> FakeASRStream:
            stream = super().open(session_id)
            finalize = stream.finalize

            async def noted() -> ASREvent:
                assert stream._pushed_ns > 0  # without audio there is nothing to decode
                used.append("asr")
                return await finalize()

            monkeypatch.setattr(stream, "finalize", noted)
            return stream

    class Voice(FakeTTS):
        async def warm_up(self) -> None:
            used.append("tts")

        async def aclose(self) -> None:
            pass

    async def warm_up_llm(*_args: Any) -> None:
        used.append("llm")

    monkeypatch.setattr(factory, "_real_asr", lambda *_args: Recogniser())
    monkeypatch.setattr(factory, "KokoroTTS", Voice)
    monkeypatch.setattr(factory, "_warm_up_llm", warm_up_llm)
    engines = await load_engines(Settings(), "real", env={})
    await engines.aclose()
    assert sorted(used) == ["asr", "llm", "tts"]


@pytest.mark.parametrize(
    ("profile", "provider", "env", "judged"),
    [
        ("real", "mlx", {}, True),
        ("real", "mlx", {"DUPLEX_DANGER_QUESTION": "0"}, False),
        ("real", "openai_compat", {}, False),
        ("fake", "mlx", {}, False),
    ],
)
async def test_only_the_local_model_judges_what_callers_say(
    monkeypatch: pytest.MonkeyPatch,
    profile: EngineProfile,
    provider: str,
    env: dict[str, str],
    judged: bool,
) -> None:
    class Voice(FakeTTS):
        async def warm_up(self) -> None:
            pass

        async def aclose(self) -> None:
            pass

    async def warm_up_llm(*_args: Any) -> None:
        pass

    monkeypatch.setattr(factory, "_real_asr", lambda *_args: FakeASR([""]))
    monkeypatch.setattr(factory, "KokoroTTS", Voice)
    monkeypatch.setattr(factory, "_warm_up_llm", warm_up_llm)
    monkeypatch.setattr(factory, "make_provider", lambda *_args, **_kwargs: ScriptedProvider([]))
    used: list[str] = []

    def question(settings: Settings, *, model: str, env: Mapping[str, str]) -> Any:
        used.append(model)
        return make_danger_question(settings, model=model, env=env)

    monkeypatch.setattr(factory, "make_danger_question", question)
    settings = Settings().model_copy(update={"llm_provider": provider})
    engines = await load_engines(settings, profile, env=env)
    clock = FakeClock()
    transport, _caller = loopback_pair(clock, session_id="judged")
    session = build_session(
        engines, transport, session_id="judged", clock=clock, tracer=NullTracer()
    )
    await engines.aclose()
    assert (session._judge is not None) is judged
    # Another model would be loaded beside the one the conversation uses.
    assert used == [engines.config.llm.model] * (profile == "real")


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
