"""Eval-script sessions in the fake-engine agent server (interfaces §1, K43).

The HTTP contract is exercised with the server's doubles (no models, no
network); the script plumbing is exercised against the real ``EngineSet``
factory helper; and one booking conversation proves that a scripted call
changes the state of an in-process clinic through the real ``ClinicClient``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from clinic.app import create_app as create_clinic_app
from duplex.agent.config import SessionConfig
from duplex.agent.factory import EngineSet, FakeScripts, build_session
from duplex.agent.ports import NullTracer
from duplex.core.cancel import CancelToken
from duplex.core.clock import FakeClock
from duplex.core.config import Settings
from duplex.core.types import Done, LLMEvent, Message, TextDelta, ToolCallEvent, ToolSpec
from duplex.llm.recorded import RecordedProvider
from duplex.server.app import create_app
from duplex.server.scripts import MAX_EVAL_TURNS, EvalScript, EvalScriptBody, EvalScriptError
from duplex.server.session_manager import SessionManager
from duplex.testing.fakes import (
    FakeASR,
    FakeToolBackend,
    FakeTransport,
    FakeTTS,
    FakeTurnDetector,
    FakeVAD,
    ScriptedProvider,
)
from duplex.testing.fixtures import silence_frames, tone_frames
from duplex.tools.clinic_client import ClinicClient
from duplex.tools.policy import ToolPolicy
from duplex.turn.endpointer import EndpointerConfig

REPO_ROOT = Path(__file__).resolve().parents[2]

#: A speech-level tone the energy VAD recognises (``FakeVAD`` threshold 100).
SPEECH_AMPLITUDE = 8000


@pytest.fixture
def api(
    make_manager: Callable[..., SessionManager], settings: Settings
) -> tuple[httpx.AsyncClient, SessionManager]:
    """An HTTP client over the app and the manager behind it."""
    manager = make_manager()
    app = create_app(manager, settings, model_status=lambda engines, cfg: {"kokoro": "loaded"})
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent")
    return client, manager


# -- HTTP contract -----------------------------------------------------------


async def test_a_scripted_session_is_accepted_with_the_fake_engines(
    api: tuple[httpx.AsyncClient, SessionManager], engines: Any
) -> None:
    client, manager = api
    try:
        response = await client.post(
            "/api/session",
            json={
                "voice": "af_heart",
                "eval": {
                    "scenario_id": "faq_hours",
                    "asr_turns": ["What are your hours on Saturday?"],
                    "llm_fixtures_dir": None,
                },
            },
        )
    finally:
        await client.aclose()
    assert response.status_code == 200
    assert set(response.json()) == {"session_id", "room", "token", "livekit_url"}
    assert manager.stats().active == 1
    [scripts] = engines.script_requests
    assert scripts.asr_turns == ("What are your hours on Saturday?",)
    assert scripts.llm_fixtures_dir is None


async def test_a_scripted_session_is_rejected_with_real_engines(
    make_manager: Callable[..., SessionManager],
    settings: Settings,
    engines: Any,
    clock: FakeClock,
    recorder: Any,
    credentials: Any,
) -> None:
    real = type(engines)(profile="real")
    manager = make_manager(engines=real)
    app = create_app(manager, settings, model_status=lambda e, c: {"kokoro": "loaded"})
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent")
    try:
        response = await client.post(
            "/api/session", json={"eval": {"scenario_id": "x", "asr_turns": ["hi"]}}
        )
    finally:
        await client.aclose()
    assert response.status_code == 400
    assert response.json() == {"error": "eval_scripts_require_fake_engines"}
    assert manager.stats().active == 0
    assert real.script_requests == []
    assert recorder.session_calls == []


async def test_the_manager_itself_refuses_scripts_on_a_real_engine_set(
    make_manager: Callable[..., SessionManager], engines: Any
) -> None:
    real = type(engines)(profile="real")
    manager = make_manager(engines=real)
    script = EvalScript(scenario_id=None, scripts=FakeScripts(asr_turns=("hi",)))
    with pytest.raises(Exception, match="eval scripts require the fake engine profile"):
        await manager.create(scripts=script)
    assert manager.stats().active == 0


async def test_a_missing_fixture_directory_is_a_400(
    api: tuple[httpx.AsyncClient, SessionManager], tmp_path: Path
) -> None:
    client, manager = api
    try:
        response = await client.post(
            "/api/session",
            json={"eval": {"asr_turns": [], "llm_fixtures_dir": str(tmp_path / "nope")}},
        )
    finally:
        await client.aclose()
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_eval_scripts"
    assert "does not exist" in response.json()["detail"]
    assert manager.stats().active == 0


async def test_a_fixture_directory_without_jsonl_is_a_400(
    api: tuple[httpx.AsyncClient, SessionManager], tmp_path: Path
) -> None:
    (tmp_path / "README.txt").write_text("not a fixture", encoding="utf-8")
    client, _manager = api
    try:
        response = await client.post(
            "/api/session", json={"eval": {"asr_turns": [], "llm_fixtures_dir": str(tmp_path)}}
        )
    finally:
        await client.aclose()
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_eval_scripts"


async def test_a_fixture_directory_is_passed_to_the_session_as_an_absolute_path(
    api: tuple[httpx.AsyncClient, SessionManager], engines: Any
) -> None:
    client, _manager = api
    fixtures = REPO_ROOT / "evals" / "fixtures" / "llm"
    try:
        response = await client.post(
            "/api/session",
            json={
                "eval": {
                    "scenario_id": "recorded",
                    "asr_turns": ["hello"],
                    "llm_fixtures_dir": str(fixtures),
                }
            },
        )
    finally:
        await client.aclose()
    assert response.status_code == 200
    [scripts] = engines.script_requests
    assert scripts.llm_fixtures_dir == str(fixtures)


async def test_too_many_scripted_turns_is_a_400(
    api: tuple[httpx.AsyncClient, SessionManager],
) -> None:
    client, _manager = api
    try:
        response = await client.post(
            "/api/session",
            json={"eval": {"asr_turns": ["turn"] * (MAX_EVAL_TURNS + 1)}},
        )
    finally:
        await client.aclose()
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_eval_scripts"


async def test_an_unknown_eval_field_is_a_422(
    api: tuple[httpx.AsyncClient, SessionManager],
) -> None:
    client, _manager = api
    try:
        response = await client.post(
            "/api/session", json={"eval": {"asr_turns": [], "script": "nope"}}
        )
    finally:
        await client.aclose()
    assert response.status_code == 422


def test_eval_script_body_validation() -> None:
    script = EvalScript.from_body(EvalScriptBody(asr_turns=["one", "two"]))
    assert script.scripts.asr_turns == ("one", "two")
    assert script.scripts.llm_fixtures_dir is None
    with pytest.raises(EvalScriptError):
        EvalScript.from_body(EvalScriptBody(llm_fixtures_dir="/definitely/not/here"))


async def test_each_scripted_session_gets_its_own_engine_set(
    make_manager: Callable[..., SessionManager], recorder: Any
) -> None:
    manager = make_manager()
    first = await manager.create(
        scripts=EvalScript(scenario_id="a", scripts=FakeScripts(asr_turns=("one",)))
    )
    second = await manager.create(
        scripts=EvalScript(scenario_id="b", scripts=FakeScripts(asr_turns=("two",)))
    )
    assert first.session_id != second.session_id
    engines_a = recorder.session_calls[0]["engines"]
    engines_b = recorder.session_calls[1]["engines"]
    assert engines_a is not engines_b
    assert engines_a is not manager.engines
    assert recorder.session_calls[0]["config"].session_id == first.session_id
    assert recorder.session_calls[1]["config"].session_id == second.session_id


async def test_an_ordinary_session_reuses_the_process_engine_set(
    make_manager: Callable[..., SessionManager], recorder: Any
) -> None:
    manager = make_manager()
    await manager.create()
    assert recorder.session_calls[0]["engines"] is manager.engines


# -- the engine-set seam -----------------------------------------------------


def fake_engine_set(
    clock: FakeClock,
    *,
    llm_factory: Callable[[], Any] | None = None,
    tools: Any = None,
) -> EngineSet:
    """A fake-profile ``EngineSet`` over in-memory engines (no ONNX, no MLX)."""
    return EngineSet(
        profile="fake",
        names={
            "vad": "fake",
            "eot": "fake",
            "asr": "fake",
            "llm": "scripted",
            "tts": "fake",
        },
        vad_factory=lambda: FakeVAD(energy_threshold=100),
        detector=FakeTurnDetector([1.0]),
        asr=FakeASR([]),
        tts=FakeTTS(clock=clock),
        llm_factory=llm_factory or (lambda: ScriptedProvider([])),
        tools=tools or FakeToolBackend(),
        endpointer_config=EndpointerConfig(),
        session_config=SessionConfig(session_id="eval", today_iso="2026-10-20"),
    )


async def test_with_fake_scripts_gives_each_session_its_own_asr_script() -> None:
    clock = FakeClock()
    engines = fake_engine_set(clock)
    first = engines.with_fake_scripts(FakeScripts(asr_turns=("one", "two")))
    second = engines.with_fake_scripts(FakeScripts(asr_turns=("three",)))

    assert first is not engines
    assert second is not engines
    assert first.asr is not second.asr
    assert first.asr is not engines.asr
    assert isinstance(first.asr, FakeASR)
    # The process's own scripted ASR stays untouched.
    assert isinstance(engines.asr, FakeASR)
    assert engines.asr.transcript_for(0) == ""

    async def finalize(asr: Any, pushed: int = 8) -> list[str]:
        stream = asr.open("session")
        texts: list[str] = []
        for _ in range(3):
            for frame in tone_frames(pushed, start_ns=clock.now_ns(), amplitude=SPEECH_AMPLITUDE):
                await stream.push(frame)
            texts.append((await stream.finalize()).text)
        await stream.aclose()
        return texts

    assert await finalize(first.asr) == ["one", "two", ""]
    assert await finalize(second.asr) == ["three", "", ""]
    # ``with_fake_scripts`` copies carry no closers: the process's set closes once.
    assert first._closers == []
    assert engines._closers == []


async def test_with_fake_scripts_selects_the_sessions_recorded_fixtures(tmp_path: Path) -> None:
    clock = FakeClock()
    engines = fake_engine_set(clock)
    fixtures = REPO_ROOT / "evals" / "fixtures" / "llm"
    scripted = engines.with_fake_scripts(FakeScripts(llm_fixtures_dir=str(fixtures)))
    provider = scripted.llm_factory()
    assert isinstance(provider, RecordedProvider)
    assert provider.source == fixtures
    assert scripted.names["llm"] == "recorded"
    # The default fake LLM is unchanged for sessions without a fixture directory.
    assert engines.names["llm"] == "scripted"
    other = tmp_path / "other"
    other.mkdir()
    (other / "fixtures.jsonl").write_text("", encoding="utf-8")
    second = engines.with_fake_scripts(FakeScripts(llm_fixtures_dir=str(other)))
    other_provider = second.llm_factory()
    assert isinstance(other_provider, RecordedProvider)
    assert other_provider.source == other


def test_with_fake_scripts_refuses_a_real_engine_set() -> None:
    clock = FakeClock()
    engines = replace(fake_engine_set(clock), profile="real")
    with pytest.raises(ValueError, match="fake engine profile"):
        engines.with_fake_scripts(FakeScripts(asr_turns=("hi",)))


# -- the fake profile's clinic client ---------------------------------------


async def test_the_fake_profile_uses_the_real_clinic_client_on_the_port_scheme() -> None:
    from duplex.agent.factory import load_engines

    settings = Settings(port_base=15000, clinic_today="2026-10-20")
    engines = await load_engines(settings, "fake", env={})
    try:
        tools = engines.tools
        assert isinstance(tools, ClinicClient)
        assert tools.base_url == f"http://127.0.0.1:{settings.ports.clinic}"
    finally:
        await engines.aclose()


async def test_clinic_url_overrides_the_fake_profiles_tool_backend() -> None:
    from duplex.agent.factory import load_engines

    settings = Settings(port_base=15000, clinic_today="2026-10-20")
    engines = await load_engines(settings, "fake", env={}, clinic_url="http://127.0.0.1:19999/")
    try:
        assert isinstance(engines.tools, ClinicClient)
        assert engines.tools.base_url == "http://127.0.0.1:19999"
    finally:
        await engines.aclose()


# -- a scripted booking through the session ---------------------------------


class BookingFlowProvider:
    """A deterministic stand-in for the model's booking conversation.

    It reads tool results out of the message history the way a real model would
    (the slot from ``find_slots``, the proposal id from ``propose_booking``),
    so the entire flow runs through the session's real ``ToolPolicy``.
    """

    name = "booking-flow"

    def __init__(self) -> None:
        self.calls: list[list[Message]] = []
        self.confirmed_booking_id: str | None = None

    def stream(
        self, messages: list[Message], tools: list[ToolSpec], cancel: CancelToken
    ) -> AsyncIterator[LLMEvent]:
        self.calls.append(list(messages))
        return self._events(len(self.calls), messages)

    async def _events(self, call_index: int, messages: list[Message]) -> AsyncIterator[LLMEvent]:
        if call_index == 1:
            yield ToolCallEvent(
                id="call-find",
                name="find_slots",
                args_json=json.dumps({"service": "initial_assessment", "day": "tuesday"}),
            )
            yield Done({}, "tool_calls")
        elif call_index == 2:
            slot_id = _last_tool_json(messages)["slots"][0]["id"]
            yield TextDelta("I have a Tuesday slot for you. Let me hold it.")
            yield ToolCallEvent(
                id="call-propose",
                name="propose_booking",
                args_json=json.dumps({"service": "initial_assessment", "slot_id": slot_id}),
            )
            yield Done({}, "tool_calls")
        elif call_index == 3:
            summary = _last_tool_json(messages)["summary"]
            yield TextDelta(f"Just to read that back: {summary}. Shall I book it?")
            yield Done({}, "stop")
        elif call_index == 4:
            yield ToolCallEvent(
                id="call-confirm",
                name="confirm_booking",
                args_json=json.dumps({"proposal_id": _proposal_id(messages)}),
            )
            yield Done({}, "tool_calls")
        else:
            self.confirmed_booking_id = _last_tool_json(messages).get("booking_id")
            yield TextDelta("You're all set. Anything else?")
            yield Done({}, "stop")


def _last_tool_json(messages: Sequence[Message]) -> dict[str, Any]:
    for message in reversed(messages):
        if message.role == "tool":
            try:
                parsed = json.loads(message.content)
            except ValueError:
                return {}
            return parsed if isinstance(parsed, dict) else {}
    return {}


def _proposal_id(messages: Sequence[Message]) -> str:
    for message in reversed(messages):
        if message.role != "tool":
            continue
        try:
            parsed = json.loads(message.content)
        except ValueError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("proposal_id"), str):
            return str(parsed["proposal_id"])
    raise AssertionError("the proposal id never reached the history")


async def pump(clock: FakeClock, *, rounds: int = 40) -> None:
    """Let every session task step, advance one 20 ms frame, step again."""
    for _ in range(rounds):
        await asyncio.sleep(0)
    clock.advance(20)
    for _ in range(rounds):
        await asyncio.sleep(0)
    await clock.settle()


async def run_until(
    clock: FakeClock, transport: FakeTransport, predicate: Callable[[], bool], steps: int = 2000
) -> None:
    for _ in range(steps):
        if predicate():
            return
        for frame in silence_frames(1, start_ns=clock.now_ns()):
            transport.inject_audio(frame)
        await pump(clock)
    raise AssertionError("condition never became true")


async def speak_then_silence(
    clock: FakeClock, transport: FakeTransport, speech_frames: int
) -> None:
    for _ in range(speech_frames):
        for frame in tone_frames(1, start_ns=clock.now_ns(), amplitude=SPEECH_AMPLITUDE):
            transport.inject_audio(frame)
        await pump(clock)


async def test_a_scripted_booking_changes_the_clinics_state() -> None:
    clinic_app = create_clinic_app(seed=1234, today=date(2026, 10, 20), admin=True)
    http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=clinic_app), base_url="http://clinic"
    )
    clinic = ClinicClient("http://clinic", client=http)
    clock = FakeClock()
    provider = BookingFlowProvider()
    engines = fake_engine_set(clock, llm_factory=lambda: provider, tools=clinic)
    scripts = FakeScripts(
        asr_turns=(
            "I'd like an initial assessment on Tuesday afternoon.",
            "Yes, please book it.",
        )
    )
    session_engines = engines.with_fake_scripts(scripts)
    transport = FakeTransport(clock)
    session = build_session(
        session_engines,
        transport,
        session_id="scripted-booking",
        clock=clock,
        tracer=NullTracer(),
        config=replace(
            session_engines.session_config, session_id="scripted-booking", today_iso="2026-10-20"
        ),
    )
    # The session's own tool policy (not a permissive double) gates the confirm.
    assert isinstance(session._policy, ToolPolicy)
    task = asyncio.create_task(session.run())
    try:
        await pump(clock)
        await run_until(clock, transport, lambda: session.state == "listening")
        await speak_then_silence(clock, transport, 20)
        await run_until(
            clock,
            transport,
            lambda: session.turns_committed == 1 and session.state == "listening",
        )
        await speak_then_silence(clock, transport, 20)
        await run_until(
            clock,
            transport,
            lambda: session.turns_committed == 2 and session.state == "listening",
        )

        assert provider.confirmed_booking_id is not None
        booking = await http.get(f"/bookings/{provider.confirmed_booking_id}")
        assert booking.status_code == 200
        assert booking.json()["service"]["id"] == "initial_assessment"
        assert [event.name for event in transport.sent_events if event.type == "tool.call"] == [
            "find_slots",
            "propose_booking",
            "confirm_booking",
        ]
    finally:
        close_task = asyncio.create_task(session.close("test"))
        for _ in range(300):
            await asyncio.sleep(0)
            clock.advance(20)
            if close_task.done():
                break
        await asyncio.wait_for(close_task, timeout=5.0)
        await asyncio.wait_for(task, timeout=5.0)
        await http.aclose()
