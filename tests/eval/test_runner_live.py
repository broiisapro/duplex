"""`run --engines fake --llm mlx --transport loopback`: the live model over a script.

The caller's words are scripted, but the audio, the voice detection, the
end-of-turn model and the clinic are real. These tests put a scripted provider
where the local model would be, so they run anywhere; the last one uses the
real model and is marked ``mlx``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

import duplex_eval.runner as runner_module
from duplex.agent.prompts import system_prompt
from duplex.core.types import AudioFrame, Done, SpeechStart, TextDelta
from duplex.llm.factory import DEFAULT_SAMPLING
from duplex.llm.recorded import RecordingProvider
from duplex.models.gpu_lock import GpuLock
from duplex.schemas.scenario import Scenario
from duplex.testing.fakes import ScriptedProvider
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.loopback_caller import (
    LineASR,
    LoopbackCall,
    LoopbackCaller,
    LoopbackEngines,
    SlowClock,
    fake_engines_for,
)
from duplex_eval.runner import (
    DEFAULT_EXPORT_DIR,
    RunError,
    RunOptions,
    ensure_clinic,
    hold_model_lock,
    load_suite_plan,
    parse_only,
    run_suite,
    select_scenarios,
    validate_options,
)
from duplex_eval.synth import CallerSynth, FakeCallerSynth

HOURS_ANSWER = "We are open Monday to Friday from eight until six, and Saturday until one."


def _free_url() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


def _answers() -> ScriptedProvider:
    return ScriptedProvider(
        [[TextDelta(text=HOURS_ANSWER), Done(usage={}, finish_reason="stop")]] * 4
    )


# --- the live path, with a scripted model ------------------------------------


async def test_live_run_scripts_the_words_and_nothing_else(tmp_path: Path) -> None:
    providers: list[ScriptedProvider] = []

    def model() -> ScriptedProvider:
        providers.append(_answers())
        return providers[-1]

    result = await run_suite(
        RunOptions(
            suite="smoke",
            only=("faq_hours",),
            repeat=2,
            engines="fake",
            llm="mlx",
            transport="loopback",
            out=tmp_path / "live",
            clinic_url=_free_url(),
        ),
        synth=CallerSynth(None, tmp_path / "synth", export_dir=DEFAULT_EXPORT_DIR),
        live_llm_factory=model,
    )

    # Every repeat is its own call, with its own model instance: a shared one
    # would carry one call's prompt cache into the next.
    assert len(providers) == 2
    for provider in providers:
        messages, tools = provider.requests[0]
        assert messages[-1].role == "user"
        assert messages[-1].content == "What are your opening hours?"
        assert tools
    assert result.lines()[0] == "SUITE smoke: 2/2 PASS"
    assert result.summary.n_runs == 2
    assert result.summary.repeat == 2
    assert result.summary.n_scenarios == 1
    assert len(list((tmp_path / "live" / "calls").glob("*.json"))) == 2

    engines = json.loads((tmp_path / "live" / "summary.json").read_text())["engines"]
    assert engines["vad"] == "silero"
    assert engines["llm"] == "mlx"
    # The real clinic answered, not a fake tool backend.
    assert all(record.clinic_state["counts"]["services"] > 0 for record in result.records)


async def test_a_french_caller_is_answered_in_french(tmp_path: Path) -> None:
    providers: list[ScriptedProvider] = []

    def model() -> ScriptedProvider:
        providers.append(_answers())
        return providers[-1]

    result = await run_suite(
        RunOptions(
            suite="fr",
            only=("fr_faq_hours",),
            engines="fake",
            llm="mlx",
            transport="loopback",
            out=tmp_path / "fr",
            clinic_url=_free_url(),
        ),
        # Without a voice model: the French clips are in the repo.
        synth=CallerSynth(None, tmp_path / "synth"),
        live_llm_factory=model,
    )
    assert result.records[0].errors == []
    messages, _tools = providers[0].requests[0]
    assert messages[0].content == system_prompt("2026-11-02", language="fr")


async def test_a_caller_without_echo_cancelling_and_an_agent_that_has_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[LoopbackCall] = []

    class Watched(LoopbackCaller):
        async def run_call(self, *args: Any, **kwargs: Any) -> LoopbackCall:
            calls.append(await super().run_call(*args, **kwargs))
            return calls[-1]

    monkeypatch.setattr("duplex_eval.runner.LoopbackCaller", Watched)

    async def run(client_aec: bool, server_aec: bool) -> Any:
        return await run_suite(
            RunOptions(
                suite="smoke",
                only=("faq_hours",),
                engines="fake",
                llm="mlx",
                transport="loopback",
                out=tmp_path / f"{client_aec}-{server_aec}",
                clinic_url=_free_url(),
                client_aec=client_aec,
                server_aec=server_aec,
            ),
            synth=CallerSynth(None, tmp_path / "synth", export_dir=DEFAULT_EXPORT_DIR),
            live_llm_factory=_answers,
        )

    result = await run(client_aec=False, server_aec=True)
    assert result.lines()[0] == "SUITE smoke: 1/1 PASS"
    assert result.summary.run_id.endswith("-client-aec-off-server-aec-on")
    # The caller said that the echo comes back, and only then the agent cancels it.
    assert calls[0].session._echo_canceller is not None
    with_aec = result.summary.agent_config_sha256

    result = await run(client_aec=True, server_aec=False)
    assert calls[1].session._echo_canceller is None
    assert result.summary.agent_config_sha256 != with_aec


async def test_live_engines_are_real_except_for_the_script(tmp_path: Path) -> None:
    from duplex.agent.settings_file import load_agent_config
    from duplex.audio.vad import SileroVAD
    from duplex.core.config import Settings
    from duplex.turn.smart_turn import SmartTurn
    from duplex_eval.loopback_caller import load_live_engines

    live = await load_live_engines(
        Settings.from_env(),
        clinic_url="http://127.0.0.1:1",
        clinic_today="2026-11-02",
        llm_factory=_answers,
    )
    try:
        plan = load_suite_plan("ci")
        scenario = plan.by_id()["backchannel_during_readback"]
        first, second = live.for_scenario(scenario), live.for_scenario(scenario)
        assert isinstance(first.vad, SileroVAD)
        assert isinstance(first.detector, SmartTurn)
        assert first.vad is not second.vad
        assert first.asr is not second.asr
        assert first.llm is not second.llm
        # The words follow the lines the caller plays, not a list of turns.
        assert isinstance(first.asr, LineASR)
        # The agent's own settings apply, with the suite's calendar.
        file = load_agent_config()
        assert first.endpointer_config == file.endpointer
        assert first.session_config is not None
        assert first.session_config.bargein_decide_ms == file.session.bargein_decide_ms
        assert first.session_config.today_iso == "2026-11-02"
        await first.aclose()
        await second.aclose()
    finally:
        await live.aclose()


async def test_only_the_live_model_is_asked_about_danger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from duplex.core.config import Settings
    from duplex.llm.danger import DangerQuestion
    from duplex_eval.loopback_caller import load_live_engines

    class NoModel(ScriptedProvider):
        def __init__(self, *_model: Any, **_settings: Any) -> None:
            super().__init__([[Done(usage={}, finish_reason="stop")]])

    monkeypatch.setattr("duplex.llm.mlx_local.MLXLocalProvider", NoModel)
    monkeypatch.setattr("duplex.llm.danger.MLXLocalProvider", NoModel)
    monkeypatch.delenv("DUPLEX_LLM_RECORD", raising=False)
    monkeypatch.delenv("DUPLEX_DANGER_QUESTION", raising=False)
    settings = Settings.from_env().model_copy(update={"llm_provider": "mlx"})
    scenario = load_suite_plan("ci").by_id()["faq_hours"]

    async def question(**options: Any) -> Any:
        live = await load_live_engines(
            settings, clinic_url="http://127.0.0.1:1", clinic_today="2026-11-02", **options
        )
        try:
            return live.for_scenario(scenario).danger_question
        finally:
            await live.aclose()

    normal, slowed = await question(), await question(slowdown=4)
    assert isinstance(normal, DangerQuestion)
    # The limit is on real time and the call isn't.
    assert slowed._timeout_s == 4 * normal._timeout_s
    assert await question(llm_factory=_answers) is None
    monkeypatch.setenv("DUPLEX_LLM_RECORD", "1")
    monkeypatch.setenv("DUPLEX_LLM_RECORD_PATH", str(tmp_path / "recorded.jsonl"))
    assert await question() is None


async def test_the_session_asks_the_question_it_was_given(tmp_path: Path) -> None:
    heard: list[str] = []

    class Judge:
        async def ask(self, said: str, cancel: Any, *, language: str = "en") -> bool:
            heard.append(said)
            return True

    def engines(scenario: Scenario) -> LoopbackEngines:
        return replace(fake_engines_for(scenario, llm=_answers()), danger_question=Judge())

    result = await run_suite(
        RunOptions(
            suite="smoke",
            only=("faq_hours",),
            transport="loopback",
            out=tmp_path / "asked",
            clinic_url=_free_url(),
        ),
        synth=FakeCallerSynth(),
        engines_factory=engines,
    )
    assert heard == ["What are your opening hours?"]
    spoken = [event["text"] for event in result.records[0].event_payloads("agent.text")]
    assert "Is anyone in danger right now?" in spoken


async def test_the_echo_scenario_leaks_speech_that_voice_detection_hears() -> None:
    from duplex.audio.resample import resample
    from duplex.core.cancel import CancelToken
    from duplex.core.config import Settings
    from duplex.testing.fakes import FakeTTS
    from duplex_eval.loopback_caller import SpeechTTS, load_live_engines

    live = await load_live_engines(
        Settings.from_env(),
        clinic_url="http://127.0.0.1:1",
        clinic_today="2026-11-02",
        llm_factory=_answers,
    )

    async def heard(engines: LoopbackEngines) -> bool:
        """Whether the agent's own voice, 20 dB quieter, sounds like a caller."""
        spoken = [
            frame.pcm
            async for frame in engines.tts.synthesize(HOURS_ANSWER, "af_heart", CancelToken())
        ]
        leaked = resample(np.concatenate(spoken), 24_000, 16_000) // 10
        frames = leaked[: len(leaked) // 320 * 320].reshape(-1, 320)
        return any(
            isinstance(event, SpeechStart)
            for index, pcm in enumerate(frames)
            for event in engines.vad.process(AudioFrame(pcm, 16_000, index * 20_000_000))
        )

    try:
        plan = load_suite_plan("ci").by_id()
        echo = live.for_scenario(plan["echo_leak_booking_flow"])
        assert isinstance(echo.tts, SpeechTTS)
        assert await heard(echo)
        other = live.for_scenario(plan["faq_hours"])
        assert type(other.tts) is FakeTTS
        assert not await heard(other)
        live.echo = True
        assert isinstance(live.for_scenario(plan["faq_hours"]).tts, SpeechTTS)
    finally:
        await live.aclose()


async def test_a_model_that_does_not_load_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(**_kwargs: Any) -> ScriptedProvider:
        raise RuntimeError("no such model")

    monkeypatch.setattr("duplex.llm.mlx_local.MLXLocalProvider", broken)
    # Nothing real loads, so this must not wait for the machine's GPU lock.
    monkeypatch.setattr(runner_module, "hold_model_lock", lambda: contextlib.nullcontext())
    with pytest.raises(RunError, match="no such model"):
        await run_suite(
            RunOptions(
                suite="smoke",
                only=("faq_hours",),
                llm="mlx",
                transport="loopback",
                out=tmp_path / "live",
                start_clinic=False,
                reset_clinic=False,
            ),
            synth=FakeCallerSynth(),
        )
    assert not (tmp_path / "live").exists()


# --- recording a run and replaying it -----------------------------------------


def _replay_options(tmp_path: Path, out: str, **overrides: Any) -> RunOptions:
    values: dict[str, Any] = {
        "suite": "smoke",
        "only": ("faq_hours",),
        "engines": "fake",
        "llm": "recorded",
        "transport": "loopback",
        "out": tmp_path / out,
        "clinic_url": _free_url(),
        "llm_fixtures_dir": tmp_path / "recorded.jsonl",
    }
    values.update(overrides)
    return RunOptions(**values)


async def test_a_recorded_run_replays_with_the_same_ears(tmp_path: Path) -> None:
    recording = tmp_path / "recorded.jsonl"
    await run_suite(
        _replay_options(tmp_path, "live", llm="mlx", llm_fixtures_dir=None),
        synth=CallerSynth(None, tmp_path / "synth", export_dir=DEFAULT_EXPORT_DIR),
        live_llm_factory=lambda: RecordingProvider(_answers(), recording, **DEFAULT_SAMPLING),
    )
    assert recording.read_text(encoding="utf-8").count("\n") == 1

    # No synth given: a replay needs no speech model, only the exported clips.
    result = await run_suite(_replay_options(tmp_path, "replay"))
    assert result.lines()[0] == "SUITE smoke: 1/1 PASS"
    assert result.records[0].errors == []
    engines = json.loads((tmp_path / "replay" / "summary.json").read_text())["engines"]
    # The detection models decide where turns end, so they have to match.
    assert (engines["vad"], engines["eot"]) == ("silero", "smart-turn")
    assert engines["llm"] == "recorded"


async def test_a_missing_recording_is_named_and_fails_the_call(tmp_path: Path) -> None:
    (tmp_path / "recorded.jsonl").write_text("", encoding="utf-8")
    result = await run_suite(_replay_options(tmp_path, "replay"))
    assert result.exit_code == 1
    assert any(
        "no recorded LLM interaction" in error and "What are your opening hours?" in error
        for error in result.records[0].errors
    )
    assert any(
        line.startswith("FAIL faq_hours") and "no recorded LLM interaction" in line
        for line in result.lines()
    )


async def test_a_replay_without_recordings_does_not_start(tmp_path: Path) -> None:
    with pytest.raises(RunError, match="nowhere"):
        await run_suite(_replay_options(tmp_path, "replay", llm_fixtures_dir=tmp_path / "nowhere"))
    assert not (tmp_path / "replay").exists()


# --- --only -------------------------------------------------------------------


def test_only_picks_scenarios_in_suite_order() -> None:
    plan = load_suite_plan("smoke")
    picked = select_scenarios(plan, ("cancel_book_then_cancel", "faq_hours"))
    assert [scenario.id for scenario in picked.scenarios] == [
        "faq_hours",
        "cancel_book_then_cancel",
    ]
    assert picked.name == "smoke"
    assert select_scenarios(plan, ()) == plan


def test_only_rejects_what_is_not_in_the_suite() -> None:
    plan = load_suite_plan("smoke")
    with pytest.raises(RunError, match=r"faq_parking.*faq_hours"):
        select_scenarios(plan, ("faq_hours", "faq_parking"))


def test_parse_only() -> None:
    assert parse_only(None) == ()
    assert parse_only("faq_hours") == ("faq_hours",)
    assert parse_only(" a, b ,a,") == ("a", "b")
    with pytest.raises(RunError, match="--only"):
        parse_only(" , ")


def test_cli_passes_only_and_repeat(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[RunOptions] = []

    async def fake_run(options: RunOptions, **_kwargs: Any) -> Any:
        seen.append(options)
        raise RunError("stop here")

    monkeypatch.setattr(runner_module, "run_suite", fake_run)
    base = ["run", "--suite", "smoke", "--transport", "loopback"]
    result = CliRunner().invoke(
        duplex_eval_app, [*base, "--only", "faq_hours,booking_basic_tuesday", "--repeat", "3"]
    )
    assert result.exit_code == 1
    assert seen[0].only == ("faq_hours", "booking_basic_tuesday")
    assert seen[0].repeat == 3
    assert seen[0].llm == "mlx"

    result = CliRunner().invoke(duplex_eval_app, [*base, "--only", ","])
    assert result.exit_code == 2


# --- --repeat -----------------------------------------------------------------


async def test_every_repeat_counts_including_the_failed_ones(tmp_path: Path) -> None:
    calls = 0

    def flaky(scenario: Scenario) -> LoopbackEngines:
        nonlocal calls
        calls += 1
        if calls in (2, 3):
            raise RuntimeError(f"call {calls} broke")
        return fake_engines_for(scenario, llm=_answers())

    result = await run_suite(
        RunOptions(
            suite="smoke",
            only=("faq_hours",),
            repeat=2,
            sessions=(2,),
            llm="scripted",
            transport="loopback",
            out=tmp_path / "repeat",
            reset_clinic=False,
            clinic_url="http://127.0.0.1:1",
        ),
        synth=FakeCallerSynth(),
        engines_factory=flaky,
    )

    assert calls == 4
    assert result.total == 4
    assert result.exit_code == 1
    broken = [line for line in result.lines() if "broke" in line]
    assert len(broken) == 2
    assert all(line.startswith("FAIL faq_hours: ") for line in broken)
    # One file per call: two failures of one repeat must not share a name.
    assert len(list((tmp_path / "repeat" / "calls").glob("*.json"))) == 4
    run = json.loads((tmp_path / "repeat" / "run.json").read_text())
    assert run["only"] == ["faq_hours"]
    assert run["repeat"] == 2


async def test_an_unanswered_turn_shows_in_the_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("duplex_eval.driver.ANSWER_PATIENCE_MS", 100.0)
    silent = ScriptedProvider([[Done(usage={}, finish_reason="stop")]])
    result = await run_suite(
        RunOptions(
            suite="smoke",
            only=("faq_hours",),
            llm="scripted",
            transport="loopback",
            out=tmp_path / "silent",
            reset_clinic=False,
            clinic_url="http://127.0.0.1:1",
        ),
        synth=FakeCallerSynth(),
        engines_factory=lambda scenario: fake_engines_for(scenario, llm=silent),
    )
    assert any("faq_hours: the agent didn't answer caller turn 1" in x for x in result.lines())


# --- the GPU lock -------------------------------------------------------------


async def test_the_model_lock_is_held_for_the_run_and_waits_its_turn(tmp_path: Path) -> None:
    path = tmp_path / "gpu.lock"
    other = GpuLock(path)
    other.acquire()
    # Another run's record: a holder in this process would be let through.
    path.write_text("1\nanother run\n", encoding="utf-8")
    entered = asyncio.Event()

    async def run() -> None:
        async with hold_model_lock(path):
            entered.set()

    waiting = asyncio.create_task(run())
    await asyncio.sleep(0.05)
    assert not entered.is_set()
    other.release()
    await waiting
    assert entered.is_set()

    async with hold_model_lock(path):
        blocked = GpuLock(path)
        with pytest.raises(TimeoutError):
            blocked.acquire(timeout=0.0)
    blocked.acquire(timeout=0.0)
    blocked.release()


async def test_the_model_lock_accepts_a_lock_this_process_holds(tmp_path: Path) -> None:
    path = tmp_path / "gpu.lock"
    with GpuLock(path) as mine:
        assert path.read_text(encoding="utf-8").startswith(f"{os.getpid()}\n")
        async with hold_model_lock(path):
            pass
        assert mine.held


# --- fixed clinic ids ---------------------------------------------------------


async def _propose(url: str) -> dict[str, Any]:
    async with httpx.AsyncClient(base_url=url, timeout=10.0) as client:
        (
            await client.post("/admin/reset", json={"seed": 1234, "today": "2026-11-02"})
        ).raise_for_status()
        state = (await client.get("/admin/state")).json()
        slot = next(item for item in state["slots"] if item["status"] == "free")
        response = await client.post(
            "/bookings/propose",
            json={
                "service": slot["service_ids"][0],
                "slot_id": slot["id"],
                "caller_name": "Alex Morgan",
                "phone": "+1 555 010 0134",
            },
        )
        response.raise_for_status()
        proposal: dict[str, Any] = response.json()
        return proposal


@pytest.mark.parametrize("fixed", [True, False], ids=["fixed", "normal"])
async def test_clinic_ids_repeat_after_a_reset_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, fixed: bool
) -> None:
    if fixed:
        monkeypatch.setenv("DUPLEX_EVAL_DETERMINISTIC_IDS", "1")
    else:
        monkeypatch.delenv("DUPLEX_EVAL_DETERMINISTIC_IDS", raising=False)
    handle = await ensure_clinic(_free_url(), seed=1234, today="2026-11-02")
    try:
        assert handle.error is None
        first, second = await _propose(handle.url), await _propose(handle.url)
    finally:
        handle.stop()
    assert (first == second) is fixed


# --- the real model -----------------------------------------------------------


@pytest.mark.mlx
async def test_faq_hours_with_the_live_local_model(tmp_path: Path) -> None:
    result = await run_suite(
        RunOptions(
            suite="smoke",
            only=("faq_hours",),
            llm="mlx",
            transport="loopback",
            out=tmp_path / "live",
            clinic_url=_free_url(),
        ),
        synth=CallerSynth(None, tmp_path / "synth", export_dir=DEFAULT_EXPORT_DIR),
    )
    print("\n".join(result.lines()))
    assert result.total == 1
    record = result.records[0]
    # Fails with "the agent didn't answer" when the model took too long.
    assert not record.errors
    said = " ".join(
        event["text"] for event in record.event_payloads("agent.text") if event["played"]
    )
    # More than the fixed opening: the model answered the question.
    assert "open" in said.lower()


# --- on a slow computer ------------------------------------------------------


async def test_a_slow_clock_stretches_every_wait() -> None:
    clock = SlowClock(5)
    started, on_clock = time.monotonic(), clock.now_ns()
    await clock.sleep(0.02)
    await clock.sleep_until(clock.now_ns() + 20_000_000)
    real = time.monotonic() - started
    assert real >= 0.2
    assert (clock.now_ns() - on_clock) / 1e9 == pytest.approx(real / 5, rel=0.1)


class _SlowModel(ScriptedProvider):
    """A model that needs 12 seconds for an answer; after 10 a turn is given up."""

    async def stream(self, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(12)
        async for event in super().stream(*args, **kwargs):
            yield event


@pytest.mark.slow
async def test_a_slow_model_is_in_time_on_a_slow_clock(tmp_path: Path) -> None:
    options = RunOptions(
        suite="ci",
        only=("guardrail_off_domain_weather",),
        engines="fake",
        llm="mlx",
        transport="loopback",
        slowdown=1.5,
        out=tmp_path / "slow",
        clinic_url=_free_url(),
    )

    def model() -> ScriptedProvider:
        text = "I can only help with the clinic, sorry."
        return _SlowModel([[TextDelta(text=text), Done(usage={}, finish_reason="stop")]])

    result = await run_suite(
        options,
        synth=CallerSynth(None, tmp_path / "synth", export_dir=DEFAULT_EXPORT_DIR),
        live_llm_factory=model,
    )
    assert result.lines()[0] == "SUITE ci: 1/1 PASS"
    # Nobody can take its times for the agent's.
    assert result.summary.run_id == "ci-s1234-l1-1.5x-slower"
    assert any("slower than real time" in warning for warning in result.warnings)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"slowdown": 0.5}, "at least 1"),
        ({"slowdown": 2, "transport": "livekit"}, "--transport loopback"),
    ],
)
def test_impossible_slowdowns_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(RunError, match=message):
        validate_options(replace(RunOptions(suite="ci", transport="loopback"), **changes))
