"""Roundtrip audio check: WER, duration, turn segmentation and the command."""

from __future__ import annotations

import asyncio
import copy
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from duplex.core.clock import FakeClock
from duplex.core.types import ASREvent, AudioFrame
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.records import CallRecord, InjectedUtterance, ReceivedFrame
from duplex_eval.roundtrip import (
    RoundtripReport,
    TurnAudio,
    agent_turns_from_record,
    duration_error,
    evaluate,
    expected_ms_from_words,
    report_line,
    run_roundtrip,
    trace_turn_durations,
    word_error_rate,
    wrong_words,
)
from duplex_eval.runner import SessionRuntimeStats
from duplex_eval.synth import FakeCallerSynth

RATE = 24000


def _tone(ms: float, *, rate: int = RATE, amplitude: int = 6000) -> np.ndarray:
    n = round(ms * rate / 1000)
    return np.round(amplitude * np.sin(2 * np.pi * 440.0 * np.arange(n) / rate)).astype(np.int16)


def _frames(
    levels_and_times: list[tuple[float, int]], *, samples: int = 480
) -> tuple[list[ReceivedFrame], np.ndarray]:
    frames = [
        ReceivedFrame(t_ns=t_ns, rms_dbfs=level, n_samples=samples, sample_rate=RATE)
        for level, t_ns in levels_and_times
    ]
    pcm = np.zeros(samples * len(frames), dtype=np.int16)
    return frames, pcm


def test_correct_duration_passes_and_chipmunk_fails() -> None:
    # 1000 ms of server audio at 24 kHz.
    assert duration_error(1000.0, 24000, 24000) == pytest.approx(0.0)
    # Played as 16 kHz: the same samples last 1500 ms (chipmunk/slow).
    assert duration_error(1000.0, 24000, 16000) == pytest.approx(0.5)


def test_expected_ms_from_words_uses_the_fake_tts_cadence() -> None:
    assert expected_ms_from_words("one two three") == pytest.approx(180.0)
    assert expected_ms_from_words("") == 0.0


async def test_roundtrip_report_passes_correct_audio_and_fails_chipmunk() -> None:
    turn = TurnAudio(
        pcm=_tone(1000.0),
        sample_rate=RATE,
        text="We are open on Saturday.",
        turn_id=1,
    )
    good = await evaluate([turn], hypotheses=["We are open on Saturday."], expected_ms=[1000.0])
    assert good.passed
    assert good.wer == 0.0
    assert good.duration_error == pytest.approx(0.0)
    assert good.line().startswith("ROUNDTRIP: WER 0.0% duration_err 0.0% PASS")

    chipmunk = TurnAudio(pcm=_tone(1000.0), sample_rate=16000, text=turn.text, turn_id=1)
    bad = await evaluate([chipmunk], hypotheses=[turn.text], expected_ms=[1000.0])
    assert not bad.passed
    assert bad.duration_error == pytest.approx(0.5)
    assert "FAIL" in bad.line()
    assert "50.0%" in bad.line()


def _said(ms: float, *, turn_id: int = 1, span_ms: float | None = None) -> TurnAudio:
    return TurnAudio(
        pcm=_tone(ms), sample_rate=RATE, text="We are open.", turn_id=turn_id, span_ms=span_ms
    )


async def test_a_length_that_was_never_measured_does_not_pass() -> None:
    report = await evaluate([_said(1000.0)], hypotheses=["We are open."])
    assert report.wer == 0.0
    assert report.duration_error is None
    assert not report.passed
    assert "duration_err n/a FAIL" in report.line()


async def test_a_long_and_a_short_turn_do_not_cancel_out() -> None:
    report = await evaluate(
        [_said(1100.0), _said(900.0, turn_id=2)],
        hypotheses=["We are open."] * 2,
        expected_ms=[1000.0, 1000.0],
    )
    assert report.duration_error == pytest.approx(0.0)
    assert not report.passed
    assert [turn.reason for turn in report.failures] == [
        "duration off by +10.0%",
        "duration off by -10.0%",
    ]


async def test_a_pause_inside_a_turn_is_part_of_its_length() -> None:
    turn = _said(800.0, span_ms=1000.0)  # 200 ms of the second are silence
    report = await evaluate([turn], hypotheses=["We are open."], expected_ms=[1000.0])
    assert report.passed, report.failures
    assert report.turns[0].duration_error == pytest.approx(0.0)


async def test_an_interrupted_turn_is_left_out() -> None:
    """The caller never heard all of its text, so it proves nothing about the audio."""
    cut = replace(_said(300.0, turn_id=2), interrupted=True)
    report = await evaluate(
        [_said(1000.0), cut], hypotheses=["We are open.", "We"], expected_ms=[1000.0, 1000.0]
    )
    assert report.passed, report.failures
    assert report.wer == 0.0
    assert [turn.turn_id for turn in report.turns] == [1]
    assert any("turn 2 was interrupted" in note for note in report.notes)

    alone = await evaluate([cut], hypotheses=["We"], expected_ms=[1000.0])
    assert not alone.passed


def test_a_turn_lasts_until_the_end_of_its_last_frame() -> None:
    (turn,) = agent_turns_from_record(_livekit_record(), _tone(1000.0))  # 50 frames of 20 ms
    assert turn.duration_ms == pytest.approx(1000.0)


def _with_gap(first: int, last: int) -> CallRecord:
    """The one-second call with silence in place of the voice in these frames."""
    record = _livekit_record()
    record.frames[first:last] = [
        replace(frame, rms_dbfs=-90.0) for frame in record.frames[first:last]
    ]
    return record


async def test_400_ms_of_silence_inside_a_turn_fail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The turn's length stays as it was, and here every word is still heard."""
    stats = replace(_stats(t0=1000.0), heard_ms_by_turn={0: 1000.0}, loud_ms_by_turn={0: 1000.0})
    report = await _livekit_roundtrip(monkeypatch, tmp_path, _with_gap(15, 35), stats)
    assert report.wer == 0.0
    assert report.duration_error == pytest.approx(0.0)
    assert not report.passed
    assert "FAIL" in report.line()
    assert report.failures[0].reason == "40.0% of the loud audio is missing"
    assert report.table()[-1].split()[-3:] == ["1000", "600", "-40.0%"]


async def test_the_opening_turn_is_not_checked_for_missing_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The caller may join after it starts, which is no gap."""
    record = _with_gap(0, 10)
    record.utterances = [
        replace(record.utterances[0], first_sample_ns=2_000_000_000, last_sample_ns=3_000_000_000)
    ]
    stats = replace(_stats(t0=1000.0), loud_ms_by_turn={0: 1000.0})
    report = await _livekit_roundtrip(monkeypatch, tmp_path, record, stats)
    assert report.failures == []
    assert any("opening turn skipped" in note for note in report.notes)


@pytest.mark.parametrize(
    ("sent_ms", "heard_ms", "passes"),
    [
        (6620.0, 6380.0, True),  # the largest loss of a good real call, 3.6 %
        (6000.0, 5700.0, True),  # exactly 5 %
        (6000.0, 5680.0, False),
        (6000.0, 0.0, False),
        (6000.0, 6400.0, True),  # nothing is missing
        (0.0, 0.0, True),  # nothing to lose
    ],
)
async def test_a_turn_may_lose_up_to_five_percent_of_its_loud_audio(
    sent_ms: float, heard_ms: float, passes: bool
) -> None:
    turn = replace(_said(1000.0), loud_ms=heard_ms, sent_loud_ms=sent_ms)
    report = await evaluate([turn], hypotheses=["We are open."], expected_ms=[1000.0])
    assert report.passed is passes, report.failures


def test_a_turn_with_unplayed_text_is_interrupted() -> None:
    record = _livekit_record()
    assert not agent_turns_from_record(record, _tone(1000.0))[0].interrupted
    record.events[0]["event"]["played"] = False
    assert agent_turns_from_record(record, _tone(1000.0))[0].interrupted


async def test_wer_above_ten_percent_fails() -> None:
    turn = TurnAudio(pcm=_tone(500.0), sample_rate=RATE, text="we are open on saturday")
    bad = await evaluate([turn], hypotheses=["we open saturday"])
    assert bad.wer > 0.10
    assert not bad.passed
    assert bad.duration_error is None
    assert any("duration not measured" in note for note in bad.notes)


def test_wrong_words_are_named() -> None:
    assert wrong_words("We are open on Friday.", "we are open on friday") == []
    assert wrong_words("Harbourview Physio is open.", "Harbor view physio is") == [
        "'harbourview' heard as 'harbor view'",
        "'open' not heard",
    ]
    assert wrong_words("Sure.", "Oh sure.") == ["'oh' heard, never said"]


async def test_the_report_names_the_wrong_words_of_every_turn() -> None:
    report = await evaluate(
        [_said(1000.0)], hypotheses=["we are oven"], expected_ms=[1000.0], wer_max=0.5
    )
    assert report.passed
    assert report.word_lines() == ["turn 1: 'open' heard as 'oven'"]


def test_word_error_rate_is_normalized() -> None:
    assert word_error_rate("I'd like to book.", "i'd like to book") == 0.0
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("hello", "") == 1.0


def test_agent_turns_are_segmented_by_silence_and_text_spans() -> None:
    frames, pcm = _frames(
        [
            (-20.0, 0),
            (-20.0, 20_000_000),
            (-90.0, 400_000_000),
            (-20.0, 420_000_000),
        ]
    )
    record = CallRecord(
        scenario_id="x",
        session_id="s",
        caller_voice="am_adam",
        frames=frames,
        events=[
            {
                "t_ns": 10_000_000,
                "event": {
                    "v": 1,
                    "type": "agent.text",
                    "session_id": "s",
                    "seq": 1,
                    "turn_id": 1,
                    "chunk_index": 0,
                    "text": "first sentence",
                    "played": True,
                },
            },
            {
                "t_ns": 430_000_000,
                "event": {
                    "v": 1,
                    "type": "agent.text",
                    "session_id": "s",
                    "seq": 2,
                    "turn_id": 2,
                    "chunk_index": 0,
                    "text": "second sentence",
                    "played": True,
                },
            },
        ],
    )
    turns = agent_turns_from_record(record, pcm)
    assert len(turns) == 2
    assert turns[0].text == "first sentence"
    assert turns[0].turn_id == 1
    assert len(turns[0].pcm) == 480 * 2
    assert turns[1].text == "second sentence"
    assert turns[1].turn_id == 2
    assert len(turns[1].pcm) == 480
    assert turns[0].start_ns == 0
    assert turns[1].start_ns == 420_000_000


async def test_loopback_fake_roundtrip_end_to_end() -> None:
    # On the fake clock no frame can be late, so every number is exact.
    clock = FakeClock()
    call = asyncio.create_task(
        run_roundtrip(transport="loopback", engines="fake", n=1, clock=clock)
    )
    for _ in range(3_000):  # one minute of call time
        if call.done():
            break
        clock.advance(20.0)
        for _ in range(8):  # let the frame travel from the agent to the caller
            await asyncio.sleep(0)
        await clock.settle()
    assert call.done(), "the call did not end within a minute of its own time"
    report = await call
    assert len(report.turns) == 2, report.notes  # the opening and one answer
    assert report.line() == "ROUNDTRIP: WER 0.0% duration_err 0.0% PASS"
    assert report.wer == 0.0
    assert report.duration_error == 0.0


def test_roundtrip_command_is_registered() -> None:
    result = CliRunner().invoke(duplex_eval_app, ["roundtrip", "--help"])
    assert result.exit_code == 0, result.output
    help_text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    for option in ("--transport", "--engines", "--n"):
        assert option in help_text


def test_report_line_format() -> None:
    report = RoundtripReport(turns=[], wer=0.05, duration_error=0.01, passed=True)
    assert report_line(report) == "ROUNDTRIP: WER 5.0% duration_err 1.0% PASS"
    report = RoundtripReport(turns=[], wer=0.20, duration_error=None, passed=False)
    assert report_line(report) == "ROUNDTRIP: WER 20.0% duration_err n/a FAIL"


def test_run_roundtrip_rejects_zero_calls() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        asyncio.run(run_roundtrip(n=0))


def test_frame_dbfs_and_audioframe_helpers_are_consistent() -> None:
    frame = AudioFrame(pcm=_tone(20.0), sample_rate=RATE, t_mono_ns=0)
    assert frame.duration_ms == pytest.approx(20.0)


class _StubStream:
    async def push(self, _frame: AudioFrame) -> None:
        return None

    async def finalize(self) -> ASREvent:
        return ASREvent(kind="final", text="Hello there.", t_mono_ns=0, turn_id=0)

    async def aclose(self) -> None:
        return None


class _StubASR:
    name = "stub"

    def open(self, _session_id: str) -> _StubStream:
        return _StubStream()


def _livekit_record() -> CallRecord:
    frames = [
        ReceivedFrame(t_ns=index * 20_000_000, rms_dbfs=-20.0, n_samples=480, sample_rate=RATE)
        for index in range(50)
    ]
    return CallRecord(
        scenario_id="roundtrip_hours",
        session_id="live-session",
        caller_voice="am_adam",
        utterances=[
            InjectedUtterance(
                index=0,
                text="What are your opening hours?",
                kind="turn",
                first_sample_ns=0,
                last_sample_ns=1_000_000,
            )
        ],
        frames=frames,
        events=[
            {
                "t_ns": 1_000_000_000,  # sent once the audio has played
                "event": {
                    "v": 1,
                    "type": "agent.text",
                    "session_id": "live-session",
                    "seq": 1,
                    "turn_id": 0,
                    "chunk_index": 0,
                    "text": "Hello there.",
                    "played": True,
                },
            }
        ],
        ended_reason="agent_end_call",
    )


async def _livekit_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    record: CallRecord,
    stats: SessionRuntimeStats | None,
) -> RoundtripReport:
    """One real-engine LiveKit roundtrip over a recorded call."""

    class FakeLiveKitCaller:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        async def run(
            self, *_args: object, agent_audio_path: Path, **_kwargs: object
        ) -> CallRecord:
            sf.write(str(agent_audio_path), _tone(1000.0), RATE, subtype="PCM_16")
            return record

    async def fake_stats(
        _agent_url: str, _session_id: str, **_kwargs: object
    ) -> tuple[SessionRuntimeStats | None, str | None]:
        return stats, None if stats is not None else "session stats unavailable: HTTP 404"

    monkeypatch.setenv("DUPLEX_RUNS_DIR", str(tmp_path / "no-traces"))
    monkeypatch.setattr("duplex_eval.caller.LiveKitCaller", FakeLiveKitCaller)
    monkeypatch.setattr("duplex_eval.runner.fetch_session_stats", fake_stats)
    return await run_roundtrip(
        transport="livekit",
        engines="real",
        n=1,
        out_dir=tmp_path,
        synth=FakeCallerSynth(),
        asr=_StubASR(),  # type: ignore[arg-type]
    )


def _stats(**played_ms: float) -> SessionRuntimeStats:
    return SessionRuntimeStats(
        session_id="live-session",
        outbound_frames=50,
        played_ms_by_turn={int(turn[1:]): ms for turn, ms in played_ms.items()},
    )


async def test_livekit_real_roundtrip_compares_each_turn_with_what_was_played(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = await _livekit_roundtrip(monkeypatch, tmp_path, _livekit_record(), _stats(t0=1000.0))
    assert report.passed, report.line() + str(report.failures)
    assert report.wer == pytest.approx(0.0)
    assert report.duration_error == pytest.approx(0.0)
    assert any("audio played per turn" in note for note in report.notes)

    short = await _livekit_roundtrip(monkeypatch, tmp_path, _livekit_record(), _stats(t0=1250.0))
    assert not short.passed
    assert short.failures[0].reason == "duration off by -20.0%"
    assert short.table()[-1].split()[:5] == ["0", "1250", "1000", "-250", "-20.0%"]


async def test_silence_around_the_voice_is_not_missing_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The server says how long the turn was audible, by the caller's own rule."""
    stats = replace(_stats(t0=1800.0), heard_ms_by_turn={0: 1000.0})
    report = await _livekit_roundtrip(monkeypatch, tmp_path, _livekit_record(), stats)
    assert report.passed, report.line() + str(report.failures)
    assert any("audible per turn" in note for note in report.notes)

    # Audio that went missing still fails: 1.25 s were audible when sent.
    stats = replace(_stats(t0=1800.0), heard_ms_by_turn={0: 1250.0})
    report = await _livekit_roundtrip(monkeypatch, tmp_path, _livekit_record(), stats)
    assert not report.passed
    assert report.failures[0].reason == "duration off by -20.0%"


async def test_a_played_turn_the_caller_never_heard_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    record = _livekit_record()
    lost = copy.deepcopy(record.events[0])
    lost["event"] |= {"turn_id": 1, "seq": 2, "text": "Goodbye."}
    lost["t_ns"] = 3_000_000_000
    record.events.append(lost)
    report = await _livekit_roundtrip(monkeypatch, tmp_path, record, _stats(t0=1000.0, t1=500.0))
    assert not report.passed
    assert [turn.turn_id for turn in report.failures] == [1]
    assert report.failures[0].hypothesis == ""
    assert report.failures[0].duration_error == pytest.approx(-1.0)


async def test_an_old_server_without_turns_is_not_measured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The frame total says nothing about a turn, so it is no substitute."""
    report = await _livekit_roundtrip(monkeypatch, tmp_path, _livekit_record(), _stats())
    assert report.duration_error is None
    assert not report.passed


async def test_livekit_real_roundtrip_reports_missing_stats(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = await _livekit_roundtrip(monkeypatch, tmp_path, _livekit_record(), None)
    assert report.duration_error is None
    assert not report.passed
    assert any("duration not measured" in note and "404" in note for note in report.notes)


def test_trace_turn_durations_reads_the_local_server_trace(tmp_path: Path) -> None:
    session = "abc123"
    directory = tmp_path / session
    directory.mkdir()
    (directory / "trace.v1.json").write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "turn_id": 0,
                        "t": {"first_frame_out": 1_000_000_000, "playback_done": 3_000_000_000},
                    },
                    {"turn_id": 1, "t": {"first_frame_out": None, "playback_done": 4_000_000_000}},
                    {
                        "turn_id": 2,
                        "t": {"first_frame_out": 4_000_000_000, "playback_done": 4_500_000_000},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    assert trace_turn_durations(session, runs_dir=tmp_path) == {0: 2000.0, 2: 500.0}
    assert trace_turn_durations("missing", runs_dir=tmp_path) == {}
