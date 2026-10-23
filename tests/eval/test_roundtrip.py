"""Roundtrip audio check: WER, duration, turn segmentation and the command."""

from __future__ import annotations

import asyncio
import re

import numpy as np
import pytest
from typer.testing import CliRunner

from duplex.core.types import AudioFrame
from duplex_eval.cli import app as duplex_eval_app
from duplex_eval.records import CallRecord, ReceivedFrame
from duplex_eval.roundtrip import (
    RoundtripReport,
    TurnAudio,
    agent_turns_from_record,
    duration_error,
    evaluate,
    expected_ms_from_words,
    report_line,
    run_roundtrip,
    word_error_rate,
)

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


async def test_wer_above_ten_percent_fails() -> None:
    turn = TurnAudio(pcm=_tone(500.0), sample_rate=RATE, text="we are open on saturday")
    bad = await evaluate([turn], hypotheses=["we open saturday"])
    assert bad.wer > 0.10
    assert not bad.passed
    assert bad.duration_error is None
    assert any("duration not measured" in note for note in bad.notes)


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
    report = await run_roundtrip(transport="loopback", engines="fake", n=1)
    assert report.turns, report.notes
    assert report.passed, report.line()
    assert report.line().startswith("ROUNDTRIP: WER 0.0% duration_err 0.0% PASS")
    assert report.duration_error is not None
    assert abs(report.duration_error) <= 0.02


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
