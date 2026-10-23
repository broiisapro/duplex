"""Consented recording: off by default, aligned WAVs, mixed output and purge."""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from duplex.core.clock import FakeClock
from duplex.server.recorder import (
    SessionRecorder,
    parse_age,
    purge_recordings,
)
from duplex.testing.fixtures import tone_frames

CALLER_RATE = 16000
AGENT_RATE = 24000
NOW = datetime(2026, 10, 23, 12, 0, tzinfo=UTC)


def recorder_at(tmp_path: Path, session_id: str = "session-1") -> tuple[SessionRecorder, FakeClock]:
    clock = FakeClock()
    return SessionRecorder(session_id, clock, root=tmp_path), clock


async def test_nothing_is_written_without_consent(tmp_path: Path) -> None:
    recorder, clock = recorder_at(tmp_path)
    for frame in tone_frames(25, sample_rate=CALLER_RATE, start_ns=clock.now_ns()):
        recorder.write_inbound(frame)
    result = await recorder.close()
    assert result is None
    assert not any(tmp_path.iterdir())  # noqa: ASYNC240 - one synchronous check in a test


async def test_consent_records_aligned_files_and_a_mix(tmp_path: Path) -> None:
    recorder, clock = recorder_at(tmp_path)
    recorder.set_enabled(True)
    for frame in tone_frames(50, sample_rate=CALLER_RATE, start_ns=clock.now_ns()):
        recorder.write_inbound(frame)
    for frame in tone_frames(50, sample_rate=AGENT_RATE, start_ns=clock.now_ns()):
        recorder.write_outbound(frame)
    result = await recorder.close()
    assert result is not None

    caller, caller_rate = sf.read(result.caller_path, dtype="int16")
    agent, agent_rate = sf.read(result.agent_path, dtype="int16")
    mix, mix_rate = sf.read(result.mix_path, dtype="int16")
    assert caller_rate == CALLER_RATE
    assert len(caller) == 50 * 320
    assert agent_rate == AGENT_RATE
    assert len(agent) == 50 * 480
    assert mix_rate == 24000
    assert len(mix) == 50 * 480
    assert result.caller_samples == 50 * 320
    assert result.agent_samples == 50 * 480
    assert np.max(np.abs(mix)) > 0


async def test_withdrawing_consent_stops_writing(tmp_path: Path) -> None:
    recorder, clock = recorder_at(tmp_path)
    recorder.set_enabled(True)
    for frame in tone_frames(10, sample_rate=AGENT_RATE, start_ns=clock.now_ns()):
        recorder.write_outbound(frame)
    recorder.set_enabled(False)
    for frame in tone_frames(50, sample_rate=AGENT_RATE, start_ns=clock.now_ns()):
        recorder.write_outbound(frame)
    result = await recorder.close()
    assert result is not None
    agent, _rate = sf.read(result.agent_path, dtype="int16")
    assert len(agent) == 10 * 480


async def test_a_later_stream_is_padded_to_the_shared_timeline(tmp_path: Path) -> None:
    recorder, _clock = recorder_at(tmp_path)
    recorder.set_enabled(True)
    caller = tone_frames(5, sample_rate=CALLER_RATE, start_ns=0)  # 0..100 ms
    for frame in caller:
        recorder.write_inbound(frame)
    late = tone_frames(5, sample_rate=AGENT_RATE, start_ns=500_000_000)  # 500..600 ms
    for frame in late:
        recorder.write_outbound(frame)
    result = await recorder.close()
    assert result is not None
    agent, _rate = sf.read(result.agent_path, dtype="int16")
    # 500 ms of leading silence then the five 20 ms tone frames.
    assert len(agent) == 12_000 + 5 * 480
    assert not np.any(agent[:12_000])
    assert np.max(np.abs(agent[12_000:])) > 0


async def test_close_is_idempotent(tmp_path: Path) -> None:
    recorder, _clock = recorder_at(tmp_path)
    recorder.set_enabled(True)
    recorder.write_outbound(tone_frames(1, sample_rate=AGENT_RATE, start_ns=0)[0])
    first = await recorder.close()
    assert first is not None
    assert await recorder.close() is None


def test_recording_paths_are_gitignored() -> None:
    repo = Path(__file__).resolve().parents[2]
    ignored = {
        line.strip()
        for line in (repo / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert "recordings/" in ignored
    result = subprocess.run(
        ["git", "-C", str(repo), "check-ignore", "-q", "recordings/session-1/mix.wav"],
        check=False,
    )
    assert result.returncode == 0


# -- purge --------------------------------------------------------------------


def _age(path: Path, *, days: float) -> None:
    stamp = (NOW - timedelta(days=days)).timestamp()
    os.utime(path, (stamp, stamp))


def test_purge_removes_only_old_session_folders(tmp_path: Path) -> None:
    old = tmp_path / "old"
    new = tmp_path / "new"
    old.mkdir()
    new.mkdir()
    (old / "mix.wav").write_bytes(b"x")
    _age(old, days=10)
    _age(new, days=1)

    report = purge_recordings(tmp_path, timedelta(days=7), now=NOW)
    assert report.removed == ("old",)
    assert report.kept == ("new",)
    assert not old.exists()
    assert new.exists()


def test_purge_dry_run_removes_nothing(tmp_path: Path) -> None:
    old = tmp_path / "old"
    old.mkdir()
    _age(old, days=10)
    report = purge_recordings(tmp_path, timedelta(days=7), dry_run=True, now=NOW)
    assert report.removed == ("old",)
    assert report.dry_run is True
    assert old.exists()


def test_purge_skips_symlinks_and_never_follows_them(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(outside, target_is_directory=True)

    report = purge_recordings(tmp_path, timedelta(days=0.0001), now=NOW)
    assert ("link", "symlink") in report.skipped
    assert outside.exists()
    assert (outside / "keep.txt").exists()


def test_purge_refuses_a_symlinked_root(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "recordings"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked"):
        purge_recordings(link, timedelta(days=7), now=NOW)


def test_purge_ignores_files_and_a_missing_root(tmp_path: Path) -> None:
    (tmp_path / "loose.txt").write_text("x", encoding="utf-8")
    report = purge_recordings(tmp_path, timedelta(days=7), now=NOW)
    assert report.removed == ()
    assert report.kept == ()

    missing = purge_recordings(tmp_path / "absent", timedelta(days=7), now=NOW)
    assert missing.removed == ()
    assert not missing.root.exists()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("7d", timedelta(days=7)),
        ("24h", timedelta(hours=24)),
        ("30m", timedelta(minutes=30)),
        ("45s", timedelta(seconds=45)),
        (" 3d ", timedelta(days=3)),
    ],
)
def test_parse_age(raw: str, expected: timedelta) -> None:
    assert parse_age(raw) == expected


@pytest.mark.parametrize("raw", ["", "7", "d7", "7w", "0d", "-1d"])
def test_parse_age_rejects_bad_values(raw: str) -> None:
    with pytest.raises(ValueError, match="older-than"):
        parse_age(raw)


async def test_the_transport_places_agent_audio_at_play_time(tmp_path: Path) -> None:
    """The wrapper uses the play clock, not the TTS synthesis timestamp."""
    from duplex.core.types import AudioFrame
    from duplex.server.recorder import RecordingTransport
    from duplex.testing.fakes import FakeTransport

    clock = FakeClock()
    recorder = SessionRecorder("s1", clock, root=tmp_path)
    recorder.set_enabled(True)
    wrapper = RecordingTransport(FakeTransport(clock), recorder)

    recorder.write_inbound(tone_frames(5, sample_rate=CALLER_RATE, start_ns=0)[0])
    clock.advance(500)
    stale_creation_time = AudioFrame(
        pcm=np.full(480, 1000, dtype=np.int16), sample_rate=AGENT_RATE, t_mono_ns=0
    )
    await wrapper.play(stale_creation_time)
    clock.advance(500)
    result = await recorder.close()
    assert result is not None
    agent, _rate = sf.read(result.agent_path, dtype="int16")
    assert len(agent) == 12_000 + 480
    assert not np.any(agent[:12_000])
