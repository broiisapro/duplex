"""``make demo-video``: a screen recording and a call's sound become an MP4 and a GIF.

The clips are made up here, with a white flash in the picture and a beep in the
sound that belong together, so the tests can tell whether the two line up.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "demo-video.sh"
MAX_BYTES = 10_000_000
RATE = 24_000

# CI installs ffmpeg, so there a missing one is a failure and not a skip.
pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None and "CI" not in os.environ, reason="ffmpeg is not installed"
)


def _ffmpeg(*args: str) -> bytes:
    command = ["ffmpeg", "-nostdin", "-v", "error", *args]
    return subprocess.run(command, check=True, capture_output=True).stdout


def _probe(path: Path) -> dict[str, Any]:
    command = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    probed: dict[str, Any] = json.loads(
        subprocess.run(command, check=True, capture_output=True).stdout
    )
    return probed


def _streams(path: Path) -> dict[str, dict[str, Any]]:
    return {stream["codec_type"]: stream for stream in _probe(path)["streams"]}


def _screen(path: Path, *, seconds: int, flash_at: float, size: str = "640x360") -> Path:
    """A dark, silent clip that turns white for half a second."""
    flash = f"drawbox=c=white:t=fill:enable='between(t,{flash_at},{flash_at + 0.5})'"
    source = f"color=c=black:s={size}:r=30:d={seconds}"
    _ffmpeg("-f", "lavfi", "-i", source, "-vf", flash, "-pix_fmt", "yuv420p", "-y", str(path))
    return path


def _call(folder: Path, *, seconds: float, beep_at: float) -> Path:
    """A call folder whose ``mix.wav`` is silent except for half a second."""
    folder.mkdir(parents=True)
    pcm = np.zeros(round(seconds * RATE), dtype=np.int16)
    start = round(beep_at * RATE)
    beep = 12_000 * np.sin(2 * np.pi * 440 * np.arange(RATE // 2) / RATE)
    pcm[start : start + beep.size] = beep.astype(np.int16)
    sf.write(str(folder / "mix.wav"), pcm, RATE, subtype="PCM_16")
    return folder


def _run(**settings: object) -> subprocess.CompletedProcess[str]:
    names = ("SCREEN", "CALL", "SOUND_AT", "GIF_FROM", "OUT")
    env = {key: value for key, value in os.environ.items() if key not in names}
    env |= {key: str(value) for key, value in settings.items()}
    return subprocess.run(["sh", str(SCRIPT)], env=env, capture_output=True, text=True, check=False)


def _flash_starts(path: Path) -> float:
    raw = _ffmpeg("-i", str(path), "-vf", "fps=30,scale=1:1,format=gray", "-f", "rawvideo", "-")
    return int(np.argmax(np.frombuffer(raw, dtype=np.uint8) > 128)) / 30


def _beep_starts(path: Path) -> float:
    raw = _ffmpeg("-i", str(path), "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-")
    return int(np.argmax(np.abs(np.frombuffer(raw, dtype="<i2").astype(np.int32)) > 3_000)) / RATE


def test_sound_and_picture_line_up(tmp_path: Path) -> None:
    # The call starts 2 s into the screen recording; both events are 3 s into the call.
    # macOS puts spaces into the names of its screen recordings.
    screen = _screen(tmp_path / "Screen Recording at 09.46.mov", seconds=12, flash_at=5.0)
    call = _call(tmp_path / "recordings" / "abc123", seconds=7.0, beep_at=3.0)
    done = _run(SCREEN=screen, CALL=call, SOUND_AT=2)
    assert done.returncode == 0, done.stderr

    video = call / "demo.mp4"
    streams = _streams(video)
    assert streams["video"]["codec_name"] == "h264"
    assert streams["video"]["pix_fmt"] == "yuv420p"  # plays in every browser
    assert streams["audio"]["codec_name"] == "aac"
    # From the start of the call to the end of the screen recording: what is
    # shown after hanging up stays in, without sound.
    assert float(_probe(video)["format"]["duration"]) == pytest.approx(10.0, abs=0.1)
    assert video.stat().st_size <= MAX_BYTES
    assert _flash_starts(video) == pytest.approx(3.0, abs=0.07)
    assert _beep_starts(video) == pytest.approx(3.0, abs=0.07)
    assert str(video) in done.stdout
    assert sorted(path.name for path in call.iterdir()) == ["demo.gif", "demo.mp4", "mix.wav"]


def test_the_gif_is_silent_loops_and_lasts_six_seconds(tmp_path: Path) -> None:
    screen = _screen(tmp_path / "screen.mov", seconds=12, flash_at=5.0, size="1600x900")
    call = _call(tmp_path / "abc123", seconds=9.0, beep_at=1.0)
    done = _run(SCREEN=screen, CALL=call, SOUND_AT=1, GIF_FROM=2.5, OUT=tmp_path / "out")
    assert done.returncode == 0, done.stderr

    gif = tmp_path / "out" / "demo.gif"
    streams = _streams(gif)
    assert set(streams) == {"video"}
    assert float(_probe(gif)["format"]["duration"]) == pytest.approx(6.0, abs=0.15)
    assert b"NETSCAPE2.0\x03\x01\x00\x00" in gif.read_bytes()  # repeats forever
    assert int(streams["video"]["width"]) == 800
    assert gif.stat().st_size <= MAX_BYTES
    # 5 s in the screen recording, 4 s in the video, 1.5 s in the GIF.
    assert _flash_starts(gif) == pytest.approx(1.5, abs=0.15)
    assert int(_streams(tmp_path / "out" / "demo.mp4")["video"]["width"]) == 1280


def test_a_long_busy_recording_stays_under_the_size_limit(tmp_path: Path) -> None:
    screen = tmp_path / "screen.mov"
    noise = "color=c=gray:s=320x180:r=30:d=90,noise=alls=100:allf=t"
    _ffmpeg("-f", "lavfi", "-i", noise, "-c:v", "mpeg4", "-q:v", "5", "-y", str(screen))
    assert screen.stat().st_size > MAX_BYTES
    call = _call(tmp_path / "abc123", seconds=80.0, beep_at=1.0)
    done = _run(SCREEN=screen, CALL=call, SOUND_AT=0)
    assert done.returncode == 0, done.stderr
    assert (call / "demo.mp4").stat().st_size <= MAX_BYTES
    assert float(_probe(call / "demo.mp4")["format"]["duration"]) == pytest.approx(90.0, abs=0.1)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"SOUND_AT": ""}, "SOUND_AT"),
        ({"SOUND_AT": "-1"}, "SOUND_AT"),
        ({"SOUND_AT": "1:20"}, "SOUND_AT"),
        ({"SOUND_AT": "8"}, "SOUND_AT"),  # after the end of the screen recording
        ({"SCREEN": "missing.mov"}, "missing.mov"),
        ({"CALL": "missing"}, "mix.wav"),
        ({"GIF_FROM": "3"}, "GIF_FROM"),  # fewer than six seconds are left
    ],
)
def test_wrong_input_is_named_and_leaves_nothing_behind(
    tmp_path: Path, change: dict[str, str], message: str
) -> None:
    screen = _screen(tmp_path / "screen.mov", seconds=8, flash_at=5.0, size="320x180")
    call = _call(tmp_path / "abc123", seconds=5.0, beep_at=1.0)
    settings = {"SCREEN": str(screen), "CALL": str(call), "SOUND_AT": "0"} | change
    done = _run(**settings)
    assert done.returncode == 2
    assert message in done.stderr
    assert [path.name for path in call.iterdir()] == ["mix.wav"]


def test_make_passes_the_settings_on(tmp_path: Path) -> None:
    screen = _screen(tmp_path / "Screen Recording.mov", seconds=8, flash_at=5.0, size="320x180")
    call = _call(tmp_path / "abc123", seconds=5.0, beep_at=1.0)
    command = ["make", "-C", str(ROOT), "demo-video", f"SCREEN={screen}", f"CALL={call}"]
    done = subprocess.run([*command, "SOUND_AT=1"], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert (call / "demo.mp4").is_file()
