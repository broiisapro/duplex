"""Background noise does not cut the agent off (real voice detection)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from duplex.audio.vad import SileroVAD, load_silero_session
from duplex.core.types import AudioFrame
from duplex_eval.noise import noise_from_spec, scale_to_dbfs

FRAME_SAMPLES = 320
HOURS = Path(__file__).parents[2] / "fixtures" / "audio" / "hours.wav"


@pytest.fixture(scope="module")
def silero() -> Any:
    try:
        return load_silero_session()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


async def send(harness: Any, pcm: np.ndarray) -> None:
    for start in range(0, len(pcm) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        harness.transport.inject_audio(
            AudioFrame(
                pcm=pcm[start : start + FRAME_SAMPLES],
                sample_rate=16000,
                t_mono_ns=harness.clock.now_ns(),
            )
        )
        await harness.pump()


async def play_over_the_opening(
    make_harness: Callable[..., Any], silero: Any, pcm: np.ndarray
) -> Any:
    """Send ``pcm`` from the caller's side while the agent says its first sentence."""
    harness = make_harness(vad=SileroVAD(session=silero), tts_frame_delay_ms=5.0)
    await harness.start()
    await harness.run_until(lambda: harness.session.state == "speaking", max_steps=20)
    await send(harness, pcm)
    return harness


@pytest.mark.parametrize("seed", [280, 1, 2, 3])
async def test_pink_noise_over_the_agent_changes_nothing(
    make_harness: Callable[..., Any], silero: Any, seed: int
) -> None:
    """One second at -30 dBFS, as in ``noise_pink_minus30`` (its seed is 280)."""
    noise = noise_from_spec("pink@-30dB", 16000, seed=seed)
    harness = await play_over_the_opening(make_harness, silero, noise)
    await harness.run_until(lambda: harness.session.state == "listening")
    assert harness.playback.pauses == 0
    assert harness.session.turns_committed == 0
    assert [event.played for event in harness.events_of("agent.text")] == [True]
    await harness.close()


async def test_speech_at_the_same_level_does_pause_the_agent(
    make_harness: Callable[..., Any], silero: Any
) -> None:
    """The control: the same setup reacts to a voice as quiet as the noise."""
    speech, _rate = sf.read(HOURS, dtype="int16")
    speech = speech[np.flatnonzero(np.abs(speech) > 330)[0] :]  # the clip opens with silence
    harness = await play_over_the_opening(
        make_harness, silero, scale_to_dbfs(speech[:16000], -30.0)
    )
    assert harness.playback.pauses == 1
    await harness.close()
