"""PRD section 12 named test: every 24 kHz TTS frame is exactly 480 samples.

Kept next to the TTS engine tests because the PRD fixes this node id; the
fuller TTS contract suite lives in ``tests/contract/test_tts_contract.py``.
"""

from __future__ import annotations

import pytest

from duplex.core.cancel import CancelToken
from duplex.core.types import AudioFrame
from duplex.testing.fakes import FakeTTS


async def test_frame_duration_matches_sample_rate() -> None:
    frames: list[AudioFrame] = [
        frame async for frame in FakeTTS().synthesize("hello there", "af_heart", CancelToken())
    ]
    assert frames, "the fake must produce audio for two words"
    for frame in frames:
        assert frame.sample_rate == 24000
        assert len(frame.pcm) == 480
        assert frame.duration_ms == pytest.approx(20.0, abs=1e-9)
