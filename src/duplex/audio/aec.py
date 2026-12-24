"""Echo cancelling: take the agent's own voice out of the caller's audio.

:class:`EchoCanceller` wraps the WebRTC canceller that comes with the LiveKit
SDK. It works out the delay between the agent's audio and its echo by itself, up
to the 400 ms the tests cover. It adds 8 ms to the caller's audio. Its noise
suppression stays off because that adds another 6 ms.

Only use it for callers whose device doesn't cancel echo. At the start of a call
it assumes there is an echo, so while the agent speaks a caller on headphones is
nearly muted until the canceller has heard several seconds without one.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Final

import numpy as np
from livekit import rtc
from numpy.typing import NDArray

from duplex.core.types import AudioFrame

__all__ = ["MAX_FAR_MS", "EchoCanceller"]

#: The WebRTC module takes blocks of exactly 10 ms.
_BLOCK_MS: Final = 10
#: Agent audio waiting to be played, at most. The transport takes 200 ms ahead.
MAX_FAR_MS: Final = 1000


def _blocks(frame: AudioFrame) -> list[NDArray[np.int16]]:
    size = frame.sample_rate * _BLOCK_MS // 1000
    if not len(frame.pcm) or len(frame.pcm) % size:
        msg = f"the echo canceller takes whole 10 ms blocks (got {len(frame.pcm)} samples)"
        raise ValueError(msg)
    return [frame.pcm[at : at + size] for at in range(0, len(frame.pcm), size)]


def _sdk_frame(block: NDArray[np.int16], sample_rate: int) -> rtc.AudioFrame:
    # A copy, because the module writes its result into the frame.
    return rtc.AudioFrame(bytearray(block.tobytes()), sample_rate, 1, len(block))


class EchoCanceller:
    """One caller's echo canceller; not safe to call from two threads.

    The caller's audio is the clock. Each 10 ms of it is compared with the next
    10 ms of the agent's audio, or with silence when the agent isn't speaking, so
    audio may be handed over ahead of time and gaps need no calls.
    """

    def __init__(self) -> None:
        self._apm = rtc.AudioProcessingModule(echo_cancellation=True)
        self._far: deque[NDArray[np.int16]] = deque(maxlen=MAX_FAR_MS // _BLOCK_MS)
        self._far_rate = 24000

    @property
    def waiting_ms(self) -> int:
        """Agent audio handed over but not compared yet."""
        return len(self._far) * _BLOCK_MS

    def push_far(self, frame: AudioFrame) -> None:
        """Hand over agent audio when it goes to the transport.

        Past :data:`MAX_FAR_MS` the oldest audio is dropped.
        """
        blocks = _blocks(frame)
        if frame.sample_rate != self._far_rate:
            self._far.clear()
            self._far_rate = frame.sample_rate
        self._far.extend(blocks)

    def clear_far(self) -> None:
        """Forget agent audio that will not be played, after an interruption."""
        self._far.clear()

    def process(self, near: AudioFrame) -> AudioFrame:
        """Return the caller's frame without the echo; same length, time and turn."""
        cleaned = []
        # At the agent's rate too: a change of rate makes the module start over.
        silence = np.zeros(self._far_rate * _BLOCK_MS // 1000, dtype=np.int16)
        for block in _blocks(near):
            far = self._far.popleft() if self._far else silence
            self._apm.process_reverse_stream(_sdk_frame(far, self._far_rate))
            frame = _sdk_frame(block, near.sample_rate)
            self._apm.process_stream(frame)
            cleaned.append(np.frombuffer(frame.data, dtype=np.int16))
        return replace(near, pcm=np.concatenate(cleaned))
