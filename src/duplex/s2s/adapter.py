"""One call with a speech-to-speech model as the agent.

The model hears the caller all the time and answers all the time, silence
included. So there is no voice detection, transcript, turn or interruption here:
sound goes in, sound and words come out, in blocks of 80 ms. The model has no
tools and says no disclosure or safety sentence. It is for test callers only.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

from duplex.agent.session import CALLER_JOIN_TIMEOUT_MS
from duplex.audio import FrameResampler, frames_from_pcm
from duplex.core.clock import Clock
from duplex.core.events import AgentTextEvent, SessionEndEvent, SessionReadyEvent
from duplex.core.protocols import Transport

__all__ = ["BLOCK_SAMPLES", "SAMPLE_RATE", "S2SAgentAdapter", "Said", "SpeechModel"]

logger = logging.getLogger(__name__)

SAMPLE_RATE: Final = 24_000
#: 80 ms, which is one step of Moshi.
BLOCK_SAMPLES: Final = 1_920
_BLOCK_NS: Final = 80_000_000
#: The whole call is one turn, because the model has none.
_TURN: Final = 0


@dataclass(frozen=True, slots=True)
class Said:
    """What the model said in one block: a piece of a word or "", and sound or nothing yet."""

    text: str
    pcm: NDArray[np.int16]


class SpeechModel(Protocol):
    """A model that turns every block it hears into a block it says."""

    async def reset(self) -> None: ...
    async def step(self, pcm: NDArray[np.int16]) -> Said: ...


class S2SAgentAdapter:
    """The agent's side of one call, in place of ``AgentSession``."""

    def __init__(
        self, model: SpeechModel, transport: Transport, *, session_id: str, clock: Clock
    ) -> None:
        self._model = model
        self._transport = transport
        self._session_id = session_id
        self._clock = clock
        self._seq = 0
        self._words = 0
        self._word = ""
        self._reason = "ended"
        self.steps = 0
        #: Steps that took longer than the 80 ms they stand for.
        self.slow_steps = 0

    async def run(self) -> None:
        """Talk until the caller is gone or :meth:`close` is called."""
        try:
            await self._model.reset()
            sound = self._transport.incoming_audio()
            try:
                async with asyncio.timeout(CALLER_JOIN_TIMEOUT_MS / 1000):
                    heard = await anext(sound, None)
            except TimeoutError:
                self._reason = self._reason and "caller_never_joined"
                return
            if heard is None:
                return
            # Not earlier, because LiveKit drops events sent to an empty room.
            await self._transport.send_event(
                SessionReadyEvent(
                    session_id=self._session_id,
                    seq=self._next_seq(),
                    disclosure_text="",
                    recording=False,
                )
            )
            resampler = FrameResampler(16_000, SAMPLE_RATE)
            block = [frame.pcm for frame in resampler.push(heard)]
            async for heard in sound:
                for frame in resampler.push(heard):
                    block.append(frame.pcm)
                    if len(block) * len(frame.pcm) == BLOCK_SAMPLES:
                        await self._step(np.concatenate(block))
                        block.clear()
        finally:
            logger.info(
                "session %s: %d steps, %d over 80 ms", self._session_id, self.steps, self.slow_steps
            )
            await self._end()

    async def close(self, reason: str) -> None:
        """End the call; :meth:`run` returns soon after."""
        self._reason = reason
        await self._end()

    async def _step(self, heard: NDArray[np.int16]) -> None:
        started_ns = self._clock.now_ns()
        said = await self._model.step(heard)
        self.steps += 1
        self.slow_steps += self._clock.now_ns() - started_ns > _BLOCK_NS
        if not self._reason:  # the call ended meanwhile
            return
        await self._say(said.text)
        for frame in frames_from_pcm(said.pcm, SAMPLE_RATE, started_ns, turn_id=_TURN):
            await self._transport.play(frame)

    async def _say(self, piece: str) -> None:
        """Send whole words. The model gives pieces; a space in front starts a word."""
        if self._word.strip() and (not piece or piece.startswith(" ")):
            event = AgentTextEvent(
                session_id=self._session_id,
                seq=self._next_seq(),
                turn_id=_TURN,
                chunk_index=self._words,
                text=self._word.strip(),
                played=True,
            )
            self._words += 1
            self._word = ""
            await self._transport.send_event(event)
        self._word += piece

    async def _end(self) -> None:
        reason, self._reason = self._reason, ""
        if reason:
            await self._say("")
            await self._transport.send_event(
                SessionEndEvent(session_id=self._session_id, seq=self._next_seq(), reason=reason)
            )
        await self._transport.close()

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq - 1
