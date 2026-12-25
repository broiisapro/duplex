"""End-of-turn detection: VAD silence plus a semantic turn detector (FR-1.9).

The endpointer consumes the inbound 16 kHz frame stream and the VAD events of
a session (in order, from the same loop) and resolves exactly one
:class:`EndOfTurn` per committed user turn through
:meth:`Endpointer.next_end_of_turn`, which the session reads.

All timing comes from the injected :class:`~duplex.core.clock.Clock`, so tests
drive the whole decision process with a :class:`~duplex.core.clock.FakeClock`:
the driver waits for ``speech_end + eot_silence_ms``, asks the detector for
P(complete) on the last ``max_detector_audio_s`` of the turn, and commits
either semantically (``reason="semantic"``), when it is asked again at
``eot_recheck_ms`` (also ``"semantic"``), at the hard cap
(``reason="cap"``) or — in ``"silence"`` mode, the ``--eot silence`` baseline —
after ``silence_only_ms`` without ever calling the detector
(``reason="silence"``). A newer VAD event cancels a pending decision and the
turn continues; a detector exception counts as "not complete".
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Final, Literal, cast

import numpy as np
from numpy.typing import NDArray

from duplex.core.clock import Clock
from duplex.core.protocols import TurnDetector
from duplex.core.types import AudioFrame, SpeechStart, VADEvent

__all__ = ["EndOfTurn", "Endpointer", "EndpointerConfig"]

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
_NS_PER_MS = 1_000_000
#: The turn-audio buffer never grows beyond this much audio (older frames drop).
MAX_TURN_MS = 15_000

type EndReason = Literal["semantic", "cap", "silence"]


@dataclass(frozen=True, slots=True)
class EndpointerConfig:
    """Thresholds and windows of the endpointing decision (PRD FR-1.9)."""

    eot_silence_ms: int = 200
    p_complete_threshold: float = 0.5
    #: Silence before the detector is asked a second time; 0 asks only once.
    eot_recheck_ms: int = 0
    #: What the first answer has to reach when there will be a second one.
    p_complete_first: float = 0.7
    max_silence_ms: int = 1500
    max_detector_audio_s: float = 8.0
    pre_roll_ms: int = 200
    silence_only_ms: int = 700
    mode: Literal["semantic", "silence"] = "semantic"

    def __post_init__(self) -> None:
        if self.mode not in ("semantic", "silence"):
            msg = f"mode must be 'semantic' or 'silence' (got {self.mode!r})"
            raise ValueError(msg)
        if not 0.0 <= self.p_complete_threshold <= 1.0:
            msg = f"p_complete_threshold must be in [0, 1] (got {self.p_complete_threshold})"
            raise ValueError(msg)
        if not 0.0 <= self.p_complete_first <= 1.0:
            msg = f"p_complete_first must be in [0, 1] (got {self.p_complete_first})"
            raise ValueError(msg)
        if self.eot_recheck_ms and not (
            self.eot_silence_ms < self.eot_recheck_ms < self.max_silence_ms
        ):
            msg = (
                "eot_recheck_ms must be 0 or lie between eot_silence_ms and max_silence_ms "
                f"(got {self.eot_recheck_ms}, {self.eot_silence_ms} and {self.max_silence_ms})"
            )
            raise ValueError(msg)
        for name, value in (
            ("eot_silence_ms", self.eot_silence_ms),
            ("max_silence_ms", self.max_silence_ms),
            ("pre_roll_ms", self.pre_roll_ms),
            ("silence_only_ms", self.silence_only_ms),
        ):
            if value < 0:
                msg = f"{name} must be non-negative (got {value})"
                raise ValueError(msg)
        if self.max_silence_ms < self.eot_silence_ms:
            msg = (
                "max_silence_ms must be at least eot_silence_ms "
                f"(got {self.max_silence_ms} < {self.eot_silence_ms})"
            )
            raise ValueError(msg)
        if self.max_detector_audio_s <= 0:
            msg = f"max_detector_audio_s must be positive (got {self.max_detector_audio_s})"
            raise ValueError(msg)


_DEFAULT_CONFIG: Final = EndpointerConfig()


@dataclass(frozen=True, slots=True)
class EndOfTurn:
    """One committed user turn, as decided by the endpointer."""

    turn_audio: NDArray[np.int16]
    speech_start_ns: int
    speech_end_ns: int
    decided_ns: int
    p_complete: float | None
    reason: EndReason
    #: When the last Smart Turn call of this turn started, or ``None`` when no
    #: detector ran (``mode="silence"``).
    detector_start_ns: int | None = None
    #: When that call returned (or failed), or ``None`` when no detector ran.
    detector_end_ns: int | None = None


class Endpointer:
    """Turns a VAD event stream and frames into one decision per user turn.

    The consumer awaits :meth:`next_end_of_turn`; a decision is computed by
    that consumer's coroutine, so no background task outlives it. ``on_frame``
    and ``on_vad`` are synchronous state updates and must be called from the
    same event loop, in stream order (``on_frame`` of a frame before
    ``on_vad`` of an event that frame produced).
    """

    def __init__(
        self,
        detector: TurnDetector | None,
        clock: Clock,
        config: EndpointerConfig = _DEFAULT_CONFIG,
    ) -> None:
        self.detector = detector
        self.clock = clock
        self.config = config
        #: When to ask the detector, and what its answer has to reach.
        self._questions = [(config.eot_silence_ms * _NS_PER_MS, config.p_complete_threshold)]
        if config.eot_recheck_ms:
            # After a short line the detector is often unsure at first and sure
            # a moment later. Asked only once, such a line waits for the cap.
            self._questions = [
                (config.eot_silence_ms * _NS_PER_MS, config.p_complete_first),
                (config.eot_recheck_ms * _NS_PER_MS, config.p_complete_threshold),
            ]
        self._max_silence_ns = config.max_silence_ms * _NS_PER_MS
        self._silence_only_ns = config.silence_only_ms * _NS_PER_MS
        self._pre_roll_limit_samples = SAMPLE_RATE * config.pre_roll_ms // 1000
        self._max_turn_samples = SAMPLE_RATE * MAX_TURN_MS // 1000
        self._detector_samples = int(config.max_detector_audio_s * SAMPLE_RATE)
        self._pre_roll: list[AudioFrame] = []
        self._pre_roll_samples = 0
        self._turn_frames: list[AudioFrame] = []
        self._turn_samples = 0
        self._dropped_turn_samples = 0
        self._in_turn = False
        self._speech_start_ns: int | None = None
        self._last_speech_end_ns: int | None = None
        self._detector_start_ns: int | None = None
        self._detector_end_ns: int | None = None
        self._revision = 0
        self._changed = asyncio.Event()

    # -- state updates -------------------------------------------------------

    def on_frame(self, frame: AudioFrame) -> None:
        """Consume one inbound 16 kHz frame, in order."""
        if frame.sample_rate != SAMPLE_RATE:
            msg = f"Endpointer consumes {SAMPLE_RATE} Hz frames (got {frame.sample_rate})"
            raise ValueError(msg)
        self._pre_roll.append(frame)
        self._pre_roll_samples += len(frame.pcm)
        while self._pre_roll_samples > self._pre_roll_limit_samples and len(self._pre_roll) > 1:
            dropped = self._pre_roll.pop(0)
            self._pre_roll_samples -= len(dropped.pcm)
        if self._in_turn:
            self._turn_frames.append(frame)
            self._turn_samples += len(frame.pcm)
            while self._turn_samples > self._max_turn_samples:
                dropped = self._turn_frames.pop(0)
                self._turn_samples -= len(dropped.pcm)
                self._dropped_turn_samples += len(dropped.pcm)

    def on_vad(self, event: VADEvent) -> None:
        """Consume one VAD event, in order (after ``on_frame`` of its frame)."""
        if isinstance(event, SpeechStart):
            if not self._in_turn:
                self._in_turn = True
                self._speech_start_ns = event.t_mono_ns
                self._turn_frames = list(self._pre_roll)
                self._turn_samples = self._pre_roll_samples
                self._detector_start_ns = None
                self._detector_end_ns = None
            self._last_speech_end_ns = None
            self._revision += 1
            self._changed.set()
        elif self._in_turn:
            self._last_speech_end_ns = event.t_mono_ns
            self._revision += 1
            self._changed.set()

    @property
    def in_turn(self) -> bool:
        """True between the first ``SpeechStart`` and the decision."""
        return self._in_turn

    @property
    def dropped_turn_samples(self) -> int:
        """Samples dropped from over-long (> 15 s) turn buffers since ``reset()``."""
        return self._dropped_turn_samples

    def reset(self) -> None:
        """Drop any open turn and pending decision."""
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        self._turn_frames = []
        self._turn_samples = 0
        self._dropped_turn_samples = 0
        self._in_turn = False
        self._speech_start_ns = None
        self._last_speech_end_ns = None
        self._detector_start_ns = None
        self._detector_end_ns = None
        self._revision += 1
        self._changed.set()

    # -- decision ------------------------------------------------------------

    async def next_end_of_turn(self) -> EndOfTurn:
        """Resolve once per committed user turn."""
        while True:
            await self._wait_for_candidate()
            revision = self._revision
            self._changed.clear()
            anchor = cast("int", self._last_speech_end_ns)

            if self.config.mode == "silence":
                if await self._wait_or_change(anchor + self._silence_only_ns, revision):
                    continue
                return self._commit("silence", None, anchor)

            cap = anchor + self._max_silence_ns
            probability: float | None = None
            for silence_ns, threshold in self._questions:
                if await self._wait_or_change(anchor + silence_ns, revision):
                    break
                probability = await self._ask_detector(cap, revision)
                if self._revision != revision:
                    break
                if probability is not None and probability >= threshold:
                    return self._commit("semantic", probability, anchor)
            if self._revision != revision:
                continue
            if self.clock.now_ns() < cap and await self._wait_or_change(cap, revision):
                continue
            if self._revision != revision:
                continue
            return self._commit("cap", probability, anchor)

    async def _wait_for_candidate(self) -> None:
        while not (self._in_turn and self._last_speech_end_ns is not None):
            self._changed.clear()
            if self._in_turn and self._last_speech_end_ns is not None:
                return
            await self._changed.wait()

    async def _wait_or_change(self, deadline_ns: int, revision: int) -> bool:
        """Wait until ``deadline_ns`` or a newer VAD event; True if one arrived."""
        if self._revision != revision:
            return True
        if self.clock.now_ns() >= deadline_ns:
            return False
        sleep_task = asyncio.create_task(self.clock.sleep_until(deadline_ns))
        change_task = asyncio.create_task(self._changed.wait())
        tasks: set[asyncio.Task[object]] = {sleep_task, change_task}
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        if change_task in done:
            return True
        return self._revision != revision

    async def _ask_detector(self, cap_ns: int, revision: int) -> float | None:
        """Run the detector, racing it against the cap and newer VAD events."""
        if self.detector is None or self.clock.now_ns() >= cap_ns:
            if self.clock.now_ns() < cap_ns:
                await self._wait_or_change(cap_ns, revision)
            return None
        audio = self._detector_audio()
        started_ns = self.clock.now_ns()
        detector_task = asyncio.create_task(self.detector.p_complete(audio))
        change_task = asyncio.create_task(self._changed.wait())
        tasks: set[asyncio.Task[object]] = {detector_task, change_task}
        if self.clock.now_ns() < cap_ns:
            sleep_task = asyncio.create_task(self.clock.sleep_until(cap_ns))
            tasks.add(sleep_task)
        else:
            sleep_task = None
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        if change_task in done:
            return None
        finished_ns = self.clock.now_ns()
        # The call started and reached a decision boundary (returned, raised, or
        # was cut at the cap): record it. A call aborted by a newer VAD event is
        # not the turn's last detector timing, because the turn continues.
        self._detector_start_ns = started_ns
        self._detector_end_ns = finished_ns
        if sleep_task is not None and sleep_task in done and detector_task not in done:
            return None
        try:
            return float(detector_task.result())
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("turn detector failed; treating the turn as not complete", exc_info=True)
            return None

    def _commit(self, reason: EndReason, probability: float | None, anchor: int) -> EndOfTurn:
        decision = EndOfTurn(
            turn_audio=self._turn_audio(),
            speech_start_ns=self._speech_start_ns if self._speech_start_ns is not None else 0,
            speech_end_ns=anchor,
            decided_ns=self.clock.now_ns(),
            p_complete=probability,
            reason=reason,
            detector_start_ns=self._detector_start_ns,
            detector_end_ns=self._detector_end_ns,
        )
        self._turn_frames = []
        self._turn_samples = 0
        self._in_turn = False
        self._speech_start_ns = None
        self._last_speech_end_ns = None
        self._detector_start_ns = None
        self._detector_end_ns = None
        self._revision += 1
        self._changed.set()
        return decision

    # -- helpers -------------------------------------------------------------

    def _detector_audio(self) -> NDArray[np.int16]:
        if not self._turn_frames:
            return np.empty(0, dtype=np.int16)
        frame_samples = np.concatenate([np.asarray(frame.pcm) for frame in self._turn_frames])
        return frame_samples[-self._detector_samples :]

    def _turn_audio(self) -> NDArray[np.int16]:
        if not self._turn_frames:
            return np.empty(0, dtype=np.int16)
        return np.concatenate([np.asarray(frame.pcm) for frame in self._turn_frames])
