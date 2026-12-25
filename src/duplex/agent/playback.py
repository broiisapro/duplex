"""Real-time playback pacer with bounded lookahead and played-text accounting.

The session speaks through one :class:`Playback` per call. It accepts text
chunks as ``(turn_id, chunk_index, text, frames)`` where ``frames`` is the
``TTSEngine.synthesize`` iterator, forwards their frames to
``Transport.play()`` paced on the injected :class:`~duplex.core.clock.Clock`
with at most ``lookahead_ms`` of audio ahead of real time (PRD section 5), and
tracks exactly what the caller heard.

The rule this class guarantees: the transport only drops frames
older than the newest ``turn_id``, so *Playback itself* must guarantee that
after ``cancel(turn_id)`` no frame of that turn is ever passed to ``play()``
again, even while a TTS producer is still yielding. The guarantee is a
cancelled flag checked immediately before every hand-off, plus a transport
``clear_playback()`` for frames already queued.

Bounded queues: at most ``max_chunks`` chunks are registered at once (the PRD's
four-chunk LLM-to-TTS queue). Every frame handed to ``play()`` is paced so no
more than ``lookahead_ms`` of audio sits ahead of real time, and a chunk that
is still waiting behind the head of the line may pre-produce at most one
lookahead window (that is what lets synthesis of chunk ``n+1`` overlap playback
of chunk ``n``). The head chunk is never throttled: its frames feed the
transport pacing directly and are retained so ``resume()`` can replay the
paused chunk from its first frame. ``submit`` returns only when its chunk has
played or was cancelled, so a zero-delay 10 s burst is still throttled to real
time by the transport-visible lookahead.

Played-text accounting (FR-1.13): a chunk that finished playing contributes
its full text; the partially played chunk contributes ``floor(words *
played_samples / total_samples)`` words -- the proportional estimate history
truncation uses. ``total_samples`` is the audio the producer yielded; once a
completed chunk of the session has established the voice's samples per word,
that average is used as the denominator for a partial chunk. When the producer
itself was cut short, the produced prefix is the denominator, so the estimate
can include a word or two of boundary audio that did not play; real engines
generate a chunk ahead of its playback, so this is rare.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import dataclass
from typing import Final, Literal

from duplex.core.clock import Clock
from duplex.core.protocols import Transport
from duplex.core.types import AudioFrame

__all__ = ["ChunkResult", "ChunkStats", "Playback"]

logger = logging.getLogger(__name__)

#: Outbound frames are exactly 480 samples at 24 kHz, so 20 ms of audio.
FRAME_SAMPLES: Final = 480
FRAME_NS: Final = 20_000_000
#: All agent audio is 24 kHz.
SAMPLES_PER_MS: Final = 24
#: Default playback lookahead (PRD section 5).
DEFAULT_LOOKAHEAD_MS: Final = 200
#: Default bound on registered chunks (the LLM-to-TTS chunk queue, PRD section 5).
DEFAULT_MAX_CHUNKS: Final = 4
#: A frame handed to the transport later than this after its play slot is late.
LATE_FRAME_NS: Final = 20_000_000

#: How ``_play_chunk`` ended.
type PlayOutcome = Literal["complete", "cancelled", "closing"]


@dataclass(frozen=True, slots=True)
class ChunkStats:
    """What one submitted chunk did, for tests, metrics and history."""

    turn_id: int
    chunk_index: int
    text: str
    total_samples: int
    played_samples: int
    complete: bool
    cancelled: bool

    @property
    def words(self) -> int:
        """Word count of the chunk text."""
        return len(self.text.split())


@dataclass(frozen=True, slots=True)
class ChunkResult:
    """Returned by :meth:`Playback.submit` when the chunk is done or cancelled."""

    turn_id: int
    chunk_index: int
    text: str
    total_samples: int
    played_samples: int
    complete: bool
    cancelled: bool

    @property
    def played(self) -> bool:
        """Whether the chunk was played in full (the ``agent.text`` flag).

        A chunk for which the voice made no sound wasn't.
        """
        return self.complete and not self.cancelled and self.total_samples > 0


class _Chunk:
    """Mutable bookkeeping for one submitted chunk."""

    __slots__ = (
        "cancelled",
        "complete",
        "failed",
        "finished",
        "first_unrealized",
        "frames",
        "frames_iter",
        "held_permits",
        "holds_slot",
        "index",
        "part_of_reply",
        "produced_ended",
        "realized_samples",
        "schedule",
        "text",
        "total_samples",
        "turn_id",
    )

    def __init__(
        self,
        turn_id: int,
        index: int,
        text: str,
        frames: AsyncIterator[AudioFrame],
        *,
        part_of_reply: bool = True,
    ) -> None:
        self.part_of_reply = part_of_reply
        self.turn_id = turn_id
        self.index = index
        self.text = text
        self.frames_iter = frames
        self.frames: list[AudioFrame] = []
        self.schedule: list[int] = []
        self.produced_ended = False
        self.cancelled = False
        self.complete = False
        #: The voice failed before the end, so the caller didn't hear all of it.
        self.failed = False
        self.realized_samples = 0
        self.total_samples = 0
        self.first_unrealized = 0
        self.held_permits = 0
        self.holds_slot = True
        self.finished = asyncio.Event()


class Playback:
    """Paced, cancellable forwarding of TTS frames to ``Transport.play``.

    Public API: ``submit`` (register a chunk and wait for its audio to play),
    ``pause``/``resume`` (barge-in pause-then-decide), ``cancel(turn_id)``,
    ``played_text(turn_id)``, ``wait_idle()`` and ``aclose()``. All timing is
    on the injected clock; no wall-clock reads.
    """

    def __init__(
        self,
        transport: Transport,
        clock: Clock,
        lookahead_ms: int = DEFAULT_LOOKAHEAD_MS,
        *,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        on_first_frame: Callable[[int], None] | None = None,
        on_frame: Callable[[AudioFrame], None] | None = None,
        on_clear: Callable[[], None] | None = None,
    ) -> None:
        if lookahead_ms <= 0:
            msg = f"lookahead_ms must be positive (got {lookahead_ms})"
            raise ValueError(msg)
        if max_chunks < 1:
            msg = f"max_chunks must be at least 1 (got {max_chunks})"
            raise ValueError(msg)
        self._transport = transport
        self._clock = clock
        self._lookahead_ns = lookahead_ms * 1_000_000
        self._frame_capacity = max(1, math.ceil(self._lookahead_ns / FRAME_NS))
        self._slots = asyncio.Semaphore(max_chunks)
        self._buffered_frames = 0
        self._pending: deque[_Chunk] = deque()
        self._current: _Chunk | None = None
        self._turns: dict[int, list[_Chunk]] = {}
        self._cancelled_turns: set[int] = set()
        self._started_turns: set[int] = set()
        self._buffer_end_ns = clock.now_ns()
        self._paused = False
        self._wake = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._closing = False
        self._runner: asyncio.Task[None] | None = None
        self._on_first_frame = on_first_frame
        #: Told about each frame before the transport gets it, and about every
        #: time the frames the transport still holds are thrown away.
        self._on_frame = on_frame
        self._on_clear = on_clear
        self._completed_samples = 0
        self._completed_words = 0
        #: Counters exposed for tests and the session's metrics.
        self.pauses = 0
        self.resumes = 0
        self.cancels = 0
        self.frames_forwarded = 0
        #: Frames handed over more than ``LATE_FRAME_NS`` after their play slot.
        self.late_frames = 0

    # -- public API ----------------------------------------------------------

    @property
    def lookahead_ms(self) -> int:
        """The pacing lookahead in milliseconds."""
        return self._lookahead_ns // 1_000_000

    @property
    def paused(self) -> bool:
        """Whether playback is paused for the pending barge-in decision."""
        return self._paused

    @property
    def idle(self) -> bool:
        """Whether every submitted chunk is fully played (or cancelled)."""
        return self._idle.is_set()

    @property
    def pending_chunks(self) -> int:
        """Registered chunks that are not the current one and not finished."""
        return len(self._pending)

    async def submit(
        self,
        turn_id: int,
        chunk_index: int,
        text: str,
        frames: AsyncIterator[AudioFrame],
        *,
        part_of_reply: bool = True,
    ) -> ChunkResult:
        """Register one TTS chunk and wait until its audio is played.

        Blocks while ``max_chunks`` other chunks are registered (bounded
        LLM-to-TTS queue). Returns early (``cancelled=True``) when the turn was
        cancelled or playback is closing; a chunk cancelled mid-flight returns
        after the frames already produced were dropped. ``part_of_reply=False``
        plays the chunk in line but leaves it out of :meth:`played_text`.
        """
        self._ensure_runner()
        await self._slots.acquire()
        chunk = _Chunk(turn_id, chunk_index, text, frames, part_of_reply=part_of_reply)
        try:
            if self._closing or turn_id in self._cancelled_turns:
                chunk.cancelled = True
                chunk.finished.set()
                return _result(chunk)
            self._turns.setdefault(turn_id, []).append(chunk)
            self._pending.append(chunk)
            self._idle.clear()
            self._notify()
            await self._pump(chunk)
            if chunk.cancelled:
                return _result(chunk)
            await chunk.finished.wait()
            return _result(chunk)
        finally:
            self._release_slot(chunk)

    def pause(self) -> None:
        """Stop forwarding immediately, clear the transport queue and remember the chunk.

        Idempotent. The paused chunk is replayed from its first frame on
        :meth:`resume`; already played samples are never recalled.
        """
        if self._paused or self._closing:
            return
        self._paused = True
        self.pauses += 1
        self._buffer_end_ns = self._clock.now_ns()
        self._clear_transport()
        current = self._current
        if current is not None:
            for index in range(current.first_unrealized, len(current.schedule)):
                current.schedule[index] = -1
        self._notify()

    def resume(self) -> None:
        """Replay the paused chunk from its start. Idempotent."""
        if not self._paused:
            return
        self._paused = False
        self.resumes += 1
        self._buffer_end_ns = self._clock.now_ns()
        self._notify()

    def cancel(self, turn_id: int) -> None:
        """Drop every chunk of ``turn_id``; no frame of it is played afterwards.

        Synchronous: after this returns, the frame pump and the runner both
        refuse to pass another frame of ``turn_id`` to ``Transport.play()``,
        and queued frames are cleared from the transport. The turn's already
        played samples stay in :meth:`played_text`.
        """
        self._cancelled_turns.add(turn_id)
        self.cancels += 1
        for chunk in self._turns.get(turn_id, ()):
            if not chunk.complete:
                chunk.cancelled = True
                chunk.finished.set()
                # Now, not when its voice job ends, which may be never.
                self._release_slot(chunk)
        self._clear_transport()
        self._buffer_end_ns = self._clock.now_ns()
        self._notify()

    def played_text(self, turn_id: int) -> str:
        """The text the caller heard for ``turn_id`` (FR-1.13 accounting)."""
        chunks = self._turns.get(turn_id)
        if not chunks:
            return ""
        for chunk in chunks:
            self._realize_due(chunk)  # counts are based on play time, not hand-off
        pieces: list[str] = []
        for chunk in chunks:
            words = chunk.text.split()
            if not words or not chunk.part_of_reply:
                continue
            if chunk.complete and not chunk.total_samples:
                continue  # the voice made no sound for it
            if chunk.complete and not chunk.cancelled and not chunk.failed:
                pieces.extend(words)
                continue
            total = chunk.total_samples
            rate = self.samples_per_word()
            if rate is not None:
                # A completed chunk of this session tells us how much audio a
                # word takes in this voice; use the larger of that estimate and
                # the produced samples as the denominator.
                total = max(total, round(rate * len(words)))
            elif chunk.failed:
                break  # nothing tells how much of it was heard
            played = chunk.realized_samples
            if total <= 0:
                break
            played_words = min(len(words), (played * len(words)) // total)
            pieces.extend(words[:played_words])
            break
        return " ".join(pieces)

    def samples_per_word(self) -> float | None:
        """Average audio samples per word over this session's completed chunks."""
        if self._completed_words <= 0:
            return None
        return self._completed_samples / self._completed_words

    def stats(self, turn_id: int) -> list[ChunkStats]:
        """Per-chunk stats for ``turn_id`` in submission order."""
        for chunk in self._turns.get(turn_id, ()):
            self._realize_due(chunk)
        return [
            ChunkStats(
                turn_id=chunk.turn_id,
                chunk_index=chunk.index,
                text=chunk.text,
                total_samples=chunk.total_samples,
                played_samples=chunk.realized_samples,
                complete=chunk.complete,
                cancelled=chunk.cancelled,
            )
            for chunk in self._turns.get(turn_id, ())
        ]

    def heard_ms(self, turn_id: int) -> float:
        """How much of the turn has been played, in milliseconds."""
        return sum(chunk.played_samples for chunk in self.stats(turn_id)) / SAMPLES_PER_MS

    def unheard_ms(self, turn_id: int) -> float | None:
        """How much of the submitted audio is still to be heard.

        ``None`` while a chunk is still being synthesized: the end isn't known.
        """
        left = 0.0
        for chunk in self._turns.get(turn_id, ()):
            if chunk.complete:
                continue
            if not chunk.produced_ended:
                return None
            self._realize_due(chunk)
            if chunk.frames:
                samples = chunk.total_samples - chunk.realized_samples
                left += samples * 1000 / chunk.frames[0].sample_rate
        return left

    def forget(self, turn_id: int) -> None:
        """Drop the statistics of ``turn_id`` (called after history commits it)."""
        self._turns.pop(turn_id, None)
        self._cancelled_turns.discard(turn_id)
        self._started_turns.discard(turn_id)

    async def wait_idle(self) -> None:
        """Wait until every chunk is fully played (or cancelled/dropped)."""
        while True:
            wake = self._wake
            if self._idle.is_set() or self._closing:
                return
            await wake.wait()

    async def aclose(self) -> None:
        """Stop the runner and release every producer. Idempotent."""
        self._closing = True
        for chunks in self._turns.values():
            for chunk in chunks:
                if not chunk.complete:
                    chunk.cancelled = True
                    chunk.finished.set()
                    self._release_permits(chunk)
        self._pending.clear()
        self._current = None
        self._notify()
        runner = self._runner
        self._runner = None
        if runner is not None and not runner.done():
            runner.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await runner
        self._idle.set()

    # -- internal: lifecycle -------------------------------------------------

    def _ensure_runner(self) -> None:
        if self._runner is None or self._runner.done():
            self._runner = asyncio.get_running_loop().create_task(
                self._run(), name="duplex-playback"
            )

    def _clear_transport(self) -> None:
        self._transport.clear_playback()
        if self._on_clear is not None:
            self._on_clear()

    def _notify(self) -> None:
        """Wake every waiter; the event is replaced so no wake-up is lost."""
        self._wake.set()
        self._wake = asyncio.Event()

    async def _sleep_until(self, deadline_ns: int) -> None:
        """Sleep on the clock until ``deadline_ns``, interruptible by a notify."""
        if self._closing or self._clock.now_ns() >= deadline_ns:
            return
        wake = self._wake
        sleep_task = asyncio.ensure_future(self._clock.sleep_until(deadline_ns))
        wake_task = asyncio.ensure_future(wake.wait())
        try:
            await asyncio.wait({sleep_task, wake_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (sleep_task, wake_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(sleep_task, wake_task, return_exceptions=True)

    # -- internal: the runner ------------------------------------------------

    async def _run(self) -> None:
        """Forward pending chunks in order, paced and cancellable."""
        try:
            while not self._closing:
                wake = self._wake
                chunk = self._current
                if chunk is None:
                    chunk = self._take_next()
                    if chunk is None:
                        if not self._idle.is_set():
                            self._idle.set()
                            self._notify()
                        await wake.wait()
                        continue
                    self._current = chunk
                    self._notify()  # a blocked producer of the head may proceed
                if chunk.cancelled:
                    self._drop_chunk(chunk)
                    self._current = None
                    continue
                outcome = await self._play_chunk(chunk)
                if outcome == "cancelled":
                    self._drop_chunk(chunk)
                self._current = None
        finally:
            for chunks in list(self._turns.values()):
                for chunk in chunks:
                    if not chunk.complete and not chunk.cancelled:
                        chunk.cancelled = True
                        chunk.finished.set()
                        self._release_permits(chunk)

    def _take_next(self) -> _Chunk | None:
        while self._pending:
            chunk = self._pending.popleft()
            if chunk.cancelled:
                self._drop_chunk(chunk)
                continue
            return chunk
        return None

    async def _play_chunk(self, chunk: _Chunk) -> PlayOutcome:
        """Play one chunk to completion, replaying it from the start after a pause."""
        schedule_index = 0
        was_paused = False
        #: The real-time slot this frame was scheduled for; decided once per
        #: frame (before any lookahead sleep) so a late wake-up cannot be
        #: mistaken for a new utterance.
        slot_ns: int | None = None
        while not self._closing and not chunk.cancelled and not chunk.complete:
            wake = self._wake
            self._realize_due(chunk)
            if self._paused:
                was_paused = True
                await wake.wait()
                continue
            if was_paused:
                was_paused = False
                schedule_index = 0
                slot_ns = None
                self._buffer_end_ns = self._clock.now_ns()
            if schedule_index >= len(chunk.frames):
                slot_ns = None
                deadline = self._pending_deadline(chunk)
                if chunk.produced_ended:
                    if deadline is not None:
                        await self._sleep_until(deadline)
                        continue
                    self._realize_due(chunk)
                    self._finish_chunk(chunk)
                    return "complete"
                # Production is still running (its pump may be waiting for a
                # buffer permit): wake on the next realization deadline so the
                # permit frees, or immediately when a frame is produced.
                if deadline is not None:
                    await self._sleep_until(deadline)
                else:
                    await wake.wait()
                continue
            # The pacer is what tags every outbound frame with its turn id
            # (engines like Kokoro yield frames that carry no turn of their own).
            frame = _tagged_frame(chunk.frames[schedule_index], chunk.turn_id)
            chunk.frames[schedule_index] = frame
            now = self._clock.now_ns()
            if slot_ns is None:
                slot_ns = self._buffer_end_ns
                if schedule_index == 0 and slot_ns <= now:
                    # The playout schedule has run dry, so this chunk's first
                    # frame opens a new real-time schedule (a pause between
                    # utterances, or the start of the call) instead of missing
                    # a slot that no longer exists.
                    slot_ns = now
                    self._buffer_end_ns = now
            ready_at = slot_ns + FRAME_NS - self._lookahead_ns
            if ready_at > now:
                await self._sleep_until(ready_at)
                continue
            now = self._clock.now_ns()
            if now - slot_ns > LATE_FRAME_NS:
                self.late_frames += 1
            play_at = max(now, slot_ns)
            self._buffer_end_ns = play_at + FRAME_NS
            _set_schedule(chunk, schedule_index, play_at)
            if chunk.turn_id not in self._started_turns:
                self._started_turns.add(chunk.turn_id)
                if self._on_first_frame is not None:
                    self._on_first_frame(chunk.turn_id)
            if self._on_frame is not None:
                self._on_frame(frame)
            await self._transport.play(frame)
            self.frames_forwarded += 1
            slot_ns = None
            schedule_index += 1
        return "cancelled" if chunk.cancelled else "closing"

    def _realize_due(self, chunk: _Chunk) -> None:
        """Count the scheduled frames whose play time has passed as played."""
        now = self._clock.now_ns()
        while chunk.first_unrealized < len(chunk.schedule):
            play_at = chunk.schedule[chunk.first_unrealized]
            if play_at < 0 or play_at > now:
                break
            frame = chunk.frames[chunk.first_unrealized]
            chunk.realized_samples += len(frame.pcm)
            chunk.first_unrealized += 1
            if chunk.held_permits > 0:
                chunk.held_permits -= 1
                self._buffered_frames -= 1
                self._notify()  # a producer waiting for buffer space may proceed

    def _pending_deadline(self, chunk: _Chunk) -> int | None:
        deadline: int | None = None
        for index in range(chunk.first_unrealized, len(chunk.schedule)):
            play_at = chunk.schedule[index]
            if play_at >= 0 and (deadline is None or play_at > deadline):
                deadline = play_at
        return deadline

    def _finish_chunk(self, chunk: _Chunk) -> None:
        chunk.complete = True
        chunk.finished.set()
        words = len(chunk.text.split())
        if words and chunk.total_samples and not chunk.failed:
            self._completed_samples += chunk.total_samples
            self._completed_words += words
        chunk.frames = []
        chunk.schedule = []
        self._notify()

    def _drop_chunk(self, chunk: _Chunk) -> None:
        chunk.cancelled = True
        chunk.finished.set()
        self._release_permits(chunk)
        chunk.frames = []
        chunk.schedule = []
        self._notify()

    def _release_slot(self, chunk: _Chunk) -> None:
        if chunk.holds_slot:
            chunk.holds_slot = False
            self._slots.release()

    def _release_permits(self, chunk: _Chunk) -> None:
        if chunk.held_permits:
            self._buffered_frames -= chunk.held_permits
            chunk.held_permits = 0
            self._notify()

    # -- internal: the producer pump -----------------------------------------

    def _may_produce(self, chunk: _Chunk) -> bool:
        """The head chunk produces freely; others share one lookahead window."""
        return chunk is self._current or self._buffered_frames < self._frame_capacity

    async def _pump(self, chunk: _Chunk) -> None:
        """Pull frames from the producer, bounded by the playback buffer.

        Future chunks (everything after the one being played) may pre-produce
        at most one lookahead window so synthesis of chunk ``n+1`` overlaps
        playback of chunk ``n`` without letting it starve the head chunk's own
        producer (which is never blocked: its frames are consumed as fast as
        the pacing allows and retained for pause/resume replay).
        """
        try:
            async for frame in chunk.frames_iter:
                while not chunk.cancelled and not self._closing and not self._may_produce(chunk):
                    wake = self._wake
                    await wake.wait()
                if chunk.cancelled or self._closing:
                    return
                _validate_frame(frame)
                chunk.frames.append(frame)
                chunk.total_samples += len(frame.pcm)
                chunk.held_permits += 1
                self._buffered_frames += 1
                self._notify()
        except Exception:
            chunk.failed = True
            raise
        finally:
            chunk.produced_ended = True
            with contextlib.suppress(asyncio.CancelledError):
                await _close_frames(chunk.frames_iter)
            self._notify()


def _result(chunk: _Chunk) -> ChunkResult:
    return ChunkResult(
        turn_id=chunk.turn_id,
        chunk_index=chunk.index,
        text=chunk.text,
        total_samples=chunk.total_samples,
        played_samples=chunk.realized_samples,
        complete=chunk.complete,
        cancelled=chunk.cancelled,
    )


def _set_schedule(chunk: _Chunk, index: int, play_at_ns: int) -> None:
    if index < len(chunk.schedule):
        chunk.schedule[index] = play_at_ns
    else:
        chunk.schedule.append(play_at_ns)


async def _close_frames(iterator: AsyncIterator[AudioFrame]) -> None:
    """Close a producer iterator we stopped early; exhausted ones are a no-op."""
    if isinstance(iterator, AsyncGenerator):
        with contextlib.suppress(RuntimeError):
            await iterator.aclose()


def _tagged_frame(frame: AudioFrame, turn_id: int) -> AudioFrame:
    """Return ``frame`` tagged with ``turn_id`` (a copy when it differs)."""
    if frame.turn_id == turn_id:
        return frame
    return AudioFrame(
        pcm=frame.pcm,
        sample_rate=frame.sample_rate,
        t_mono_ns=frame.t_mono_ns,
        turn_id=turn_id,
    )


def _validate_frame(frame: AudioFrame) -> None:
    if frame.sample_rate != 24000 or len(frame.pcm) != FRAME_SAMPLES:
        msg = (
            "playback accepts 24 kHz frames of exactly "
            f"{FRAME_SAMPLES} samples (got {frame.sample_rate} Hz, "
            f"{len(frame.pcm)} samples)"
        )
        raise ValueError(msg)
