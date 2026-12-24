"""The in-process loopback transport: a caller and the agent on one event loop.

``loopback_pair(clock)`` returns a :class:`LoopbackTransport` (the agent's end,
implementing the frozen :class:`~duplex.core.protocols.Transport`) and a
:class:`LoopbackCallerEnd` (the caller's end). Together they are the transport
the eval harness runs when no WebRTC is needed and the transport every
agent-session test can use: no sockets, no Docker, and no wall-clock sleeps when
a :class:`~duplex.core.clock.FakeClock` is injected.

What is faithful to the real transport (and why it matters for the eval):

* **Caller audio** is delivered as 16 kHz mono 20 ms frames, in order, through a
  bounded queue of 50 frames that drops the oldest when the agent falls behind.
  Frames are handed over as soon as the agent reads them: the one-way latency
  option models the network leg on the *agent to caller* side, so inbound
  timestamps stay the caller's capture times (in LiveKit, media that has
  arrived is already in the past as well).
* **Agent audio** is paced on the injected clock, not on hand-off. ``play()``
  schedules a 24 kHz frame at its play time (the first one at
  ``now + one_way_latency_ms``, then back to back); ``received_audio()`` yields
  it with ``t_mono_ns`` set to the clock time the caller can hear it, never
  earlier. Without this, every loopback latency number would be the agent's
  processing time rather than the caller's.
* **Backpressure** is the frozen 200 ms lookahead: ``play()`` awaits on the
  clock while accepting a frame would put more audio ahead of its play time.
* **The playback epoch** is the highest ``turn_id`` seen by ``play()``; older
  frames are dropped and counted, so an interrupted turn can never resurface
  after a newer turn has begun.
* **``clear_playback()``** is synchronous and idempotent. It drops every frame
  whose play time has not arrived yet and keeps audio that is already due,
  exactly like a receiver that stops publishing.
* **Frame accounting** (:meth:`LoopbackTransport.frame_counters`) counts the
  frames accepted by ``play()``, the frames refused by the epoch/closed rules
  and the frames an intentional ``clear_playback()`` removed, for the agent
  server's per-session stats (decision K44).
* **Data-channel events** cross as JSON and are parsed back through the
  pydantic models, so the loopback catches a non-serialisable or malformed
  event the same way the wire would.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Final

from duplex.core.clock import Clock
from duplex.core.events import (
    ClientEvent,
    ServerEvent,
    client_event_from_json,
    server_event_from_json,
)
from duplex.core.types import AudioFrame, PlaybackStats
from duplex.transport.counters import (
    OutboundLedger,
    TransportFrameCounters,
    TurnFrames,
    is_audible,
)

__all__ = [
    "EVENT_QUEUE_MAX",
    "INBOUND_QUEUE_FRAMES",
    "PLAYBACK_LOOKAHEAD_NS",
    "LoopbackCallerEnd",
    "LoopbackTransport",
    "ScheduledFrame",
    "loopback_pair",
]

logger = logging.getLogger(__name__)

#: Inbound audio queue bound: 50 frames of 20 ms (frozen semantics).
INBOUND_QUEUE_FRAMES: Final = 50
#: Outbound playback lookahead: 200 ms (frozen semantics).
PLAYBACK_LOOKAHEAD_NS: Final = 200_000_000
#: One 20 ms frame at 24 kHz.
OUTBOUND_FRAME_SAMPLES: Final = 480
#: One 20 ms frame at 16 kHz.
INBOUND_FRAME_SAMPLES: Final = 320
#: Both data-channel queues stay bounded; a burst is counted, never unbounded.
EVENT_QUEUE_MAX: Final = 256
#: One outbound frame's duration in nanoseconds (20 ms at 24 kHz).
_FRAME_NS: Final = round(OUTBOUND_FRAME_SAMPLES / 24000 * 1_000_000_000)


@dataclass(slots=True)
class ScheduledFrame:
    """One accepted outbound frame and the clock time the caller hears it."""

    frame: AudioFrame
    play_at_ns: int


class LoopbackTransport:
    """The agent's end of :func:`loopback_pair`; implements ``Transport``.

    Test and inspection hooks mirror the in-memory fake so the shared transport
    contract suite can observe both transports the same way:
    :attr:`inbound_dropped_frames`, :attr:`sent_events`,
    :attr:`dropped_events`, :meth:`accepted_frames`, :meth:`played_frames`,
    :meth:`pending_frames`, :meth:`inject_audio` and
    :meth:`inject_client_event`. They are not part of the protocol.
    """

    def __init__(
        self,
        clock: Clock,
        *,
        one_way_latency_ms: float = 0.0,
        session_id: str = "loopback",
    ) -> None:
        if one_way_latency_ms < 0:
            msg = f"one_way_latency_ms must be non-negative (got {one_way_latency_ms})"
            raise ValueError(msg)
        self._clock = clock
        self._session_id = session_id
        self._one_way_ns = round(one_way_latency_ms * 1_000_000)

        self._inbound: asyncio.Queue[AudioFrame | None] = asyncio.Queue(
            maxsize=INBOUND_QUEUE_FRAMES
        )
        self._inbound_dropped = 0
        self._closed = False
        self._closed_event = asyncio.Event()
        self._started = False

        self._outbound: deque[ScheduledFrame] = deque()
        self._outbound_ready = asyncio.Event()
        self._frames = OutboundLedger()
        self._buffer_end_ns = clock.now_ns() + self._one_way_ns
        self._epoch_turn_id: int | None = None
        self._played_samples = 0
        self._dropped_samples = 0

        self._sent: list[ServerEvent] = []
        self._events_out: asyncio.Queue[ServerEvent | None] = asyncio.Queue(maxsize=EVENT_QUEUE_MAX)
        self._dropped_events = 0
        self._client_in: asyncio.Queue[ClientEvent | None] = asyncio.Queue(maxsize=EVENT_QUEUE_MAX)
        self._dropped_client_events = 0

    # -- read-only view ------------------------------------------------------

    @property
    def session_id(self) -> str:
        """The session identity this transport belongs to."""
        return self._session_id

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has run."""
        return self._closed

    @property
    def started(self) -> bool:
        """Whether :meth:`start` has run."""
        return self._started

    def _closing(self) -> bool:
        """Read the close flag through a call so mypy never narrows it across awaits."""
        return self._closed

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        """Mark the transport started; idempotent (there is nothing to connect)."""
        self._started = True

    async def close(self) -> None:
        """Stop both iterators and drop unplayed audio; idempotent."""
        if self._closed:
            return
        self._closed = True
        self._closed_event.set()
        now_ns = self._clock.now_ns()
        self._drop_where(lambda entry: entry.play_at_ns > now_ns, intentional=False)
        self._buffer_end_ns = now_ns
        self._outbound_ready.set()
        _put_sentinel(self._inbound)
        _put_sentinel(self._events_out)
        _put_sentinel(self._client_in)

    # -- inbound -------------------------------------------------------------

    def inject_audio(self, frame: AudioFrame) -> None:
        """Enqueue one inbound 16 kHz 20 ms frame (test hook, like the fake).

        The caller end uses :meth:`LoopbackCallerEnd.send_audio`; this is the
        synchronous equivalent the shared transport contract suite drives.
        """
        self._push_inbound(frame)

    def _push_inbound(self, frame: AudioFrame) -> None:
        _validate_inbound(frame)
        if self._closed:
            return
        if not _put_dropping_oldest(self._inbound, frame):
            self._inbound_dropped += 1

    @property
    def inbound_dropped_frames(self) -> int:
        """Frames dropped because the 50-frame inbound queue was full."""
        return self._inbound_dropped

    def incoming_audio(self) -> AsyncIterator[AudioFrame]:
        """Yield caller frames in order until :meth:`close` (single consumer)."""
        return self._incoming_audio()

    async def _incoming_audio(self) -> AsyncIterator[AudioFrame]:
        while True:
            frame = await self._inbound.get()
            if frame is None:
                return
            yield frame

    # -- outbound ------------------------------------------------------------

    async def play(self, frame: AudioFrame) -> None:
        """Publish one 24 kHz 20 ms frame, honouring lookahead and the epoch.

        Awaits on the injected clock while accepting the frame would put more
        than 200 ms of audio ahead of its play time. A frame whose ``turn_id``
        is older than the playback epoch is dropped silently and counted;
        frames with ``turn_id=None`` are always accepted.
        """
        _validate_outbound(frame)
        if self._closing():
            self._dropped_samples += len(frame.pcm)
            self._frames.dropped()
            return
        if (
            frame.turn_id is not None
            and self._epoch_turn_id is not None
            and frame.turn_id < self._epoch_turn_id
        ):
            self._dropped_samples += len(frame.pcm)
            self._frames.dropped()
            return
        while True:
            now_ns = self._clock.now_ns()
            if self._buffer_end_ns + _FRAME_NS - now_ns <= PLAYBACK_LOOKAHEAD_NS:
                break
            await self._clock.sleep_until(self._buffer_end_ns + _FRAME_NS - PLAYBACK_LOOKAHEAD_NS)
        if self._closing():
            self._dropped_samples += len(frame.pcm)
            self._frames.dropped()
            return
        play_at_ns = max(self._clock.now_ns(), self._buffer_end_ns)
        self._buffer_end_ns = play_at_ns + _FRAME_NS
        self._frames.accepted(frame.turn_id, audible=is_audible(frame))
        if frame.turn_id is not None:
            self._epoch_turn_id = (
                frame.turn_id
                if self._epoch_turn_id is None
                else max(self._epoch_turn_id, frame.turn_id)
            )
        self._outbound.append(ScheduledFrame(frame=frame, play_at_ns=play_at_ns))
        self._outbound_ready.set()

    def clear_playback(self) -> None:
        """Drop every frame whose play time has not arrived; synchronous and idempotent."""
        now_ns = self._clock.now_ns()
        self._drop_where(lambda entry: entry.play_at_ns > now_ns, intentional=True)
        self._buffer_end_ns = now_ns

    def _drop_where(
        self, predicate: Callable[[ScheduledFrame], bool], *, intentional: bool
    ) -> None:
        """Keep the frames for which ``predicate`` is false; count the rest as dropped."""
        keep: deque[ScheduledFrame] = deque()
        for entry in self._outbound:
            if predicate(entry):
                self._dropped_samples += len(entry.frame.pcm)
                self._frames.removed(entry.frame.turn_id, intentional=intentional)
            else:
                keep.append(entry)
        self._outbound = keep

    def frame_counters(self) -> TransportFrameCounters:
        """Accepted, dropped and cleared outbound frames (decision K44)."""
        return self._frames.snapshot()

    def turn_frames(self) -> tuple[TurnFrames, ...]:
        """The frames of each turn that were handed over and not removed again."""
        return self._frames.turns()

    def playback_stats(self) -> PlaybackStats:
        """Exact played/queued/dropped sample counts at ``clock.now_ns()``."""
        now_ns = self._clock.now_ns()
        due = sum(len(entry.frame.pcm) for entry in self._outbound if entry.play_at_ns <= now_ns)
        queued = sum(len(entry.frame.pcm) for entry in self._outbound if entry.play_at_ns > now_ns)
        return PlaybackStats(
            played_samples=self._played_samples + due,
            dropped_samples=self._dropped_samples,
            queued_samples=queued,
        )

    def accepted_frames(self) -> list[ScheduledFrame]:
        """Every frame accepted by ``play()`` and not yet consumed, in order."""
        return list(self._outbound)

    def played_frames(self) -> list[ScheduledFrame]:
        """Accepted frames whose play time has arrived."""
        now_ns = self._clock.now_ns()
        return [entry for entry in self._outbound if entry.play_at_ns <= now_ns]

    def pending_frames(self) -> list[ScheduledFrame]:
        """Accepted frames still ahead of the clock."""
        now_ns = self._clock.now_ns()
        return [entry for entry in self._outbound if entry.play_at_ns > now_ns]

    def received_audio(self) -> AsyncIterator[AudioFrame]:
        """Yield agent frames at their play time on the clock (caller's view).

        A consumer waiting ahead of the next play time is woken by
        :meth:`close`; with a :class:`~duplex.core.clock.FakeClock` allow the
        event loop a few turns for the iterator to observe the close.
        """
        return self._received_audio()

    async def _received_audio(self) -> AsyncIterator[AudioFrame]:
        while True:
            entry = await self._next_due_frame()
            if entry is None:
                return
            yield AudioFrame(
                pcm=entry.frame.pcm,
                sample_rate=entry.frame.sample_rate,
                t_mono_ns=self._clock.now_ns(),
                turn_id=entry.frame.turn_id,
            )

    async def _next_due_frame(self) -> ScheduledFrame | None:
        while True:
            if not self._outbound:
                if self._closed:
                    return None
                self._outbound_ready.clear()
                if self._outbound or self._closed:
                    continue
                await self._outbound_ready.wait()
                continue
            entry = self._outbound[0]
            if entry.play_at_ns > self._clock.now_ns():
                await self._wait_until_play_time(entry.play_at_ns)
                if self._closed:
                    return None
                continue
            self._outbound.popleft()
            self._played_samples += len(entry.frame.pcm)
            return entry

    async def _wait_until_play_time(self, play_at_ns: int) -> None:
        """Wait for the clock to reach ``play_at_ns`` or for the transport to close."""
        if self._closed:
            return
        sleep_task = asyncio.ensure_future(self._clock.sleep_until(play_at_ns))
        close_task = asyncio.ensure_future(self._closed_event.wait())
        try:
            await asyncio.wait({sleep_task, close_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (sleep_task, close_task):
                if not task.done():
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    # -- data channel --------------------------------------------------------

    async def send_event(self, event: ServerEvent) -> None:
        """Serialise ``event`` as JSON, validate it and deliver it to the caller."""
        payload = event.model_dump_json()
        parsed = server_event_from_json(payload)
        self._sent.append(parsed)
        if self._closed:
            return
        if not _put_dropping_oldest(self._events_out, parsed):
            self._dropped_events += 1

    @property
    def sent_events(self) -> list[ServerEvent]:
        """Server events sent so far, in order (test hook)."""
        return list(self._sent)

    @property
    def dropped_events(self) -> int:
        """Server events dropped because the caller's event queue was full."""
        return self._dropped_events

    @property
    def dropped_client_events(self) -> int:
        """Client events dropped because the agent's queue was full."""
        return self._dropped_client_events

    def events(self) -> AsyncIterator[ServerEvent]:
        """Yield server events until :meth:`close` (single consumer)."""
        return self._events()

    async def _events(self) -> AsyncIterator[ServerEvent]:
        while True:
            event = await self._events_out.get()
            if event is None:
                return
            yield event

    def inject_client_event(self, event: ClientEvent) -> None:
        """Deliver one client event to the agent (test hook, like the fake)."""
        self._receive_client_payload(event.model_dump_json())

    def _receive_client_payload(self, payload: str | bytes) -> None:
        try:
            parsed = client_event_from_json(payload)
        except Exception:
            logger.warning("loopback: dropping an invalid client event payload")
            return
        if self._closed:
            return
        if not _put_dropping_oldest(self._client_in, parsed):
            self._dropped_client_events += 1

    def client_events(self) -> AsyncIterator[ClientEvent]:
        """Yield client events until :meth:`close` (single consumer)."""
        return self._client_events()

    async def _client_events(self) -> AsyncIterator[ClientEvent]:
        while True:
            event = await self._client_in.get()
            if event is None:
                return
            yield event


class LoopbackCallerEnd:
    """The caller's end of :func:`loopback_pair`.

    ``send_audio`` publishes 16 kHz 20 ms frames to the agent;
    ``received_audio`` yields the agent's 24 kHz frames at their play time;
    ``events`` yields the agent's data-channel events; ``send_event`` posts a
    client event. The ``*_nowait`` variants are synchronous aliases for tests
    and the eval driver's frame pump.
    """

    def __init__(self, transport: LoopbackTransport) -> None:
        self._transport = transport

    @property
    def transport(self) -> LoopbackTransport:
        """The paired agent transport (for assertions that need its stats)."""
        return self._transport

    async def send_audio(self, frame: AudioFrame) -> None:
        """Publish one 16 kHz 20 ms caller frame to the agent."""
        self._transport._push_inbound(frame)

    def send_audio_nowait(self, frame: AudioFrame) -> None:
        """Synchronous form of :meth:`send_audio` (no awaits inside)."""
        self._transport._push_inbound(frame)

    def received_audio(self) -> AsyncIterator[AudioFrame]:
        """Yield the agent's frames at their play time (single consumer)."""
        return self._transport.received_audio()

    def events(self) -> AsyncIterator[ServerEvent]:
        """Yield the agent's data-channel events (single consumer)."""
        return self._transport.events()

    async def send_event(self, event: ClientEvent) -> None:
        """Publish one client event to the agent."""
        self.send_event_nowait(event)

    def send_event_nowait(self, event: ClientEvent) -> None:
        """Synchronous form of :meth:`send_event`."""
        self._transport._receive_client_payload(event.model_dump_json())

    async def close(self) -> None:
        """Hang up: close the paired transport (idempotent)."""
        await self._transport.close()


def loopback_pair(
    clock: Clock,
    *,
    one_way_latency_ms: float = 0.0,
    session_id: str = "loopback",
) -> tuple[LoopbackTransport, LoopbackCallerEnd]:
    """Build an agent transport and its caller end on ``clock``."""
    transport = LoopbackTransport(
        clock, one_way_latency_ms=one_way_latency_ms, session_id=session_id
    )
    return transport, LoopbackCallerEnd(transport)


def _put_dropping_oldest[T](queue: asyncio.Queue[T | None], item: T) -> bool:
    """Put ``item``; returns False when the oldest entry had to be dropped."""
    try:
        queue.put_nowait(item)
        return True
    except asyncio.QueueFull:
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
        queue.put_nowait(item)
        return False


def _put_sentinel(queue: asyncio.Queue[Any]) -> None:
    if queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with contextlib.suppress(asyncio.QueueFull):
        queue.put_nowait(None)


def _validate_inbound(frame: AudioFrame) -> None:
    if frame.sample_rate != 16000:
        msg = f"inbound frames are 16 kHz (got {frame.sample_rate})"
        raise ValueError(msg)
    if len(frame.pcm) != INBOUND_FRAME_SAMPLES:
        msg = f"inbound frames are exactly {INBOUND_FRAME_SAMPLES} samples (got {len(frame.pcm)})"
        raise ValueError(msg)


def _validate_outbound(frame: AudioFrame) -> None:
    if frame.sample_rate != 24000:
        msg = f"outbound frames are 24 kHz (got {frame.sample_rate})"
        raise ValueError(msg)
    if len(frame.pcm) != OUTBOUND_FRAME_SAMPLES:
        msg = f"outbound frames are exactly {OUTBOUND_FRAME_SAMPLES} samples (got {len(frame.pcm)})"
        raise ValueError(msg)
