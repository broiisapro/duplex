"""The WebRTC transport: a LiveKit participant that speaks and listens for Duplex.

One :class:`LiveKitTransport` is the agent's end of one call. On :meth:`start`
it connects to the self-hosted LiveKit server, publishes a 24 kHz mono agent
track and registers for the caller's audio and data-channel events. The caller
end is whatever joins the same room (the browser client or the eval harness's
Python caller).

SDK facts this module relies on (measured with the scripts in ``spikes/livekit``):

* ``rtc.AudioStream.from_track(track, sample_rate=16000, num_channels=1,
  frame_size_ms=20, capacity=N)`` delivers exactly 320-sample 16 kHz frames.
  ``capacity`` must be set explicitly; the SDK default (0) is an unbounded
  drop-oldest ring.
* ``rtc.AudioSource(24000, 1, queue_size_ms=100)`` keeps the SDK queue short
  because Duplex's own pacer owns the lookahead. ``capture_frame`` paces at
  real time once that queue is full; ``clear_queue()`` empties it
  synchronously.
* livekit 1.1.21 dispatches room events by name (``track_subscribed``,
  ``track_unsubscribed``, ``data_received``, ``disconnected``) and hands
  ``data_received`` a ``DataPacket`` object, not the old positional payload.

Everything that can be decided from the injected clock is: the inbound frame
timestamp is the local monotonic time at receipt, and outbound playout is
scheduled at ``max(now, buffer end)`` with the fixed 200 ms lookahead. The SDK
queue is never allowed to grow beyond 100 ms.

Frame accounting (:meth:`LiveKitTransport.frame_counters`) counts the frames
accepted by the audio source, the frames refused by the epoch/closed rules and
the frames an intentional ``clear_playback()`` removed, for the agent server's
per-session stats.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import Any, Final

import livekit.rtc as rtc
import numpy as np
from livekit.rtc.participant import PublishDataError

from duplex.core.clock import Clock
from duplex.core.events import (
    ClientEvent,
    ServerEvent,
    client_event_from_json,
)
from duplex.core.types import AudioFrame, PlaybackStats
from duplex.transport.counters import (
    OutboundLedger,
    TransportFrameCounters,
    TurnFrames,
    is_audible,
)

__all__ = [
    "EVENTS_TOPIC",
    "INBOUND_QUEUE_FRAMES",
    "OUTBOUND_FRAME_SAMPLES",
    "PLAYBACK_LOOKAHEAD_NS",
    "LiveKitTransport",
    "load_library",
]

logger = logging.getLogger(__name__)


def load_library() -> None:
    """Load LiveKit's native library now instead of during the first call.

    The SDK loads it with the first object that needs it. That blocks the event
    loop for 0.1 s or more, so every call that is running loses sound.
    """
    rtc.AudioResampler(48_000, 24_000)


#: How long the process waits for the SDK's last callbacks when it exits.
_EXIT_GRACE_S: Final = 0.2
#: How long after a failed message the SDK may take to say that the room is gone.
_GONE_WITHIN_S: Final = 1.0


def _let_sdk_callbacks_finish() -> None:
    """Keep the interpreter alive until the SDK's native threads have left Python.

    A native thread that wants the interpreter lock once Python has started to
    shut down is ended on the spot. On Linux that unwinds through the SDK's Rust
    frames, which aborts the process (exit code 134) after all work was done.
    Exit hooks run last in, first out. The SDK adds its own, which stops new
    callbacks, when it is first used and so after this module is imported. This
    one therefore runs after it, with only running callbacks left to wait for.
    """
    # A second Ctrl-C would only print a traceback after everything is done.
    with contextlib.suppress(KeyboardInterrupt):
        time.sleep(_EXIT_GRACE_S)


atexit.register(_let_sdk_callbacks_finish)

#: Reliable data-channel topic carrying the agent's server events.
EVENTS_TOPIC: Final = "duplex.events"
#: Inbound audio queue bound: 50 frames of 20 ms, as ``Transport`` requires.
INBOUND_QUEUE_FRAMES: Final = 50
#: Outbound playback lookahead: 200 ms, as ``Transport`` requires.
PLAYBACK_LOOKAHEAD_NS: Final = 200_000_000
#: One 20 ms frame at 24 kHz.
OUTBOUND_FRAME_SAMPLES: Final = 480
#: One 20 ms frame at 16 kHz.
INBOUND_FRAME_SAMPLES: Final = 320
#: The SDK audio queue stays short: Duplex's pacer owns the lookahead.
SDK_QUEUE_MS: Final = 100
#: Client-to-agent events are bounded like the loopback's.
CLIENT_QUEUE_MAX: Final = 256
#: One outbound frame's duration in nanoseconds (20 ms at 24 kHz).
_FRAME_NS: Final = round(OUTBOUND_FRAME_SAMPLES / 24000 * 1_000_000_000)
#: Inbound sample rate the stream is configured for.
_INBOUND_RATE: Final = 16000
#: Outbound sample rate the agent publishes.
_OUTBOUND_RATE: Final = 24000


def core_frame_from_sdk(frame: rtc.AudioFrame, t_mono_ns: int) -> AudioFrame:
    """Convert one SDK 16 kHz mono frame to a core :class:`AudioFrame`.

    ``frame.data`` is a writable memory view over the SDK buffer, so the samples
    are copied: the buffer is recycled as soon as the stream advances.
    """
    pcm = np.frombuffer(frame.data, dtype=np.int16, count=frame.samples_per_channel).copy()
    return AudioFrame(pcm=pcm, sample_rate=frame.sample_rate, t_mono_ns=t_mono_ns, turn_id=None)


def sdk_frame_from_core(frame: AudioFrame) -> rtc.AudioFrame:
    """Copy one core 24 kHz mono frame into a new SDK ``AudioFrame``."""
    sdk_frame = rtc.AudioFrame.create(_OUTBOUND_RATE, 1, len(frame.pcm))
    np.frombuffer(sdk_frame.data, dtype=np.int16)[:] = frame.pcm
    return sdk_frame


class LiveKitTransport:
    """The agent's LiveKit participant for one session; implements ``Transport``.

    ``url`` is the room's WebSocket URL (``ws://127.0.0.1:<signal port>``) and
    ``token`` is minted for ``identity`` with room-join, publish and subscribe
    grants. The agent joins on :meth:`start`; the caller may join before or
    after it.
    """

    def __init__(self, url: str, token: str, *, identity: str, clock: Clock) -> None:
        if not url:
            msg = "LiveKitTransport needs a non-empty LiveKit URL"
            raise ValueError(msg)
        if not token:
            msg = "LiveKitTransport needs a non-empty access token"
            raise ValueError(msg)
        self._url = url
        self._token = token
        self._identity = identity
        self._clock = clock

        self._room: rtc.Room | None = None
        self._source: rtc.AudioSource | None = None
        self._track: rtc.LocalAudioTrack | None = None
        self._audio_stream: rtc.AudioStream | None = None
        self._reader_task: asyncio.Task[None] | None = None

        self._inbound: asyncio.Queue[AudioFrame | None] = asyncio.Queue(
            maxsize=INBOUND_QUEUE_FRAMES
        )
        self._inbound_dropped = 0
        self._client_in: asyncio.Queue[ClientEvent | None] = asyncio.Queue(maxsize=CLIENT_QUEUE_MAX)
        self._dropped_client_events = 0

        # (play_at_ns, samples, turn_id)
        self._outbound: deque[tuple[int, int, int | None]] = deque()
        self._buffer_end_ns = clock.now_ns()
        self._epoch_turn_id: int | None = None
        self._generation = 0
        self._played_samples = 0
        self._dropped_samples = 0
        self._frames = OutboundLedger()
        self._sent_events = 0

        self._started = False
        self._closed = False
        self._disconnected = False
        self._inbound_finished = False
        self._closed_event = asyncio.Event()
        #: Set when the caller has left or the room is lost, even if nobody reads
        #: ``incoming_audio()`` any more.
        self.caller_left = asyncio.Event()
        #: Set once this side has lost the room, which ``caller_left`` alone doesn't say.
        self._gone = asyncio.Event()

    # -- read-only view ------------------------------------------------------

    @property
    def identity(self) -> str:
        """The participant identity this transport joins with."""
        return self._identity

    @property
    def url(self) -> str:
        """The LiveKit room URL."""
        return self._url

    @property
    def room(self) -> rtc.Room | None:
        """The connected SDK room, or ``None`` before :meth:`start`."""
        return self._room

    @property
    def started(self) -> bool:
        """Whether :meth:`start` has connected and published."""
        return self._started

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has run."""
        return self._closed

    @property
    def sent_events(self) -> int:
        """How many server events were published on the data channel."""
        return self._sent_events

    @property
    def inbound_dropped_frames(self) -> int:
        """Frames dropped because the inbound queue was full."""
        return self._inbound_dropped

    @property
    def caller_audio_connected(self) -> bool:
        """Whether the caller's microphone track is being received.

        Useful for callers and tests that must not start speaking before the
        agent subscribes (the first second of audio is otherwise lost).
        """
        return self._audio_stream is not None

    def _closing(self) -> bool:
        """Read the close flag through a call so mypy never narrows it across awaits."""
        return self._closed

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        """Connect, publish the agent track and subscribe to the caller; idempotent."""
        if self._closed:
            msg = "LiveKitTransport is closed"
            raise RuntimeError(msg)
        if self._started:
            return
        loop = asyncio.get_running_loop()
        room = rtc.Room(loop)
        room.on("track_subscribed", self._on_track_subscribed)
        room.on("track_unsubscribed", self._on_track_unsubscribed)
        room.on("participant_disconnected", self._on_participant_disconnected)
        room.on("data_received", self._on_data_received)
        room.on("disconnected", self._on_disconnected)
        self._room = room
        await room.connect(self._url, self._token)

        source = rtc.AudioSource(_OUTBOUND_RATE, 1, queue_size_ms=SDK_QUEUE_MS, loop=loop)
        # In a thread: with several calls running it can block for 0.2 s, and that
        # is all the sound the other calls have buffered.
        track = await asyncio.to_thread(
            rtc.LocalAudioTrack.create_audio_track, "duplex-agent", source
        )
        options = rtc.TrackPublishOptions()
        options.source = rtc.TrackSource.SOURCE_MICROPHONE
        await room.local_participant.publish_track(track, options)
        self._source = source
        self._track = track
        self._buffer_end_ns = self._clock.now_ns()
        self._started = True
        logger.info(
            "livekit: %s joined room %s (%d participant(s))",
            self._identity,
            room.name,
            room.num_participants,
        )

    async def close(self) -> None:
        """Disconnect, stop every task and release media; idempotent."""
        if self._closed:
            return
        self._closed = True
        self._closed_event.set()
        self._buffer_end_ns = self._clock.now_ns()
        self._drop_playout(lambda play_at_ns: play_at_ns > self._clock.now_ns(), intentional=False)
        _put_sentinel(self._inbound)
        _put_sentinel(self._client_in)

        stream = self._audio_stream
        self._audio_stream = None
        if stream is not None:
            with contextlib.suppress(Exception):
                await stream.aclose()
        task = self._reader_task
        self._reader_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

        source = self._source
        self._source = None
        if source is not None:
            with contextlib.suppress(Exception):
                source.clear_queue()
            with contextlib.suppress(Exception):
                await source.aclose()

        room = self._room
        self._room = None
        if room is not None:
            with contextlib.suppress(Exception):
                await room.disconnect()
        # Last, because the room still uses it. The session can stay in memory for
        # a while after the call, and the track would keep three files open.
        self._track = None

    # -- inbound -------------------------------------------------------------

    def _on_track_subscribed(
        self,
        track: rtc.Track,
        _publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        """Start one 16 kHz stream for the caller's microphone track."""
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        if self._closed:
            return
        if self._audio_stream is not None:
            logger.info("livekit: ignoring a second caller audio track (%s)", participant.identity)
            return
        stream = rtc.AudioStream.from_track(
            track=track,
            sample_rate=_INBOUND_RATE,
            num_channels=1,
            frame_size_ms=20,
            capacity=INBOUND_QUEUE_FRAMES,
        )
        self._audio_stream = stream
        self._reader_task = asyncio.create_task(
            self._read_audio(stream), name="duplex-livekit-reader"
        )
        logger.info("livekit: subscribed to %s's microphone", participant.identity)

    def _on_track_unsubscribed(
        self,
        track: rtc.Track,
        _publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        """The caller's track ended: end ``incoming_audio`` for the session."""
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        logger.info("livekit: %s's microphone ended", participant.identity)
        self._finish_inbound()

    async def _read_audio(self, stream: rtc.AudioStream) -> None:
        """Move SDK frames into the bounded inbound queue."""
        try:
            async for event in stream:
                if self._closing():
                    return
                frame = event.frame
                if (
                    frame.sample_rate != _INBOUND_RATE
                    or frame.samples_per_channel != INBOUND_FRAME_SAMPLES
                ):
                    logger.warning(
                        "livekit: dropping a %d Hz/%d-sample inbound frame",
                        frame.sample_rate,
                        frame.samples_per_channel,
                    )
                    continue
                core = core_frame_from_sdk(frame, self._clock.now_ns())
                if not _put_dropping_oldest(self._inbound, core):
                    self._inbound_dropped += 1
        except asyncio.CancelledError:
            raise
        except Exception:  # pragma: no cover - the SDK closing under us
            logger.exception("livekit: inbound audio stream failed")
        finally:
            self._finish_inbound()

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        """The caller left the room (the SDK does not emit track_unsubscribed for it)."""
        # Not who: a phone caller's identity can be traced back to their number.
        logger.info("livekit: the caller left the room")
        self._finish_inbound()

    def _finish_inbound(self) -> None:
        if self._closed or self._inbound_finished:
            return
        self._inbound_finished = True
        self.caller_left.set()
        _put_sentinel(self._inbound)

    def incoming_audio(self) -> AsyncIterator[AudioFrame]:
        """Yield the caller's 16 kHz frames until the call ends (single consumer)."""
        return self._incoming_audio()

    async def _incoming_audio(self) -> AsyncIterator[AudioFrame]:
        while True:
            frame = await self._inbound.get()
            if frame is None:
                return
            yield frame

    # -- outbound ------------------------------------------------------------

    async def play(self, frame: AudioFrame) -> None:
        """Publish one 24 kHz 20 ms frame with 200 ms lookahead and epoch drops."""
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
        generation = self._generation
        while True:
            now_ns = self._clock.now_ns()
            if self._buffer_end_ns + _FRAME_NS - now_ns <= PLAYBACK_LOOKAHEAD_NS:
                break
            await self._clock.sleep_until(self._buffer_end_ns + _FRAME_NS - PLAYBACK_LOOKAHEAD_NS)
        if self._closing():
            self._dropped_samples += len(frame.pcm)
            self._frames.dropped()
            return
        if self._generation != generation:
            # A ``clear_playback()`` ran while this frame waited for the
            # lookahead window: the barge-in cleared it deliberately.
            self._dropped_samples += len(frame.pcm)
            self._frames.refused_by_clear()
            return
        source = self._source
        if source is None:  # pragma: no cover - only before start or after close
            self._dropped_samples += len(frame.pcm)
            self._frames.dropped()
            return
        play_at_ns = max(self._clock.now_ns(), self._buffer_end_ns)
        self._buffer_end_ns = play_at_ns + _FRAME_NS
        try:
            await source.capture_frame(sdk_frame_from_core(frame))
        except Exception:
            if self._closing():
                self._dropped_samples += len(frame.pcm)
                self._frames.dropped()
                return
            raise
        self._frames.accepted(frame.turn_id, audible=is_audible(frame))
        closing = self._closing()
        if closing or self._generation != generation:
            # The call ended or a clear ran while this frame was the last one in
            # the SDK's queue, and both of them empty that queue.
            self._dropped_samples += len(frame.pcm)
            self._frames.removed(frame.turn_id, intentional=not closing)
        else:
            self._settle_played(self._clock.now_ns())
            self._outbound.append((play_at_ns, len(frame.pcm), frame.turn_id))
        if frame.turn_id is not None:
            self._epoch_turn_id = (
                frame.turn_id
                if self._epoch_turn_id is None
                else max(self._epoch_turn_id, frame.turn_id)
            )

    def clear_playback(self) -> None:
        """Drop every frame not yet played, including the SDK queue; synchronous."""
        self._generation += 1
        now_ns = self._clock.now_ns()
        self._drop_playout(lambda play_at_ns: play_at_ns > now_ns, intentional=True)
        self._buffer_end_ns = now_ns
        source = self._source
        if source is not None:
            with contextlib.suppress(Exception):
                source.clear_queue()

    def _settle_played(self, now_ns: int) -> None:
        """Count the frames whose play time has come and stop keeping them."""
        while self._outbound and self._outbound[0][0] <= now_ns:
            self._played_samples += self._outbound.popleft()[1]

    def _drop_playout(self, predicate: Callable[[int], bool], *, intentional: bool) -> None:
        keep: deque[tuple[int, int, int | None]] = deque()
        for entry in self._outbound:
            if predicate(entry[0]):
                self._dropped_samples += entry[1]
                self._frames.removed(entry[2], intentional=intentional)
            else:
                keep.append(entry)
        self._outbound = keep

    def frame_counters(self) -> TransportFrameCounters:
        """Accepted, dropped and cleared outbound frames."""
        return self._frames.snapshot()

    def turn_frames(self) -> tuple[TurnFrames, ...]:
        """The frames of each turn that were handed over and not removed again."""
        return self._frames.turns()

    def playback_stats(self) -> PlaybackStats:
        """Exact played/queued/dropped sample counts at ``clock.now_ns()``."""
        self._settle_played(self._clock.now_ns())
        queued = sum(samples for _, samples, _ in self._outbound)
        return PlaybackStats(
            played_samples=self._played_samples,
            dropped_samples=self._dropped_samples,
            queued_samples=queued,
        )

    # -- data channel --------------------------------------------------------

    async def send_event(self, event: ServerEvent) -> None:
        """Publish one server event as reliable JSON on ``duplex.events``."""
        payload = event.model_dump_json()
        room = self._room
        if room is None or self._closed:
            logger.debug("livekit: dropping %s after close", event.type)
            return
        try:
            await room.local_participant.publish_data(payload, reliable=True, topic=EVENTS_TOPIC)
        except PublishDataError:
            # The connection can close a moment before the SDK reports it.
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(_GONE_WITHIN_S):
                    await self._gone.wait()
            if not self._gone.is_set():
                raise
            logger.debug("livekit: dropping %s, the room is gone", event.type)
            return
        self._sent_events += 1

    def client_events(self) -> AsyncIterator[ClientEvent]:
        """Yield the caller's data-channel events (single consumer)."""
        return self._client_events()

    async def _client_events(self) -> AsyncIterator[ClientEvent]:
        while True:
            event = await self._client_in.get()
            if event is None:
                return
            yield event

    def _on_data_received(self, packet: rtc.DataPacket) -> None:
        """Parse a ``duplex.events`` packet; invalid payloads are logged and dropped."""
        if packet.topic != EVENTS_TOPIC:
            return
        if self._closed:
            return
        try:
            event = client_event_from_json(packet.data)
        except Exception:
            logger.warning("livekit: dropping an invalid client event payload")
            return
        if not _put_dropping_oldest(self._client_in, event):
            self._dropped_client_events += 1

    # -- connection state ----------------------------------------------------

    def _on_disconnected(self, reason: object = None) -> None:
        """The room dropped: end both iterators; the session then tears down.

        ``close()`` still runs the media teardown; this handler only makes the
        session's loops finish so it can close the call.
        """
        logger.info("livekit: disconnected (%s)", reason)
        if self._closed or self._disconnected:
            return
        self._disconnected = True
        self._gone.set()
        self.caller_left.set()
        _put_sentinel(self._inbound)
        _put_sentinel(self._client_in)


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


def _validate_outbound(frame: AudioFrame) -> None:
    if frame.sample_rate != _OUTBOUND_RATE:
        msg = f"outbound frames are 24 kHz (got {frame.sample_rate})"
        raise ValueError(msg)
    if len(frame.pcm) != OUTBOUND_FRAME_SAMPLES:
        msg = f"outbound frames are exactly {OUTBOUND_FRAME_SAMPLES} samples (got {len(frame.pcm)})"
        raise ValueError(msg)
