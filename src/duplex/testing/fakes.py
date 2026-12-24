"""Deterministic fakes for every core protocol.

The fakes implement the same frozen semantics the contract tests assert, so
the session core can be built and tested entirely against them. Rules they
follow:

* no network, no real models, no files;
* no real time: every delay runs on the injected :class:`~duplex.core.clock.Clock`,
  so a test drives the fake with ``FakeClock.advance`` / ``settle``;
* bounded queues everywhere (never a bare ``asyncio.Queue()``);
* every output is a pure function of the input and the clock.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from duplex.core.cancel import CancelToken
from duplex.core.clock import Clock, MonotonicClock
from duplex.core.events import ClientEvent, ServerEvent
from duplex.core.types import (
    ASREvent,
    AudioFrame,
    Done,
    LLMEvent,
    Message,
    PlaybackStats,
    SpeechEnd,
    SpeechStart,
    ToolError,
    ToolSpec,
    VADEvent,
)

#: Inbound audio queue bound (PRD section 5: 50 frames, dropping the oldest).
INBOUND_QUEUE_FRAMES: Final = 50
#: Outbound playback lookahead bound (PRD section 5: 200 ms).
PLAYBACK_LOOKAHEAD_NS: Final = 200_000_000
#: One 20 ms frame at 24 kHz.
OUTBOUND_FRAME_SAMPLES: Final = 480
#: One 20 ms frame at 16 kHz.
INBOUND_FRAME_SAMPLES: Final = 320
#: Event queues in the fakes stay bounded; tests consume them as they go.
EVENT_QUEUE_MAX: Final = 64
#: The preset voices FakeTTS supports, the same as in ``config/voices.allowlist``.
FAKE_TTS_VOICES: Final[tuple[str, ...]] = (
    "af_heart",
    "ff_siwis",
    "af_bella",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
)


def _is_cancelled(cancel: CancelToken) -> bool:
    """Read the token through a call so static analysis never elides the check."""
    return cancel.is_set


#: FakeTTS tone: a fixed 440 Hz sine at -12 dBFS-ish amplitude, 60 ms per word.
FAKE_TTS_MS_PER_WORD: Final = 60.0
FAKE_TTS_TONE_HZ: Final = 440.0
FAKE_TTS_AMPLITUDE: Final = 8000


@dataclass(frozen=True, slots=True)
class OutboundFrame:
    """A frame accepted by :meth:`FakeTransport.play` with its playback time."""

    frame: AudioFrame
    play_at_ns: int


class FakeTransport:
    """In-memory :class:`~duplex.core.protocols.Transport` for tests.

    Inbound: tests call :meth:`inject_audio` (16 kHz frames) and consume
    :meth:`incoming_audio`; the queue holds :data:`INBOUND_QUEUE_FRAMES` frames
    and drops the oldest, counting drops in :attr:`inbound_dropped_frames`.

    Outbound: :meth:`play` enforces the frozen semantics — it waits on the
    clock while the buffer would exceed the 200 ms lookahead, drops frames
    whose ``turn_id`` is older than the playback epoch (highest ``turn_id``
    seen since ``start()``), and records every accepted frame as an
    :class:`OutboundFrame`. :meth:`clear_playback` synchronously drops frames
    that have not reached their playback time and is idempotent.
    :meth:`playback_stats` reports exact played/dropped/queued sample counts.
    """

    def __init__(self, clock: Clock | None = None) -> None:
        self._clock = clock or MonotonicClock()
        self._inbound: asyncio.Queue[AudioFrame | None] = asyncio.Queue(
            maxsize=INBOUND_QUEUE_FRAMES
        )
        self._client: asyncio.Queue[ClientEvent | None] = asyncio.Queue(maxsize=EVENT_QUEUE_MAX)
        self._sent: list[ServerEvent] = []
        self._accepted: list[OutboundFrame] = []
        self._buffer_end_ns = self._clock.now_ns()
        self._epoch_turn_id: int | None = None
        self._dropped_samples = 0
        self._inbound_dropped = 0
        self._closed = False
        self._started = False

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        """Mark the transport started; idempotent."""
        self._started = True

    async def close(self) -> None:
        """Stop both iterators; idempotent."""
        if self._closed:
            return
        self._closed = True
        self._put_sentinel(self._inbound)
        self._put_sentinel(self._client)

    @property
    def started(self) -> bool:
        return self._started

    # -- inbound -------------------------------------------------------------

    def inject_audio(self, frame: AudioFrame) -> None:
        """Enqueue one inbound 16 kHz frame; drops the oldest when full."""
        if frame.sample_rate != 16000:
            msg = f"inbound frames are 16 kHz (got {frame.sample_rate})"
            raise ValueError(msg)
        try:
            self._inbound.put_nowait(frame)
        except asyncio.QueueFull:
            self._inbound.get_nowait()
            self._inbound_dropped += 1
            self._inbound.put_nowait(frame)

    @property
    def inbound_dropped_frames(self) -> int:
        """How many inbound frames were dropped because the queue was full."""
        return self._inbound_dropped

    def incoming_audio(self) -> AsyncIterator[AudioFrame]:
        """Yield injected caller frames until :meth:`close` (single consumer)."""
        return self._incoming_audio()

    async def _incoming_audio(self) -> AsyncIterator[AudioFrame]:
        while not self._closed or not self._inbound.empty():
            frame = await self._inbound.get()
            if frame is None:
                return
            yield frame

    # -- outbound ------------------------------------------------------------

    async def play(self, frame: AudioFrame) -> None:
        """Publish one 24 kHz 20 ms frame, honouring lookahead and the epoch.

        Awaits on the clock while accepting the frame would put more than
        200 ms of audio ahead of ``clock.now_ns()``. A frame whose ``turn_id``
        is older than the playback epoch is dropped and counted; frames with
        ``turn_id=None`` are always accepted.
        """
        if frame.sample_rate != 24000 or len(frame.pcm) != OUTBOUND_FRAME_SAMPLES:
            msg = (
                "outbound frames are 24 kHz, exactly "
                f"{OUTBOUND_FRAME_SAMPLES} samples (got {frame.sample_rate} Hz, "
                f"{len(frame.pcm)} samples)"
            )
            raise ValueError(msg)
        if (
            frame.turn_id is not None
            and self._epoch_turn_id is not None
            and frame.turn_id < self._epoch_turn_id
        ):
            self._dropped_samples += len(frame.pcm)
            return
        duration_ns = round(OUTBOUND_FRAME_SAMPLES / frame.sample_rate * 1_000_000_000)
        while self._buffer_end_ns + duration_ns - self._clock.now_ns() > PLAYBACK_LOOKAHEAD_NS:
            await self._clock.sleep_until(self._buffer_end_ns + duration_ns - PLAYBACK_LOOKAHEAD_NS)
        play_at_ns = max(self._clock.now_ns(), self._buffer_end_ns)
        self._buffer_end_ns = play_at_ns + duration_ns
        if frame.turn_id is not None:
            if self._epoch_turn_id is None:
                self._epoch_turn_id = frame.turn_id
            else:
                self._epoch_turn_id = max(self._epoch_turn_id, frame.turn_id)
        self._accepted.append(OutboundFrame(frame=frame, play_at_ns=play_at_ns))

    def clear_playback(self) -> None:
        """Drop every frame that has not reached its playback time; idempotent.

        Synchronous, as frozen: frames already played are never recalled, and
        dropped sample counts appear in :meth:`playback_stats`.
        """
        now_ns = self._clock.now_ns()
        kept: list[OutboundFrame] = []
        dropped: list[OutboundFrame] = []
        for outbound in self._accepted:
            (kept if outbound.play_at_ns <= now_ns else dropped).append(outbound)
        self._dropped_samples += sum(len(outbound.frame.pcm) for outbound in dropped)
        self._accepted = kept
        self._buffer_end_ns = now_ns

    def playback_stats(self) -> PlaybackStats:
        """Exact played/queued/dropped sample counts at ``clock.now_ns()``."""
        now_ns = self._clock.now_ns()
        played = sum(
            len(outbound.frame.pcm) for outbound in self._accepted if outbound.play_at_ns <= now_ns
        )
        queued = sum(
            len(outbound.frame.pcm) for outbound in self._accepted if outbound.play_at_ns > now_ns
        )
        return PlaybackStats(
            played_samples=played,
            dropped_samples=self._dropped_samples,
            queued_samples=queued,
        )

    def accepted_frames(self) -> list[OutboundFrame]:
        """Every frame accepted by ``play()``, in acceptance order."""
        return list(self._accepted)

    def played_frames(self) -> list[OutboundFrame]:
        """Accepted frames whose playback time has been reached."""
        now_ns = self._clock.now_ns()
        return [outbound for outbound in self._accepted if outbound.play_at_ns <= now_ns]

    def pending_frames(self) -> list[OutboundFrame]:
        """Accepted frames that are still buffered ahead of the clock."""
        now_ns = self._clock.now_ns()
        return [outbound for outbound in self._accepted if outbound.play_at_ns > now_ns]

    # -- data channel --------------------------------------------------------

    async def send_event(self, event: ServerEvent) -> None:
        """Record one server event (tests read :attr:`sent_events`)."""
        self._sent.append(event)

    @property
    def sent_events(self) -> list[ServerEvent]:
        """Server events sent so far, in order."""
        return list(self._sent)

    def inject_client_event(self, event: ClientEvent) -> None:
        """Enqueue one client event for :meth:`client_events`."""
        self._client.put_nowait(event)

    def client_events(self) -> AsyncIterator[ClientEvent]:
        """Yield injected client events until :meth:`close` (single consumer)."""
        return self._client_events()

    async def _client_events(self) -> AsyncIterator[ClientEvent]:
        while not self._closed or not self._client.empty():
            event = await self._client.get()
            if event is None:
                return
            yield event

    def _put_sentinel(self, queue: asyncio.Queue[Any]) -> None:
        if queue.full():
            queue.get_nowait()
        queue.put_nowait(None)


class FakeVAD:
    """Scripted or energy-threshold :class:`~duplex.core.protocols.VADEngine`.

    Scripted mode (``script``): each entry is ``(call_index, event)`` and the
    event is returned from the ``call_index``-th ``process()`` call (0-based).
    Energy mode (``energy_threshold``): a frame is speech when its peak
    absolute sample is at or above the threshold; ``SpeechStart`` carries the
    first loud frame's time and ``SpeechEnd`` the **last loud frame's time**,
    exactly as the frozen semantics require. ``reset()`` re-arms both modes.
    """

    def __init__(
        self,
        script: Sequence[tuple[int, VADEvent]] | None = None,
        *,
        energy_threshold: int | None = None,
    ) -> None:
        if script is not None and energy_threshold is not None:
            msg = "pass either a script or an energy threshold, not both"
            raise ValueError(msg)
        self._script: dict[int, list[VADEvent]] = {}
        for call_index, event in script or ():
            self._script.setdefault(call_index, []).append(event)
        self._energy_threshold = energy_threshold
        self._call_index = 0
        self._in_speech = False
        self._last_loud_ns: int | None = None

    def process(self, frame: AudioFrame) -> list[VADEvent]:
        """Consume one 16 kHz frame and return the events it triggers."""
        call_index = self._call_index
        self._call_index += 1
        if self._energy_threshold is not None:
            return self._energy_events(frame)
        return list(self._script.get(call_index, ()))

    def reset(self) -> None:
        """Clear all state so a new session starts clean."""
        self._call_index = 0
        self._in_speech = False
        self._last_loud_ns = None

    def _energy_events(self, frame: AudioFrame) -> list[VADEvent]:
        events: list[VADEvent] = []
        if frame.pcm.size == 0:
            loud = False
        else:
            loud = int(np.max(np.abs(frame.pcm.astype(np.int32)))) >= int(
                self._energy_threshold or 0
            )
        if loud:
            if not self._in_speech:
                self._in_speech = True
                events.append(SpeechStart(t_mono_ns=frame.t_mono_ns))
            self._last_loud_ns = frame.t_mono_ns
        elif self._in_speech:
            self._in_speech = False
            events.append(SpeechEnd(t_mono_ns=self._last_loud_ns or frame.t_mono_ns))
        return events


class FakeTurnDetector:
    """Scripted :class:`~duplex.core.protocols.TurnDetector`.

    Returns the given probabilities in order, repeating the last one once the
    script is exhausted, and records every input in :attr:`calls`.
    """

    def __init__(self, probabilities: Sequence[float] = (1.0,)) -> None:
        if not probabilities:
            msg = "at least one probability is required"
            raise ValueError(msg)
        for probability in probabilities:
            if not 0.0 <= probability <= 1.0:
                msg = f"probabilities must be in [0, 1] (got {probability})"
                raise ValueError(msg)
        self._probabilities = list(probabilities)
        self._index = 0
        self.calls: list[NDArray[np.int16] | NDArray[np.float32]] = []

    async def p_complete(self, audio_16k: NDArray[np.int16] | NDArray[np.float32]) -> float:
        """Return the next scripted probability for this call."""
        self.calls.append(audio_16k)
        if self._index < len(self._probabilities):
            value = self._probabilities[self._index]
            self._index += 1
        else:
            value = self._probabilities[-1]
        return value


class FakeASR:
    """Scripted :class:`~duplex.core.protocols.StreamingASR`.

    Each turn finalizes to the next scripted transcript (empty once the script
    is exhausted). Partials appear every ``partial_cadence_ms`` of pushed audio
    and grow through the transcript in three steps. ``finalize_latency_ms``
    runs on the injected clock, so tests stay deterministic. ``languages`` holds
    the language of each transcript; a turn without one reports none.
    """

    def __init__(
        self,
        transcripts: Sequence[str] = ("",),
        *,
        languages: Sequence[str | None] = (),
        partial_cadence_ms: int = 300,
        finalize_latency_ms: int = 0,
        clock: Clock | None = None,
    ) -> None:
        if partial_cadence_ms <= 0:
            msg = f"partial_cadence_ms must be positive (got {partial_cadence_ms})"
            raise ValueError(msg)
        self._transcripts = list(transcripts)
        self._languages = list(languages)
        self._cadence_ns = partial_cadence_ms * 1_000_000
        self._finalize_latency_ns = finalize_latency_ms * 1_000_000
        self._clock = clock or MonotonicClock()
        self.opens: list[str] = []

    def open(self, session_id: str) -> FakeASRStream:
        """Open a stream for ``session_id`` and remember it in :attr:`opens`."""
        self.opens.append(session_id)
        return FakeASRStream(self, session_id)

    def transcript_for(self, turn_id: int) -> str:
        if 0 <= turn_id < len(self._transcripts):
            return self._transcripts[turn_id]
        return ""

    def language_for(self, turn_id: int) -> str | None:
        return self._languages[turn_id] if turn_id < len(self._languages) else None


class FakeASRStream:
    """One session's stream from :class:`FakeASR`."""

    def __init__(self, asr: FakeASR, session_id: str) -> None:
        self._asr = asr
        self.session_id = session_id
        self._events: asyncio.Queue[ASREvent | None] = asyncio.Queue(maxsize=EVENT_QUEUE_MAX)
        self._turn_id = 0
        self._pushed_ns = 0
        self._next_partial_ns = asr._cadence_ns
        self._partials_this_turn = 0
        self._last_frame_ns = 0
        self._closed = False

    @property
    def turn_id(self) -> int:
        return self._turn_id

    async def push(self, frame: AudioFrame) -> None:
        """Consume one 16 kHz frame; emit a partial at the cadence boundary."""
        if frame.sample_rate != 16000:
            msg = f"ASR streams consume 16 kHz frames (got {frame.sample_rate})"
            raise ValueError(msg)
        self._last_frame_ns = frame.t_mono_ns
        self._pushed_ns += round(frame.duration_ms * 1_000_000)
        if self._pushed_ns >= self._next_partial_ns:
            self._next_partial_ns += self._asr._cadence_ns
            text = self._partial_text()
            self._partials_this_turn += 1
            await self._events.put(
                ASREvent(
                    kind="partial",
                    text=text,
                    t_mono_ns=frame.t_mono_ns,
                    turn_id=self._turn_id,
                )
            )

    def events(self) -> AsyncIterator[ASREvent]:
        """Yield partials and finals until :meth:`aclose` (single consumer)."""
        return self._events_iter()

    async def _events_iter(self) -> AsyncIterator[ASREvent]:
        while True:
            event = await self._events.get()
            if event is None:
                return
            yield event

    async def finalize(self) -> ASREvent:
        """Return the one final of this turn and reset for the next turn."""
        if self._asr._finalize_latency_ns > 0:
            await self._asr._clock.sleep(self._asr._finalize_latency_ns / 1_000_000_000)
        text = self._asr.transcript_for(self._turn_id) if self._pushed_ns > 0 else ""
        final = ASREvent(
            kind="final",
            text=text,
            t_mono_ns=self._last_frame_ns,
            turn_id=self._turn_id,
            language=self._asr.language_for(self._turn_id) if text else None,
        )
        await self._events.put(final)
        self._turn_id += 1
        self._pushed_ns = 0
        self._next_partial_ns = self._asr._cadence_ns
        self._partials_this_turn = 0
        return final

    async def aclose(self) -> None:
        """End ``events()``; idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._events.full():
            self._events.get_nowait()
        self._events.put_nowait(None)

    def _partial_text(self) -> str:
        words = self._asr.transcript_for(self._turn_id).split()
        if not words:
            return ""
        step = self._partials_this_turn + 1
        count = math.ceil(len(words) * step / 3)
        return " ".join(words[:count])


class ScriptedProvider:
    """Scripted :class:`~duplex.core.protocols.LLMProvider`.

    ``scripts`` holds one event sequence per ``stream()`` call (the first call
    gets ``scripts[0]``, and so on; after exhaustion a call yields only
    ``Done``). A script that does not end with ``Done`` gets one appended, so
    the frozen "ends with Done unless cancelled" rule always holds.
    ``token_delay_ms`` delays every event on the injected clock; ``cancel`` is
    checked before each event and after each delay, so at most one further
    event can be produced after ``cancel.set()``. Requests are recorded in
    :attr:`requests`.
    """

    name = "scripted"

    def __init__(
        self,
        scripts: Sequence[Sequence[LLMEvent]],
        *,
        token_delay_ms: float = 0.0,
        clock: Clock | None = None,
    ) -> None:
        self._scripts = [list(script) for script in scripts]
        self._clock = clock or MonotonicClock()
        self._token_delay_s = token_delay_ms / 1000.0
        self._call_index = 0
        self.requests: list[tuple[list[Message], list[ToolSpec]]] = []

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]:
        """Record the request and stream the next scripted sequence."""
        self.requests.append((list(messages), list(tools)))
        return self._stream(cancel)

    async def _stream(self, cancel: CancelToken) -> AsyncIterator[LLMEvent]:
        if self._call_index < len(self._scripts):
            events = list(self._scripts[self._call_index])
            self._call_index += 1
        else:
            events = []
        if not events or not isinstance(events[-1], Done):
            events.append(Done(usage={}, finish_reason="stop"))
        for event in events:
            if _is_cancelled(cancel):
                return
            if self._token_delay_s > 0:
                await self._clock.sleep(self._token_delay_s)
            if _is_cancelled(cancel):
                return
            yield event


class FakeTTS:
    """Deterministic :class:`~duplex.core.protocols.TTSEngine`.

    Emits a fixed 440 Hz sine: ``ms_per_word`` (60 ms by default) of audio per
    word, cut into exactly 480-sample 24 kHz frames with the last frame
    zero-padded. ``frame_delay_ms`` delays each frame on the injected clock and
    ``cancel`` is checked between frames. Frames carry ``turn_id=None``; the
    playback pacer tags them with the turn before ``Transport.play``.
    """

    sample_rate = 24000

    def __init__(
        self,
        *,
        frame_delay_ms: float = 0.0,
        ms_per_word: float = FAKE_TTS_MS_PER_WORD,
        tone_hz: float = FAKE_TTS_TONE_HZ,
        amplitude: int = FAKE_TTS_AMPLITUDE,
        clock: Clock | None = None,
    ) -> None:
        self._frame_delay_s = frame_delay_ms / 1000.0
        self._ms_per_word = ms_per_word
        self._tone_hz = tone_hz
        self._amplitude = amplitude
        self._clock = clock or MonotonicClock()

    def voices(self) -> list[str]:
        """The fixed preset voice ids this fake supports."""
        return list(FAKE_TTS_VOICES)

    def synthesize(self, text: str, voice: str, cancel: CancelToken) -> AsyncIterator[AudioFrame]:
        """Stream the deterministic tone for ``text`` in 480-sample frames."""
        if voice not in FAKE_TTS_VOICES:
            msg = f"unknown voice {voice!r}; choose one of {', '.join(FAKE_TTS_VOICES)}"
            raise ValueError(msg)
        return self._synthesize(text, cancel)

    async def _synthesize(self, text: str, cancel: CancelToken) -> AsyncIterator[AudioFrame]:
        words = len(text.split())
        total_samples = round(words * self._ms_per_word * self.sample_rate / 1000.0)
        generated = 0
        while generated < total_samples:
            if _is_cancelled(cancel):
                return
            if self._frame_delay_s > 0:
                await self._clock.sleep(self._frame_delay_s)
                if _is_cancelled(cancel):
                    return
            take = min(OUTBOUND_FRAME_SAMPLES, total_samples - generated)
            pcm = np.zeros(OUTBOUND_FRAME_SAMPLES, dtype=np.int16)
            indices = np.arange(generated, generated + take, dtype=np.float64)
            pcm[:take] = np.round(
                self._amplitude * np.sin(2.0 * np.pi * self._tone_hz * indices / self.sample_rate)
            ).astype(np.int16)
            generated += take
            yield AudioFrame(
                pcm=pcm,
                sample_rate=self.sample_rate,
                t_mono_ns=self._clock.now_ns(),
                turn_id=None,
            )


ToolResult = dict[str, Any] | ToolError


class FakeToolBackend:
    """Scripted :class:`~duplex.core.protocols.ToolBackend`.

    ``results`` maps a tool name to a result dict, a :class:`ToolError`, or a
    sequence of either consumed one per call (the last entry repeats). Unknown
    names raise ``ToolError("unknown_tool", ...)``. Every call is recorded in
    :attr:`calls` as ``(name, args)``.
    """

    def __init__(
        self,
        results: Mapping[str, ToolResult | Sequence[ToolResult]] | None = None,
    ) -> None:
        self._results: dict[str, list[ToolResult]] = {}
        for name, value in (results or {}).items():
            if isinstance(value, (ToolError, dict)):
                self._results[name] = [value]
                continue
            entries = list(value)
            if not entries:
                msg = f"scripted result list for {name!r} is empty"
                raise ValueError(msg)
            self._results[name] = entries
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Return the next scripted result for ``name`` or raise its error."""
        self.calls.append((name, args))
        if name not in self._results:
            raise ToolError("unknown_tool", f"no scripted result for {name!r}")
        entries = self._results[name]
        result = entries[0] if len(entries) == 1 else entries.pop(0)
        if isinstance(result, ToolError):
            raise result
        return result
