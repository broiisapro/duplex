"""The frozen component interfaces (PRD section 9, "Interface contracts").

Names and signatures here are the contract: every fake (``duplex.testing.fakes``),
every real engine and the session core must match them exactly. The docstrings
below are also the contract — they state the frozen semantics from the
architecture draft, and ``tests/contract/`` asserts each of them against every
implementation.

Cross-cutting rules that hold for all of them:

* all audio is ``int16`` mono; inbound is 16 kHz, outbound is 24 kHz, and every
  frame is exactly 20 ms (320 / 480 samples);
* durations come from ``Clock.now_ns()`` (``time.monotonic_ns()``), never
  ``time.time()``;
* outbound frames and LLM/TTS work carry the ``turn_id`` of their turn;
* queues are bounded, and async work runs in structured concurrency
  (``asyncio.TaskGroup``), so cancellation propagates.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from duplex.core.cancel import CancelToken
from duplex.core.events import ClientEvent, ServerEvent
from duplex.core.types import (
    ASREvent,
    AudioFrame,
    LLMEvent,
    Message,
    PlaybackStats,
    ToolSpec,
    VADEvent,
)

__all__ = [
    "ASRStream",
    "LLMProvider",
    "StreamingASR",
    "TTSEngine",
    "ToolBackend",
    "Transport",
    "TurnDetector",
    "VADEngine",
]


class Transport(Protocol):
    """The media/data path between the agent and the caller.

    Implementations: ``LiveKitTransport`` (WebRTC) and ``LoopbackTransport``
    (in-process). Frozen semantics:

    * ``incoming_audio()`` yields caller audio as 16 kHz mono 20 ms
      ``AudioFrame``s (exactly 320 samples), tagged with ``turn_id=None``; it
      is an async iterator owned by the caller, and it stops when the
      transport closes. The internal inbound queue is bounded (50 frames,
      dropping the oldest with a counter).
    * ``play()`` accepts agent audio: 24 kHz, exactly 480 samples (20 ms),
      tagged with the ``turn_id`` of the speaking turn. It **awaits while the
      playback lookahead exceeds 200 ms** (backpressure), and it never raises
      because of cancellation. A frame whose ``turn_id`` is older than the
      transport's current playback epoch is dropped silently and counted in
      ``playback_stats().dropped_samples``; ``turn_id=None`` frames are always
      accepted. The playback epoch is the highest ``turn_id`` seen by
      ``play()`` since ``start()`` (turn ids increase per turn), so stale
      frames of an interrupted turn can never be published after a newer turn
      has begun.
    * ``clear_playback()`` is **synchronous and idempotent**. It drops every
      outbound frame that has not been played yet — including frames already
      handed to any underlying SDK queue — and never recalls audio that has
      already been played. Dropped sample counts are exposed through
      ``playback_stats()`` (the PRD keeps the ``-> None`` signature; the
      counts live in the stats method instead of a return value).
    * ``send_event()`` serialises one :data:`ServerEvent` as JSON to the
      reliable data-channel topic ``duplex.events``; ``client_events()`` yields
      parsed :data:`ClientEvent`s from that topic.
    * ``close()`` is idempotent, stops both iterators and releases media.
    """

    async def start(self) -> None: ...

    def incoming_audio(self) -> AsyncIterator[AudioFrame]: ...

    async def play(self, frame: AudioFrame) -> None: ...

    def clear_playback(self) -> None: ...

    def playback_stats(self) -> PlaybackStats: ...

    async def send_event(self, event: ServerEvent) -> None: ...

    def client_events(self) -> AsyncIterator[ClientEvent]: ...

    async def close(self) -> None: ...


class VADEngine(Protocol):
    """Voice-activity detection over the inbound 16 kHz frame stream.

    ``process()`` is synchronous and consumes exactly one 16 kHz frame; a
    frame may produce zero, one or (on a pathological segment) more events.
    Per the frozen semantics, the ``t_mono_ns`` of a returned
    :class:`~duplex.core.types.SpeechStart`/:class:`~duplex.core.types.SpeechEnd`
    is the capture time of the first/last frame of the speech segment — never
    the detection time (detection delay is measured separately).

    ``reset()`` clears all internal state (probabilities, hangover counters)
    between sessions or after a transport restart.
    """

    def process(self, frame: AudioFrame) -> list[VADEvent]: ...

    def reset(self) -> None: ...


class TurnDetector(Protocol):
    """Semantic end-of-turn probability for one user turn's audio.

    ``p_complete()`` is async because real implementations run on a
    ``ModelHost`` thread. ``audio_16k`` is at most 8 s of mono 16 kHz audio,
    either ``int16`` or ``float32`` in ``[-1, 1]``. The return value is a
    probability in ``[0, 1]``. The decision (threshold, silence windows, hard
    cap) belongs to the endpointer, not to this component.
    """

    async def p_complete(self, audio_16k: NDArray[np.int16] | NDArray[np.float32]) -> float: ...


class StreamingASR(Protocol):
    """Factory for per-session streaming recognizers.

    ``open()`` returns an :class:`ASRStream` dedicated to one session; a
    session owns exactly one stream at a time.
    """

    def open(self, session_id: str) -> ASRStream: ...


class ASRStream(Protocol):
    """One caller turn at a time of streaming recognition.

    Frozen semantics:

    * ``push()`` consumes 16 kHz mono 20 ms frames; it does not block on
      recognition (the engine runs on its own ``ModelHost`` thread) but the
      implementation may apply bounded backpressure.
    * ``events()`` yields :class:`~duplex.core.types.ASREvent`s to a single
      consumer: ``partial`` while speech is in progress and exactly one
      ``final`` per turn. The final's ``t_mono_ns`` is the capture time of the
      last frame pushed before ``finalize()``.
    * ``finalize()`` returns exactly one ``final`` event for the current turn
      and then resets the stream for the next turn; partials observed after
      that belong to the next turn. Calling it with no audio yields a final
      with empty text.
    * ``aclose()`` is idempotent and ends ``events()``.
    """

    async def push(self, frame: AudioFrame) -> None: ...

    def events(self) -> AsyncIterator[ASREvent]: ...

    async def finalize(self) -> ASREvent: ...

    async def aclose(self) -> None: ...


class LLMProvider(Protocol):
    """A streaming chat-completion provider with tool calling.

    ``name`` is the implementation's identifier (for example ``"scripted"``),
    used in traces and health output. ``stream()`` is an async generator that:

    * yields zero or more :class:`~duplex.core.types.TextDelta`s and
      :class:`~duplex.core.types.ToolCallEvent`s, then exactly one
      :class:`~duplex.core.types.Done`` — unless cancelled, in which case it
      stops without ``Done``;
    * honours ``cancel`` within one token: after ``cancel.set()``, at most one
      more event is produced before the generator returns;
    * emits tool calls whose ``args_json`` is always a JSON-parseable string
      (malformed model output is repaired once, then retried, before any
      event is yielded).
    """

    name: str

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        cancel: CancelToken,
    ) -> AsyncIterator[LLMEvent]: ...


class TTSEngine(Protocol):
    """Streaming text-to-speech.

    Frozen semantics:

    * ``sample_rate`` is always 24000.
    * ``voices()`` returns the preset voice ids this engine supports, a subset
      of ``config/voices.allowlist``. Only preset voices exist: no code path
      accepts reference audio, by design (FR-1.27).
    * ``synthesize()`` is an async generator yielding mono ``int16``
      :class:`~duplex.core.types.AudioFrame`s at 24 kHz whose length is
      **exactly 480 samples** (20 ms); the last frame of the utterance is
      zero-padded if needed. Each frame carries the current turn id.
    * ``cancel`` is checked between frames: after ``cancel.set()``, at most one
      more frame is yielded before the generator returns.
    """

    sample_rate: int

    def voices(self) -> list[str]: ...

    def synthesize(
        self,
        text: str,
        voice: str,
        cancel: CancelToken,
    ) -> AsyncIterator[AudioFrame]: ...


class ToolBackend(Protocol):
    """The agent's tools (the clinic client in Phase 1).

    ``call()`` receives a tool name and the JSON-decoded arguments; it returns
    a JSON-serialisable result dict. Domain failures (unknown slot, expired
    proposal, …) are raised as :class:`~duplex.core.types.ToolError` with a
    short ``code`` and a readable ``message``; callers assume nothing about
    argument validity beyond JSON parseability.
    """

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]: ...
