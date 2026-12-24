"""Parakeet streaming ASR on MLX (the Phase 1 default engine).

Partials come from ``parakeet-mlx``'s streaming decoder (a small
right context -- the model's local attention cannot finalize a normal-length
turn cheaply), and the **one final per turn** comes from a fresh batch decode
of the turn's buffered audio (WER 0.0 on the fixtures; a batch decode costs
~300 ms where a streaming finalize corrupts the text). The model
(``mlx-community/parakeet-tdt-0.6b-v3``, pinned in ``config/models.lock.toml``)
is loaded from the registry's local directory on a
:class:`~duplex.models.host.ModelHost` thread at ASR priority.

Threading and attention: every MLX call happens in a host submission, and the
streaming decoder's local attention is re-asserted at the start of each
submission while the batch finalize switches the encoder back to full
attention -- the two modes share one model, so each submission sets the mode
it needs (``set_attention_model`` runs on the host thread only, which
serializes every switch).

Frozen :class:`~duplex.core.protocols.ASRStream` semantics: partials at least
every ``partial_cadence_ms`` of pushed audio (each carries ``turn_id``), exactly
one final per ``finalize()``, then a reset for the next turn; turns are capped
at ``max_turn_seconds`` (longer turns keep the most recent audio, logged).

The batch decode gets silence before and after the turn. A live turn starts in
the middle of a sound, because voice detection needs a moment to notice speech,
and the model then drops words or returns no text at all. The silence in front
is what fixes that; silence at the end alone does not.

``parakeet_mlx``/``mlx`` are imported lazily so the module imports on any
platform; only the ``mlx``-marked tests load the model.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from duplex.asr._tdt import greedy_text
from duplex.core.clock import Clock, MonotonicClock
from duplex.core.types import ASREvent, AudioFrame, Priority
from duplex.models.host import ModelHost

if TYPE_CHECKING:
    from duplex.models.registry import Registry

__all__ = ["DEFAULT_PARTIAL_CADENCE_MS", "ParakeetASR"]

_logger = logging.getLogger("duplex.asr.parakeet")

#: Model name in ``config/models.lock.toml``.
_MODEL_NAME: Final = "parakeet"
#: Streaming attention context: 256 encoder frames left, 16 right (~1.28 s).
DEFAULT_CONTEXT: Final[tuple[int, int]] = (256, 16)
#: Audio fed to the streaming decoder per ``add_audio`` call.
DEFAULT_CHUNK_MS: Final = 100
#: A partial is emitted every this many ms of pushed audio.
DEFAULT_PARTIAL_CADENCE_MS: Final = 300
#: The batch finalize decodes at most this much of the turn (PRD).
DEFAULT_MAX_TURN_SECONDS: Final = 15.0
#: Silence decoded before and after a turn. 200 ms in front was enough for every
#: clip tried and 100 ms was not.
DEFAULT_LEAD_PAD_MS: Final = 300
DEFAULT_TAIL_PAD_MS: Final = 300
#: Samples per second of inbound audio.
_SAMPLE_RATE: Final = 16000
#: Bounded queues: decoded-ahead audio chunks and outbound events.
_CHUNK_QUEUE_MAX: Final = 4
_EVENT_QUEUE_MAX: Final = 64


class _AttentionState:
    """The encoder's current attention mode, tracked on the host thread.

    ``set_attention_model`` rebuilds the attention modules of every layer, so
    each mode is built once and swapped in when the streaming and batch paths
    hand the model over. The modules share their weights.
    """

    def __init__(self) -> None:
        self.mode: tuple[str, tuple[int, int]] | None = None
        self.built: dict[tuple[str, tuple[int, int]], tuple[Any, list[Any]]] = {}


class ParakeetASR:
    """Streaming Parakeet implementing :class:`~duplex.core.protocols.StreamingASR`."""

    def __init__(
        self,
        *,
        registry: Registry | None = None,
        context: tuple[int, int] = DEFAULT_CONTEXT,
        chunk_ms: int = DEFAULT_CHUNK_MS,
        partial_cadence_ms: int = DEFAULT_PARTIAL_CADENCE_MS,
        max_turn_seconds: float = DEFAULT_MAX_TURN_SECONDS,
        lead_pad_ms: int = DEFAULT_LEAD_PAD_MS,
        tail_pad_ms: int = DEFAULT_TAIL_PAD_MS,
        clock: Clock | None = None,
        host: ModelHost[Any] | None = None,
    ) -> None:
        if chunk_ms <= 0 or partial_cadence_ms <= 0:
            msg = "chunk_ms and partial_cadence_ms must be positive"
            raise ValueError(msg)
        if lead_pad_ms < 0 or tail_pad_ms < 0:
            msg = "lead_pad_ms and tail_pad_ms must not be negative"
            raise ValueError(msg)
        if registry is None:
            from duplex.models.registry import registry_from_env

            registry = registry_from_env()
        self._registry = registry
        self._context = (int(context[0]), int(context[1]))
        self._chunk_samples = _SAMPLE_RATE * chunk_ms // 1000
        self._cadence_ns = partial_cadence_ms * 1_000_000
        self._max_turn_samples = int(max_turn_seconds * _SAMPLE_RATE)
        self._lead_pad = np.zeros(_SAMPLE_RATE * lead_pad_ms // 1000, dtype=np.int16)
        self._tail_pad = np.zeros(_SAMPLE_RATE * tail_pad_ms // 1000, dtype=np.int16)
        self._clock = clock or MonotonicClock()
        self._attention = _AttentionState()
        self._host: ModelHost[Any] = (
            host if host is not None else ModelHost("parakeet", self._load_model)
        )
        self.opens: list[str] = []

    # -- StreamingASR --------------------------------------------------------

    def open(self, session_id: str) -> _ParakeetStream:
        """Open a per-session stream (one caller turn at a time)."""
        self.opens.append(session_id)
        return _ParakeetStream(self, session_id)

    async def aclose(self) -> None:
        """Stop the model host thread (idempotent)."""
        await self._host.close()

    # -- host submissions ----------------------------------------------------

    def _load_model(self) -> Any:
        from parakeet_mlx import from_pretrained

        # A local path: from_pretrained falls back to the directory when the
        # Hugging Face lookup rejects it, so no download happens at run time.
        return from_pretrained(str(self._registry.model_path(_MODEL_NAME)))

    def _ensure_attention(
        self, model: Any, mode: str, context: tuple[int, int] | None = None
    ) -> None:
        """Set the encoder's attention mode once per mode change (host thread)."""
        state = (mode, context or (0, 0))
        if self._attention.mode == state:
            return
        encoder = model.encoder
        built = self._attention.built.get(state)
        if built is None:
            encoder.set_attention_model(mode, context)
            self._attention.built[state] = (
                encoder.pos_enc,
                [layer.self_attn for layer in encoder.layers],
            )
        else:
            encoder.pos_enc, attentions = built
            for layer, attention in zip(encoder.layers, attentions, strict=True):
                layer.self_attn = attention
        self._attention.mode = state

    def _new_decoder_blocking(self, model: Any) -> Any:
        return model.transcribe_stream(context_size=self._context, depth=1)

    def _decode_blocking(self, decoder: Any, model: Any, chunk: np.ndarray) -> str:
        """Feed one chunk to the streaming decoder; return its current text."""
        import mlx.core as mx

        self._ensure_attention(model, "rel_pos_local_attn", self._context)
        decoder.add_audio(mx.array(chunk))
        return str(decoder.result.text).strip()

    def _transcribe_blocking(self, model: Any, pcm: np.ndarray) -> str:
        """Batch-decode one turn's int16 16 kHz audio; return its text."""
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        self._ensure_attention(model, "rel_pos")
        audio = mx.array(pcm.astype(np.float32) / 32768.0)
        mel = get_logmel(audio, model.preprocessor_config)
        features, lengths = model.encoder(mel)
        mx.eval(features, lengths)
        return greedy_text(model, features, int(lengths[0]))

    async def _submit[U](self, fn: Any, cancel: Any = None) -> U:
        return await self._host.submit(fn, priority=Priority.ASR, cancel=cancel)


class _ParakeetStream:
    """One caller turn at a time of streaming recognition on one model host."""

    def __init__(self, engine: ParakeetASR, session_id: str) -> None:
        self._engine = engine
        self.session_id = session_id
        self._events: asyncio.Queue[ASREvent | None] = asyncio.Queue(maxsize=_EVENT_QUEUE_MAX)
        self._chunks: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize=_CHUNK_QUEUE_MAX)
        self._turn_id = 0
        self._pushed_ns = 0
        self._since_partial_ns = 0
        self._last_frame_ns = 0
        self._last_text = ""
        self._turn_arrays: list[np.ndarray] = []
        self._turn_samples = 0
        self._trimmed = False
        self._pending = np.empty(0, dtype=np.int16)
        self._decoder: Any = None
        self._decoder_turn: int | None = None
        self._worker: asyncio.Task[None] | None = None
        self._closed = False
        self._dropped_chunks = 0

    @property
    def turn_id(self) -> int:
        return self._turn_id

    @property
    def dropped_chunks(self) -> int:
        return self._dropped_chunks

    # -- ASRStream -----------------------------------------------------------

    async def push(self, frame: AudioFrame) -> None:
        """Buffer one 16 kHz frame, feed the decoder and emit partials."""
        if frame.sample_rate != _SAMPLE_RATE:
            msg = f"ASR streams consume 16 kHz frames (got {frame.sample_rate})"
            raise ValueError(msg)
        if self._closed:
            return
        self._last_frame_ns = frame.t_mono_ns
        frame_ns = round(frame.duration_ms * 1_000_000)
        self._pushed_ns += frame_ns
        self._since_partial_ns += frame_ns
        pcm = frame.pcm
        if pcm.size:
            self._turn_arrays.append(pcm)
            self._turn_samples += len(pcm)
            self._trim_turn()
            self._pending = pcm if self._pending.size == 0 else np.concatenate([self._pending, pcm])
        self._ensure_worker()
        chunk_samples = self._engine._chunk_samples
        while self._pending.size >= chunk_samples:
            chunk = self._pending[:chunk_samples]
            self._pending = self._pending[chunk_samples:]
            self._enqueue_chunk(chunk)
        if self._since_partial_ns >= self._engine._cadence_ns:
            self._since_partial_ns -= self._engine._cadence_ns
            self._emit_partial(frame.t_mono_ns)

    def events(self) -> AsyncIterator[ASREvent]:
        """Yield partials and finals until :meth:`aclose` (single consumer)."""
        return self._events_iter()

    async def finalize(self) -> ASREvent:
        """Batch-decode the turn's audio, emit the one final, then reset.

        The final carries the time of the last frame pushed; the silence added
        around the audio doesn't count.
        """
        # Queued streaming chunks of this turn are superseded by the batch
        # decode; drop what has not started so it does not delay the final.
        self._drain_chunks()
        text = ""
        if self._turn_arrays:
            pcm = np.concatenate(
                [self._engine._lead_pad, *self._turn_arrays, self._engine._tail_pad]
            )
            text = await self._engine._submit(
                lambda model: self._engine._transcribe_blocking(model, pcm)
            )
        final = ASREvent(
            kind="final",
            text=text,
            t_mono_ns=self._last_frame_ns,
            turn_id=self._turn_id,
        )
        await self._events.put(final)
        self._reset_for_next_turn()
        return final

    async def aclose(self) -> None:
        """Stop the worker and end ``events()``; idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        self._decoder = None
        self._put_event(None)

    # -- internals -----------------------------------------------------------

    def _ensure_worker(self) -> None:
        if self._worker is None and not self._closed:
            self._worker = asyncio.create_task(self._decode_loop())

    async def _decode_loop(self) -> None:
        while True:
            chunk = await self._chunks.get()
            if chunk is None:
                return
            chunk = self._take_waiting(chunk)
            turn = self._turn_id
            if self._decoder_turn != turn:
                # A new turn starts with a fresh streaming decoder: the old one
                # still holds the previous turn's audio and tokens.
                decoder: Any = await self._engine._submit(self._engine._new_decoder_blocking)
                self._decoder = decoder
                self._decoder_turn = turn
            else:
                decoder = self._decoder
            text: str = await self._engine._submit(
                lambda model, decoder=decoder, chunk=chunk: self._engine._decode_blocking(
                    decoder, model, chunk
                )
            )
            if self._decoder_turn == turn:
                self._last_text = text

    def _take_waiting(self, chunk: np.ndarray) -> np.ndarray:
        """``chunk`` and all audio that arrived while the last step was running.

        A step costs about the same for 100 ms of audio as for 300 ms, so taking
        what piled up lets the decoder catch up instead of losing audio.
        """
        waiting = [chunk]
        while not self._chunks.empty():
            following = self._chunks.get_nowait()
            if following is not None:
                waiting.append(following)
        return np.concatenate(waiting) if len(waiting) > 1 else chunk

    def _enqueue_chunk(self, chunk: np.ndarray) -> None:
        try:
            self._chunks.put_nowait(chunk.astype(np.float32) / 32768.0)
        except asyncio.QueueFull:
            self._chunks.get_nowait()
            self._dropped_chunks += 1
            self._chunks.put_nowait(chunk.astype(np.float32) / 32768.0)

    def _emit_partial(self, t_mono_ns: int) -> None:
        event = ASREvent(
            kind="partial",
            text=self._last_text,
            t_mono_ns=t_mono_ns,
            turn_id=self._turn_id,
        )
        self._put_event(event)

    def _put_event(self, event: ASREvent | None) -> None:
        try:
            self._events.put_nowait(event)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                self._events.get_nowait()
            self._events.put_nowait(event)

    async def _events_iter(self) -> AsyncIterator[ASREvent]:
        while True:
            event = await self._events.get()
            if event is None:
                return
            yield event

    def _trim_turn(self) -> None:
        """Keep the most recent ``max_turn_seconds`` of audio for the final."""
        while self._turn_samples > self._engine._max_turn_samples and self._turn_arrays:
            removed = self._turn_arrays.pop(0)
            self._turn_samples -= len(removed)
            if not self._trimmed:
                _logger.info(
                    "parakeet stream %s: turn longer than %.1f s; keeping the most recent audio",
                    self.session_id,
                    self._engine._max_turn_samples / _SAMPLE_RATE,
                )
                self._trimmed = True

    def _reset_for_next_turn(self) -> None:
        self._turn_id += 1
        self._pushed_ns = 0
        self._since_partial_ns = 0
        self._turn_arrays = []
        self._turn_samples = 0
        self._trimmed = False
        self._pending = np.empty(0, dtype=np.int16)
        self._last_text = ""
        self._decoder = None
        self._decoder_turn = None
        self._drain_chunks()

    def _drain_chunks(self) -> None:
        while not self._chunks.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._chunks.get_nowait()
