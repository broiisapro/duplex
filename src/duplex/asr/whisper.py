"""Whisper ASR on MLX (the comparison engine, selected with ``DUPLEX_ASR=whisper``).

Whisper is not a streaming model, so ``WhisperASR`` produces partials by
re-transcribing the last 15 s of the turn at most every ``partial_interval_ms``
of pushed audio, and the one final per turn with a full transcribe of the
turn (≤ ``max_turn_seconds``, the same as for Parakeet). The model
(``mlx-community/whisper-large-v3-turbo``, the registry's ``full`` profile) is
loaded from the registry's local directory on a
:class:`~duplex.models.host.ModelHost` thread at ASR priority.

Frozen :class:`~duplex.core.protocols.ASRStream` semantics: exactly one final
per ``finalize()``, then a reset for the next turn; ``aclose()`` is idempotent.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from duplex.core.clock import Clock, MonotonicClock
from duplex.core.types import ASREvent, AudioFrame, Priority
from duplex.models.host import ModelHost

if TYPE_CHECKING:
    from duplex.models.registry import Registry

__all__ = ["WhisperASR"]

_logger = logging.getLogger("duplex.asr.whisper")

_MODEL_NAME: Final = "whisper-turbo"
_SAMPLE_RATE: Final = 16000
#: Default re-transcription interval: at most one partial per 600 ms of audio.
DEFAULT_PARTIAL_INTERVAL_MS: Final = 600
#: The final covers at most this much of the turn, and keeps the most recent audio.
DEFAULT_MAX_TURN_SECONDS: Final = 45.0
#: A partial covers at most this much, so a long turn doesn't make each one slower.
PARTIAL_WINDOW_SECONDS: Final = 15.0
_EVENT_QUEUE_MAX: Final = 64


class WhisperASR:
    """Re-transcribing Whisper implementing :class:`~duplex.core.protocols.StreamingASR`."""

    def __init__(
        self,
        *,
        registry: Registry | None = None,
        partial_interval_ms: int = DEFAULT_PARTIAL_INTERVAL_MS,
        max_turn_seconds: float = DEFAULT_MAX_TURN_SECONDS,
        clock: Clock | None = None,
        host: ModelHost[Any] | None = None,
    ) -> None:
        if partial_interval_ms <= 0:
            msg = "partial_interval_ms must be positive"
            raise ValueError(msg)
        if registry is None:
            from duplex.models.registry import registry_from_env

            registry = registry_from_env()
        self._registry = registry
        self._interval_ns = partial_interval_ms * 1_000_000
        self._max_turn_samples = int(max_turn_seconds * _SAMPLE_RATE)
        self._clock = clock or MonotonicClock()
        self._host: ModelHost[Any] = (
            host if host is not None else ModelHost("whisper", self._load_model)
        )
        self.opens: list[str] = []

    # -- StreamingASR --------------------------------------------------------

    def open(self, session_id: str) -> _WhisperStream:
        """Open a per-session stream (one caller turn at a time)."""
        self.opens.append(session_id)
        return _WhisperStream(self, session_id)

    async def aclose(self) -> None:
        """Stop the model host thread (idempotent)."""
        await self._host.close()

    # -- host submissions ----------------------------------------------------

    def _load_model(self) -> Any:
        import mlx.core as mx
        from mlx_whisper.load_models import load_model
        from mlx_whisper.transcribe import ModelHolder

        path = str(self._registry.model_path(_MODEL_NAME))
        model = load_model(path, dtype=mx.float16)
        # Let mlx-whisper's module-level holder reuse this copy instead of
        # loading a second one on the first transcribe() call.
        ModelHolder.model = model
        ModelHolder.model_path = path
        return model

    def _transcribe_blocking(self, model: Any, model_path: str, pcm: np.ndarray) -> str:
        import mlx_whisper

        audio = pcm.astype(np.float32) / 32768.0
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=model_path,
            language="en",
            verbose=None,
            condition_on_previous_text=False,
        )
        return str(result["text"]).strip()

    async def _submit[U](self, fn: Any, cancel: Any = None) -> U:
        return await self._host.submit(fn, priority=Priority.ASR, cancel=cancel)


class _WhisperStream:
    """One caller turn at a time of re-transcribing recognition."""

    def __init__(self, engine: WhisperASR, session_id: str) -> None:
        self._engine = engine
        self.session_id = session_id
        self._events: asyncio.Queue[ASREvent | None] = asyncio.Queue(maxsize=_EVENT_QUEUE_MAX)
        self._wake = asyncio.Event()
        self._turn_id = 0
        self._pushed_ns = 0
        self._transcribed_ns = 0
        self._last_frame_ns = 0
        self._last_text = ""
        self._turn_arrays: list[np.ndarray] = []
        self._turn_samples = 0
        self._trimmed = False
        self._worker: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def turn_id(self) -> int:
        return self._turn_id

    # -- ASRStream -----------------------------------------------------------

    async def push(self, frame: AudioFrame) -> None:
        """Buffer one 16 kHz frame and let the worker re-transcribe if due."""
        if frame.sample_rate != _SAMPLE_RATE:
            msg = f"ASR streams consume 16 kHz frames (got {frame.sample_rate})"
            raise ValueError(msg)
        if self._closed:
            return
        self._last_frame_ns = frame.t_mono_ns
        self._pushed_ns += round(frame.duration_ms * 1_000_000)
        if frame.pcm.size:
            self._turn_arrays.append(frame.pcm)
            self._turn_samples += len(frame.pcm)
            self._trim_turn()
        self._ensure_worker()
        if self._pushed_ns - self._transcribed_ns >= self._engine._interval_ns:
            self._wake.set()

    def events(self) -> AsyncIterator[ASREvent]:
        """Yield partials and finals until :meth:`aclose` (single consumer)."""
        return self._events_iter()

    async def finalize(self) -> ASREvent:
        """Full transcribe of the turn's audio, one final, then reset."""
        pcm = np.concatenate(self._turn_arrays) if self._turn_arrays else np.empty(0, np.int16)
        text: str = ""
        if pcm.size:
            text = await self._engine._submit(
                lambda model: self._engine._transcribe_blocking(model, self._model_path, pcm)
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
        self._put_event(None)

    # -- internals -----------------------------------------------------------

    @property
    def _model_path(self) -> str:
        return str(self._engine._registry.model_path(_MODEL_NAME))

    def _ensure_worker(self) -> None:
        if self._worker is None and not self._closed:
            self._worker = asyncio.create_task(self._transcribe_loop())

    async def _transcribe_loop(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            while (
                not self._closed
                and self._pushed_ns - self._transcribed_ns >= self._engine._interval_ns
            ):
                turn = self._turn_id
                pcm = self._recent_audio()
                self._transcribed_ns = self._pushed_ns
                text: str = await self._engine._submit(
                    lambda model, pcm=pcm: self._engine._transcribe_blocking(
                        model, self._model_path, pcm
                    )
                )
                if turn != self._turn_id:
                    break
                self._last_text = text
                self._put_event(
                    ASREvent(
                        kind="partial",
                        text=text,
                        t_mono_ns=self._last_frame_ns,
                        turn_id=turn,
                    )
                )
            if self._pushed_ns - self._transcribed_ns >= self._engine._interval_ns:
                self._wake.set()

    def _recent_audio(self) -> np.ndarray:
        """The last ``PARTIAL_WINDOW_SECONDS`` of the turn."""
        left = int(PARTIAL_WINDOW_SECONDS * _SAMPLE_RATE)
        start = len(self._turn_arrays)
        while start and left >= len(self._turn_arrays[start - 1]):
            start -= 1
            left -= len(self._turn_arrays[start])
        recent = self._turn_arrays[start:]
        return np.concatenate(recent) if recent else np.empty(0, np.int16)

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
        while self._turn_samples > self._engine._max_turn_samples and self._turn_arrays:
            removed = self._turn_arrays.pop(0)
            self._turn_samples -= len(removed)
            if not self._trimmed:
                _logger.info(
                    "whisper stream %s: turn longer than %.1f s; keeping the most recent audio",
                    self.session_id,
                    self._engine._max_turn_samples / _SAMPLE_RATE,
                )
                self._trimmed = True

    def _reset_for_next_turn(self) -> None:
        self._turn_id += 1
        self._pushed_ns = 0
        self._transcribed_ns = 0
        self._turn_arrays = []
        self._turn_samples = 0
        self._trimmed = False
        self._last_text = ""
