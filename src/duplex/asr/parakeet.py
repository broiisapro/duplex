"""Parakeet ASR on MLX (the default engine).

Every transcript is a full decode of the turn's audio so far: a partial for each
``partial_cadence_ms`` of new audio while the caller speaks, and the one final
when the turn ends. At most one partial per stream is decoded at a time, and a
final never waits behind one that hasn't started; one that is running stops at
the next token. The model (``mlx-community/parakeet-tdt-0.6b-v3``, pinned in
``config/models.lock.toml``) is loaded from the registry's local directory on a
:class:`~duplex.models.host.ModelHost` thread, and every MLX call happens there.

A partial's ``t_mono_ns`` is the time of the last frame it covers. If a decode is
still running when the next partial is due, the latest text is repeated. After
``finalize()`` the stream starts the next turn at once, so audio pushed while the
final is being decoded belongs to that next turn. The final covers up to
``max_turn_seconds``; a longer turn keeps its most recent audio, which is logged.
Partials cover the last 15 s, so a long turn doesn't make each of them slower.

Only tokens of the Latin alphabet are used, because the model otherwise writes
some short English sounds in Cyrillic.

The batch decode gets silence before and after the turn. A live turn starts in
the middle of a sound, because voice detection needs a moment to notice speech,
and the model then drops words or returns no text at all. The silence in front
is what fixes that; silence at the end alone does not.

A turn may also stop in the middle of a sentence. The model then made up an ending
in 82 of 2035 recordings of real speakers that were cut off somewhere, 4 % ("Give
me a check for the first time."). Such words are left out.

``parakeet_mlx``/``mlx`` are imported lazily so the module imports on any
platform; only the ``mlx``-marked tests load the model.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from duplex.asr._tdt import FRAME_MS, HUM_BONUS, greedy_text, hum_tokens, latin_tokens
from duplex.asr.language import language_of
from duplex.audio.levels import windowed_dbfs
from duplex.core.cancel import CancelToken
from duplex.core.clock import Clock, MonotonicClock
from duplex.core.types import ASREvent, AudioFrame, Priority
from duplex.models.host import Cancelled, ModelHost

if TYPE_CHECKING:
    from duplex.models.registry import Registry

__all__ = ["DEFAULT_PARTIAL_CADENCE_MS", "ParakeetASR"]

_logger = logging.getLogger("duplex.asr.parakeet")

#: Model name in ``config/models.lock.toml``.
_MODEL_NAME: Final = "parakeet"
#: A partial is due after this many ms of new audio.
DEFAULT_PARTIAL_CADENCE_MS: Final = 300
#: The final decodes at most this much of the turn. With 15 s, callers who talked
#: for longer lost how they began: 28 % word errors on clips over 15 s, now 2 %.
#: On a slow CI Mac 45 s took up to 2.6 s and 60 s up to 6.6 s, which is longer
#: than a session waits for a final.
DEFAULT_MAX_TURN_SECONDS: Final = 45.0
#: A partial decodes at most this much, because one is due every 300 ms.
PARTIAL_WINDOW_SECONDS: Final = 15.0
#: Silence decoded before and after a turn. 200 ms in front was enough for every
#: clip tried and 100 ms was not.
DEFAULT_LEAD_PAD_MS: Final = 300
DEFAULT_TAIL_PAD_MS: Final = 300
#: Silence behind the last sound for a second try, before the tail pad. Of 180
#: clips of one or two words, 2 came out empty with this much, 10 with none and
#: 16 with 1500 ms.
_SILENCE_AFTER_SHORT_WORD_MS: Final = 1000
#: Samples per second of inbound audio.
_SAMPLE_RATE: Final = 16000
_EVENT_QUEUE_MAX: Final = 64


class ParakeetASR:
    """Streaming Parakeet implementing :class:`~duplex.core.protocols.StreamingASR`."""

    def __init__(
        self,
        *,
        registry: Registry | None = None,
        partial_cadence_ms: int = DEFAULT_PARTIAL_CADENCE_MS,
        max_turn_seconds: float = DEFAULT_MAX_TURN_SECONDS,
        lead_pad_ms: int = DEFAULT_LEAD_PAD_MS,
        tail_pad_ms: int = DEFAULT_TAIL_PAD_MS,
        clock: Clock | None = None,
        host: ModelHost[Any] | None = None,
    ) -> None:
        if partial_cadence_ms <= 0:
            msg = "partial_cadence_ms must be positive"
            raise ValueError(msg)
        if lead_pad_ms < 0 or tail_pad_ms < 0:
            msg = "lead_pad_ms and tail_pad_ms must not be negative"
            raise ValueError(msg)
        if registry is None:
            from duplex.models.registry import registry_from_env

            registry = registry_from_env()
        self._registry = registry
        self._cadence_ns = partial_cadence_ms * 1_000_000
        self._max_turn_samples = int(max_turn_seconds * _SAMPLE_RATE)
        self._lead_pad = np.zeros(_SAMPLE_RATE * lead_pad_ms // 1000, dtype=np.int16)
        self._tail_pad = np.zeros(_SAMPLE_RATE * tail_pad_ms // 1000, dtype=np.int16)
        self._clock = clock or MonotonicClock()
        # Built and used on the host thread.
        self._allowed: Any = None
        self._hum_bonus: dict[str, Any] = {}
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

    def _transcribe_blocking(
        self, model: Any, pcm: np.ndarray, stop: Callable[[], bool] | None = None
    ) -> str:
        """Decode int16 16 kHz audio to text; ``stop`` ends the decoding early."""
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        # The silence added at the end is zeros, which a line with sound never has.
        sound_samples = len(np.trim_zeros(pcm, "b"))
        audio = mx.array(pcm.astype(np.float32) / 32768.0)
        mel = get_logmel(audio, model.preprocessor_config)
        features, lengths = model.encoder(mel)
        mx.eval(features, lengths)
        if self._allowed is None:
            self._allowed = mx.array(latin_tokens(model.vocabulary))

        def hum_bonus(said: str) -> Any:
            if said in self._hum_bonus:
                return self._hum_bonus[said]
            tokens = hum_tokens(model.vocabulary, said)
            if not tokens:  # not kept, because callers say no end of other things
                return None
            bonus = np.zeros(len(model.vocabulary), dtype=np.float32)
            bonus[tokens] = HUM_BONUS
            self._hum_bonus[said] = mx.array(bonus)
            return self._hum_bonus[said]

        return greedy_text(
            model,
            features,
            int(lengths[0]),
            allowed=self._allowed,
            hum_bonus=hum_bonus,
            stop=stop,
            last_frame=sound_samples * 1000 // (_SAMPLE_RATE * FRAME_MS),
        )

    async def _decode(
        self, frames: list[np.ndarray], *, partial: bool, cancel: CancelToken | None = None
    ) -> str:
        """Decode one turn's frames, with silence around them, on the host thread."""
        pcm = np.concatenate([self._lead_pad, *frames, self._tail_pad])
        stop = None if cancel is None else lambda: cancel.is_set
        return await self._host.submit(
            lambda model: self._transcribe_blocking(model, pcm, stop),
            # Every caller shares this host. A partial must not go before another
            # caller's final, so it waits one place lower.
            priority=Priority.LLM if partial else Priority.ASR,
            cancel=cancel,
        )


def _with_silence_after(pcm: np.ndarray, silence_ms: int) -> np.ndarray | None:
    """The turn with ``silence_ms`` after its last sound: cut, or made longer.

    A sound is a 20 ms window louder than halfway (in dB) between the quietest
    and the loudest part of the turn. None if there is no sound, or if the
    silence already has that length.
    """
    levels = windowed_dbfs(pcm, _SAMPLE_RATE, 20)
    if levels.size == 0 or levels.max() == levels.min():
        return None
    sounds = np.flatnonzero(levels > (levels.max() + levels.min()) / 2)
    length = (int(sounds[-1]) + 1) * _SAMPLE_RATE // 50 + _SAMPLE_RATE * silence_ms // 1000
    if length == len(pcm):
        return None
    return np.pad(pcm[:length], (0, max(0, length - len(pcm))))


class _ParakeetStream:
    """One caller turn at a time of recognition on one model host."""

    def __init__(self, engine: ParakeetASR, session_id: str) -> None:
        self._engine = engine
        self.session_id = session_id
        self._events: asyncio.Queue[ASREvent | None] = asyncio.Queue(maxsize=_EVENT_QUEUE_MAX)
        self._due = asyncio.Event()
        self._turn_id = 0
        self._pushed_ns = 0
        self._decoded_ns = 0
        self._since_partial_ns = 0
        self._last_frame_ns = 0
        self._last_partial_ns = 0
        self._last_text = ""
        self._turn_arrays: list[np.ndarray] = []
        self._turn_samples = 0
        self._trimmed = False
        self._partial_cancel: CancelToken | None = None
        self._worker: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def turn_id(self) -> int:
        return self._turn_id

    # -- ASRStream -----------------------------------------------------------

    async def push(self, frame: AudioFrame) -> None:
        """Buffer one 16 kHz frame and ask for a partial when one is due."""
        if frame.sample_rate != _SAMPLE_RATE:
            msg = f"ASR streams consume 16 kHz frames (got {frame.sample_rate})"
            raise ValueError(msg)
        if self._closed:
            return
        self._last_frame_ns = frame.t_mono_ns
        frame_ns = round(frame.duration_ms * 1_000_000)
        self._pushed_ns += frame_ns
        self._since_partial_ns += frame_ns
        if frame.pcm.size:
            self._turn_arrays.append(frame.pcm)
            self._turn_samples += len(frame.pcm)
            self._trim_turn()
        if self._worker is None:
            self._worker = asyncio.create_task(self._partial_loop())
        if self._since_partial_ns >= self._engine._cadence_ns:
            self._since_partial_ns -= self._engine._cadence_ns
            if self._due.is_set() or self._partial_cancel is not None:
                # The decoder is behind: repeat what is known, so that events
                # keep coming at the promised rate.
                self._emit_partial(self._last_text, frame.t_mono_ns)
        if self._partial_due:
            self._due.set()

    def events(self) -> AsyncIterator[ASREvent]:
        """Yield partials and finals until :meth:`aclose` (single consumer)."""
        return self._events_iter()

    async def finalize(self) -> ASREvent:
        """Decode the turn's audio, emit the one final and start the next turn.

        The final carries the time of the last frame pushed; the silence added
        around the audio doesn't count. Its language is read from the words, and
        None if they don't show one.

        After a short word, the length of the silence behind it decides whether
        the model returns the word or nothing. So an empty final is decoded once
        more, with as much silence as short words need.
        """
        turn_id, frames, t_mono_ns = self._turn_id, self._turn_arrays, self._last_frame_ns
        self._start_next_turn()
        text = await self._engine._decode(frames, partial=False) if frames else ""
        if frames and not text:
            retimed = _with_silence_after(np.concatenate(frames), _SILENCE_AFTER_SHORT_WORD_MS)
            if retimed is not None:
                text = await self._engine._decode([retimed], partial=False)
        final = ASREvent(
            kind="final",
            text=text,
            t_mono_ns=t_mono_ns,
            turn_id=turn_id,
            language=language_of(text),
        )
        await self._events.put(final)
        return final

    async def aclose(self) -> None:
        """Stop the worker and end ``events()``; idempotent."""
        if self._closed:
            return
        self._closed = True
        self._cancel_partial()
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        self._put_event(None)

    # -- internals -----------------------------------------------------------

    @property
    def _partial_due(self) -> bool:
        return self._pushed_ns - self._decoded_ns >= self._engine._cadence_ns

    async def _partial_loop(self) -> None:
        """Decode the turn so far whenever a partial is due, one at a time."""
        while True:
            await self._due.wait()
            self._due.clear()
            while self._partial_due:
                await self._decode_partial()

    async def _decode_partial(self) -> None:
        t_mono_ns = self._last_frame_ns
        self._decoded_ns = self._pushed_ns
        cancel = self._partial_cancel = CancelToken()
        try:
            text = await self._engine._decode(self._recent_audio(), partial=True, cancel=cancel)
        except Cancelled:
            return
        if cancel.is_set:
            return
        self._partial_cancel = None
        self._last_text = text
        self._emit_partial(text, t_mono_ns)

    def _recent_audio(self) -> list[np.ndarray]:
        """The last ``PARTIAL_WINDOW_SECONDS`` of the turn."""
        left = int(PARTIAL_WINDOW_SECONDS * _SAMPLE_RATE)
        start = len(self._turn_arrays)
        while start and left >= len(self._turn_arrays[start - 1]):
            start -= 1
            left -= len(self._turn_arrays[start])
        return self._turn_arrays[start:]

    def _emit_partial(self, text: str, t_mono_ns: int) -> None:
        # Never earlier than the partial before it, which may have been a repeat.
        self._last_partial_ns = max(self._last_partial_ns, t_mono_ns)
        self._put_event(
            ASREvent(
                kind="partial",
                text=text,
                t_mono_ns=self._last_partial_ns,
                turn_id=self._turn_id,
            )
        )

    def _cancel_partial(self) -> None:
        if self._partial_cancel is not None:
            self._partial_cancel.set()
            self._partial_cancel = None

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

    def _start_next_turn(self) -> None:
        self._cancel_partial()
        self._due.clear()
        self._turn_id += 1
        self._pushed_ns = 0
        self._decoded_ns = 0
        self._since_partial_ns = 0
        self._last_partial_ns = 0
        self._last_text = ""
        self._turn_arrays = []
        self._turn_samples = 0
        self._trimmed = False
