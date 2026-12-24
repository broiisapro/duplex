"""Kokoro text-to-speech on MLX (the Phase 1 local engine).

The model (``mlx-community/Kokoro-82M-bf16``, pinned in
``config/models.lock.toml``) is loaded from the registry's local directory on a
:class:`~duplex.models.host.ModelHost` thread at TTS priority, and every call
to :meth:`KokoroTTS.synthesize` does its MLX work inside one host submission --
the event loop never blocks on synthesis.

Frozen :class:`~duplex.core.protocols.TTSEngine` semantics: 24 kHz output in
exactly 480-sample int16 frames (last frame zero-padded), ``cancel`` checked
before synthesis and between frames, most of the silence around the words
trimmed (:mod:`duplex.tts._silence`), and only preset voices from
``config/voices.allowlist`` (FR-1.27 -- no code path accepts reference audio).

``mlx``/``mlx_audio`` are imported lazily so the module imports on any
platform; only the ``mlx``-marked tests ever load the model.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from duplex.core.cancel import CancelToken
from duplex.core.clock import Clock, MonotonicClock
from duplex.core.types import AudioFrame, Priority
from duplex.models.host import Cancelled, ModelHost
from duplex.tts._silence import FRAME_SAMPLES, trim_silence
from duplex.tts.textnorm import normalize_for_tts
from duplex.tts.voices import voice_language

if TYPE_CHECKING:
    from duplex.models.registry import Registry

__all__ = ["DEFAULT_ALLOWLIST_PATH", "FRAME_SAMPLES", "KokoroTTS", "load_allowlist"]

#: Repository-relative location of the voice allowlist.
DEFAULT_ALLOWLIST_PATH: Final = Path(__file__).resolve().parents[3] / "config" / "voices.allowlist"
#: Model name in ``config/models.lock.toml``.
_MODEL_NAME: Final = "kokoro"
#: Warm-up phrase: short, exercises the G2P pipeline and the generator.
_WARM_UP_TEXT: Final = "Hello."
#: The one voice warm-up uses (the agent voice, always allowlisted).
_WARM_UP_VOICE: Final = "af_heart"


def _is_cancelled(cancel: CancelToken) -> bool:
    """Read the token through a call so mypy never narrows the flag away."""
    return cancel.is_set


def load_allowlist(path: Path = DEFAULT_ALLOWLIST_PATH) -> list[str]:
    """Read ``config/voices.allowlist``: one voice id per line, ``#`` comments."""
    voices: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        voices.append(entry)
    if not voices:
        msg = f"voice allowlist {path} is empty"
        raise ValueError(msg)
    return voices


class KokoroTTS:
    """Streaming Kokoro synthesis implementing :class:`~duplex.core.protocols.TTSEngine`."""

    sample_rate: int = 24000

    def __init__(
        self,
        *,
        registry: Registry | None = None,
        allowlist_path: Path | None = None,
        clock: Clock | None = None,
        host: ModelHost[Any] | None = None,
        seed: int = 0,
    ) -> None:
        if registry is None:
            from duplex.models.registry import registry_from_env

            registry = registry_from_env()
        self._registry = registry
        self._allowlist = load_allowlist(allowlist_path or DEFAULT_ALLOWLIST_PATH)
        self._seed = seed
        self._clock = clock or MonotonicClock()
        self._host: ModelHost[Any] = (
            host if host is not None else ModelHost("kokoro", self._load_model)
        )

    # -- TTSEngine -----------------------------------------------------------

    def voices(self) -> list[str]:
        """The allowlisted preset voice ids (a subset of ``config/voices.allowlist``)."""
        return list(self._allowlist)

    def synthesize(
        self,
        text: str,
        voice: str,
        cancel: CancelToken,
    ) -> AsyncIterator[AudioFrame]:
        """Stream one utterance as 480-sample 24 kHz int16 frames.

        ``text`` is normalized for speech (numbers, dates, abbreviations) before
        synthesis, in the language of the voice; ``voice`` must be in the
        allowlist. Raises ``ValueError`` for
        an unknown voice (the caller hears nothing).
        """
        if voice not in self._allowlist:
            msg = f"unknown voice {voice!r}; allowed voices: {', '.join(self._allowlist)}"
            raise ValueError(msg)
        normalized = normalize_for_tts(text, language=voice_language(voice))
        return self._synthesize(normalized, voice, cancel)

    async def warm_up(self) -> None:
        """Load the model and synthesize one short phrase (server startup).

        The first synthesis builds the spaCy/espeak G2P pipeline (7-9 s cold);
        doing it here keeps the first caller turn fast.
        """
        await self._host.submit(
            lambda model: self._synthesize_blocking(
                model, _WARM_UP_TEXT, self._voice_path(_WARM_UP_VOICE), cancel=None
            ),
            priority=Priority.TTS,
        )

    async def aclose(self) -> None:
        """Stop the model host thread (idempotent)."""
        await self._host.close()

    # -- internals -----------------------------------------------------------

    def _load_model(self) -> Any:
        from mlx_audio.tts.utils import load

        # ``model_type`` is required: the directory is named after the pinned
        # revision, which mlx-audio cannot map to the Kokoro architecture.
        return load(str(self._registry.model_path(_MODEL_NAME)), model_type="kokoro")

    def _voice_path(self, voice: str) -> Path:
        path = self._registry.model_path(_MODEL_NAME) / "voices" / f"{voice}.safetensors"
        if not path.is_file():
            msg = f"voice file {path} is missing; run `duplex models pull --profile local`"
            raise ValueError(msg)
        return path

    def _synthesize_blocking(
        self,
        model: Any,
        text: str,
        voice_path: Path,
        cancel: CancelToken | None,
    ) -> np.ndarray | None:
        """Run Kokoro on the host thread; return int16 PCM or None when cancelled.

        Checks the cancel token between generator segments so a barge-in stops
        the synthesis cooperatively instead of finishing a long utterance.
        """
        import mlx.core as mx

        # The vocoder draws Gaussian noise; a fixed seed makes synthesis
        # deterministic (same text and voice -> identical audio every call).
        mx.random.seed(self._seed)
        pieces: list[np.ndarray] = []
        # "a" stands for English pronunciation, "f" for French.
        lang_code = "f" if voice_language(voice_path.stem) == "fr" else "a"
        for result in model.generate(text, voice=str(voice_path), speed=1.0, lang_code=lang_code):
            if cancel is not None and cancel.is_set:
                return None
            pieces.append(np.asarray(result.audio, dtype=np.float32).reshape(-1))
        if not pieces:
            return None
        audio: np.ndarray = np.concatenate(pieces)
        # Kokoro emits float32 in [-1, 1]; int16 with clipping and rounding.
        pcm: np.ndarray = np.rint(np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        return pcm

    async def _synthesize(
        self, text: str, voice: str, cancel: CancelToken
    ) -> AsyncIterator[AudioFrame]:
        if not text.strip() or _is_cancelled(cancel):
            return
        voice_path = self._voice_path(voice)
        try:
            pcm = await self._host.submit(
                lambda model: self._synthesize_blocking(model, text, voice_path, cancel),
                priority=Priority.TTS,
                cancel=cancel,
            )
        except Cancelled:
            return
        if pcm is None:
            return
        pcm = trim_silence(pcm, text)
        for offset in range(0, len(pcm), FRAME_SAMPLES):
            if _is_cancelled(cancel):
                return
            yield AudioFrame(
                pcm=pcm[offset : offset + FRAME_SAMPLES],
                sample_rate=self.sample_rate,
                t_mono_ns=self._clock.now_ns(),
                turn_id=None,
            )
