"""Caller speech synthesis with an on-disk cache, plus a deterministic fake.

The eval harness injects *caller* speech into the agent: every scenario turn's
text is rendered once with Kokoro (a caller voice, never the agent voice
``af_heart``), resampled to the inbound 16 kHz rate and reused from a cache in
later runs. Cache keys cover every input that changes the audio -- the text,
the voice, the pinned Kokoro model revision, the target sample rate and the
synthesis seed -- so a model bump can never replay stale audio.

Bounds are part of the contract: the leading and trailing digital silence is
trimmed to a fixed :data:`PAD_MS`, the trimmed region is declared to be speech,
and :class:`CallerClip` reports its first/last speech sample. The scenario
driver turns that into ``InjectedUtterance.last_sample_ns`` -- the eval's
ground truth is the injected utterance, never VAD output (PRD section 5).

``duplex-eval synth-cache`` exports a suite's utterances as FLAC with a
manifest so Linux CI (no Kokoro) runs the same audio; :class:`CallerSynth`
falls back to that export when it has no TTS or when synthesis fails.
"""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from duplex.audio.frames import pcm_from_frames
from duplex.audio.levels import windowed_dbfs
from duplex.audio.resample import resample
from duplex.core.cancel import CancelToken
from duplex.core.protocols import TTSEngine
from duplex.core.types import AudioFrame

__all__ = [
    "AGENT_VOICE",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_EXPORT_DIR",
    "EXPORT_DIRS",
    "FAKE_CALLER_MS_PER_WORD",
    "PAD_MS",
    "SAMPLE_RATE",
    "SPEECH_THRESHOLD_DBFS",
    "TTS_SAMPLE_RATE",
    "CallerClip",
    "CallerSynth",
    "CallerSynthError",
    "CallerSynthesizer",
    "FakeCallerSynth",
    "cache_key",
    "export_manifest_path",
    "kokoro_revision",
    "load_manifest",
    "trim_to_speech",
]

#: Inbound (caller) audio rate used everywhere in the pipeline.
SAMPLE_RATE: Final = 16_000
#: Kokoro's native output rate.
TTS_SAMPLE_RATE: Final = 24_000
#: Silence kept before/after the trimmed speech region.
PAD_MS: Final = 50
#: Window used to find the speech region (matches the committed fixtures).
WINDOW_MS: Final = 10
#: Speech threshold; below this a window counts as digital silence.
SPEECH_THRESHOLD_DBFS: Final = -45.0
#: The agent's own voice: never usable for a caller.
AGENT_VOICE: Final = "af_heart"
#: Default cache location (gitignored via ``.cache/``).
DEFAULT_CACHE_DIR: Final = Path(".cache") / "duplex-eval" / "synth"
#: Repository-relative export directory used by ``duplex-eval synth-cache``.
DEFAULT_EXPORT_DIR: Final = (
    Path(__file__).resolve().parents[2] / "evals" / "fixtures" / "audio" / "ci"
)
#: Every committed export. ``full`` and ``fr`` hold only what ``ci`` doesn't have.
EXPORT_DIRS: Final = (
    DEFAULT_EXPORT_DIR,
    DEFAULT_EXPORT_DIR.parent / "full",
    DEFAULT_EXPORT_DIR.parent / "fr",
)
#: Manifest filename inside an export directory.
MANIFEST_NAME: Final = "manifest.json"
#: Fake caller voice timing: one 60 ms tone per word (the fake-TTS cadence).
FAKE_CALLER_MS_PER_WORD: Final = 60.0
#: Fake caller tone: deliberately different from the agent's 440 Hz fake tone.
FAKE_CALLER_TONE_HZ: Final = 220.0
FAKE_CALLER_AMPLITUDE: Final = 6000
#: A caller clip always holds whole 20 ms frames so the driver can pace it.
_FRAME_SAMPLES: Final = SAMPLE_RATE // 50


class CallerSynthesizer(Protocol):
    """The caller-audio interface the driver, runner and CLI consume.

    :class:`CallerSynth` (Kokoro + cache/export) and :class:`FakeCallerSynth`
    both satisfy it; tests inject either.
    """

    @property
    def model_revision(self) -> str: ...

    @property
    def seed(self) -> int: ...

    def key_for(self, text: str, voice: str) -> str: ...

    async def synthesize(self, text: str, voice: str) -> CallerClip: ...


class CallerSynthError(RuntimeError):
    """Caller audio could not be produced (no TTS and no exported fixture)."""


@dataclass(frozen=True, slots=True, eq=False)
class CallerClip:
    """One synthesized caller utterance at 16 kHz, with exact speech bounds.

    ``pcm`` holds the whole utterance: :data:`PAD_MS` of digital silence, the
    speech region ``[speech_start_sample, speech_end_sample)`` and another
    :data:`PAD_MS` of silence (plus zero padding to a whole 20 ms frame).
    ``speech_end_sample`` is exclusive, so the last speech sample is
    ``speech_end_sample - 1``.
    """

    text: str
    voice: str
    pcm: NDArray[np.int16]
    speech_start_sample: int
    speech_end_sample: int
    cache_key: str = ""
    source: str = "synthesized"
    sample_rate: int = SAMPLE_RATE

    @property
    def n_samples(self) -> int:
        """Total samples in :attr:`pcm`."""
        return int(self.pcm.size)

    @property
    def duration_s(self) -> float:
        """Total clip duration in seconds (silence included)."""
        return self.n_samples / self.sample_rate

    @property
    def speech_duration_s(self) -> float:
        """Duration of the declared speech region in seconds."""
        return (self.speech_end_sample - self.speech_start_sample) / self.sample_rate

    def frame_offsets(self) -> list[int]:
        """Sample offsets of the 20 ms frames this clip is sent in."""
        return list(range(0, self.n_samples, _FRAME_SAMPLES))


def _window_samples(sample_rate: int) -> int:
    return round(sample_rate * WINDOW_MS / 1000.0)


def trim_to_speech(
    pcm: NDArray[np.int16],
    *,
    sample_rate: int = SAMPLE_RATE,
    pad_ms: int = PAD_MS,
    threshold_dbfs: float = SPEECH_THRESHOLD_DBFS,
) -> tuple[NDArray[np.int16], int, int]:
    """Trim digital silence and pad with exactly ``pad_ms`` on both sides.

    Speech is the span from the first to the last :data:`WINDOW_MS` window whose
    RMS is at or above ``threshold_dbfs`` (the fixture construction). Returns
    ``(pcm_out, speech_start_sample, speech_end_sample)`` with the region
    exclusive at the end and zero padding to a whole 20 ms frame. Raises
    :class:`ValueError` for an all-silent buffer: a silent scenario turn is a
    scenario bug, never a clip.
    """
    samples = np.asarray(pcm, dtype=np.int16)
    if samples.ndim != 1:
        msg = f"caller audio must be one-dimensional, got shape {samples.shape}"
        raise ValueError(msg)
    window = _window_samples(sample_rate)
    levels = windowed_dbfs(samples, sample_rate, WINDOW_MS)
    voiced = np.flatnonzero(levels >= threshold_dbfs)
    if voiced.size == 0:
        msg = "caller audio contains no speech above the silence threshold"
        raise ValueError(msg)
    start = int(voiced[0]) * window
    end = min((int(voiced[-1]) + 1) * window, int(samples.size))
    pad = round(sample_rate * pad_ms / 1000.0)
    padded = np.concatenate(
        (
            np.zeros(pad, dtype=np.int16),
            samples[start:end],
            np.zeros(pad, dtype=np.int16),
        )
    )
    tail = (-padded.size) % _FRAME_SAMPLES
    if tail:
        padded = np.concatenate((padded, np.zeros(tail, dtype=np.int16)))
    return padded, pad, pad + (end - start)


def cache_key(
    text: str,
    voice: str,
    *,
    model_revision: str,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 0,
) -> str:
    """Stable sha256 over every input that changes the rendered audio."""
    payload = {
        "text": text,
        "voice": voice,
        "revision": model_revision,
        "sample_rate": sample_rate,
        "seed": seed,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def kokoro_revision(lock_path: Path | None = None) -> str:
    """The pinned Kokoro revision from ``config/models.lock.toml``.

    Read with ``tomllib`` directly so importing this module never pulls the
    model registry (and its HTTP client). A missing lock yields ``"unknown"``;
    the cache key then still separates text/voice/rate/seed.
    """
    path = lock_path or Path(__file__).resolve().parents[2] / "config" / "models.lock.toml"
    try:
        with path.open("rb") as handle:
            lock: dict[str, Any] = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return "unknown"
    for model in lock.get("models", []):
        if model.get("name") == "kokoro":
            return str(model.get("revision", "unknown"))
    return "unknown"


def export_manifest_path(directory: Path | str) -> Path:
    """The manifest file inside an export directory."""
    return Path(directory) / MANIFEST_NAME


def load_manifest(directory: Path | str) -> dict[str, Any]:
    """Read an export manifest; raises :class:`CallerSynthError` when absent."""
    path = export_manifest_path(directory)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        msg = f"no caller-audio export at {path}: run `duplex-eval synth-cache`"
        raise CallerSynthError(msg) from exc
    if not isinstance(data, dict) or not isinstance(data.get("clips"), dict):
        msg = f"malformed caller-audio manifest at {path}"
        raise CallerSynthError(msg)
    return data


def _read_cache(path: Path) -> CallerClip | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            pcm = np.asarray(data["pcm"], dtype=np.int16)
            return CallerClip(
                text=str(data["text"]),
                voice=str(data["voice"]),
                pcm=pcm,
                speech_start_sample=int(data["speech_start_sample"]),
                speech_end_sample=int(data["speech_end_sample"]),
                cache_key=str(data["cache_key"]),
                source="cache",
                sample_rate=int(data["sample_rate"]),
            )
    except (OSError, KeyError, ValueError):
        return None


def _write_cache(path: Path, clip: CallerClip) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        with tmp.open("wb") as handle:
            np.savez(
                handle,
                pcm=clip.pcm,
                text=np.array(clip.text),
                voice=np.array(clip.voice),
                speech_start_sample=np.array(clip.speech_start_sample),
                speech_end_sample=np.array(clip.speech_end_sample),
                cache_key=np.array(clip.cache_key),
                sample_rate=np.array(clip.sample_rate),
            )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class CallerSynth:
    """Render caller utterances with Kokoro, cached on disk and exportable.

    Lookup order for ``(text, voice)``: the on-disk cache, then the exported
    fixture directories (:data:`EXPORT_DIRS` by default), then the injected
    TTS. A clip loaded from an export is written into the cache, so later calls
    are local reads. On a machine without Kokoro (Linux CI) pass ``tts=None``:
    only the cache and export are consulted.

    ``model_revision`` defaults to the pinned Kokoro revision in
    ``config/models.lock.toml``; tests pass an explicit value so keys are
    independent of the machine's lock file.
    """

    def __init__(
        self,
        tts: TTSEngine | None,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        *,
        model_revision: str | None = None,
        seed: int = 0,
        export_dir: Path | str | Sequence[Path] | None = EXPORT_DIRS,
        use_export: bool = True,
    ) -> None:
        self._tts = tts
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._revision = model_revision or kokoro_revision()
        self._seed = seed
        if export_dir is None or not use_export:
            self._export_dirs: tuple[Path, ...] = ()
        elif isinstance(export_dir, Path | str):
            self._export_dirs = (Path(export_dir),)
        else:
            self._export_dirs = tuple(export_dir)
        self._clips: dict[str, tuple[Path, dict[str, Any]]] | None = None
        #: Counters for the runner / tests.
        self.cache_hits = 0
        self.export_hits = 0
        self.synthesized = 0
        self.failed_syntheses = 0

    @property
    def model_revision(self) -> str:
        """The Kokoro revision that participates in the cache key."""
        return self._revision

    @property
    def seed(self) -> int:
        """The synthesis seed that participates in the cache key."""
        return self._seed

    @property
    def cache_dir(self) -> Path:
        """Where rendered clips are stored."""
        return self._cache_dir

    def validate_voice(self, voice: str) -> None:
        """Reject the agent voice and voices the TTS does not offer."""
        if voice == AGENT_VOICE:
            msg = f"caller voice must not be the agent voice {AGENT_VOICE!r}"
            raise ValueError(msg)
        if self._tts is not None:
            available = self._tts.voices()
            if available and voice not in available:
                msg = f"unknown caller voice {voice!r}; available: {', '.join(available)}"
                raise ValueError(msg)

    def key_for(self, text: str, voice: str) -> str:
        """The cache key for one ``(text, voice)`` pair."""
        return cache_key(
            text,
            voice,
            model_revision=self._revision,
            sample_rate=SAMPLE_RATE,
            seed=self._seed,
        )

    async def synthesize(self, text: str, voice: str) -> CallerClip:
        """Return the caller clip for ``text`` in ``voice`` (cache-aware)."""
        self.validate_voice(voice)
        key = self.key_for(text, voice)
        cached = _read_cache(self._cache_dir / f"{key}.npz")
        if cached is not None:
            self.cache_hits += 1
            return cached
        exported = self._from_export(key)
        if exported is not None:
            self.export_hits += 1
            _write_cache(self._cache_dir / f"{key}.npz", exported)
            return exported
        if self._tts is None:
            msg = (
                f"no cached or exported caller audio for {voice!r}: {text[:60]!r}; "
                "run `duplex-eval synth-cache` on a machine with Kokoro"
            )
            raise CallerSynthError(msg)
        try:
            pcm24 = await self._render(text, voice)
        except Exception as exc:  # fall back to an export, then re-raise
            self.failed_syntheses += 1
            exported = self._from_export(key)
            if exported is not None:
                self.export_hits += 1
                _write_cache(self._cache_dir / f"{key}.npz", exported)
                return exported
            msg = f"caller synthesis failed for {voice!r}: {text[:60]!r}"
            raise CallerSynthError(msg) from exc
        pcm16 = resample(pcm24, TTS_SAMPLE_RATE, SAMPLE_RATE)
        padded, start, end = trim_to_speech(pcm16)
        clip = CallerClip(
            text=text,
            voice=voice,
            pcm=padded,
            speech_start_sample=start,
            speech_end_sample=end,
            cache_key=key,
            source="synthesized",
        )
        _write_cache(self._cache_dir / f"{key}.npz", clip)
        self.synthesized += 1
        return clip

    async def _render(self, text: str, voice: str) -> NDArray[np.int16]:
        if self._tts is None:  # pragma: no cover - guarded by the caller
            msg = "no TTS engine configured"
            raise CallerSynthError(msg)
        frames: list[AudioFrame] = []
        cancel = CancelToken()
        async for frame in self._tts.synthesize(text, voice, cancel):
            if frame.sample_rate != TTS_SAMPLE_RATE:
                msg = f"TTS must return {TTS_SAMPLE_RATE} Hz audio (got {frame.sample_rate})"
                raise CallerSynthError(msg)
            frames.append(frame)
        if not frames:
            msg = f"TTS returned no audio for {text[:60]!r}"
            raise CallerSynthError(msg)
        return pcm_from_frames(frames)

    # -- exported fixtures ---------------------------------------------------

    def _exported_clips(self) -> dict[str, tuple[Path, dict[str, Any]]]:
        """Every exported clip by its key; the first directory wins."""
        if self._clips is None:
            self._clips = {}
            for directory in self._export_dirs:
                try:
                    manifest = load_manifest(directory)
                except CallerSynthError:
                    continue
                for key, entry in manifest["clips"].items():
                    if isinstance(entry, dict):
                        self._clips.setdefault(key, (directory, entry))
        return self._clips

    def _from_export(self, key: str) -> CallerClip | None:
        found = self._exported_clips().get(key)
        if found is None:
            return None
        directory, entry = found
        path = directory / str(entry.get("file", ""))
        try:
            import soundfile as sf
        except ImportError:  # pragma: no cover - soundfile is a dependency
            return None
        try:
            pcm, rate = sf.read(str(path), dtype="int16", always_2d=False)
        except (OSError, RuntimeError):
            return None
        if rate != SAMPLE_RATE or getattr(pcm, "ndim", 1) != 1:
            return None
        return CallerClip(
            text=str(entry.get("text", "")),
            voice=str(entry.get("voice", "")),
            pcm=np.asarray(pcm, dtype=np.int16),
            speech_start_sample=int(entry.get("speech_start_sample", 0)),
            speech_end_sample=int(entry.get("speech_end_sample", len(pcm))),
            cache_key=key,
            source="export",
            sample_rate=SAMPLE_RATE,
        )


class FakeCallerSynth:
    """Deterministic caller audio for tests and entirely synthetic runs.

    One 220 Hz tone per word, :data:`FAKE_CALLER_MS_PER_WORD` per word, at
    16 kHz with the same exact 50 ms pads and bounds as :class:`CallerSynth`.
    No caching and no models: the result is a pure function of the text.

    This is *not* speech: use it with fake VAD/ASR paths. CI runs that need a
    real VAD use the exported Kokoro clips through :class:`CallerSynth`.
    """

    def __init__(self, *, ms_per_word: float = FAKE_CALLER_MS_PER_WORD, seed: int = 0) -> None:
        self._ms_per_word = ms_per_word
        self._seed = seed
        self.calls: list[tuple[str, str]] = []

    @property
    def model_revision(self) -> str:
        """A fixed revision marker for the fake (keys are not used)."""
        return f"fake-{self._seed}"

    @property
    def seed(self) -> int:
        """The fake's deterministic seed marker."""
        return self._seed

    def validate_voice(self, voice: str) -> None:
        """Reject only the agent voice: every other preset id is accepted."""
        if voice == AGENT_VOICE:
            msg = f"caller voice must not be the agent voice {AGENT_VOICE!r}"
            raise ValueError(msg)

    def key_for(self, text: str, voice: str) -> str:
        """Cache-style key for symmetry with :class:`CallerSynth`."""
        return cache_key(
            text,
            voice,
            model_revision=self.model_revision,
            sample_rate=SAMPLE_RATE,
            seed=self._seed,
        )

    async def synthesize(self, text: str, voice: str) -> CallerClip:
        """Render the deterministic tone clip."""
        self.validate_voice(voice)
        self.calls.append((text, voice))
        words = max(1, len(text.split()))
        n_samples = round(words * self._ms_per_word * SAMPLE_RATE / 1000.0)
        indices = np.arange(n_samples, dtype=np.float64)
        tone = np.round(
            FAKE_CALLER_AMPLITUDE
            * np.sin(2.0 * np.pi * FAKE_CALLER_TONE_HZ * indices / SAMPLE_RATE)
        ).astype(np.int16)
        padded, start, end = trim_to_speech(tone)
        return CallerClip(
            text=text,
            voice=voice,
            pcm=padded,
            speech_start_sample=start,
            speech_end_sample=end,
            cache_key=self.key_for(text, voice),
            source="fake",
        )
