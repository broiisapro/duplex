"""Synthesize the committed speech fixtures with Kokoro on MLX.

Re-runnable: each run regenerates every WAV in this directory and rewrites
``labels.json``. The script holds ``~/.cache/duplex/gpu.lock`` for the whole
run (one model load, then one synthesis pass), so it never overlaps other
real-model work on the machine.

Run from the repository root with the local model profile already pulled:

    uv run python fixtures/audio/make_fixtures.py

Caller voices only (never the agent voice ``af_heart``). There is one French
voice, so ``french.wav`` has the voice the agent uses for French. Every WAV is mono
16 kHz int16 with exactly 500 ms of digital silence before and after the
speech, so the labelled boundaries are exact by construction: a boundary is
the first/last 10 ms window whose RMS is above -45 dBFS, plus the padding.
``noise_only.wav`` is seeded pink noise at -30 dBFS with no speech.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from duplex.audio.resample import clip_to_int16, resample
from duplex.models.gpu_lock import GpuLock
from duplex.models.registry import registry_from_env
from duplex.tts.voices import voice_language

SAMPLE_RATE = 16000
KOKORO_SAMPLE_RATE = 24000
SYNTHESIS_SEED = 0
SILENCE_MS = 500
WINDOW_MS = 10
SPEECH_THRESHOLD_DBFS = -45.0
FULL_SCALE = 32768.0
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_MS // 1000
PAD_SAMPLES = SAMPLE_RATE * SILENCE_MS // 1000
NOISE_DBFS = -30.0
NOISE_SECONDS = 3.0
NOISE_SEED = 20261018
OUTPUT_DIR = Path(__file__).resolve().parent

REFERENCE_BOOK_TUESDAY = "Hi, I'd like to book an initial assessment next Tuesday afternoon."


@dataclass(frozen=True, slots=True)
class Clip:
    """One fixture to synthesize: file stem, text and caller voice."""

    name: str
    text: str
    voice: str


CLIPS: tuple[Clip, ...] = (
    Clip("book_tuesday", REFERENCE_BOOK_TUESDAY, "am_michael"),
    Clip("hours", "What are your hours on Saturday?", "af_bella"),
    Clip("complete", "I'd like to book an appointment on Tuesday.", "am_adam"),
    Clip("incomplete", "I'd like to book on\u2026 um\u2026", "bf_emma"),
    Clip("mmhm", "mm-hm", "bm_george"),
    Clip(
        "french",
        "Bonjour, je voudrais prendre un rendez-vous mardi après-midi, s'il vous plaît.",
        "ff_siwis",
    ),
)


def synthesize(model: object, text: str, voice_path: Path) -> np.ndarray:
    """Synthesize ``text`` with one voice; return 16 kHz int16 mono PCM.

    The voice argument is the direct path to the pinned voice file, which is
    how mlx-audio loads a voice without touching the network.
    """
    import mlx.core as mx

    # The Kokoro vocoder draws Gaussian noise; a fixed seed keeps re-runs and
    # the engine's own synthesis deterministic.
    mx.random.seed(SYNTHESIS_SEED)
    chunks: list[np.ndarray] = []
    lang_code = "f" if voice_language(voice_path.stem) == "fr" else "a"
    for result in model.generate(  # type: ignore[attr-defined]
        text, voice=str(voice_path), speed=1.0, lang_code=lang_code
    ):
        audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)
        chunks.append(audio)
    if not chunks:
        msg = "Kokoro produced no audio"
        raise RuntimeError(msg)
    float24 = np.concatenate(chunks)
    pcm24 = clip_to_int16(float24 * 32767.0)
    return resample(pcm24, KOKORO_SAMPLE_RATE, SAMPLE_RATE)


def window_rms_dbfs(pcm: np.ndarray, window_samples: int = WINDOW_SAMPLES) -> np.ndarray:
    """Per-window RMS in dBFS (0 dBFS is full scale); the tail is dropped."""
    windows = pcm[: len(pcm) - len(pcm) % window_samples]
    if windows.size == 0:
        return np.empty(0, dtype=np.float64)
    blocks = windows.reshape(-1, window_samples).astype(np.float64)
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-12) / FULL_SCALE)


def speech_bounds_ms(
    pcm: np.ndarray, threshold_dbfs: float = SPEECH_THRESHOLD_DBFS
) -> tuple[float, float] | None:
    """First/last 10 ms window above ``threshold_dbfs``, as (start, end) ms."""
    levels = window_rms_dbfs(pcm)
    above = np.nonzero(levels > threshold_dbfs)[0]
    if above.size == 0:
        return None
    first, last = int(above[0]), int(above[-1])
    return (
        1000.0 * first * WINDOW_SAMPLES / SAMPLE_RATE,
        1000.0 * (last + 1) * WINDOW_SAMPLES / SAMPLE_RATE,
    )


def pink_noise_pcm(n_samples: int, *, dbfs: float, seed: int) -> np.ndarray:
    """Seeded pink noise (1/f amplitude shaping) whose RMS sits at ``dbfs``."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLE_RATE)
    shaping = np.zeros_like(freqs)
    shaping[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spectrum * shaping, n=n_samples)
    target_rms = 10.0 ** (dbfs / 20.0) * FULL_SCALE
    pink *= target_rms / float(np.sqrt(np.mean(pink**2)))
    return clip_to_int16(pink)


def write_wav(path: Path, pcm: np.ndarray) -> None:
    sf.write(path, pcm, SAMPLE_RATE, subtype="PCM_16")


def main() -> None:
    registry = registry_from_env()
    model_entry = registry.lock.model("kokoro")
    model_dir = registry.model_path("kokoro")
    for required in ("config.json", "kokoro-v1_0.safetensors"):
        if not (model_dir / required).is_file():
            msg = f"{required} missing under {model_dir}; run `duplex models pull --profile local`"
            raise SystemExit(msg)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels: dict[str, object] = {
        "model": model_entry.repo,
        "revision": model_entry.revision,
        "script": "fixtures/audio/make_fixtures.py",
        "silence_ms": SILENCE_MS,
        "files": {},
    }
    files: dict[str, object] = {}

    with GpuLock():
        from mlx_audio.tts.utils import load

        model = load(str(model_dir), model_type="kokoro")
        for clip in CLIPS:
            voice_path = model_dir / "voices" / f"{clip.voice}.safetensors"
            if not voice_path.is_file():
                msg = f"voice file missing: {voice_path}"
                raise SystemExit(msg)
            speech = synthesize(model, clip.text, voice_path)
            bounds = speech_bounds_ms(speech)
            if bounds is None:
                msg = f"{clip.name}: no speech above {SPEECH_THRESHOLD_DBFS} dBFS"
                raise SystemExit(msg)
            padded = np.concatenate(
                [
                    np.zeros(PAD_SAMPLES, dtype=np.int16),
                    speech,
                    np.zeros(PAD_SAMPLES, dtype=np.int16),
                ]
            )
            filename = f"{clip.name}.wav"
            write_wav(OUTPUT_DIR / filename, padded)
            files[filename] = {
                "text": clip.text,
                "voice": clip.voice,
                "sample_rate": SAMPLE_RATE,
                "speech_start_ms": round(SILENCE_MS + bounds[0], 3),
                "speech_end_ms": round(SILENCE_MS + bounds[1], 3),
            }
            print(
                f"{filename}: {len(padded) / SAMPLE_RATE:.2f} s, voice {clip.voice}, "
                f"speech {bounds[0]:.0f}-{bounds[1]:.0f} ms (raw)"
            )

        noise = pink_noise_pcm(round(NOISE_SECONDS * SAMPLE_RATE), dbfs=NOISE_DBFS, seed=NOISE_SEED)
        write_wav(OUTPUT_DIR / "noise_only.wav", noise)
        files["noise_only.wav"] = {
            "text": "",
            "voice": None,
            "sample_rate": SAMPLE_RATE,
            "speech_start_ms": None,
            "speech_end_ms": None,
        }
        print(f"noise_only.wav: {len(noise) / SAMPLE_RATE:.2f} s pink noise at {NOISE_DBFS} dBFS")

    (OUTPUT_DIR / "book_tuesday.txt").write_text(REFERENCE_BOOK_TUESDAY + "\n", encoding="utf-8")
    labels["files"] = files
    (OUTPUT_DIR / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(files)} fixtures + labels.json under {OUTPUT_DIR}")


if __name__ == "__main__":
    print("python", sys.version.split()[0], file=sys.stderr)
    main()
