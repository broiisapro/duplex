"""Question (d): Kokoro via mlx-audio on MLX.

Measures, for the pinned model and voice af_heart:
  * cold and warm time-to-first-audio for a 6-word chunk,
  * real-time factor for a 20-word sentence (5 runs, median + p95),
  * output sample rate and dtype,
  * the extra G2P packages the English path needs (misaki / spaCy / espeak).

Also writes the test WAVs that parakeet_stream.py and smart_turn.py consume
(kept out of git: TMPDIR/duplex-spike-models).

Run from the repo root, with the G2P extras added ephemerally:

    uv run --with "misaki==0.9.4" --with num2words --with spacy \
        --with phonemizer-fork --with espeakng-loader --with torch --with transformers \
        python spikes/models/kokoro_tts.py

The first run downloads the model (~170 MB) and the spaCy model (12 MB).
"""

from __future__ import annotations

import importlib.metadata
import sys

import numpy as np
from common import (
    TMP_DIR,
    Timings,
    format_table,
    now_ns,
    peak_rss_mb,
    result_line,
    rss_mb,
    write_wav16,
)
from gpu_lock import gpu_lock

MODEL_ID = "mlx-community/Kokoro-82M-bf16"
VOICE = "af_heart"

SIX_WORDS = "I'd like to book an appointment."
TWENTY_WORDS = (
    "I would like to book an appointment with the physiotherapist on Tuesday "
    "afternoon at two o'clock please."
)
COMPLETE = "I would like to book an appointment on Tuesday."
INCOMPLETE = "I'd like to book on, um…"

G2P_PACKAGES = [
    "misaki",
    "num2words",
    "spacy",
    "en-core-web-sm",
    "phonemizer-fork",
    "espeakng-loader",
    "torch",
    "transformers",
    "addict",
    "regex",
]


def synthesize_once(model: object, text: str) -> tuple[object, float, float]:
    """Return (result, first_audio_ms, total_ms) for one generate() call."""
    import mlx.core as mx

    start = now_ns()
    generator = model.generate(text, voice=VOICE, speed=1.0, split_pattern=r"\n+")  # type: ignore[attr-defined]
    result = next(generator)
    mx.eval(result.audio)  # type: ignore[attr-defined]
    first_audio_ns = now_ns() - start
    for _ in generator:
        pass
    total_ns = now_ns() - start
    return result, first_audio_ns / 1e6, total_ns / 1e6


def package_version(name: str) -> str:
    """Version of ``name``, tolerating dash/underscore spelling differences."""
    for candidate in (name, name.replace("-", "_")):
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "MISSING"


def main() -> None:
    # Versions are collected after the cold run: misaki installs the spaCy
    # model (en_core_web_sm) lazily when the pipeline is first built.
    with gpu_lock("kokoro"):
        import mlx.core as mx
        from mlx_audio.tts.utils import load

        load_start = now_ns()
        model = load(MODEL_ID)
        load_ms = (now_ns() - load_start) / 1e6
        x_rss = rss_mb()
        print(
            f"loaded in {load_ms:.0f} ms, rss {x_rss} MiB, "
            f"mlx peak {mx.get_peak_memory() / 1e9:.2f} GB"
        )

        # Cold: the first generate builds the KokoroPipeline (spaCy model, espeak).
        cold_result, cold_ms, _ = synthesize_once(model, SIX_WORDS)
        print(f"cold first audio for 6 words: {cold_ms:.0f} ms")

        six = Timings("six_words_first_audio_ms")
        twenty = Timings("twenty_words_total_ms")
        twenty_rtf = []
        for run in range(5):
            result, first_ms, _total_ms = synthesize_once(model, SIX_WORDS)
            six.add_ns(int(first_ms * 1e6))
            assert result.sample_rate == cold_result.sample_rate  # type: ignore[attr-defined]

            result20, _first20_ms, total20_ms = synthesize_once(model, TWENTY_WORDS)
            twenty.add_ns(int(total20_ms * 1e6))
            audio_s = float(result20.audio.shape[-1]) / result20.sample_rate  # type: ignore[attr-defined]
            twenty_rtf.append(round(total20_ms / 1000.0 / audio_s, 3))
            print(
                f"run {run + 1}: six_words first={first_ms:.1f} ms; "
                f"twenty_words total={total20_ms:.1f} ms, audio={audio_s:.2f} s, "
                f"RTF={twenty_rtf[-1]:.3f}"
            )

        # Extra: a cold-and-warm pair for the exact sentence the issue names.
        _, warm_complete_ms, _ = synthesize_once(model, COMPLETE)
        print(f"complete utterance synth: {warm_complete_ms:.0f} ms")

        # Save test audio for parakeet (c) and smart turn (f), outside git.
        for name, text in (
            ("complete", COMPLETE),
            ("incomplete", INCOMPLETE),
            ("book_tuesday", SIX_WORDS),
        ):
            result, first_ms, _ = synthesize_once(model, text)
            samples = np.array(result.audio, copy=False).reshape(-1)
            write_wav16(TMP_DIR / f"{name}.wav", samples, result.sample_rate)
            print(
                f"wrote {TMP_DIR / (name + '.wav')}: "
                f"{len(samples) / result.sample_rate:.2f} s @ {result.sample_rate} Hz "
                f"dtype={result.audio.dtype} (first audio {first_ms:.0f} ms)"
            )

        versions = {
            pkg: package_version(pkg) for pkg in [*G2P_PACKAGES, "mlx", "mlx-audio", "numpy"]
        }
        report = {
            "model": MODEL_ID,
            "voice": VOICE,
            "load_ms": round(load_ms, 1),
            "rss_after_load_mb": x_rss,
            "mlx_peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
            "sample_rate": cold_result.sample_rate,  # type: ignore[attr-defined]
            "audio_dtype": str(cold_result.audio.dtype),  # type: ignore[attr-defined]
            "cold_first_audio_ms": round(cold_ms, 1),
            "six_words_first_audio": six.summary(),
            "twenty_words_total": twenty.summary(),
            "twenty_words_rtf_runs": twenty_rtf,
            "twenty_words_rtf_median": float(np.median(twenty_rtf)),
            "versions": versions,
            "peak_rss_script_mb": peak_rss_mb(),
        }
        print(
            format_table(
                [
                    {"metric": "cold 6-word first audio", "value": f"{cold_ms:.0f} ms"},
                    {
                        "metric": "warm 6-word first audio (median)",
                        "value": f"{six.summary()['median_ms']} ms",
                    },
                    {
                        "metric": "warm 20-word total (median)",
                        "value": f"{twenty.summary()['median_ms']} ms",
                    },
                    {"metric": "20-word RTF (median)", "value": f"{np.median(twenty_rtf):.3f}"},
                    {"metric": "sample rate", "value": str(cold_result.sample_rate)},  # type: ignore[attr-defined]
                    {"metric": "dtype", "value": str(cold_result.audio.dtype)},  # type: ignore[attr-defined]
                ],
                ["metric", "value"],
            )
        )
        result_line(report)


if __name__ == "__main__":
    print("python", sys.version.split()[0])
    main()
