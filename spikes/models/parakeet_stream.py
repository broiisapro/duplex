"""Question (c): parakeet-mlx streaming ASR.

Loads mlx-community/parakeet-tdt-0.6b-v3 and answers, with numbers:

  * batch decode baseline (``model.transcribe``) on the Kokoro test clip,
  * streaming (``transcribe_stream``, depth=1) with the issue's context
    (256, 256) and with small right contexts (64/16/8 encoder frames): draft
    quality at the end of speech, how much extra silence finalizes the draft
    region, and the per-100 ms processing cost,
  * how drafts vs finalized tokens are exposed after each push,
  * a steady-state extended stream at (256, 16).

Context math for this model: hop_length 160 at 16 kHz with subsampling 8 ->
one encoder frame = 80 ms, so right_context=16 -> ~1.28 s finalization lag.

    uv run python spikes/models/parakeet_stream.py
"""

from __future__ import annotations

import re
import sys

import jiwer
import mlx.core as mx
import numpy as np
from common import (
    TMP_DIR,
    Timings,
    now_ns,
    peak_rss_mb,
    read_wav,
    resample_to,
    result_line,
    rss_mb,
    write_wav16,
)
from gpu_lock import gpu_lock

MODEL_ID = "mlx-community/parakeet-tdt-0.6b-v3"
CHUNK_SAMPLES = 1600  # 100 ms at 16 kHz
REFERENCE = "I'd like to book an appointment."
GAP_SAMPLES = 8000  # 0.5 s between repeats in the extended stream
ENCODER_FRAME_S = 0.08


def normalize(text: str) -> str:
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return " ".join(text.split())


def wer(reference: str, hypothesis: str) -> float:
    return round(jiwer.wer(normalize(reference), normalize(hypothesis)), 4)


def push(
    streaming: object, pcm16: np.ndarray, timings: Timings, collect_texts: bool = False
) -> list[str]:
    texts: list[str] = []
    for start in range(0, len(pcm16), CHUNK_SAMPLES):
        chunk = pcm16[start : start + CHUNK_SAMPLES]
        t0 = now_ns()
        streaming.add_audio(mx.array(chunk))  # type: ignore[attr-defined]
        timings.add_ns(now_ns() - t0)
        if collect_texts:
            texts.append(streaming.result.text)  # type: ignore[attr-defined]
    return texts


def stream_run(
    model: object, pcm16: np.ndarray, context: tuple[int, int], pad_chunks: int
) -> dict[str, object]:
    """One streaming pass: speech, then at most ``pad_chunks`` of silence."""
    timings = Timings(f"context_{context[0]}_{context[1]}_chunk_ms")
    with model.transcribe_stream(context_size=context, depth=1) as st:  # type: ignore[attr-defined]
        texts = push(st, pcm16, timings, collect_texts=True)
        text_at_end = st.result.text
        finalized_at_end = len(st.finalized_tokens)
        draft_at_end = len(st.draft_tokens)

        pushed = 0
        pad_start = now_ns()
        while st.draft_tokens and pushed < pad_chunks:
            st.add_audio(mx.zeros(CHUNK_SAMPLES, dtype=mx.float32))
            pushed += 1
        pad_wall_ms = (now_ns() - pad_start) / 1e6
        text_after_pad = st.result.text
        finalized_after_pad = len(st.finalized_tokens)
        draft_after_pad = len(st.draft_tokens)

    return {
        "context": list(context),
        "pushes": len(texts),
        "per_100ms": timings.summary(),
        "rtf_vs_wall": round(timings.summary()["median_ms"] / 100.0, 2),
        "draft_tokens_at_end": draft_at_end,
        "finalized_tokens_at_end": finalized_at_end,
        "text_at_end": text_at_end,
        "wer_at_end": wer(REFERENCE, text_at_end),
        "silence_chunks_pushed": pushed,
        "silence_s": round(pushed * 0.1, 2),
        "pad_wall_ms": round(pad_wall_ms, 1),
        "finalized_tokens_after_pad": finalized_after_pad,
        "draft_tokens_after_pad": draft_after_pad,
        "text_after_pad": text_after_pad,
        "wer_after_pad": wer(REFERENCE, text_after_pad),
        "last_push_texts": texts[-3:],
    }


def main() -> None:
    audio24, rate24 = read_wav(TMP_DIR / "book_tuesday.wav")
    speech16 = np.asarray(resample_to(audio24, rate24, 16000), dtype=np.float32)
    speech_s = len(speech16) / 16000.0
    gap = np.zeros(GAP_SAMPLES, dtype=np.float32)
    extended = np.concatenate([speech16, gap, speech16, gap, speech16])
    print(f"speech {speech_s:.2f} s, extended {len(extended) / 16000:.2f} s")

    with gpu_lock("parakeet"):
        from parakeet_mlx import from_pretrained

        load_start = now_ns()
        model = from_pretrained(MODEL_ID)
        load_ms = (now_ns() - load_start) / 1e6
        rss = rss_mb()
        print(f"loaded in {load_ms:.0f} ms, rss {rss} MiB")

        # Batch baseline: full-context decode of the same clip.
        batch_timing = Timings("batch_transcribe_ms")
        batch_text = ""
        for _ in range(5):
            t0 = now_ns()
            batch = model.transcribe(str(TMP_DIR / "book_tuesday.wav"))
            batch_timing.add_ns(now_ns() - t0)
            batch_text = batch.text
        print(f"batch: {batch_text!r} wer={wer(REFERENCE, batch_text)}")
        batch_report = {
            "text": batch_text,
            "wer": wer(REFERENCE, batch_text),
            "timing": batch_timing.summary(),
        }

        # Streaming: the issue's (256,256) plus small right contexts.
        runs = []
        for context, pad in (((256, 256), 230), ((256, 64), 70), ((256, 16), 20), ((256, 8), 12)):
            report = stream_run(model, speech16, context, pad)
            runs.append(report)
            print(
                f"context {context}: text@end={report['text_at_end']!r} "
                f"wer={report['wer_at_end']} | silence to finalize "
                f"{report['silence_s']} s | text@pad={report['text_after_pad']!r} "
                f"wer={report['wer_after_pad']} | median {report['per_100ms']['median_ms']} ms/chunk"
            )

        # Batch decode of a whole turn (the cheapest way to produce a final):
        # write the 7.53 s stream as a 16 kHz WAV and decode it 3 times.
        extended_wav = TMP_DIR / "extended_16k.wav"
        write_wav16(extended_wav, extended, 16000)
        extended_batch = Timings("batch_extended_ms")
        extended_batch_text = ""
        for _ in range(5):
            t0 = now_ns()
            extended_batch_text = model.transcribe(str(extended_wav)).text
            extended_batch.add_ns(now_ns() - t0)
        print(
            f"batch extended (7.53 s): median {extended_batch.summary()['median_ms']} ms, "
            f"wer={wer(' '.join([REFERENCE] * 3), extended_batch_text)}"
        )

        # Steady state at (256,16) over the 3x extended stream.
        extended_timings = Timings("extended_100ms_chunk_ms")
        with model.transcribe_stream(context_size=(256, 16), depth=1) as st2:
            push(st2, extended, extended_timings)
            extended_end_text = st2.result.text
            extended_end_len = len(st2.finalized_tokens)
            pad2 = 0
            while st2.draft_tokens and pad2 < 60:
                st2.add_audio(mx.zeros(CHUNK_SAMPLES, dtype=mx.float32))
                pad2 += 1
            extended_final_text = st2.result.text
        reference3 = " ".join([REFERENCE] * 3)
        extended_report = {
            "audio_s": round(len(extended) / 16000, 2),
            "per_100ms": extended_timings.summary(),
            "finalized_tokens_at_end": extended_end_len,
            "text_at_end": extended_end_text,
            "wer_at_end": wer(reference3, extended_end_text),
            "silence_to_finalize_s": round(pad2 * 0.1, 2),
            "text_after_pad": extended_final_text,
            "wer_after_pad": wer(reference3, extended_final_text),
        }
        print(f"extended (256,16): {extended_report}")

        result_line(
            {
                "model": MODEL_ID,
                "encoder_frame_s": ENCODER_FRAME_S,
                "load_ms": round(load_ms, 1),
                "rss_after_load_mb": rss,
                "peak_rss_mb": peak_rss_mb(),
                "batch": batch_report,
                "batch_extended": {
                    "audio_s": round(len(extended) / 16000, 2),
                    "timing": extended_batch.summary(),
                    "text": extended_batch_text,
                    "wer": wer(" ".join([REFERENCE] * 3), extended_batch_text),
                },
                "streams": runs,
                "extended": extended_report,
            }
        )


if __name__ == "__main__":
    print("parakeet spike; python", sys.version.split()[0])
    main()
