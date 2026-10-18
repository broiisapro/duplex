"""Question (f): Smart Turn v3.2 (smart-turn-v3.2-cpu.onnx) on onnxruntime.

Preprocessing copied from the reference implementation
(https://github.com/pipecat-ai/smart-turn, inference.py + audio_utils.py,
master 2026-10-17):

  1. truncate to the last 8 s, or pad with zeros *at the beginning* to 8 s;
  2. WhisperFeatureExtractor(chunk_length=8), sampling_rate=16000,
     padding="max_length", max_length=8*16000, truncation=True,
     do_normalize=True -> log-mel input_features (1, 80, 800) float32;
  3. onnxruntime session with ORT_SEQUENTIAL, inter_op 1 thread,
     ORT_ENABLE_ALL; one output, the sigmoid P(complete).

Runs P(complete) on a Kokoro-synthesized complete vs incomplete utterance and
reports the ONNX input signature and CPU inference time.

    uv run python spikes/models/smart_turn.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from common import TMP_DIR, Timings, now_ns, read_wav, resample_to, result_line
from gpu_lock import gpu_lock
from huggingface_hub import hf_hub_download
from transformers import WhisperFeatureExtractor

REPO = "pipecat-ai/smart-turn-v3"
REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
FILENAME = "smart-turn-v3.2-cpu.onnx"
EXPECTED_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def truncate_or_pad(audio: np.ndarray, seconds: float = 8.0, rate: int = 16000) -> np.ndarray:
    """Reference audio_utils.truncate_audio_to_last_n_seconds."""
    max_samples = int(seconds * rate)
    if len(audio) > max_samples:
        return audio[-max_samples:]
    if len(audio) < max_samples:
        return np.pad(audio, (max_samples - len(audio), 0), mode="constant")
    return audio


def build_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options)


def p_complete(
    session: ort.InferenceSession, extractor: WhisperFeatureExtractor, audio16: np.ndarray
) -> float:
    padded = truncate_or_pad(audio16)
    inputs = extractor(
        padded,
        sampling_rate=16000,
        return_tensors="np",
        padding="max_length",
        max_length=8 * 16000,
        truncation=True,
        do_normalize=True,
    )
    features = inputs.input_features.squeeze(0).astype(np.float32)
    features = np.expand_dims(features, axis=0)
    outputs = session.run(None, {session.get_inputs()[0].name: features})
    return float(outputs[0][0].item())


def main() -> None:
    model_path = Path(
        hf_hub_download(REPO, FILENAME, revision=REVISION, cache_dir=str(TMP_DIR / "hf"))
    )
    digest = sha256(model_path)
    assert digest == EXPECTED_SHA256, f"sha mismatch: {digest}"

    extractor = WhisperFeatureExtractor(chunk_length=8)
    with gpu_lock("smart-turn"):
        session = build_session(model_path)
        io = {
            "inputs": [(i.name, i.shape, i.type) for i in session.get_inputs()],
            "outputs": [(o.name, o.shape, o.type) for o in session.get_outputs()],
        }
        print(f"onnx io: {io}")

        reports = {}
        for name in ("complete", "incomplete"):
            audio24, rate24 = read_wav(TMP_DIR / f"{name}.wav")
            audio16 = np.asarray(resample_to(audio24, rate24, 16000), dtype=np.float32)
            run = Timings(f"{name}_inference_ms")
            probabilities = []
            for _ in range(5):
                t0 = now_ns()
                probability = p_complete(session, extractor, audio16)
                run.add_ns(now_ns() - t0)
                probabilities.append(round(probability, 4))
            reports[name] = {
                "audio_s": round(len(audio16) / 16000, 2),
                "probabilities": probabilities,
                "median_probability": float(np.median(probabilities)),
                "inference": run.summary(),
            }
            print(f"{name}: p(complete)={probabilities} inference={run.summary()}")

        result_line(
            {
                "model": FILENAME,
                "revision": REVISION,
                "sha256": digest,
                "io": io,
                "preprocessing": {
                    "pad": "zeros at the beginning to 8 s",
                    "truncate": "keep the last 8 s",
                    "extractor": "WhisperFeatureExtractor(chunk_length=8, do_normalize=True)",
                    "input_shape": "(1, 80, 800) float32",
                },
                "utterances": reports,
            }
        )


if __name__ == "__main__":
    main()
