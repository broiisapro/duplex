"""Bonus: Silero VAD ONNX input/state signature on onnxruntime 1.31.

Pins the v6.2.3 tag (commit 5cd7945676eb32225748052e2e6a0580e4686a08) and
verifies the sha256 from the architecture draft.

Signature at 16 kHz (from the pinned reference `utils_vad.py`):
  * ``input``   float32 [batch, 576] = 64-sample context + the 512-sample frame;
  * ``state``   float32 [2, batch, 128], zeroed per stream;
  * ``sr``      int64 scalar (16000);
  * outputs ``output`` (speech probability) and ``state`` (to carry over).
After each call the context becomes the last 64 samples of the input.

    uv run python spikes/models/silero_vad.py
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from common import TMP_DIR, now_ns, read_wav, resample_to, result_line

COMMIT = "5cd7945676eb32225748052e2e6a0580e4686a08"
URL = f"https://github.com/snakers4/silero-vad/raw/{COMMIT}/src/silero_vad/data/silero_vad.onnx"
EXPECTED_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
FRAME = 512
CONTEXT = 64


def fetch(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256, f"sha mismatch: {digest}"
    return digest


class StreamingVAD:
    """The reference wrapper's state/context mechanics, one frame at a time."""

    def __init__(self, session: ort.InferenceSession) -> None:
        self.session = session
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.context, frame.reshape(1, -1).astype(np.float32)], axis=1)
        outputs = self.session.run(
            None,
            {"input": x, "state": self.state, "sr": np.array(16000, dtype=np.int64)},
        )
        probability, state = float(outputs[0][0][0]), outputs[1]
        self.state = state.astype(np.float32)
        self.context = x[..., -CONTEXT:]
        return probability


def main() -> None:
    model_path = TMP_DIR / "silero_vad_v6.2.3.onnx"
    digest = fetch(model_path)
    session = ort.InferenceSession(str(model_path))
    io = {
        "inputs": [(i.name, i.shape, i.type) for i in session.get_inputs()],
        "outputs": [(o.name, o.shape, o.type) for o in session.get_outputs()],
    }
    print(f"onnx io: {io}")

    audio24, rate24 = read_wav(TMP_DIR / "complete.wav")
    audio16 = np.asarray(resample_to(audio24, rate24, 16000), dtype=np.float32)

    # Fresh-state probes: silence vs mid-speech.
    probes = {}
    for label, frame in (
        ("silence", np.zeros(FRAME, dtype=np.float32)),
        ("speech_mid", audio16[16000 : 16000 + FRAME]),
    ):
        vad = StreamingVAD(session)
        probes[label] = round(vad(frame), 4)

    # Sequential pass over the whole utterance, state and context carried.
    vad = StreamingVAD(session)
    start = now_ns()
    probabilities = [
        vad(audio16[index : index + FRAME]) for index in range(0, len(audio16) - FRAME + 1, FRAME)
    ]
    elapsed_ms = (now_ns() - start) / 1e6
    print(f"probes: {probes}")
    print(
        f"sequential: {len(probabilities)} frames in {elapsed_ms:.0f} ms "
        f"({elapsed_ms / len(probabilities):.2f} ms/frame), "
        f"max={max(probabilities):.3f}, mean={np.mean(probabilities):.3f}"
    )

    result_line(
        {
            "model": "silero_vad.onnx",
            "commit": COMMIT,
            "sha256": digest,
            "onnxruntime": ort.__version__,
            "io": io,
            "input_samples": FRAME + CONTEXT,
            "probes": probes,
            "sequential": {
                "frames": len(probabilities),
                "total_ms": round(elapsed_ms, 1),
                "ms_per_frame": round(elapsed_ms / len(probabilities), 3),
                "max_probability": round(max(probabilities), 3),
                "mean_probability": round(float(np.mean(probabilities)), 3),
                "last_10": [round(p, 3) for p in probabilities[-10:]],
            },
        }
    )


if __name__ == "__main__":
    main()
