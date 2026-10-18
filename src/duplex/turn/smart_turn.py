"""Smart Turn v3.2 end-of-turn detector over ONNX (PRD FR-1.9; decision K22).

The reference implementation (``pipecat-ai/smart-turn`` commit
``6724325ef6edf07056c00da4f603c85e2eae6828``, ``inference.py``) feeds the
model Whisper log-mel features of the last ≤ 8 s of audio and reads a sigmoid
probability from the single output — the ONNX graph already includes the
sigmoid, so the raw output *is* P(complete). Feature extraction is our numpy
port (:mod:`duplex.turn.features`); inference runs on a dedicated single-thread
executor so the event loop never blocks, and the ONNX session is configured
with one intra-op and one inter-op thread for the shared, single-core CI
machine.

The model file is pinned in ``config/models.lock.toml`` and resolved through
the registry (``duplex models path smart-turn``).
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from duplex.turn.features import whisper_log_mel

__all__ = ["SmartTurn", "default_smart_turn_model_path"]

_INPUT_NAME = "input_features"

logger = logging.getLogger(__name__)


class TurnOnnxSession(Protocol):
    """The subset of ``onnxruntime.InferenceSession`` this detector uses."""

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, Any]
    ) -> list[NDArray[np.float32]]: ...


def default_smart_turn_model_path() -> Path:
    """The pinned ``smart-turn-v3.2-cpu.onnx`` path from the model registry."""
    from duplex.models.registry import registry_from_env

    registry = registry_from_env()
    model = registry.lock.model("smart-turn")
    onnx_files = [entry for entry in model.files if entry.path.endswith(".onnx")]
    if len(onnx_files) != 1:
        msg = f"smart-turn: expected exactly one .onnx file, found {len(onnx_files)}"
        raise RuntimeError(msg)
    return registry.file_path(model, onnx_files[0])


def _build_session(model_path: Path) -> ort.InferenceSession:
    if not model_path.is_file():
        msg = (
            f"Smart Turn model not found at {model_path}; "
            "run `duplex models pull --profile ci` (or --profile local) first"
        )
        raise FileNotFoundError(msg)
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )


class SmartTurn:
    """``TurnDetector`` over the pinned Smart Turn v3.2 CPU ONNX model.

    ``p_complete()`` accepts mono 16 kHz ``int16`` or ``float32`` in [-1, 1],
    keeps the last 8 s (zero-padding shorter audio at the beginning) and
    returns the model's sigmoid probability. Feature extraction and inference
    run on one dedicated worker thread; ``close()`` releases it.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        session: TurnOnnxSession | None = None,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        path = Path(model_path) if model_path is not None else default_smart_turn_model_path()
        self.model_path = path
        self._session: TurnOnnxSession = session if session is not None else _build_session(path)
        self._executor = executor or ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="smart-turn"
        )
        self._owns_executor = executor is None
        self._closed = False
        if session is None:
            self._run_inference(np.zeros(16000, dtype=np.int16))

    @property
    def closed(self) -> bool:
        return self._closed

    async def p_complete(self, audio_16k: NDArray[np.int16] | NDArray[np.float32]) -> float:
        """Probability that the caller's turn is complete, in [0, 1]."""
        if self._closed:
            msg = "SmartTurn is closed"
            raise RuntimeError(msg)
        audio = cast("NDArray[np.int16] | NDArray[np.float32]", np.array(audio_16k, copy=True))
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: self._run_inference(audio))

    def close(self) -> None:
        """Shut the worker thread down; idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._owns_executor:
            self._executor.shutdown(wait=False)

    # -- internals -----------------------------------------------------------

    def _run_inference(self, audio_16k: NDArray[np.int16] | NDArray[np.float32]) -> float:
        started_ns = time.monotonic_ns()
        features = whisper_log_mel(audio_16k)
        outputs = self._session.run(None, {_INPUT_NAME: features[np.newaxis, :, :]})
        probability = float(np.asarray(outputs[0]).reshape(-1)[0])
        elapsed_ms = (time.monotonic_ns() - started_ns) / 1_000_000.0
        logger.info("smart-turn inference: %.1f ms (p=%.4f)", elapsed_ms, probability)
        return probability
