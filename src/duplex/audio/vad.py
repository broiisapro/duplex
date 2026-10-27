"""Silero VAD v6.2.3 over ONNX (PRD FR-1.5; decision K23).

The model file is pinned in ``config/models.lock.toml`` and resolved through
the registry (``duplex models path silero-vad``). Each inference call takes a
64-sample context prepended to a 512-sample window (576 samples total), a
``[2, 1, 128]`` state tensor carried across calls and the sample rate as an
int64 scalar; the output is the speech probability of the window.

Frames arrive as exact 320-sample 20 ms frames and are buffered into
512-sample windows. Hysteresis follows FR-1.5: ``SpeechStart`` once the
probability is at or above ``speech_threshold`` for at least ``min_speech_ms``
of consecutive windows, ``SpeechEnd`` once it is below ``exit_threshold`` for
at least ``min_silence_ms``. Wall time never enters: the engine maps each
window boundary onto the input frame that contains it, so the returned
timestamps are actual frame capture times, never detection times.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from duplex.core.types import AudioFrame, SpeechEnd, SpeechStart, VADEvent

__all__ = [
    "ScriptedOnnxSession",
    "SileroVAD",
    "VADConfig",
    "default_silero_model_path",
    "load_silero_session",
]

#: Silero v6.2.3 window, context and state shapes (decision K23).
WINDOW_SAMPLES: Final = 512
CONTEXT_SAMPLES: Final = 64
STATE_SHAPE: Final = (2, 1, 128)
SAMPLE_RATE: Final = 16000
#: How many recent input frames are kept to map window boundaries to times.
_FRAME_HISTORY: Final = 16


class OnnxSession(Protocol):
    """The subset of ``onnxruntime.InferenceSession`` the engine uses.

    Tests inject a deterministic implementation; production uses the real
    session built from the pinned model file.
    """

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, Any]
    ) -> list[NDArray[np.float32]]: ...


class ScriptedOnnxSession:
    """Deterministic :class:`OnnxSession` for tests and contract suites.

    Returns the scripted probabilities in order (cycling when exhausted) and a
    state tensor derived from the call count, so the engine's hysteresis and
    timestamp arithmetic can be tested without the model. Every feed is
    recorded: ``feeds[i]["input"]`` and ``feeds[i]["state"]`` are copies of
    what the engine passed on call ``i`` (``inputs[i]`` is a convenience copy
    of the input matrix).
    """

    def __init__(self, probabilities: Sequence[float]) -> None:
        if not probabilities:
            msg = "at least one probability is required"
            raise ValueError(msg)
        self.probabilities = list(probabilities)
        self.calls = 0
        self.feeds: list[dict[str, Any]] = []
        self.inputs: list[NDArray[np.float32]] = []

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, Any]
    ) -> list[NDArray[np.float32]]:
        self.calls += 1
        self.feeds.append({key: np.array(value, copy=True) for key, value in input_feed.items()})
        self.inputs.append(np.array(input_feed["input"], copy=True))
        probability = self.probabilities[(self.calls - 1) % len(self.probabilities)]
        state = np.full(STATE_SHAPE, float(self.calls), dtype=np.float32)
        return [np.array([[probability]], dtype=np.float32), state]


def default_silero_model_path() -> Path:
    """The pinned ``silero_vad.onnx`` path from the model registry."""
    from duplex.models.registry import registry_from_env

    registry = registry_from_env()
    model = registry.lock.model("silero-vad")
    onnx_files = [entry for entry in model.files if entry.path.endswith(".onnx")]
    if len(onnx_files) != 1:
        msg = f"silero-vad: expected exactly one .onnx file, found {len(onnx_files)}"
        raise RuntimeError(msg)
    return registry.file_path(model, onnx_files[0])


def load_silero_session(model_path: Path | None = None) -> ort.InferenceSession:
    """Build the Silero ONNX session (one process-wide graph, shared by VADs).

    ``model_path`` defaults to the pinned model in the registry. The session is
    single-threaded and sequential so several per-call VAD instances can share
    the graph without over-subscribing a loaded machine.
    """
    path = Path(model_path) if model_path is not None else default_silero_model_path()
    if not path.is_file():
        msg = (
            f"Silero VAD model not found at {path}; "
            "run `duplex models pull --profile ci` (or --profile local) first"
        )
        raise FileNotFoundError(msg)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


@dataclass(frozen=True, slots=True)
class VADConfig:
    """Hysteresis thresholds and durations for :class:`SileroVAD` (FR-1.5).

    ``speech_threshold`` starts a speech run and ``exit_threshold`` is the
    lower bar an active segment must keep meeting, so
    ``exit_threshold <= speech_threshold`` (0.35 and 0.5 by default).
    """

    speech_threshold: float = 0.5
    exit_threshold: float = 0.35
    min_speech_ms: int = 120
    min_silence_ms: int = 200

    def __post_init__(self) -> None:
        if not 0.0 <= self.exit_threshold <= self.speech_threshold <= 1.0:
            msg = (
                "thresholds must satisfy 0 <= exit_threshold <= speech_threshold <= 1 "
                f"(got {self.exit_threshold}, {self.speech_threshold})"
            )
            raise ValueError(msg)
        if self.min_speech_ms < 0 or self.min_silence_ms < 0:
            msg = (
                "min_speech_ms and min_silence_ms must be non-negative "
                f"(got {self.min_speech_ms}, {self.min_silence_ms})"
            )
            raise ValueError(msg)


_DEFAULT_CONFIG: Final = VADConfig()


class SileroVAD:
    """Streaming Silero VAD over exact 16 kHz, 20 ms ``AudioFrame``s.

    ``process()`` buffers samples into 512-sample windows and returns any
    events the window decides. ``reset()`` clears the window buffer, the
    64-sample model context, the recurrent state and the hysteresis counters
    so a new session starts from the same state a fresh instance would.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        config: VADConfig = _DEFAULT_CONFIG,
        *,
        session: OnnxSession | None = None,
    ) -> None:
        self.config = config
        path = Path(model_path) if model_path is not None else default_silero_model_path()
        self.model_path = path
        self._session: OnnxSession = session if session is not None else load_silero_session(path)
        self._min_speech_samples = SAMPLE_RATE * config.min_speech_ms // 1000
        self._min_silence_samples = SAMPLE_RATE * config.min_silence_ms // 1000
        self._buffer = np.empty(0, dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
        self._state = np.zeros(STATE_SHAPE, dtype=np.float32)
        self._frames: deque[tuple[int, int, int]] = deque(maxlen=_FRAME_HISTORY)
        self._samples_seen = 0
        self._window_start_sample = 0
        self._in_speech = False
        self._run_start_ns: int | None = None
        self._run_samples = 0
        self._silence_samples = 0
        self._last_speech_end_ns = 0
        if session is None:
            self._infer(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
            self._state = np.zeros(STATE_SHAPE, dtype=np.float32)
            self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)

    def process(self, frame: AudioFrame) -> list[VADEvent]:
        """Consume one 16 kHz frame and return the events its windows decide."""
        if frame.sample_rate != SAMPLE_RATE:
            msg = f"SileroVAD consumes {SAMPLE_RATE} Hz frames (got {frame.sample_rate})"
            raise ValueError(msg)
        pcm = np.asarray(frame.pcm)
        start_sample = self._samples_seen
        self._samples_seen += len(pcm)
        self._frames.append((start_sample, self._samples_seen, frame.t_mono_ns))
        if len(pcm):
            normalized = pcm.astype(np.float32) / 32768.0
            self._buffer = np.concatenate((self._buffer, normalized))

        events: list[VADEvent] = []
        while self._buffer.size >= WINDOW_SAMPLES:
            window = self._buffer[:WINDOW_SAMPLES]
            self._buffer = self._buffer[WINDOW_SAMPLES:]
            window_start = self._window_start_sample
            window_end = window_start + WINDOW_SAMPLES
            self._window_start_sample = window_end
            probability = self._infer(window)
            events.extend(self._apply_probability(probability, window_start, window_end))
        return events

    def reset(self) -> None:
        """Clear model state, buffered audio and hysteresis counters."""
        self._buffer = np.empty(0, dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
        self._state = np.zeros(STATE_SHAPE, dtype=np.float32)
        self._frames.clear()
        self._samples_seen = 0
        self._window_start_sample = 0
        self._in_speech = False
        self._run_start_ns = None
        self._run_samples = 0
        self._silence_samples = 0
        self._last_speech_end_ns = 0

    # -- internals -----------------------------------------------------------

    def _infer(self, window: NDArray[np.float32]) -> float:
        inputs = np.concatenate((self._context, window)).reshape(1, -1)
        outputs = self._session.run(
            None,
            {
                "input": inputs,
                "state": self._state,
                "sr": np.array(SAMPLE_RATE, dtype=np.int64),
            },
        )
        probability = float(np.asarray(outputs[0]).reshape(-1)[0])
        self._state = np.asarray(outputs[1], dtype=np.float32)
        self._context = inputs[0, -CONTEXT_SAMPLES:].copy()
        return probability

    def _apply_probability(
        self, probability: float, window_start: int, window_end: int
    ) -> list[VADEvent]:
        events: list[VADEvent] = []
        if not self._in_speech:
            if probability >= self.config.speech_threshold:
                if self._run_start_ns is None:
                    self._run_start_ns = self._time_for_sample(window_start)
                    self._run_samples = 0
                self._run_samples += WINDOW_SAMPLES
                if self._run_samples >= self._min_speech_samples:
                    self._in_speech = True
                    self._silence_samples = 0
                    self._last_speech_end_ns = self._time_for_sample(window_end - 1)
                    events.append(SpeechStart(t_mono_ns=self._run_start_ns))
            else:
                self._run_start_ns = None
                self._run_samples = 0
        else:
            if probability >= self.config.exit_threshold:
                self._silence_samples = 0
                self._last_speech_end_ns = self._time_for_sample(window_end - 1)
            else:
                self._silence_samples += WINDOW_SAMPLES
                if self._silence_samples >= self._min_silence_samples:
                    self._in_speech = False
                    self._run_start_ns = None
                    self._run_samples = 0
                    self._silence_samples = 0
                    events.append(SpeechEnd(t_mono_ns=self._last_speech_end_ns))
        return events

    def _time_for_sample(self, sample: int) -> int:
        """The capture time of the input frame containing ``sample``."""
        for frame_start, frame_end, t_mono_ns in reversed(self._frames):
            if frame_start <= sample < frame_end:
                return t_mono_ns
        if self._frames:
            return self._frames[0][2]
        return 0
