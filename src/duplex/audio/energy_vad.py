"""Frame-level energy VAD: a dBFS threshold with the Silero hysteresis rules.

Used by tests and as a CI fallback where no ONNX session is available. A frame
is speech when its RMS level is at or above ``speech_dbfs`` and stays part of
the running segment while its level is at or above ``exit_dbfs`` (FR-1.5's
hysteresis, expressed in levels instead of probabilities). Event timestamps
are the capture times of the first and last frames of the run, exactly as the
frozen ``VADEngine`` semantics require.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from duplex.audio.levels import rms_dbfs
from duplex.core.types import AudioFrame, SpeechEnd, SpeechStart, VADEvent

__all__ = ["EnergyVAD", "EnergyVADConfig"]

SAMPLE_RATE = 16000


@dataclass(frozen=True, slots=True)
class EnergyVADConfig:
    """dBFS thresholds and durations for :class:`EnergyVAD`."""

    speech_dbfs: float = -45.0
    exit_dbfs: float = -50.0
    min_speech_ms: int = 120
    min_silence_ms: int = 200

    def __post_init__(self) -> None:
        if self.exit_dbfs > self.speech_dbfs:
            msg = (
                "exit_dbfs must be at or below speech_dbfs "
                f"(got {self.exit_dbfs}, {self.speech_dbfs})"
            )
            raise ValueError(msg)
        if self.min_speech_ms < 0 or self.min_silence_ms < 0:
            msg = (
                "min_speech_ms and min_silence_ms must be non-negative "
                f"(got {self.min_speech_ms}, {self.min_silence_ms})"
            )
            raise ValueError(msg)


_DEFAULT_CONFIG: Final = EnergyVADConfig()


class EnergyVAD:
    """Streaming energy-threshold VAD over exact 16 kHz, 20 ms ``AudioFrame``s."""

    def __init__(self, config: EnergyVADConfig = _DEFAULT_CONFIG) -> None:
        self.config = config
        self._min_speech_samples = SAMPLE_RATE * config.min_speech_ms // 1000
        self._min_silence_samples = SAMPLE_RATE * config.min_silence_ms // 1000
        self._in_speech = False
        self._run_start_ns: int | None = None
        self._run_samples = 0
        self._silence_samples = 0
        self._last_speech_end_ns = 0

    def process(self, frame: AudioFrame) -> list[VADEvent]:
        """Consume one 16 kHz frame and return the events it decides."""
        if frame.sample_rate != SAMPLE_RATE:
            msg = f"EnergyVAD consumes {SAMPLE_RATE} Hz frames (got {frame.sample_rate})"
            raise ValueError(msg)
        level = rms_dbfs(frame.pcm)
        events: list[VADEvent] = []
        if not self._in_speech:
            if level >= self.config.speech_dbfs:
                if self._run_start_ns is None:
                    self._run_start_ns = frame.t_mono_ns
                    self._run_samples = 0
                self._run_samples += len(frame.pcm)
                if self._run_samples >= self._min_speech_samples:
                    self._in_speech = True
                    self._silence_samples = 0
                    self._last_speech_end_ns = frame.t_mono_ns
                    events.append(SpeechStart(t_mono_ns=self._run_start_ns))
            else:
                self._run_start_ns = None
                self._run_samples = 0
        elif level >= self.config.exit_dbfs:
            self._silence_samples = 0
            self._last_speech_end_ns = frame.t_mono_ns
        else:
            self._silence_samples += len(frame.pcm)
            if self._silence_samples >= self._min_silence_samples:
                self._in_speech = False
                self._run_start_ns = None
                self._run_samples = 0
                self._silence_samples = 0
                events.append(SpeechEnd(t_mono_ns=self._last_speech_end_ns))
        return events

    def reset(self) -> None:
        """Clear the hysteresis counters; a fresh stream behaves identically."""
        self._in_speech = False
        self._run_start_ns = None
        self._run_samples = 0
        self._silence_samples = 0
        self._last_speech_end_ns = 0
