"""Core value types shared by every Duplex component.

These definitions are a shared interface contract: a change to them needs a
``contract:`` pull request of its own.

Conventions that apply to every component:

* all internal audio is ``int16`` mono; caller audio is 16 kHz and agent audio
  is 24 kHz; a 20 ms frame is exactly 320 samples at 16 kHz and 480 samples at
  24 kHz;
* timestamps are nanoseconds on a local ``time.monotonic_ns()`` clock (never
  ``time.time()``) and never compared across processes;
* every outbound :class:`AudioFrame` and every LLM/TTS task carries the
  ``turn_id`` of the turn it belongs to.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

#: Sample rates a valid :class:`AudioFrame` may carry. 16 kHz is the inbound
#: (caller) rate, 24 kHz the outbound (agent) rate; 8 kHz and 48 kHz appear in
#: tests and the Phase 5 SIP path.
ALLOWED_SAMPLE_RATES: Final[frozenset[int]] = frozenset({8000, 16000, 24000, 48000})


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class AudioFrame:
    """A block of mono PCM audio.

    ``pcm`` is a 1-D ``numpy`` array of ``int16`` samples; ``sample_rate`` is
    the rate the samples are at; ``t_mono_ns`` is the capture/creation time on
    the local monotonic clock; ``turn_id`` ties the frame to a conversation
    turn (``None`` only for frames that belong to no turn, e.g. test tones).

    Frame duration must be ``len(pcm) / sample_rate`` seconds exactly; callers
    that need 20 ms frames use 320 samples at 16 kHz and 480 samples at 24 kHz.
    """

    pcm: NDArray[np.int16]
    sample_rate: int
    t_mono_ns: int
    turn_id: int | None = None

    def __post_init__(self) -> None:
        if self.pcm.dtype != np.int16:
            msg = f"AudioFrame.pcm must be int16 (got {self.pcm.dtype})"
            raise ValueError(msg)
        if self.pcm.ndim != 1:
            msg = f"AudioFrame.pcm must be 1-D mono (got shape {self.pcm.shape})"
            raise ValueError(msg)
        if self.sample_rate not in ALLOWED_SAMPLE_RATES:
            allowed = ", ".join(str(rate) for rate in sorted(ALLOWED_SAMPLE_RATES))
            msg = f"AudioFrame.sample_rate must be one of {allowed} (got {self.sample_rate})"
            raise ValueError(msg)

    @property
    def duration_ms(self) -> float:
        """Exact duration in milliseconds: ``1000 * len(pcm) / sample_rate``."""
        return 1000.0 * len(self.pcm) / self.sample_rate

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AudioFrame):
            return NotImplemented
        return (
            self.sample_rate == other.sample_rate
            and self.t_mono_ns == other.t_mono_ns
            and self.turn_id == other.turn_id
            and self.pcm.dtype == other.pcm.dtype
            and self.pcm.shape == other.pcm.shape
            and bool(np.array_equal(self.pcm, other.pcm))
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"AudioFrame(samples={self.pcm.shape[0]}, sample_rate={self.sample_rate}, "
            f"t_mono_ns={self.t_mono_ns}, turn_id={self.turn_id})"
        )


@dataclass(frozen=True, slots=True)
class PlaybackStats:
    """Cumulative outbound-playback accounting since transport start.

    ``played_samples`` counts samples actually handed to the audio path,
    ``dropped_samples`` counts samples discarded by ``clear_playback()`` or by
    the stale-``turn_id`` drop rule in ``Transport.play()``, and
    ``queued_samples`` is the current lookahead not yet played. Together they
    make playback accounting exact (frozen semantics item 3).
    """

    played_samples: int = 0
    dropped_samples: int = 0
    queued_samples: int = 0


@dataclass(frozen=True, slots=True)
class ToolCall:
    """An LLM-requested tool call with raw, JSON-parseable arguments."""

    id: str
    name: str
    args_json: str


# Valid :class:`Message` roles, matching the OpenAI-style chat shape.
type Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True, slots=True)
class Message:
    """One entry of LLM conversation history.

    ``tool_calls`` is set on assistant messages that request tools;
    ``tool_call_id`` is set on tool-result messages. ``interrupted`` marks an
    assistant message whose playback was cut short: ``content`` then holds only
    the words the caller actually heard (frozen semantics: FR-1.13).
    """

    role: Role
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    interrupted: bool = False


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool exposed to the LLM: a name, a description and a JSON-Schema object."""

    name: str
    description: str
    parameters: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class SpeechStart:
    """Speech onset. ``t_mono_ns`` is the capture time of the first speech frame."""

    t_mono_ns: int


@dataclass(frozen=True, slots=True)
class SpeechEnd:
    """Speech offset. ``t_mono_ns`` is the capture time of the last speech frame."""

    t_mono_ns: int


type VADEvent = SpeechStart | SpeechEnd
# What ``VADEngine.process`` returns. Frozen semantics: ``t_mono_ns`` is the time
# of the first/last frame of the speech segment as captured on the local
# monotonic clock, never the detection time. Detection delay is a separate
# field or metric, not this timestamp.

type ASRKind = Literal["partial", "final"]


@dataclass(frozen=True, slots=True)
class ASREvent:
    """An ASR partial or the single final of a user turn.

    ``t_mono_ns`` is the capture time of the last audio frame included in the
    transcript; ``turn_id`` is the turn the text belongs to. ``language`` is
    the spoken language of a final, such as ``"en"`` or ``"fr"``, and ``None``
    when the engine does not report one.
    """

    kind: ASRKind
    text: str
    t_mono_ns: int
    turn_id: int
    language: str | None = None


@dataclass(frozen=True, slots=True)
class TextDelta:
    """One streamed LLM text token (or token group)."""

    text: str


@dataclass(frozen=True, slots=True)
class ToolCallStarted:
    """The model has begun to write a call of this tool.

    Its ``ToolCallEvent`` follows, unless the stream ends first.
    """

    name: str


@dataclass(frozen=True, slots=True)
class ToolCallEvent:
    """An LLM tool call. ``args_json`` is always JSON-parseable."""

    id: str
    name: str
    args_json: str


@dataclass(frozen=True, slots=True)
class Done:
    """Normal stream end: token usage and the provider's finish reason."""

    usage: Mapping[str, int]
    finish_reason: str


type LLMEvent = TextDelta | ToolCallStarted | ToolCallEvent | Done
# What ``LLMProvider.stream`` yields: deltas and tool calls, then ``Done``. A
# provider may announce a tool call with ``ToolCallStarted`` before it is complete.


class ToolError(Exception):
    """A domain error raised by ``ToolBackend.call`` toward the LLM.

    ``code`` is a short machine-readable identifier (for example
    ``"booking_not_found"``); ``message`` is a human/LLM-readable explanation.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class Priority(IntEnum):
    """ModelHost request priority, ordered ``ASR > LLM > TTS``.

    Larger values run first: ASR turns preempt LLM generation, which preempts
    TTS synthesis. ``ModelHost`` serializes equal-priority requests FIFO.
    """

    ASR = 3
    LLM = 2
    TTS = 1


__all__ = [
    "ALLOWED_SAMPLE_RATES",
    "ASREvent",
    "ASRKind",
    "AudioFrame",
    "Done",
    "LLMEvent",
    "Message",
    "PlaybackStats",
    "Priority",
    "Role",
    "SpeechEnd",
    "SpeechStart",
    "TextDelta",
    "ToolCall",
    "ToolCallEvent",
    "ToolCallStarted",
    "ToolError",
    "ToolSpec",
    "VADEvent",
]
