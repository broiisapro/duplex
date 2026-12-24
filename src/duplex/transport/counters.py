"""Outbound frame accounting at the media boundary (decision K44).

The eval's concurrency gates and the report read *frame* counts, not sample
counts, because the interface's late-frame budget is per 20 ms frame. The
transports own the two numbers only they can see:

* ``dropped_frames`` — frames refused for a reason other than an intentional
  ``clear_playback()`` (the stale-``turn_id`` epoch rule, a closed transport, a
  failed hand-off to the media stack);
* ``cleared_frames`` — frames that were accepted and then removed by
  ``clear_playback()`` (a barge-in), which is deliberate and separately budgeted.

The ledger also counts, per ``turn_id``, the frames that were accepted and not
removed again, which is the audio of that turn the caller got to hear
(:class:`TurnFrames`). A frame removed because the call ended doesn't count
either: nobody heard it. A synthetic voice has silence before and after its
words, which a listener can't tell from no audio, so the ledger also keeps which
of these frames were audible.

The third number the interface reports, ``late_frames``, is counted one layer up
in :class:`duplex.agent.playback.Playback`: only the pacer knows a frame's
scheduled real-time play slot before it is handed over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from duplex.audio.levels import rms_dbfs
from duplex.core.types import AudioFrame

__all__ = [
    "AUDIBLE_DBFS",
    "FRAME_MS",
    "OutboundLedger",
    "TransportFrameCounters",
    "TurnFrames",
    "is_audible",
]

#: Every outbound frame lasts 20 ms (480 samples at 24 kHz).
FRAME_MS: Final = 20.0
#: A frame at or below this level is silence. The eval's caller uses the same rule.
AUDIBLE_DBFS: Final = -45.0


def is_audible(frame: AudioFrame) -> bool:
    """Whether ``frame`` is louder than :data:`AUDIBLE_DBFS`."""
    return rms_dbfs(frame.pcm) > AUDIBLE_DBFS


@dataclass(frozen=True, slots=True)
class TransportFrameCounters:
    """A transport's cumulative outbound frame counts since it started."""

    accepted_frames: int = 0
    dropped_frames: int = 0
    cleared_frames: int = 0


@dataclass(frozen=True, slots=True)
class TurnFrames:
    """The agent audio of one turn that was handed over and not taken back."""

    turn_id: int
    frames_out: int
    #: Frames from the first to the last audible one, quiet ones between included.
    frames_heard: int = 0
    #: Audible frames only.
    frames_loud: int = 0

    @property
    def played_ms(self) -> float:
        """How long all of the turn's frames last."""
        return self.frames_out * FRAME_MS

    @property
    def heard_ms(self) -> float:
        """How long the voice itself lasts, without the silence around it."""
        return self.frames_heard * FRAME_MS

    @property
    def loud_ms(self) -> float:
        """How much of it is sound; the receiver has less when audio was lost inside."""
        return self.frames_loud * FRAME_MS


@dataclass(slots=True)
class OutboundLedger:
    """Mutable per-transport counter set behind :meth:`snapshot`.

    Every update is constant-time, so the audio path can call it without ever
    awaiting. Frames with ``turn_id=None`` count in the totals only.
    """

    accepted_frames: int = 0
    dropped_frames: int = 0
    cleared_frames: int = 0
    #: One byte per frame of the turn: 1 when it was audible.
    _by_turn: dict[int, bytearray] = field(default_factory=dict)

    def accepted(self, turn_id: int | None = None, *, audible: bool = False) -> None:
        """Count one frame handed to the media path."""
        self.accepted_frames += 1
        if turn_id is not None:
            self._by_turn.setdefault(turn_id, bytearray()).append(audible)

    def dropped(self, count: int = 1) -> None:
        """Count ``count`` frames that never reached the media path."""
        self.dropped_frames += count

    def refused_by_clear(self) -> None:
        """Count one frame a clear stopped before it was accepted."""
        self.cleared_frames += 1

    def removed(self, turn_id: int | None, *, intentional: bool) -> None:
        """Take the newest frame of a turn back: cleared on purpose, or lost with the call.

        Frames play in the order they were accepted, so the ones that have not
        played yet are always a turn's newest.
        """
        if intentional:
            self.cleared_frames += 1
        else:
            self.dropped_frames += 1
        if turn_id is not None:
            self._by_turn[turn_id].pop()

    def turns(self) -> tuple[TurnFrames, ...]:
        """The frames still counted as played, per turn, ordered by ``turn_id``."""
        return tuple(
            TurnFrames(turn_id, len(audible), _audible_span(audible), sum(audible))
            for turn_id, audible in sorted(self._by_turn.items())
        )

    def snapshot(self) -> TransportFrameCounters:
        """The current counts as an immutable value."""
        return TransportFrameCounters(
            accepted_frames=self.accepted_frames,
            dropped_frames=self.dropped_frames,
            cleared_frames=self.cleared_frames,
        )


def _audible_span(audible: bytearray) -> int:
    first = audible.find(1)
    return audible.rfind(1) - first + 1 if first >= 0 else 0
