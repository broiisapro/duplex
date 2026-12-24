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
either: nobody heard it.

The third number the interface reports, ``late_frames``, is counted one layer up
in :class:`duplex.agent.playback.Playback`: only the pacer knows a frame's
scheduled real-time play slot before it is handed over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

__all__ = ["FRAME_MS", "OutboundLedger", "TransportFrameCounters", "TurnFrames"]

#: Every outbound frame lasts 20 ms (480 samples at 24 kHz).
FRAME_MS: Final = 20.0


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

    @property
    def played_ms(self) -> float:
        """The same amount as a duration in milliseconds."""
        return self.frames_out * FRAME_MS


@dataclass(slots=True)
class OutboundLedger:
    """Mutable per-transport counter set behind :meth:`snapshot`.

    Every update is constant-time, so the audio path can call it without ever
    awaiting. Frames with ``turn_id=None`` count in the totals only.
    """

    accepted_frames: int = 0
    dropped_frames: int = 0
    cleared_frames: int = 0
    _by_turn: dict[int, int] = field(default_factory=dict)

    def accepted(self, turn_id: int | None = None) -> None:
        """Count one frame handed to the media path."""
        self.accepted_frames += 1
        if turn_id is not None:
            self._by_turn[turn_id] = self._by_turn.get(turn_id, 0) + 1

    def dropped(self, count: int = 1) -> None:
        """Count ``count`` frames that never reached the media path."""
        self.dropped_frames += count

    def refused_by_clear(self) -> None:
        """Count one frame a clear stopped before it was accepted."""
        self.cleared_frames += 1

    def removed(self, turn_id: int | None, *, intentional: bool) -> None:
        """Take one accepted frame back: cleared on purpose, or lost with the call."""
        if intentional:
            self.cleared_frames += 1
        else:
            self.dropped_frames += 1
        if turn_id is not None:
            self._by_turn[turn_id] -= 1

    def turns(self) -> tuple[TurnFrames, ...]:
        """The frames still counted as played, per turn, ordered by ``turn_id``."""
        return tuple(
            TurnFrames(turn_id, self._by_turn[turn_id]) for turn_id in sorted(self._by_turn)
        )

    def snapshot(self) -> TransportFrameCounters:
        """The current counts as an immutable value."""
        return TransportFrameCounters(
            accepted_frames=self.accepted_frames,
            dropped_frames=self.dropped_frames,
            cleared_frames=self.cleared_frames,
        )
