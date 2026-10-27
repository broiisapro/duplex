"""Outbound frame accounting at the media boundary (decision K44).

The eval's concurrency gates and the report read *frame* counts, not sample
counts, because the interface's late-frame budget is per 20 ms frame. The
transports own the two numbers only they can see:

* ``dropped_frames`` — frames refused for a reason other than an intentional
  ``clear_playback()`` (the stale-``turn_id`` epoch rule, a closed transport, a
  failed hand-off to the media stack);
* ``cleared_frames`` — frames that were accepted and then removed by
  ``clear_playback()`` (a barge-in), which is deliberate and separately budgeted.

The third number the interface reports, ``late_frames``, is counted one layer up
in :class:`duplex.agent.playback.Playback`: only the pacer knows a frame's
scheduled real-time play slot before it is handed over.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["OutboundLedger", "TransportFrameCounters"]


@dataclass(frozen=True, slots=True)
class TransportFrameCounters:
    """A transport's cumulative outbound frame counts since it started."""

    accepted_frames: int = 0
    dropped_frames: int = 0
    cleared_frames: int = 0


@dataclass(slots=True)
class OutboundLedger:
    """Mutable per-transport counter set behind :meth:`snapshot`.

    Every method is a constant-time integer update, so the audio path can call
    it without ever awaiting or allocating.
    """

    accepted_frames: int = 0
    dropped_frames: int = 0
    cleared_frames: int = 0

    def accepted(self) -> None:
        """Count one frame handed to the media path."""
        self.accepted_frames += 1

    def dropped(self, count: int = 1) -> None:
        """Count ``count`` frames lost without an intentional clear."""
        self.dropped_frames += count

    def cleared(self, count: int = 1) -> None:
        """Count ``count`` frames removed by ``clear_playback()``."""
        self.cleared_frames += count

    def snapshot(self) -> TransportFrameCounters:
        """The current counts as an immutable value."""
        return TransportFrameCounters(
            accepted_frames=self.accepted_frames,
            dropped_frames=self.dropped_frames,
            cleared_frames=self.cleared_frames,
        )
