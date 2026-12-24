"""Per-session and process runtime statistics for the API.

``GET /api/sessions/{id}/stats`` and the ``runtime`` block of ``GET /api/health``
read these numbers. They come from three places and are never estimated:

* the pacer (:class:`~duplex.agent.playback.Playback`) counts the frames it
  hands to the transport and how many of those missed their real-time play slot;
* the transport counts frames it refused (other than by an intentional
  ``clear_playback()``) and frames a barge-in cleared, and keeps the frames
  that did play per turn;
* the model hosts and the loop-lag monitor report queue-wait p95 per role and
  the event-loop lag p99, and :func:`duplex.telemetry.runtime_stats.process_rss_mb`
  reports the process's peak RSS.

A session's numbers are frozen when it ends and served for
:data:`ENDED_STATS_TTL_S` afterwards, so a caller that hangs up can still read
what happened during the call.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Final, TypedDict, cast

from duplex.server.engines import EngineSetLike
from duplex.telemetry.loop_lag import LoopLagMonitor, LoopLagStats
from duplex.telemetry.runtime_stats import (
    ModelHostSnapshot,
    SupportsStats,
)
from duplex.telemetry.runtime_stats import (
    snapshot as runtime_snapshot,
)
from duplex.transport.counters import TransportFrameCounters, TurnFrames

__all__ = [
    "ENDED_STATS_TTL_S",
    "HOST_ROLES",
    "RuntimeHealth",
    "RuntimeStats",
    "SessionRuntimeStats",
    "model_hosts_from_engines",
]

logger = logging.getLogger(__name__)

#: How long a finished session's stats stay readable.
ENDED_STATS_TTL_S: Final = 600.0
#: The same window in nanoseconds (the manager's clock is monotonic ns).
ENDED_STATS_TTL_NS: Final = int(ENDED_STATS_TTL_S * 1_000_000_000)
#: The model roles whose queue wait the stats report, in the order the API lists them.
HOST_ROLES: Final[tuple[str, str, str]] = ("asr", "llm", "tts")


class RuntimeHealth(TypedDict):
    """The ``runtime`` block of ``GET /api/health``."""

    rss_mb: float
    open_files: int
    tasks: int
    loop_lag_p99_ms: float
    sessions_active: int


@dataclass(frozen=True, slots=True)
class SessionRuntimeStats:
    """One session's runtime numbers."""

    session_id: str
    ended: bool
    outbound_frames: int
    late_frames: int
    dropped_frames: int
    cleared_frames: int
    host_queue_wait_p95_ms: dict[str, float]
    loop_lag_p99_ms: float
    rss_mb: float
    open_files: int = 0
    tasks: int = 0
    turns: tuple[TurnFrames, ...] = ()

    @property
    def late_frame_rate(self) -> float:
        """Late frames as a fraction of the frames handed over (0.0 with none)."""
        if self.outbound_frames <= 0:
            return 0.0
        return self.late_frames / self.outbound_frames

    def as_dict(self) -> dict[str, Any]:
        """The JSON shape of ``GET /api/sessions/{id}/stats``."""
        return {
            "session_id": self.session_id,
            "ended": self.ended,
            "outbound_frames": self.outbound_frames,
            "late_frames": self.late_frames,
            "late_frame_rate": self.late_frame_rate,
            "dropped_frames": self.dropped_frames,
            "cleared_frames": self.cleared_frames,
            "host_queue_wait_p95_ms": dict(self.host_queue_wait_p95_ms),
            "loop_lag_p99_ms": self.loop_lag_p99_ms,
            "rss_mb": self.rss_mb,
            "open_files": self.open_files,
            "tasks": self.tasks,
            "turns": [
                {
                    "turn_id": turn.turn_id,
                    "frames_out": turn.frames_out,
                    "played_ms": turn.played_ms,
                    "heard_ms": turn.heard_ms,
                    "loud_ms": turn.loud_ms,
                }
                for turn in self.turns
            ],
        }


class RuntimeStats:
    """Collects the process- and session-scoped numbers the API reports.

    ``loop_lag`` is the process's live :class:`LoopLagMonitor` when the server
    runs (``duplex serve`` starts one); ``model_hosts`` maps a role
    (``asr``/``llm``/``tts``) to its ``ModelHost``. Both are optional, so tests
    and the fake profile report honest zeros instead of guessing.
    """

    def __init__(
        self,
        *,
        loop_lag: LoopLagMonitor | LoopLagStats | None = None,
        model_hosts: dict[str, SupportsStats] | None = None,
    ) -> None:
        self._loop_lag = loop_lag
        self._model_hosts: dict[str, SupportsStats] = dict(model_hosts or {})

    @classmethod
    def from_engines(
        cls,
        engines: EngineSetLike,
        *,
        loop_lag: LoopLagMonitor | LoopLagStats | None = None,
    ) -> RuntimeStats:
        """Build the collector for a loaded engine set (real hosts where present)."""
        return cls(loop_lag=loop_lag, model_hosts=model_hosts_from_engines(engines))

    def health(self, *, sessions_active: int) -> RuntimeHealth:
        """The ``runtime`` block of ``GET /api/health``."""
        snap = runtime_snapshot(
            loop_lag=self._loop_lag, model_hosts=self._model_hosts, open_sessions=sessions_active
        )
        return {
            "rss_mb": snap["rss_mb"],
            "open_files": snap["open_files"],
            "tasks": snap["tasks"],
            "loop_lag_p99_ms": snap["loop_lag_ms"]["p99"],
            "sessions_active": sessions_active,
        }

    def sample(
        self,
        session_id: str,
        *,
        playback: object | None = None,
        transport: object | None = None,
        ended: bool,
    ) -> SessionRuntimeStats:
        """One session's numbers at this instant (a pure read)."""
        counters = _frame_counters(transport)
        handed = _int_attr(playback, "frames_forwarded")
        outbound = handed if handed > 0 else counters.accepted_frames
        snap = runtime_snapshot(loop_lag=self._loop_lag, model_hosts=self._model_hosts)
        modelhost = snap["modelhost"]
        return SessionRuntimeStats(
            session_id=session_id,
            ended=ended,
            outbound_frames=outbound,
            late_frames=_int_attr(playback, "late_frames"),
            dropped_frames=counters.dropped_frames,
            cleared_frames=counters.cleared_frames,
            host_queue_wait_p95_ms={role: _wait_ms(modelhost.get(role)) for role in HOST_ROLES},
            loop_lag_p99_ms=snap["loop_lag_ms"]["p99"],
            rss_mb=snap["rss_mb"],
            open_files=snap["open_files"],
            tasks=snap["tasks"],
            turns=_turn_frames(transport),
        )


def model_hosts_from_engines(engines: EngineSetLike) -> dict[str, SupportsStats]:
    """Resolve the process's ``ModelHost`` objects per role, where they exist.

    ``ParakeetASR``/``WhisperASR``/``KokoroTTS`` each own one ``ModelHost``; the
    local LLM's host is shared per model path and resolved lazily by the
    provider, so it is looked up through the same factory the provider uses
    (a lookup only: the host loads when the first session asks it to). The fake
    profile has no hosts and therefore reports zeros.
    """
    hosts: dict[str, SupportsStats] = {}
    for role in ("asr", "tts"):
        host = getattr(getattr(engines, role, None), "_host", None)
        if host is not None and hasattr(host, "stats"):
            hosts[role] = cast(SupportsStats, host)
    llm = _llm_host(engines)
    if llm is not None:
        hosts["llm"] = llm
    return hosts


def _llm_host(engines: EngineSetLike) -> SupportsStats | None:
    name = engines.names.get("llm", "")
    if not name.startswith("mlx:"):
        return None
    model = name.split(":", 1)[1]
    try:
        from duplex.llm.mlx_local import shared_model_host
        from duplex.models.registry import registry_from_env

        host = shared_model_host(registry_from_env().model_path(model))
    except Exception as exc:  # the lock or the model may be absent on a dev box
        logger.warning("stats: no LLM model host for %r (%s)", name, exc)
        return None
    return host


def _frame_counters(transport: object | None) -> TransportFrameCounters:
    getter = getattr(transport, "frame_counters", None)
    if getter is None:
        return TransportFrameCounters()
    counters = getter()
    return counters if isinstance(counters, TransportFrameCounters) else TransportFrameCounters()


def _turn_frames(transport: object | None) -> tuple[TurnFrames, ...]:
    getter = getattr(transport, "turn_frames", None)
    return tuple(getter()) if getter is not None else ()


def _int_attr(source: object | None, name: str) -> int:
    value = getattr(source, name, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _wait_ms(stats: ModelHostSnapshot | None) -> float:
    return float(stats["wait_ms_p95"]) if stats is not None else 0.0
