"""The session manager: rooms, tokens, supervised sessions and capacity.

``SessionManager.create()`` mints the caller and agent tokens for a fresh room
named ``duplex-<session_id>``, connects the agent's ``LiveKitTransport``,
builds one :class:`~duplex.agent.session.AgentSession` over the shared engines
and runs it in a supervised task. The agent participant has joined by the time
``create()`` returns, which is what makes ``POST /api/session`` + a browser
``Room.connect`` work within the two-second budget of FR-1.1.

Lifecycle rules:

* at most ``max_sessions`` (default 8) live sessions; the ninth raises
  :class:`CapacityError` and the API answers ``429 {"error": "capacity"}``;
* a session ends when its loop returns (``session.end`` from the agent, the
  caller's track ending, a transport error) or on :meth:`close_session` /
  :meth:`shutdown`; teardown is awaited for at most two seconds, then the task
  is cancelled;
* a session that is still running two seconds after its caller left is ended the
  same way, so a model that hangs can't fill the server with dead calls;
* every session's task is removed from the manager before ``create()`` can
  reuse its capacity, and closing the manager is idempotent;
* a finished session's runtime stats stay readable for ten minutes
  (:meth:`session_runtime_stats`), then expire.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from duplex.agent.config import DEFAULT_VOICE, SessionConfig
from duplex.agent.ports import NullTracer, Tracer
from duplex.core.clock import Clock, MonotonicClock
from duplex.core.config import Settings
from duplex.core.protocols import Transport
from duplex.server.engines import EngineSetLike, build_session
from duplex.server.recorder import DEFAULT_RECORDINGS_DIR, RecordingTransport, SessionRecorder
from duplex.server.scripts import EvalScript, EvalScriptsRequireFakeEngines
from duplex.server.stats import ENDED_STATS_TTL_NS, RuntimeStats, SessionRuntimeStats
from duplex.server.tokens import DEFAULT_TOKEN_TTL_S, LiveKitCredentials

__all__ = [
    "CapacityError",
    "RoomAssignment",
    "SessionInfo",
    "SessionManager",
    "SessionStats",
]

logger = logging.getLogger(__name__)

#: Budget for one session's teardown before its task is cancelled (PRD §5).
TEARDOWN_BUDGET_S = 2.0
#: How long a session may go on after its caller has left. It normally ends at
#: once; one that waits for a model that hangs would keep its slot for good.
CALLER_LEFT_GRACE_S = 2.0
#: Prefix of every room and participant identity this manager creates.
ROOM_PREFIX = "duplex-"


class CapacityError(RuntimeError):
    """Every session slot is taken (the API answers 429)."""


@dataclass(frozen=True, slots=True)
class RoomAssignment:
    """Everything a transport factory needs to join one room."""

    room: str
    url: str
    identity: str
    token: str


@dataclass(frozen=True, slots=True)
class SessionInfo:
    """What ``POST /api/session`` returns to the caller."""

    session_id: str
    room: str
    token: str
    livekit_url: str
    agent_identity: str


@dataclass(frozen=True, slots=True)
class SessionStats:
    """The manager's counters for ``GET /api/health``."""

    active: int
    total_created: int
    total_completed: int
    total_failed: int

    def as_dict(self) -> dict[str, int]:
        return {
            "active": self.active,
            "total_created": self.total_created,
            "total_completed": self.total_completed,
            "total_failed": self.total_failed,
        }


@dataclass
class _SessionRecord:
    """One live session: its transport, the session object and its task."""

    session_id: str
    room: str
    transport: Transport
    recorder: SessionRecorder | None = None
    tracer: Tracer | None = None
    session: Any = None
    task: asyncio.Task[None] | None = None
    #: Ends the session when it outlives its caller.
    watcher: asyncio.Task[None] | None = None
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    end_reason: str | None = None


def _default_transport_factory(
    settings: Settings, clock: Clock
) -> Callable[[RoomAssignment], Transport]:
    """The real (LiveKit) transport factory for ``settings``."""

    def factory(assignment: RoomAssignment) -> Transport:
        from duplex.transport.livekit_rt import (  # type: ignore[import-not-found, unused-ignore]
            LiveKitTransport,
        )

        transport: Transport = LiveKitTransport(
            assignment.url, assignment.token, identity=assignment.identity, clock=clock
        )
        return transport

    return factory


class SessionManager:
    """Admission control and supervision for the agent's live sessions."""

    def __init__(
        self,
        engines: EngineSetLike,
        settings: Settings,
        *,
        max_sessions: int = 8,
        clock: Clock | None = None,
        transport_factory: Callable[[RoomAssignment], Transport] | None = None,
        session_factory: Callable[..., Any] | None = None,
        tracer_factory: Callable[[str], Tracer] | None = None,
        credentials: LiveKitCredentials | None = None,
        token_ttl_s: int = DEFAULT_TOKEN_TTL_S,
        recording_root: Path | None = DEFAULT_RECORDINGS_DIR,
        runtime: RuntimeStats | None = None,
    ) -> None:
        if max_sessions <= 0:
            msg = f"max_sessions must be positive (got {max_sessions})"
            raise ValueError(msg)
        self._engines = engines
        self._settings = settings
        self._max_sessions = max_sessions
        self._clock = clock or MonotonicClock()
        self._credentials = credentials or LiveKitCredentials.from_settings(settings)
        self._token_ttl_s = token_ttl_s
        self._transport_factory = transport_factory or _default_transport_factory(
            settings, self._clock
        )
        # The default factory comes from the agent and is typed over its EngineSet;
        # the manager only relies on the EngineSetLike shape (tests inject a
        # session factory of their own over a double).
        self._session_factory = session_factory or cast(Callable[..., Any], build_session)
        self._tracer_factory = tracer_factory or (lambda _session_id: NullTracer())
        self._recording_root = recording_root
        self._runtime = runtime or RuntimeStats()
        self._sessions: dict[str, _SessionRecord] = {}
        #: Finished sessions' frozen stats, keyed by id, with the end time.
        self._ended_stats: dict[str, tuple[int, SessionRuntimeStats]] = {}
        self._lock = asyncio.Lock()
        self._closed = False
        self._total_created = 0
        self._total_completed = 0
        self._total_failed = 0

    # -- read-only view ------------------------------------------------------

    @property
    def engines(self) -> EngineSetLike:
        """The shared engines (the health endpoint reads their names)."""
        return self._engines

    @property
    def settings(self) -> Settings:
        """The process settings this manager was built with."""
        return self._settings

    @property
    def max_sessions(self) -> int:
        """The hard session limit (PRD: 8)."""
        return self._max_sessions

    @property
    def runtime(self) -> RuntimeStats:
        """The process runtime collector behind the health and stats endpoints."""
        return self._runtime

    def stats(self) -> SessionStats:
        """Active sessions and lifetime totals."""
        return SessionStats(
            active=len(self._sessions),
            total_created=self._total_created,
            total_completed=self._total_completed,
            total_failed=self._total_failed,
        )

    def session_ids(self) -> list[str]:
        """The ids of the live sessions, for diagnostics."""
        return list(self._sessions)

    def session_runtime_stats(self, session_id: str) -> SessionRuntimeStats | None:
        """One session's stats: live, or frozen for 10 minutes after it ended.

        ``None`` means the id was never seen or its ten-minute window expired;
        the API turns that into a ``404``.
        """
        self._prune_ended_stats()
        record = self._sessions.get(session_id)
        if record is not None:
            return self._runtime.sample(
                session_id,
                playback=getattr(record.session, "playback", None),
                transport=record.transport,
                ended=False,
            )
        entry = self._ended_stats.get(session_id)
        return entry[1] if entry is not None else None

    def _prune_ended_stats(self) -> None:
        """Drop frozen reports older than the retention window."""
        if not self._ended_stats:
            return
        now_ns = self._clock.now_ns()
        stale = [
            session_id
            for session_id, (ended_ns, _report) in self._ended_stats.items()
            if now_ns - ended_ns > ENDED_STATS_TTL_NS
        ]
        for session_id in stale:
            del self._ended_stats[session_id]

    # -- lifecycle -----------------------------------------------------------

    async def create(
        self,
        voice: str | None = None,
        *,
        scripts: EvalScript | None = None,
    ) -> SessionInfo:
        """Start one session and return the caller's join details.

        Reserves a slot, connects the agent (awaiting the join so the caller can
        connect immediately), builds the session and starts its task. Raises
        :class:`CapacityError` when every slot is taken and
        :class:`~duplex.server.scripts.EvalScriptsRequireFakeEngines` when
        ``scripts`` is given to a real-engine server.
        """
        session_id = uuid.uuid4().hex[:12]
        return await self._start(session_id, f"{ROOM_PREFIX}{session_id}", voice, scripts)

    async def join(self, room: str) -> str:
        """Answer a caller who is already in ``room`` (``<kind>-<session id>``).

        Returns the session id. Raises like :meth:`create`.
        """
        session_id = room.partition("-")[2]
        return (await self._start(session_id, room, None, None)).session_id

    async def wait_ended(self, session_id: str) -> None:
        """Return once the session has ended (at once for an unknown id)."""
        record = self._sessions.get(session_id)
        if record is not None:
            await record.finished.wait()

    async def _start(
        self, session_id: str, room: str, voice: str | None, scripts: EvalScript | None
    ) -> SessionInfo:
        async with self._lock:
            if self._closed:
                msg = "the session manager is shut down"
                raise RuntimeError(msg)
            if len(self._sessions) >= self._max_sessions:
                raise CapacityError(f"{self._max_sessions} sessions are already active")
            self._prune_ended_stats()
            session_engines = self._engines
            if scripts is not None:
                session_engines = self._scripted_engines(scripts)
            agent_identity = f"agent-{session_id}"
            caller_identity = f"caller-{session_id}"
            assignment = RoomAssignment(
                room=room,
                url=self._credentials.url,
                identity=agent_identity,
                token=self._credentials.agent_token(
                    room=room, identity=agent_identity, ttl_s=self._token_ttl_s
                ),
            )
            caller_token = self._credentials.caller_token(
                room=room, identity=caller_identity, ttl_s=self._token_ttl_s
            )
            transport = self._transport_factory(assignment)
            recorder = (
                SessionRecorder(session_id, self._clock, root=self._recording_root)
                if self._recording_root is not None
                else None
            )
            record = _SessionRecord(
                session_id=session_id,
                room=room,
                transport=RecordingTransport(transport, recorder) if recorder else transport,
                recorder=recorder,
            )
            self._sessions[session_id] = record
            # Start from the tuning the agent factory loaded from
            # config/agent.toml (turn-taking budgets, playback lookahead, ...)
            # and override only what belongs to this session.
            loaded_config = getattr(session_engines, "session_config", None)
            if isinstance(loaded_config, SessionConfig):
                config = replace(
                    loaded_config,
                    session_id=session_id,
                    voice=voice or DEFAULT_VOICE,
                    today_iso=self._settings.clinic_today,
                )
            else:
                config = SessionConfig(
                    session_id=session_id,
                    voice=voice or DEFAULT_VOICE,
                    today_iso=self._settings.clinic_today,
                )

        try:
            await transport.start()
            record.tracer = self._tracer_factory(session_id)
            record.session = self._session_factory(
                session_engines,
                record.transport,
                session_id=session_id,
                clock=self._clock,
                tracer=record.tracer,
                config=config,
                on_recording_changed=(
                    record.recorder.set_enabled if record.recorder is not None else None
                ),
            )
            record.task = asyncio.create_task(
                self._run(record), name=f"duplex-session-{session_id}"
            )
            caller_left = getattr(transport, "caller_left", None)
            if caller_left is not None:
                record.watcher = asyncio.create_task(
                    self._end_after_caller(record, caller_left),
                    name=f"duplex-caller-left-{session_id}",
                )
        except BaseException:
            self._sessions.pop(session_id, None)
            with contextlib.suppress(Exception):
                await transport.close()
            raise

        self._total_created += 1
        logger.info(
            "session %s: started (voice=%s%s)",
            session_id,
            config.voice,
            f", eval={scripts.scenario_id}" if scripts is not None else "",
        )
        return SessionInfo(
            session_id=session_id,
            room=room,
            token=caller_token,
            livekit_url=self._credentials.url,
            agent_identity=agent_identity,
        )

    def _scripted_engines(self, script: EvalScript) -> EngineSetLike:
        """The per-session engine set for an eval script (fake profile only)."""
        build = getattr(self._engines, "with_fake_scripts", None)
        if build is None or getattr(self._engines, "profile", None) != "fake":
            msg = "eval scripts require the fake engine profile"
            raise EvalScriptsRequireFakeEngines(msg)
        engines: EngineSetLike = build(script.scripts)
        return engines

    async def _run(self, record: _SessionRecord) -> None:
        """Supervise one session until its loop returns."""
        failed = False
        try:
            await record.session.run()
        except asyncio.CancelledError:
            record.end_reason = record.end_reason or "cancelled"
            raise
        except Exception:
            failed = True
            record.end_reason = record.end_reason or "error"
            logger.exception("session %s: failed", record.session_id)
        else:
            record.end_reason = record.end_reason or "ended"
        finally:
            self._sessions.pop(record.session_id, None)
            if record.watcher is not None:
                record.watcher.cancel()
            if failed:
                self._total_failed += 1
            else:
                self._total_completed += 1
            tracer = record.tracer
            if tracer is not None:
                with contextlib.suppress(Exception):
                    tracer.close(session_end_reason=record.end_reason)
            if record.recorder is not None:
                with contextlib.suppress(Exception):
                    result = await record.recorder.close()
                    if result is not None:
                        logger.info(
                            "session %s: recording written (%d caller / %d agent samples)",
                            record.session_id,
                            result.caller_samples,
                            result.agent_samples,
                        )
            # The session closes its transport in its own shutdown; this is the
            # safety net for a session that died before doing so.
            with contextlib.suppress(Exception):
                await record.transport.close()
            final = self._runtime.sample(
                record.session_id,
                playback=getattr(record.session, "playback", None),
                transport=record.transport,
                ended=True,
            )
            self._ended_stats[record.session_id] = (self._clock.now_ns(), final)
            self._prune_ended_stats()
            record.finished.set()
            logger.info("session %s: %s", record.session_id, record.end_reason)

    async def _end_after_caller(self, record: _SessionRecord, caller_left: asyncio.Event) -> None:
        """End a session that is still running a while after its caller has left."""
        await caller_left.wait()
        await asyncio.sleep(CALLER_LEFT_GRACE_S)
        logger.warning(
            "session %s: still running %.0f s after the caller left; ending it",
            record.session_id,
            CALLER_LEFT_GRACE_S,
        )
        await self._stop(record, "caller_left")

    async def close_session(self, session_id: str, reason: str = "closed") -> bool:
        """End one session and await its teardown (≤ 2 s); False if unknown."""
        record = self._sessions.get(session_id)
        if record is None:
            return False
        await self._stop(record, reason)
        return True

    async def _stop(self, record: _SessionRecord, reason: str) -> None:
        record.end_reason = record.end_reason or reason
        session = record.session
        if session is not None:
            with contextlib.suppress(Exception):
                await session.close(reason)
        task = record.task
        if task is None:
            record.finished.set()
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(record.finished.wait(), timeout=TEARDOWN_BUDGET_S)
        if not task.done():
            logger.warning(
                "session %s: teardown exceeded %.0f s; cancelling",
                record.session_id,
                TEARDOWN_BUDGET_S,
            )
            task.cancel()
            await asyncio.wait({task}, timeout=TEARDOWN_BUDGET_S)
        if not task.done():
            # Its slot must not depend on whatever it still waits for. If it ends
            # later, ``_run`` finishes the bookkeeping.
            logger.error("session %s: ignores being cancelled; letting it go", record.session_id)
            self._sessions.pop(record.session_id, None)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(record.transport.close(), timeout=TEARDOWN_BUDGET_S)

    async def shutdown(self) -> None:
        """End every session and refuse new ones; idempotent."""
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            records = list(self._sessions.values())
        if records:
            logger.info("shutting down %d active session(s)", len(records))
        await asyncio.gather(
            *(self._stop(record, "shutdown") for record in records), return_exceptions=True
        )

    async def aclose(self) -> None:
        """Close every session and release the shared engines; idempotent."""
        await self.shutdown()
        with contextlib.suppress(Exception):
            await self._engines.aclose()
