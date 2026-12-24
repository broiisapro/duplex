"""The agent's HTTP API: ``POST /api/session`` and ``GET /api/health`` (FR-1.1).

``create_app(manager, settings)`` wraps a ready :class:`SessionManager` in a
FastAPI app whose lifespan shuts the manager and the shared engines down. The
caller-facing contract is the one in PRD §9 and the web client's ``api.ts``:

* ``POST /api/session {voice?}`` → ``200 {session_id, room, token, livekit_url}``;
  an unknown voice is a ``400``, a full house a ``429 {"error": "capacity"}``;
* ``POST /api/session {eval: {scenario_id, asr_turns, llm_fixtures_dir}}`` (only
  with ``--engines fake``) starts a scripted call for the eval harness — see
  :mod:`duplex.server.scripts`; real engines answer
  ``400 {"error": "eval_scripts_require_fake_engines"}``;
* ``GET /api/health`` → ``{ok, profile, models, sessions, runtime, config}``
  where ``profile`` is the engine profile (``fake`` or ``real``), ``runtime``
  carries the process RSS, the loop-lag p99 and the active session count, and
  ``config`` the active agent configuration (path, overlay, the effective
  values and their SHA-256; ``null`` for an engine set without one);
* ``GET /api/sessions/{id}/stats`` → that session's outbound/late/dropped/
  cleared frame counts, the audio played per turn (without what an
  interruption cleared), per-role model queue waits, loop lag and RSS,
  available while it runs and for ten minutes after it ends (``404``
  otherwise).

The model table comes from the engine set's names plus a size-presence check
against ``config/models.lock.toml`` (the full sha256 verification is
``duplex models verify``; hashing several GB on every health poll would be
wrong). A missing model makes ``ok`` false without taking the API down, so a
half-provisioned machine reports exactly what is missing.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncIterator, Callable
from pathlib import Path as FilePath
from typing import Any, Final, Literal

from fastapi import Body, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from duplex.core.config import Settings
from duplex.server.engines import EngineProfile, EngineSetLike
from duplex.server.scripts import (
    EvalScript,
    EvalScriptBody,
    EvalScriptError,
    EvalScriptsRequireFakeEngines,
)
from duplex.server.session_manager import CapacityError, SessionInfo, SessionManager
from duplex.tts.kokoro_mlx import DEFAULT_ALLOWLIST_PATH, load_allowlist

__all__ = [
    "HealthResponse",
    "ModelState",
    "RuntimeHealthBody",
    "SessionRequestBody",
    "SessionResponseBody",
    "SessionStatsBody",
    "TurnStatsBody",
    "create_app",
    "default_model_status",
]

logger = logging.getLogger(__name__)

type ModelState = Literal["loaded", "missing"]

#: Engine name (as reported in ``EngineSet.names``) -> model lock entry.
_ENGINE_MODELS: dict[str, str] = {
    "silero": "silero-vad",
    "smart-turn": "smart-turn",
    "smart-turn-v3.2": "smart-turn",
    "parakeet": "parakeet",
    "whisper": "whisper-turbo",
    "kokoro": "kokoro",
    "qwen3-4b": "qwen3-4b",
    "qwen3-1.7b": "qwen3-1.7b",
}


#: No-body marker for ``POST /api/session`` (B008: no call in an argument default).
_OPTIONAL_BODY: Final = Body(default=None)


class SessionRequestBody(BaseModel):
    """Optional body of ``POST /api/session``.

    ``eval`` names the optional eval-script object. It is
    declared under its Python name with the wire alias because ``eval`` is a
    builtin; clients always send ``eval``.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    voice: str | None = None
    eval_scripts: EvalScriptBody | None = Field(default=None, alias="eval")


class SessionResponseBody(BaseModel):
    """The caller's join details (exactly the fields the web client validates)."""

    session_id: str
    room: str
    token: str
    livekit_url: str


class RuntimeHealthBody(BaseModel):
    """The process's runtime numbers inside ``GET /api/health``.

    When no call runs, ``open_files`` and ``tasks`` return to where they started,
    unless something leaks.
    """

    rss_mb: float
    open_files: int = 0
    tasks: int = 0
    loop_lag_p99_ms: float
    sessions_active: int


class HealthResponse(BaseModel):
    """Readiness: engine profile, models, live sessions, runtime stats and config.

    ``engines`` says which engine has which job, for example ``{"asr":
    "parakeet", ...}``, or ``{"s2s": "moshi"}`` when one model does it all.
    """

    ok: bool
    profile: EngineProfile
    engines: dict[str, str]
    models: dict[str, ModelState]
    sessions: dict[str, int]
    runtime: RuntimeHealthBody
    config: dict[str, Any] | None = None


class TurnStatsBody(BaseModel):
    """The agent audio of one turn that was played to the caller.

    ``heard_ms`` leaves out the silence before the first and after the last
    audible frame, ``loud_ms`` also the silence in between.
    """

    turn_id: int
    frames_out: int
    played_ms: float
    heard_ms: float
    loud_ms: float


class SessionStatsBody(BaseModel):
    """One session's runtime stats."""

    session_id: str
    ended: bool
    outbound_frames: int
    late_frames: int
    late_frame_rate: float
    dropped_frames: int
    cleared_frames: int
    host_queue_wait_p95_ms: dict[str, float]
    loop_lag_p99_ms: float
    rss_mb: float
    open_files: int = 0
    tasks: int = 0
    turns: list[TurnStatsBody]


def default_model_status(engines: EngineSetLike, settings: Settings) -> dict[str, ModelState]:
    """Presence/size status for every model the engine set needs.

    Uses the registry's public path helpers; a model counts as loaded when every
    pinned file exists with the pinned size. Unreadable lock or an unknown model
    name reports ``missing`` instead of failing the health endpoint.
    """
    from duplex.models.registry import Registry, RegistryError, registry_from_env

    try:
        registry: Registry = registry_from_env()
        lock = registry.lock
    except (RegistryError, OSError) as exc:
        logger.warning("health: model lock unavailable (%s)", exc)
        return dict.fromkeys(_known_models(engines), "missing")

    statuses: dict[str, ModelState] = {}
    for engine_name in _known_models(engines):
        model_name = _ENGINE_MODELS.get(engine_name.rsplit(":", 1)[-1])
        if model_name is None:
            statuses[engine_name] = "loaded"
            continue
        try:
            model = lock.model(model_name)
        except RegistryError:
            statuses[model_name] = "missing"
            continue
        loaded = all(
            registry.file_path(model, model_file).is_file()
            and registry.file_path(model, model_file).stat().st_size == model_file.size
            for model_file in model.files
        )
        statuses[model_name] = "loaded" if loaded else "missing"
    return statuses


def _known_models(engines: EngineSetLike) -> list[str]:
    """The distinct engine names behind the roles, in role order."""
    seen: list[str] = []
    for engine_name in engines.names.values():
        if engine_name not in seen:
            seen.append(engine_name)
    return seen


def create_app(
    manager: SessionManager,
    settings: Settings,
    *,
    model_status: Callable[[EngineSetLike, Settings], dict[str, ModelState]] | None = None,
    allowlist_path: str | None = None,
) -> FastAPI:
    """Build the FastAPI app around ``manager``; the lifespan closes it."""
    status_for = model_status or default_model_status
    voices = set(
        load_allowlist(FilePath(allowlist_path) if allowlist_path else DEFAULT_ALLOWLIST_PATH)
    )
    web = settings.ports.web
    origins = [f"http://127.0.0.1:{web}", f"http://localhost:{web}"]

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info("agent API ready (web origin %s)", ", ".join(origins))
        try:
            yield
        finally:
            await manager.aclose()

    app = FastAPI(
        title="Duplex agent",
        version="0.1.0",
        description="Real-time voice agent API (Harbourview Physio demo line).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    app.state.manager = manager
    app.state.settings = settings
    app.state.voices = frozenset(voices)

    @app.post(
        "/api/session",
        response_model=SessionResponseBody,
        responses={
            400: {"description": "unknown voice or unusable eval script"},
            429: {"description": "capacity"},
        },
    )
    async def create_session(
        request: Request, body: SessionRequestBody | None = _OPTIONAL_BODY
    ) -> SessionResponseBody | JSONResponse:
        """Start one call and hand the caller its room token."""
        voice = body.voice if body is not None else None
        if voice is not None and voice not in request.app.state.voices:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "unknown_voice",
                    "allowed": sorted(request.app.state.voices),
                },
            )
        script: EvalScript | None = None
        if body is not None and body.eval_scripts is not None:
            if getattr(manager.engines, "profile", None) != "fake":
                return JSONResponse(
                    status_code=400,
                    content={"error": "eval_scripts_require_fake_engines"},
                )
            try:
                script = EvalScript.from_body(body.eval_scripts)
            except EvalScriptError as exc:
                return JSONResponse(
                    status_code=400,
                    content={"error": "invalid_eval_scripts", "detail": exc.detail},
                )
        try:
            info: SessionInfo = await manager.create(voice=voice, scripts=script)
        except CapacityError:
            return JSONResponse(status_code=429, content={"error": "capacity"})
        except EvalScriptsRequireFakeEngines:
            return JSONResponse(
                status_code=400,
                content={"error": "eval_scripts_require_fake_engines"},
            )
        return SessionResponseBody(
            session_id=info.session_id,
            room=info.room,
            token=info.token,
            livekit_url=info.livekit_url,
        )

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Report model readiness, live session counts, runtime and the config."""
        models = status_for(manager.engines, settings)
        sessions = manager.stats()
        summary = getattr(manager.engines, "config_summary", None)
        return HealthResponse(
            ok=all(state == "loaded" for state in models.values()),
            profile=manager.engines.profile,
            engines=dict(manager.engines.names),
            models=models,
            sessions=sessions.as_dict(),
            runtime=RuntimeHealthBody(**manager.runtime.health(sessions_active=sessions.active)),
            config=summary() if callable(summary) else None,
        )

    @app.get(
        "/api/sessions/{session_id}/stats",
        response_model=SessionStatsBody,
        responses={404: {"description": "unknown or expired session"}},
    )
    async def session_stats(session_id: str) -> SessionStatsBody | JSONResponse:
        """One session's runtime stats, live or for ten minutes after it ended."""
        report = manager.session_runtime_stats(session_id)
        if report is None:
            return JSONResponse(status_code=404, content={"error": "unknown_session"})
        return SessionStatsBody(**report.as_dict())

    return app


async def run(manager: SessionManager, settings: Settings, *, host: str, port: int) -> None:
    """Serve the app with uvicorn until cancelled (used by ``duplex serve``)."""
    import uvicorn

    config = uvicorn.Config(create_app(manager, settings), host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()
