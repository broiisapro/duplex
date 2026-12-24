"""``duplex serve``: run the agent API with the real or fake engine profile.

The process loads the engines once, takes ``~/.cache/duplex/gpu.lock`` when the
real (MLX) engines are used, warms every lazy model up (Kokoro and the local
LLM inside the factory, the speech recogniser here), starts the FastAPI app on
the port scheme's agent port and holds the lock until the server exits. Ctrl-C
is handled by uvicorn; the app's lifespan closes every session and releases the
engines.

``--config <toml>`` (or ``DUPLEX_AGENT_CONFIG``) is an overlay on
``config/agent.toml`` for tuning runs: the resolved effective values and their
SHA-256 are printed at startup and reported by ``GET /api/health``.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Literal

import typer

__all__ = ["ASR_WARM_UP_FRAMES", "serve_command"]


#: One second of silence through the recogniser at startup, so its 2.5 GB
#: model is in memory before the first caller speaks (Parakeet and Whisper load
#: lazily on the first request otherwise).
ASR_WARM_UP_FRAMES = 50


async def _warm_up_asr(engines: Any) -> None:
    """Load the speech recogniser's model with one second of silence."""
    import numpy as np

    from duplex.core.types import AudioFrame

    silence = np.zeros(320, dtype=np.int16)
    stream = engines.asr.open("warm-up")
    try:
        for index in range(ASR_WARM_UP_FRAMES):
            await stream.push(
                AudioFrame(
                    pcm=silence,
                    sample_rate=16000,
                    t_mono_ns=index * 20_000_000,
                    turn_id=None,
                )
            )
        await stream.finalize()
    finally:
        await stream.aclose()


def _profile(raw: str) -> Literal["real", "fake"]:
    value = raw.strip().lower()
    if value == "real":
        return "real"
    if value == "fake":
        return "fake"
    msg = f"--engines must be 'real' or 'fake' (got {raw!r})"
    raise typer.BadParameter(msg)


def _resolve_port(settings: Any, port: int | None) -> int:
    resolved = settings.ports.agent if port is None else port
    if not 1 <= resolved <= 65535:
        msg = f"--port must be between 1 and 65535 (got {resolved})"
        raise typer.BadParameter(msg)
    return int(resolved)


async def _serve(
    settings: Any,
    profile: Literal["real", "fake"],
    host: str,
    port: int,
    clinic_url: str | None = None,
    config_path: Path | None = None,
) -> int:
    """Load the config and engines, take the GPU lock if needed and run the API."""
    from duplex.agent.ports import Tracer
    from duplex.agent.settings_file import ConfigFileError, load_agent_config
    from duplex.cli.gpu import gpu_user
    from duplex.core.clock import MonotonicClock
    from duplex.models.gpu_lock import GpuLock
    from duplex.server.app import run
    from duplex.server.engines import load_engines
    from duplex.server.session_manager import SessionManager
    from duplex.server.stats import RuntimeStats
    from duplex.telemetry.loop_lag import LoopLagMonitor
    from duplex.telemetry.otel import setup_tracing
    from duplex.telemetry.turn_trace import TurnTrace

    try:
        agent_config = load_agent_config(overlay=config_path)
    except ConfigFileError as exc:
        typer.echo(f"duplex serve: invalid agent config: {exc}", err=True)
        return 1
    summary = agent_config.summary()
    overlay = summary["overlay"]
    typer.echo(
        f"duplex serve: config {summary['path']}"
        + (f" + overlay {overlay}" if overlay else "")
        + f" sha256 {summary['sha256']}"
    )

    clock = MonotonicClock()
    tracing = setup_tracing(settings)
    loop_lag = LoopLagMonitor(clock)
    lock = GpuLock() if profile == "real" else None
    manager: SessionManager | None = None
    if lock is not None:
        user = gpu_user()
        if user is not None:
            typer.echo(f"duplex serve: waiting for the GPU, in use by {user}")
        await lock.acquire_async()
    try:
        try:
            engines = await load_engines(
                settings, profile, config=agent_config, clinic_url=clinic_url
            )
            if profile == "real":
                typer.echo("duplex serve: warming up the speech recogniser")
                await _warm_up_asr(engines)
        except Exception as exc:
            typer.echo(
                f"duplex serve: could not load the {profile} engines: {exc}\n"
                "duplex serve: run `duplex models pull` first (see `duplex doctor`)",
                err=True,
            )
            return 1

        def tracer_factory(session_id: str) -> Tracer:
            return TurnTrace(
                session_id,
                clock,
                tracer_provider=tracing,
                engines=engines.names,
            )

        loop_lag.start()
        runtime = RuntimeStats.from_engines(engines, loop_lag=loop_lag)
        manager = SessionManager(
            engines, settings, clock=clock, tracer_factory=tracer_factory, runtime=runtime
        )
        names = ", ".join(f"{role}={name}" for role, name in engines.names.items())
        typer.echo(f"duplex serve: http://{host}:{port} (engines: {names})")
        await run(manager, settings, host=host, port=port)
        return 0
    finally:
        if manager is not None:
            await manager.aclose()
        await loop_lag.stop()
        if lock is not None:
            lock.release()


def serve_command(
    engines: str = typer.Option(
        "real", "--engines", help="Engine profile: 'real' (MLX/ONNX) or 'fake'."
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int | None = typer.Option(
        None,
        "--port",
        help="Port; defaults to the port scheme's agent port (8080, or DUPLEX_PORT_BASE+80).",
    ),
    clinic_url: str | None = typer.Option(
        None,
        "--clinic-url",
        help="Clinic base URL for the tools; defaults to the port scheme's clinic.",
    ),
    config: str | None = typer.Option(
        None,
        "--config",
        help="TOML overlay on config/agent.toml for a tuning run; DUPLEX_AGENT_CONFIG is the same.",
    ),
) -> None:
    """Serve the agent API (LiveKit transport, external callers)."""
    from duplex.core.config import load_settings

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    profile = _profile(engines)
    settings = load_settings()
    resolved = _resolve_port(settings, port)
    try:
        code = asyncio.run(
            _serve(
                settings,
                profile,
                host,
                resolved,
                clinic_url,
                Path(config) if config else None,
            )
        )
    except KeyboardInterrupt:  # pragma: no cover - the terminal path
        code = 0
    raise typer.Exit(code)
