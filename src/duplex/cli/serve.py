"""``duplex serve``: run the agent API with the real or fake engine profile.

The process loads the engines once, takes ``~/.cache/duplex/gpu.lock`` when the
real (MLX) engines are used, starts the FastAPI app on the port scheme's agent
port and holds the lock until the server exits. Ctrl-C is handled by uvicorn;
the app's lifespan closes every session and releases the engines.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal, cast

import typer

__all__ = ["serve_command"]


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
) -> int:
    """Load the engines, take the GPU lock if needed and run the API."""
    from duplex.agent.ports import Tracer
    from duplex.core.clock import MonotonicClock
    from duplex.models.gpu_lock import GpuLock
    from duplex.server.app import run
    from duplex.server.engines import load_engines
    from duplex.server.session_manager import SessionManager
    from duplex.server.stats import RuntimeStats
    from duplex.telemetry.loop_lag import LoopLagMonitor
    from duplex.telemetry.otel import setup_tracing
    from duplex.telemetry.turn_trace import TurnTrace

    clock = MonotonicClock()
    tracing = setup_tracing(settings)
    loop_lag = LoopLagMonitor(clock)
    lock = GpuLock() if profile == "real" else None
    manager: SessionManager | None = None
    if lock is not None:
        typer.echo("duplex serve: waiting for the GPU lock (real engines)")
        await lock.acquire_async()
    try:
        try:
            engines = await load_engines(settings, profile, clinic_url=clinic_url)
        except Exception as exc:
            typer.echo(
                f"duplex serve: could not load the {profile} engines: {exc}\n"
                "duplex serve: run `duplex models pull` first (see `duplex doctor`)",
                err=True,
            )
            return 1

        def tracer_factory(session_id: str) -> Tracer:
            # TurnTrace mirrors the port's TurnMetricsData in its own module
            # (the interface fixes the shape, not the class identity).
            return cast(
                Tracer,
                TurnTrace(
                    session_id,
                    clock,
                    tracer_provider=tracing,
                    engines=engines.names,
                ),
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
) -> None:
    """Serve the agent API (LiveKit transport, external callers)."""
    from duplex.core.config import load_settings

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    profile = _profile(engines)
    settings = load_settings()
    resolved = _resolve_port(settings, port)
    try:
        code = asyncio.run(_serve(settings, profile, host, resolved, clinic_url))
    except KeyboardInterrupt:  # pragma: no cover - the terminal path
        code = 0
    raise typer.Exit(code)
