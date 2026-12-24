"""``duplex host --public``: answer the calls of the public demo on this computer.

It makes outgoing connections only and uses the local models only. It saves
neither the sound nor the words of a call. The trace of each call, in
``runs/<call>/trace.v1.json``, holds only timings, tool names and whether the
tools worked.

LiveKit's address and keys, the Worker's address and the heartbeat secret come
from the environment, best from a file of their own, so that the local commands
never see them::

    uv run --env-file .env.public duplex host --public
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

import typer

if TYPE_CHECKING:
    from duplex.core.config import Settings

__all__ = ["host_command"]

#: Every one is needed; none has a default, so the local dev server isn't
#: announced to the public page by mistake.
REQUIRED = (
    "LIVEKIT_URL",
    "LIVEKIT_API_KEY",
    "LIVEKIT_API_SECRET",
    "DUPLEX_WORKER_URL",
    "HEARTBEAT_SECRET",
)


async def _host(
    settings: Settings, profile: Literal["real", "fake"], env: Mapping[str, str]
) -> None:
    import httpx

    from duplex.cli.serve import session_manager
    from duplex.core.clock import MonotonicClock
    from duplex.server.public_host import CALLS_AT_ONCE, PublicHost, worker_heartbeat
    from duplex.server.room_host import LiveKitRooms
    from duplex.server.tokens import LiveKitCredentials

    credentials = LiveKitCredentials.from_settings(settings, env=dict(env))
    async with (
        session_manager(
            "host",
            settings,
            profile,
            max_sessions=CALLS_AT_ONCE,
            credentials=credentials,
            recording_root=None,
            keep_words=False,
        ) as manager,
        LiveKitRooms(credentials) as rooms,
        httpx.AsyncClient(timeout=10) as client,
    ):
        beat = worker_heartbeat(client, env["DUPLEX_WORKER_URL"], env["HEARTBEAT_SECRET"])
        await PublicHost(manager, rooms, beat, MonotonicClock(), say=typer.echo).run()


def host_command(
    public: bool = typer.Option(
        False,
        "--public",
        help="Answer the calls of the public demo. Needed, so nobody does by accident.",
    ),
    engines: str = typer.Option(
        "real", "--engines", help="Engine profile: 'real' (MLX/ONNX) or 'fake'."
    ),
) -> None:
    """Answer the public demo's calls on this computer (outgoing connections only)."""
    from duplex.cli.serve import _profile
    from duplex.core.config import load_settings

    if not public:
        typer.echo("host: add --public to answer calls from the internet", err=True)
        raise typer.Exit(2)
    profile = _profile(engines)
    settings = load_settings()
    if settings.llm_provider != "mlx":
        typer.echo(
            f"host: DUPLEX_LLM_PROVIDER is {settings.llm_provider!r}, but public calls are "
            "answered by the local model only; unset it",
            err=True,
        )
        raise typer.Exit(2)
    if os.environ.get("DUPLEX_LLM_RECORD", "").strip():
        typer.echo(
            "host: DUPLEX_LLM_RECORD would save what callers say; unset it",
            err=True,
        )
        raise typer.Exit(2)
    missing = [name for name in REQUIRED if not os.environ.get(name, "").strip()]
    if missing:
        typer.echo(f"host: not set: {', '.join(missing)}", err=True)
        raise typer.Exit(2)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        asyncio.run(_host(settings, profile, os.environ))
    except KeyboardInterrupt:  # pragma: no cover - the terminal path
        typer.echo("host: stopped")
