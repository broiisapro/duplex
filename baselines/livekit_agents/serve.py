"""``python serve.py``: the agent API with the LiveKit Agents version answering the calls.

It takes the port and the API of ``duplex serve``, so ``duplex-eval run --transport livekit`` can
call it.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
from typing import Any

from agent import FrameworkCall, LiveKitRoom
from duplex.agent.config import SessionConfig
from duplex.cli.serve import session_manager
from duplex.core.config import load_settings
from duplex.server.app import run


def framework_session(
    engines: Any, room: Any, *, session_id: str, config: SessionConfig, **_: Any
) -> FrameworkCall:
    """Build a call the way the session manager asks for one."""
    return FrameworkCall(
        engines, room, session_id=session_id, voice=config.voice, today_iso=config.today_iso
    )


async def serve(profile: Any) -> None:
    """Load the engines, then serve until stopped."""
    settings = load_settings()
    async with session_manager(
        "livekit-agents",
        settings,
        profile,
        transport_factory=LiveKitRoom,
        session_factory=framework_session,
        recording_root=None,
    ) as manager:
        await run(manager, settings, host="127.0.0.1", port=settings.ports.agent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve the LiveKit Agents version.")
    parser.add_argument("--engines", choices=["real", "fake"], default="real")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve(parser.parse_args().engines))
