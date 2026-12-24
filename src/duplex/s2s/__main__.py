"""``python -m duplex.s2s``: the agent API with Moshi answering the calls.

It takes the port and the API of ``duplex serve``, so ``duplex-eval run
--transport livekit`` can call it. The weights come from
``duplex models pull --profile s2s``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys

from duplex.core.config import load_settings
from duplex.models.gpu_lock import GpuLock
from duplex.models.registry import registry_from_env
from duplex.s2s.moshi import MoshiEngines, MoshiWorker, moshi_command, session_manager
from duplex.server.app import run


async def serve() -> None:
    """Load Moshi, then serve until stopped."""
    registry = registry_from_env()
    if not registry.verify("s2s").ok:
        sys.exit("duplex.s2s: Moshi is missing; run `duplex models pull --profile s2s`")
    settings = load_settings()
    async with GpuLock():
        worker = MoshiWorker(moshi_command(registry.model_path("moshi")))
        manager = session_manager(MoshiEngines(worker), settings)
        try:
            await worker.reset()
            await run(manager, settings, host="127.0.0.1", port=settings.ports.agent)
        finally:
            await manager.aclose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve())
