"""Moshi, in a process of its own, and the server that calls it.

``moshi-mlx`` needs older versions of MLX and NumPy than the rest of Duplex, so
it lives in its own project, ``baselines/moshi``. Its worker reads blocks of
sound from standard input and answers each one on standard output; the format is
described in ``baselines/moshi/worker.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from duplex.agent.factory import EngineProfile
from duplex.core.config import Settings
from duplex.core.protocols import Transport
from duplex.s2s.adapter import BLOCK_SAMPLES, S2SAgentAdapter, Said
from duplex.server.session_manager import SessionManager

__all__ = ["BLOCK_SAMPLES", "MoshiEngines", "MoshiWorker", "moshi_command", "session_manager"]

logger = logging.getLogger(__name__)

PROJECT: Final = Path(__file__).resolve().parents[3] / "baselines" / "moshi"
#: How long the worker may take to stop once its input is closed.
STOP_S: Final = 5.0


def moshi_command(model_dir: Path) -> list[str]:
    """The command that starts the worker with the weights in ``model_dir``."""
    python = ["uv", "run", "--project", str(PROJECT), "--frozen", "python"]
    return [*python, str(PROJECT / "worker.py"), str(model_dir)]


class MoshiWorker:
    """The worker process as a :class:`~duplex.s2s.adapter.SpeechModel`.

    It starts with the first call and stays for the next ones, because loading
    the weights takes much longer than a caller waits.
    """

    def __init__(self, command: Sequence[str]) -> None:
        self._command = list(command)
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    async def reset(self) -> None:
        """Forget the last call. Starts the worker if there is none, and waits for it."""
        await asyncio.shield(self._ask(b""))

    async def step(self, pcm: NDArray[np.int16]) -> Said:
        """Give the model 80 ms of the caller and get what it says meanwhile."""
        if pcm.size != BLOCK_SAMPLES:
            msg = f"a block has {BLOCK_SAMPLES} samples (got {pcm.size})"
            raise ValueError(msg)
        # An answer nobody waits for any more is still read, so that the next
        # question doesn't get it.
        return await asyncio.shield(self._ask(pcm.astype("<i2").tobytes()))

    async def _ask(self, block: bytes) -> Said:
        async with self._lock:
            process = self._process
            if process is None or process.returncode is not None:
                if block:
                    msg = "Moshi isn't running"
                    raise RuntimeError(msg)
                process = await self._start()
            assert process.stdin is not None
            assert process.stdout is not None
            try:
                process.stdin.write(struct.pack(">I", len(block)) + block)
                await process.stdin.drain()
                text_size, pcm_size = struct.unpack(">II", await process.stdout.readexactly(8))
                text = await process.stdout.readexactly(text_size)
                pcm = await process.stdout.readexactly(pcm_size)
            except (asyncio.IncompleteReadError, ConnectionError) as error:
                msg = f"Moshi stopped (exit code {await process.wait()})"
                raise RuntimeError(msg) from error
            return Said(text.decode(), np.frombuffer(pcm, dtype="<i2").astype(np.int16))

    async def _start(self) -> asyncio.subprocess.Process:
        logger.info("starting Moshi")
        # In a group of its own, so that Ctrl-C reaches only the server, which
        # then stops the worker in order.
        self._process = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        return self._process

    async def aclose(self) -> None:
        """Stop the worker; idempotent."""
        process, self._process = self._process, None
        if process is None or process.returncode is not None:
            return
        assert process.stdin is not None
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), STOP_S)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()


class MoshiEngines:
    """What the server needs to know about its engines: there is only one."""

    profile: EngineProfile = "real"
    names: Mapping[str, str] = {"s2s": "moshi"}

    def __init__(self, worker: MoshiWorker) -> None:
        self.worker = worker

    async def aclose(self) -> None:
        await self.worker.aclose()


def session_manager(engines: MoshiEngines, settings: Settings, **options: Any) -> SessionManager:
    """A session manager whose calls are answered by Moshi, one at a time.

    Nothing is recorded: Moshi can't ask the caller for consent.
    """

    def session(
        engines: MoshiEngines, transport: Transport, *, session_id: str, clock: Any, **_: Any
    ) -> S2SAgentAdapter:
        return S2SAgentAdapter(engines.worker, transport, session_id=session_id, clock=clock)

    return SessionManager(
        engines, settings, max_sessions=1, session_factory=session, recording_root=None, **options
    )
