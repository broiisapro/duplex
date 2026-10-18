"""Cross-process exclusive lock for real-model (GPU/Metal) work.

One machine, one GPU: ``pytest -m mlx``, ``duplex-eval --engines real`` and
``duplex dev`` must never run their models at the same time. They all take an
exclusive ``fcntl.flock`` on ``~/.cache/duplex/gpu.lock`` (PRD section 8).

The file records the holder's pid and command line, and a waiter logs exactly
``waiting for gpu.lock held by pid N`` so a human can see who is using the
GPU. Both a synchronous context manager and an async-friendly
:meth:`GpuLock.acquire_async` (which polls with ``asyncio.sleep`` and never
blocks the event loop) are provided. ``flock`` is released automatically if
the holder dies, on macOS and Linux alike.
"""

from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import sys
import time
from pathlib import Path
from types import TracebackType
from typing import Self

__all__ = ["DEFAULT_LOCK_PATH", "GpuLock", "GpuLockTimeout"]

_logger = logging.getLogger("duplex.models.gpu_lock")

#: The lock file every real-model process contends on.
DEFAULT_LOCK_PATH = Path.home() / ".cache" / "duplex" / "gpu.lock"
#: Default poll interval while waiting for the lock, in seconds.
DEFAULT_POLL_SECONDS = 0.25


class GpuLockTimeout(TimeoutError):
    """The GPU lock could not be acquired within the requested timeout."""


class GpuLock:
    """An exclusive, cross-process lock on ``~/.cache/duplex/gpu.lock``.

    ``acquire`` (sync) and :meth:`acquire_async` poll with ``LOCK_EX |
    LOCK_NB`` so the waiter can log the holder and honour a timeout. Acquiring
    an already-held instance is a no-op; ``release`` is safe without a lock.
    """

    def __init__(
        self,
        path: Path | None = None,
        *,
        poll_seconds: float = DEFAULT_POLL_SECONDS,
    ) -> None:
        self.path = Path(path) if path is not None else DEFAULT_LOCK_PATH
        self._poll_seconds = poll_seconds
        self._fd: int | None = None

    @property
    def held(self) -> bool:
        """Whether this instance currently holds the lock."""
        return self._fd is not None

    def acquire(self, timeout: float | None = None) -> None:
        """Block until the lock is held; raise :class:`GpuLockTimeout` on timeout.

        ``timeout=None`` waits forever. The first time the lock is found held,
        one ``waiting for gpu.lock held by pid N`` line is logged.
        """
        if self._fd is not None:
            return
        fd = self._open()
        deadline = None if timeout is None else time.monotonic() + timeout
        logged = False
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if not logged:
                        self._log_waiting(fd)
                        logged = True
                    if deadline is not None and time.monotonic() >= deadline:
                        msg = f"could not acquire {self.path} within {timeout}s"
                        raise GpuLockTimeout(msg) from None
                    time.sleep(self._poll_seconds)
            self._fd = fd
            self._write_holder(fd)
        except BaseException:
            os.close(fd)
            raise

    async def acquire_async(self, timeout: float | None = None) -> None:  # noqa: ASYNC109
        """Like :meth:`acquire`, but polls with ``asyncio.sleep`` (loop stays free).

        The ``timeout`` parameter is this method's own contract (a bounded
        wait), not a wrapper around ``asyncio.timeout``.
        """
        if self._fd is not None:
            return
        fd = self._open()
        deadline = None if timeout is None else time.monotonic() + timeout
        logged = False
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if not logged:
                        self._log_waiting(fd)
                        logged = True
                    if deadline is not None and time.monotonic() >= deadline:
                        msg = f"could not acquire {self.path} within {timeout}s"
                        raise GpuLockTimeout(msg) from None
                    await asyncio.sleep(self._poll_seconds)
            self._fd = fd
            self._write_holder(fd)
        except BaseException:
            os.close(fd)
            raise

    def release(self) -> None:
        """Release the lock (clearing the holder record); safe without a lock."""
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    async def __aenter__(self) -> Self:
        await self.acquire_async()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    # -- internals -----------------------------------------------------------

    def _open(self) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)

    def _log_waiting(self, fd: int) -> None:
        holder_pid = self._read_holder_pid(fd)
        if holder_pid is None:
            _logger.info("waiting for gpu.lock (holder unknown)")
        else:
            _logger.info("waiting for gpu.lock held by pid %s", holder_pid)

    def _read_holder_pid(self, fd: int) -> int | None:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            raw = os.read(fd, 128).decode("utf-8", errors="replace")
        except OSError:
            return None
        lines = raw.splitlines()
        if not lines:
            return None
        try:
            return int(lines[0])
        except ValueError:
            return None

    def _write_holder(self, fd: int) -> None:
        payload = f"{os.getpid()}\n{' '.join(sys.argv)}\n".encode()
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, payload)
        os.ftruncate(fd, len(payload))
