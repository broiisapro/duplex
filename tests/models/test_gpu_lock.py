"""GpuLock: cross-process exclusivity, holder record, timeouts and the pytest hook."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from duplex.models.gpu_lock import DEFAULT_LOCK_PATH, GpuLock, GpuLockTimeout
from duplex.testing.gpu_lock_plugin import holds_gpu_lock

#: Acquires the lock at ``argv[1]`` with timeout ``argv[2]``; optionally holds
#: it for ``argv[3]`` seconds; prints "locked" once acquired. Exit codes:
#: 0 acquired (and released), 3 timed out.
_SUBPROCESS = """
import sys
import time
from pathlib import Path

from duplex.models.gpu_lock import GpuLock, GpuLockTimeout

lock = GpuLock(Path(sys.argv[1]), poll_seconds=0.02)
try:
    lock.acquire(timeout=float(sys.argv[2]))
except GpuLockTimeout:
    sys.exit(3)
print("locked", flush=True)
if len(sys.argv) > 3:
    time.sleep(float(sys.argv[3]))
lock.release()
sys.exit(0)
"""


def run_subprocess(
    path: Path, timeout: str, hold: str | None = None
) -> subprocess.CompletedProcess[str]:
    args = [sys.executable, "-c", _SUBPROCESS, str(path), timeout]
    if hold is not None:
        args.append(hold)
    return subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)


def test_default_path_is_the_documented_location() -> None:
    assert Path.home() / ".cache" / "duplex" / "gpu.lock" == DEFAULT_LOCK_PATH


def test_lock_is_exclusive_across_processes(tmp_path: Path) -> None:
    path = tmp_path / "gpu.lock"
    with GpuLock(path, poll_seconds=0.02):
        blocked = run_subprocess(path, "0.3")
        assert blocked.returncode == 3, blocked.stderr  # timed out while held
    acquired = run_subprocess(path, "5")
    assert acquired.returncode == 0, acquired.stderr
    assert "locked" in acquired.stdout


def test_holder_pid_and_command_are_written(tmp_path: Path) -> None:
    path = tmp_path / "gpu.lock"
    lock = GpuLock(path)
    lock.acquire()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == str(os.getpid())
        assert lines[1]  # a non-empty command line
    finally:
        lock.release()
    assert path.read_text(encoding="utf-8") == ""


def test_waiting_log_names_the_holder_pid(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "gpu.lock"
    proc = subprocess.Popen(
        [sys.executable, "-c", _SUBPROCESS, str(path), "5", "0.6"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert "locked" in proc.stdout.readline()
        with (
            caplog.at_level(logging.INFO, logger="duplex.models.gpu_lock"),
            GpuLock(path, poll_seconds=0.05),
        ):
            pass
        messages = [record.getMessage() for record in caplog.records]
        assert any("waiting for gpu.lock held by pid" in message for message in messages)
    finally:
        proc.wait(timeout=15)
    assert proc.returncode == 0


def test_timeout_raises_when_the_lock_stays_held(tmp_path: Path) -> None:
    path = tmp_path / "gpu.lock"
    with GpuLock(path, poll_seconds=0.01), pytest.raises(GpuLockTimeout):
        GpuLock(path, poll_seconds=0.01).acquire(timeout=0.05)


def test_release_without_acquire_and_reentrant_acquire_are_safe(tmp_path: Path) -> None:
    lock = GpuLock(tmp_path / "gpu.lock")
    lock.release()
    lock.acquire()
    lock.acquire()  # no-op while held
    assert lock.held is True
    lock.release()
    assert lock.held is False


def test_sync_context_manager(tmp_path: Path) -> None:
    lock = GpuLock(tmp_path / "gpu.lock")
    with lock:
        assert lock.held is True
    assert lock.held is False


async def test_acquire_async_succeeds_when_free(tmp_path: Path) -> None:
    lock = GpuLock(tmp_path / "gpu.lock", poll_seconds=0.02)
    async with lock:
        assert lock.held is True
    assert lock.held is False


async def test_acquire_async_polls_without_blocking_the_loop(tmp_path: Path) -> None:
    path = tmp_path / "gpu.lock"
    holder = GpuLock(path)
    holder.acquire()
    ticks = 0
    stop = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not stop.is_set():
            await asyncio.sleep(0.01)
            ticks += 1

    ticker_task = asyncio.create_task(ticker())
    waiter = GpuLock(path, poll_seconds=0.02)
    try:
        with pytest.raises(GpuLockTimeout):
            await waiter.acquire_async(timeout=0.15)
    finally:
        stop.set()
        await ticker_task
        holder.release()
    assert ticks >= 5, "the event loop kept running while the lock was polled"


@pytest.mark.mlx
def test_plugin_holds_the_real_lock_for_mlx_marked_tests() -> None:
    """End-to-end: because this test is marked ``mlx``, the plugin holds the lock.

    Deselected by ``pytest -m "not mlx"`` (unit runs); runs under ``make
    test-mlx`` / ``models-smoke``.
    """
    assert DEFAULT_LOCK_PATH.exists()
    with pytest.raises(GpuLockTimeout):
        GpuLock(poll_seconds=0.01).acquire(timeout=0.05)


def test_plugin_holds_the_gpu_lock_only_for_mlx_marked_items() -> None:
    class FakeItem:
        def __init__(self, marker: object | None) -> None:
            self._marker = marker

        def get_closest_marker(self, name: str) -> object | None:
            return self._marker if name == "mlx" else None

    assert holds_gpu_lock(FakeItem(object())) is True
    assert holds_gpu_lock(FakeItem(None)) is False
