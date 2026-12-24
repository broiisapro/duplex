"""Which process is using the GPU, and what ``duplex dev`` says about it."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from duplex.cli import dev
from duplex.cli.gpu import MAX_COMMAND_CHARS, GpuUser, _shorten, gpu_user
from duplex.core.config import Settings
from duplex.models import gpu_lock
from duplex.models.gpu_lock import GpuLock

HOLD = """
import sys, time
from pathlib import Path
from duplex.models.gpu_lock import GpuLock
lock = GpuLock(Path(sys.argv[1]))
sys.argv = sys.argv[2:]
lock.acquire()
print("locked", flush=True)
time.sleep(60)
"""


@pytest.fixture
def lock_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A lock file of this test's own; the real one is never touched."""
    path = tmp_path / "gpu.lock"
    monkeypatch.setattr(gpu_lock, "DEFAULT_LOCK_PATH", path)
    return path


@pytest.fixture
def other_process(lock_path: Path) -> Iterator[subprocess.Popen[str]]:
    """Another process that holds the lock, in a process group of its own."""
    process = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(lock_path), "/some/long/.venv/bin/pytest", "-m", "mlx"],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "locked"
    yield process
    process.kill()
    process.wait()


def test_a_free_gpu_has_no_user(lock_path: Path) -> None:
    assert gpu_user() is None  # no lock file yet
    lock = GpuLock(lock_path)
    lock.acquire()
    lock.release()
    assert gpu_user() is None
    lock_path.write_text("4242\nleft by a process that crashed\n")
    assert gpu_user() is None


def test_the_user_is_named_with_its_command(other_process: subprocess.Popen[str]) -> None:
    user = gpu_user()
    assert user is not None
    assert user.pid == other_process.pid
    assert str(user) == f"process {other_process.pid} (pytest -m mlx)"


def test_looking_does_not_take_the_lock(lock_path: Path) -> None:
    assert gpu_user() is None
    lock = GpuLock(lock_path)
    lock.acquire(timeout=0)
    lock.release()


def test_a_command_is_shown_short() -> None:
    assert _shorten("/x/site-packages/pytest/__main__.py -m mlx") == "pytest -m mlx"
    assert _shorten("") == ""
    assert len(_shorten("pytest " + "tests/a " * 50)) == MAX_COMMAND_CHARS


def test_an_unknown_user_is_still_reported() -> None:
    assert str(GpuUser(None, "")) == "another process"


class _Supervisor:
    """Children that never start; the agent's pid is given."""

    def __init__(self, pid: int) -> None:
        self.pid = pid

    def start(self, *_args: Any, **_kwargs: Any) -> _Supervisor:
        return self

    def stop(self) -> None:
        pass


def _closing_message(monkeypatch: pytest.MonkeyPatch, agent_pid: int, engines: Any) -> str:
    said: list[str] = []
    monkeypatch.setattr(dev, "_wait_for_url", lambda *_a, **_k: True)
    monkeypatch.setattr(dev, "_wait_for_health", lambda *_a, **_k: None)
    code = dev.run_stack(
        Settings(port_base=15000),
        engines=engines,
        echo=lambda text, **_k: said.append(text),
        supervisor=_Supervisor(agent_pid),  # type: ignore[arg-type]
    )
    assert code == 1
    return said[-1]


def test_dev_names_the_process_that_holds_the_gpu(
    other_process: subprocess.Popen[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    message = _closing_message(monkeypatch, agent_pid=1, engines="real")
    assert f"process {other_process.pid}" in message
    assert "pytest -m mlx" in message
    assert "models not loaded" not in message


def test_dev_does_not_blame_its_own_agent_or_a_free_gpu(
    other_process: subprocess.Popen[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent holds the GPU itself while it loads its models."""
    assert "models not loaded" in _closing_message(monkeypatch, other_process.pid, "real")
    assert "models not loaded" in _closing_message(monkeypatch, 1, "fake")
    other_process.kill()
    other_process.wait()
    assert "models not loaded" in _closing_message(monkeypatch, 1, "real")
