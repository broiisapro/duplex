"""Pytest plugin: hold the GPU lock for every test marked ``mlx``.

Registered from the root ``pyproject.toml`` pytest ``addopts`` as
``-p duplex.testing.gpu_lock_plugin``. (A root ``tests/conftest.py`` cannot be
added while ``tests/clinic/conftest.py`` exists and ``tests/`` is not a
package: mypy rejects two top-level ``conftest`` modules and aborts the run.)

Real-model tests must never run concurrently on one machine (PRD section 8),
so the first ``mlx``-marked test in a process acquires
``~/.cache/duplex/gpu.lock`` and the process keeps it until the session ends.
Unit tests are unaffected. ``tests/models/test_gpu_lock.py`` covers the lock
itself and the marker predicate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pytest

from duplex.models.gpu_lock import GpuLock

_HELD: dict[Path, GpuLock] = {}


class HasMarkers(Protocol):
    """The part of ``pytest.Item`` this plugin needs (keeps it unit-testable)."""

    def get_closest_marker(self, name: str) -> object | None: ...


def holds_gpu_lock(item: HasMarkers) -> bool:
    """True when ``item`` is marked ``mlx`` and therefore needs the GPU lock."""
    return item.get_closest_marker("mlx") is not None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Acquire the GPU lock once per process before the first ``mlx`` test."""
    if not holds_gpu_lock(item):
        return
    lock = GpuLock()
    if lock.path in _HELD:
        return
    lock.acquire()
    _HELD[lock.path] = lock


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Release any lock this process still holds."""
    for lock in _HELD.values():
        lock.release()
    _HELD.clear()
