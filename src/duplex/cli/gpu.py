"""Which process is using the GPU, for the messages of ``serve`` and ``dev``.

Every command that runs real models takes ``~/.cache/duplex/gpu.lock`` first and
writes its process id and command into it. Reading that says whom a start is
waiting for.
"""

from __future__ import annotations

import fcntl
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = ["GpuUser", "gpu_user"]

#: Longer commands are cut, to keep the message on a line or two.
MAX_COMMAND_CHARS: Final = 120


@dataclass(frozen=True, slots=True)
class GpuUser:
    """The process that holds the GPU lock."""

    pid: int | None
    command: str

    def __str__(self) -> str:
        if self.pid is None:
            return "another process"
        return f"process {self.pid}" + (f" ({self.command})" if self.command else "")

    def in_group(self, group: int) -> bool:
        """Whether it belongs to the process group ``group``."""
        if self.pid is None:
            return False
        try:
            return os.getpgid(self.pid) == group
        except ProcessLookupError:
            return False


def gpu_user() -> GpuUser | None:
    """The process that holds the GPU lock now, or ``None`` when it is free.

    The lock decides, not the text in the file: a process that crashed leaves
    its text behind, but not its lock.
    """
    # Imported here so that every other command starts without the model code.
    from duplex.models import gpu_lock

    try:
        fd = os.open(gpu_lock.DEFAULT_LOCK_PATH, os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pid, _, command = os.read(fd, 4096).decode("utf-8", errors="replace").partition("\n")
            return GpuUser(int(pid) if pid.isdecimal() else None, _shorten(command.strip()))
        return None
    finally:
        os.close(fd)  # also gives the shared lock back


def _shorten(command: str) -> str:
    """The command without the folder of its program, cut to a readable length."""
    program, space, arguments = command.partition(" ")
    path = Path(program)
    # ``python -m pytest`` is recorded as ``…/pytest/__main__.py``.
    name = path.parent.name if path.name == "__main__.py" else path.name
    command = name + space + arguments
    if len(command) <= MAX_COMMAND_CHARS:
        return command
    return command[: MAX_COMMAND_CHARS - 1] + "…"
