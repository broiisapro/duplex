"""Child-process supervision for ``duplex dev`` and its tests.

Each child (clinic, agent, web) runs in its **own session/process group**
(``start_new_session=True``), so Ctrl-C reaches only the supervisor, which then
terminates every group it started — never a process it did not start. That is
the classic dev-runner bug this module exists to prevent: no orphaned vite,
uvicorn or clinic process after a Ctrl-C.

The supervisor is deliberately synchronous and small: start, poll, wait for a
signal, stop. It is created once per ``duplex dev`` and also used by the tests
with plain ``sys.executable`` children.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Child", "ProcessSupervisor"]

#: How long a group gets between SIGTERM and SIGKILL.
DEFAULT_STOP_TIMEOUT_S = 5.0


@dataclass
class Child:
    """One supervised process in its own group."""

    name: str
    popen: subprocess.Popen[Any]

    @property
    def pid(self) -> int:
        return self.popen.pid

    @property
    def returncode(self) -> int | None:
        return self.popen.poll()

    @property
    def alive(self) -> bool:
        return self.popen.poll() is None

    def exit_line(self) -> str | None:
        """A short message when the child has exited, else ``None``."""
        code = self.popen.poll()
        if code is None:
            return None
        return f"{self.name}: exited with code {code}"


@dataclass
class ProcessSupervisor:
    """Starts children in their own groups and stops exactly those groups."""

    stop_timeout_s: float = DEFAULT_STOP_TIMEOUT_S
    children: list[Child] = field(default_factory=list)

    def start(
        self,
        name: str,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
    ) -> Child:
        """Start one child in a new session; its stdout/stderr are inherited."""
        child = Child(
            name=name,
            popen=subprocess.Popen(
                list(argv),
                env=dict(env) if env is not None else None,
                cwd=cwd,
                start_new_session=True,
            ),
        )
        self.children.append(child)
        return child

    # -- inspection ----------------------------------------------------------

    def failed(self) -> list[Child]:
        """Children that have exited with a non-zero code."""
        return [
            child
            for child in self.children
            if child.returncode is not None and child.returncode != 0
        ]

    def exited(self) -> list[Child]:
        """Every child that has exited, whatever the code."""
        return [child for child in self.children if child.returncode is not None]

    # -- waiting -------------------------------------------------------------

    def wait_forever(self, *, poll_s: float = 0.2) -> int:
        """Block until SIGINT/SIGTERM or a child exits; return an exit code.

        Returns ``0`` for a signal (a normal Ctrl-C) and the child's code when a
        child exited first. Handlers are restored before returning.
        """
        stop: dict[str, int | None] = {"signum": None}

        def handler(signum: int, _frame: object) -> None:
            stop["signum"] = signum

        previous = {sig: signal.signal(sig, handler) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            while stop["signum"] is None:
                exited = self.exited()
                if exited:
                    return exited[0].returncode or 0
                time.sleep(poll_s)
            return 0
        finally:
            for sig, old in previous.items():
                signal.signal(sig, old)

    # -- teardown ------------------------------------------------------------

    def stop(self) -> None:
        """SIGTERM every child group, then SIGKILL whatever survived; reap all."""
        live = [child for child in self.children if child.alive]
        for child in reversed(live):
            self._signal_group(child, signal.SIGTERM)
        deadline = time.monotonic() + self.stop_timeout_s
        while any(child.alive for child in live) and time.monotonic() < deadline:
            time.sleep(0.05)
        for child in self.children:
            if child.alive:
                self._signal_group(child, signal.SIGKILL)
        for child in self.children:
            with contextlib.suppress(Exception):
                child.popen.wait(timeout=1.0)

    @staticmethod
    def _signal_group(child: Child, sig: int) -> None:
        """Signal the child's whole process group (never a bare pid)."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(child.pid), sig)


def console_command(name: str, module: str, attribute: str) -> list[str]:
    """The installed console script, or an equivalent ``python -c`` invocation."""
    script = None
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = os.path.join(directory, name)
        if os.access(candidate, os.X_OK):
            script = candidate
            break
    if script is not None:
        return [script]
    return [sys.executable, "-c", f"from {module} import {attribute} as _main; _main()"]
