"""The tests with the real models, one file after the other: ``make test-mlx``.

A model stays in memory for as long as its process runs. In one process the
tests load every model there is and can use up a Mac's memory, so each file gets
a process of its own, and its models are gone when it ends.

It says how much memory it needs and what is available, and doesn't start with
less (``make test-mlx ANYWAY=1`` does). Exits with 1 when a file failed and with
3 when it didn't start.
"""

from __future__ import annotations

import argparse
import re
import signal
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

from calls_at_once import GB, ROOT, read_available

#: For the largest file: speech recognition, language model and voice together
#: are 5 GB on the disk and need room to work. An estimate, not a measurement.
NEEDS: Final = 8 * GB
STOP_TIMEOUT_S: Final = 15.0
PYTEST: Final = (sys.executable, "-m", "pytest", "-q", "-m", "mlx")


def _interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def files_with_tests(paths: Sequence[str], pytest: Sequence[str], root: Path) -> list[str]:
    """Every file under ``paths`` that has a test for the real models."""
    listed = subprocess.run(
        [*pytest, "--collect-only", *paths], cwd=root, capture_output=True, text=True, check=False
    )
    # 5: there is no such test, which the caller reports.
    if listed.returncode not in (0, 5):
        raise SystemExit(f"test-mlx: pytest can't read the tests:\n{listed.stdout[-3000:]}")
    found = re.findall(r"^(\S+\.py)(?:::|: \d)", listed.stdout, re.MULTILINE)
    return list(dict.fromkeys(found))


def _run(command: Sequence[str], root: Path) -> int:
    """Run one file; when this is stopped, let its tests clean up first."""
    with subprocess.Popen(command, cwd=root) as process:
        try:
            return process.wait()
        except KeyboardInterrupt:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                process.kill()
            raise


def main(
    argv: Sequence[str] | None = None,
    *,
    available: Callable[[], int] = read_available,
    pytest: Sequence[str] = PYTEST,
    root: Path = ROOT,
) -> int:
    parser = argparse.ArgumentParser(description="Run the tests with the real models")
    parser.add_argument("paths", nargs="*", default=["tests"])
    parser.add_argument("--anyway", action="store_true", help="start with too little memory")
    arguments = parser.parse_args(argv)

    free = available()
    print(
        f"test-mlx: needs about {NEEDS / GB:g} GB of memory, {free / GB:.1f} GB is available",
        flush=True,
    )
    if free < NEEDS and not arguments.anyway:
        print("test-mlx: not starting; close something, or use `make test-mlx ANYWAY=1`")
        return 3

    files = files_with_tests(arguments.paths, pytest, root)
    if not files:
        print("test-mlx: there is no test for the real models here")
        return 1
    signal.signal(signal.SIGTERM, _interrupt)
    failed: list[str] = []
    try:
        for number, file in enumerate(files, start=1):
            print(f"\ntest-mlx: {number}/{len(files)} {file}", flush=True)
            if _run([*pytest, file], root) != 0:
                failed.append(file)
    except KeyboardInterrupt:
        print("\ntest-mlx: stopped")
        return 130
    print(f"\ntest-mlx: {len(files) - len(failed)} of {len(files)} files passed")
    for file in failed:
        print(f"FAILED {file}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
