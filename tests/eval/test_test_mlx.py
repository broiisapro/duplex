"""``make test-mlx``: one process per file, and only with enough memory."""

from __future__ import annotations

import importlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
GB = 1024**3
#: Like the real one, but for tests that carry no marker and need no model.
PLAIN = (sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider")


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("test_mlx")


def _write(folder: Path, name: str, body: str) -> None:
    (folder / f"test_{name}.py").write_text(f"import os, pathlib\n\ndef test_it():\n    {body}\n")


def test_every_file_has_a_process_of_its_own_and_all_of_them_run(
    script: ModuleType, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    for name in ("one", "two", "three"):
        body = f"pathlib.Path({str(tmp_path)!r}, '{name}.pid').write_text(str(os.getpid()))"
        _write(tmp_path, name, body + ("; assert False" if name == "one" else ""))
    code = script.main(["."], available=lambda: 20 * GB, pytest=PLAIN, root=tmp_path)
    assert code == 1
    assert len({path.read_text() for path in tmp_path.glob("*.pid")}) == 3
    out = capfd.readouterr().out
    assert out.startswith("test-mlx: needs about 8 GB of memory, 20.0 GB is available\n")
    assert "2 of 3 files passed" in out
    assert "test_one.py" in out[out.rindex("FAILED") :]


def test_it_does_not_start_without_the_memory(
    script: ModuleType, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, "one", "pass")

    def run(*options: str) -> int:
        code: int = script.main(
            [".", *options], available=lambda: 7 * GB, pytest=PLAIN, root=tmp_path
        )
        return code

    assert run() == 3
    assert "7.0 GB is available" in capfd.readouterr().out
    assert run("--anyway") == 0


def test_no_tests_is_not_a_pass(script: ModuleType, tmp_path: Path) -> None:
    assert script.main(["."], available=lambda: 20 * GB, pytest=PLAIN, root=tmp_path) == 1


def test_stopping_it_stops_the_tests(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    body = f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))"
    _write(tmp_path, "long", f"{body}; __import__('time').sleep(60)")
    code = (
        f"import pathlib, sys; sys.path.insert(0, {str(ROOT / 'scripts')!r}); import test_mlx; "
        f"sys.exit(test_mlx.main(['.'], available=lambda: 2**40, pytest={PLAIN!r}, "
        f"root=pathlib.Path({str(tmp_path)!r})))"
    )
    with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL) as process:
        deadline = time.monotonic() + 60
        while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < deadline:
            time.sleep(0.05)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=30) == 130
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
