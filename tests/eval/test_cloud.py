"""``duplex-eval ratelimit-probe``: a placeholder for now."""

from __future__ import annotations

import subprocess
import sys

import typer
from typer.testing import CliRunner

from duplex_eval.cli.ratelimit import ratelimit_probe_command


def test_ratelimit_probe_says_it_is_not_implemented() -> None:
    app = typer.Typer()
    app.command()(ratelimit_probe_command)
    result = CliRunner().invoke(app, [])
    assert result.exit_code == 2
    assert "ratelimit-probe: not implemented yet (Epic 07)" in result.stderr


def test_ratelimit_probe_imports_nothing_heavy() -> None:
    code = (
        "import sys, duplex_eval.cli.ratelimit\n"
        "heavy = {'numpy', 'mlx', 'mlx_lm', 'livekit', 'onnxruntime'} & set(sys.modules)\n"
        "assert not heavy, heavy\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
