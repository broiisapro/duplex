"""``duplex-eval soak``: a placeholder for now."""

from __future__ import annotations

import subprocess
import sys

import typer
from typer.testing import CliRunner

from duplex_eval.cli.soak import soak_command


def test_soak_says_it_is_not_implemented() -> None:
    app = typer.Typer()
    app.command()(soak_command)
    result = CliRunner().invoke(app, ["--minutes", "1"])
    assert result.exit_code == 2
    assert "soak: not implemented yet (Epic 05)" in result.stderr


def test_soak_imports_nothing_heavy() -> None:
    code = (
        "import sys, duplex_eval.cli.soak\n"
        "heavy = {'numpy', 'mlx', 'mlx_lm', 'livekit', 'onnxruntime'} & set(sys.modules)\n"
        "assert not heavy, heavy\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
