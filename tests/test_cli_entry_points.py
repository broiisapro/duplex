"""The three console scripts answer ``--help`` and ``--version`` with exit code 0."""

from __future__ import annotations

import typer
from typer.testing import CliRunner

from clinic import __version__ as clinic_version
from clinic.cli import app as clinic_app
from duplex import __version__ as duplex_version
from duplex.cli import app as duplex_app
from duplex_eval import __version__ as duplex_eval_version
from duplex_eval.cli import app as duplex_eval_app

runner = CliRunner()

CASES = [
    ("duplex", duplex_app, duplex_version),
    ("clinic", clinic_app, clinic_version),
    ("duplex-eval", duplex_eval_app, duplex_eval_version),
]


def test_help_exits_zero() -> None:
    for _, app, _ in CASES:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0, result.output
        assert "Usage" in result.output


def test_version_exits_zero() -> None:
    for name, app, version in CASES:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0, result.output
        assert f"{name} {version}" in result.output


def test_apps_are_typer_instances() -> None:
    for _, app, _ in CASES:
        assert isinstance(app, typer.Typer)
