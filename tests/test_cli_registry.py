"""The pre-registered CLI surface: every Phase 1 (sub)command exists.

Registration (every expected (sub)command is listed in ``--help``) is tested
for both CLIs. ``duplex`` has no stubs left. Some ``duplex-eval`` commands may
still be stubs: each of those prints ``<command>: not implemented yet (Epic
NN)`` to stderr and exits 2 until it is finished, and finishing one needs no
change here. The CLI must also import without heavy dependencies, so ``--help``
stays fast.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time

import pytest
import typer
from typer.testing import CliRunner

from duplex.cli import app as duplex_app
from duplex.cli.stub import stub
from duplex_eval.cli import app as duplex_eval_app

runner = CliRunner()

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def plain(text: str) -> str:
    """Help output without ANSI colour: Rich forces colour when CI=true is set."""
    return _ANSI_RE.sub("", text)


# (sub)command argv for `duplex`, as listed in its help output.
DUPLEX_COMMANDS: list[tuple[str, ...]] = [
    ("doctor",),
    ("dev",),
    ("serve",),
    ("host",),
    ("models",),
    ("models", "pull"),
    ("models", "verify"),
    ("models", "path"),
    ("models", "lock-entry"),
    ("recordings",),
    ("recordings", "purge"),
]

# (sub)command argv for `duplex-eval`.
DUPLEX_EVAL_COMMANDS: list[tuple[str, ...]] = [
    ("run",),
    ("check",),
    ("report",),
    ("asr-bench",),
    ("datasets",),
    ("datasets", "pull"),
    ("scenarios",),
    ("scenarios", "validate"),
    ("roundtrip",),
    ("compare",),
    ("soak",),
    ("ratelimit-probe",),
    ("official",),
]

# `duplex-eval` commands that started as stubs: the argv that reaches the stub
# and the epic it names. A finished command stays listed.
DUPLEX_EVAL_PLANNED: list[tuple[tuple[str, ...], str]] = [
    (("compare", "evals/results/a", "evals/results/b"), "08"),
    (("soak",), "05"),
    (("ratelimit-probe",), "07"),
    (("official",), "05"),
]


def is_unfinished(app: typer.Typer, name: str) -> bool:
    """Whether the command ``name`` still calls ``stub()``.

    Read from the function rather than found out by running it: a finished
    command run without arguments could start a long evaluation.
    """
    (command,) = [info for info in app.registered_commands if info.name == name]
    assert command.callback is not None
    return "stub" in command.callback.__code__.co_names


def check_planned_command(app: typer.Typer, argv: tuple[str, ...], epic: str) -> None:
    """A planned command either prints the unfinished message or works."""
    name = argv[0]
    if is_unfinished(app, name):
        result = runner.invoke(app, list(argv))
        assert result.exit_code == 2, result.output
        assert f"{name}: not implemented yet (Epic {epic})" in plain(result.stderr)
    else:
        result = runner.invoke(app, [name, "--help"])
        assert result.exit_code == 0, result.output
        assert "Usage" in plain(result.output)


@pytest.mark.parametrize("argv", DUPLEX_COMMANDS, ids=lambda argv: " ".join(argv))
def test_duplex_commands_registered(argv: tuple[str, ...]) -> None:
    """Every listed (sub)command answers --help with its own usage line."""
    result = runner.invoke(duplex_app, [*argv, "--help"])
    assert result.exit_code == 0, result.output
    assert "Usage" in plain(result.output)
    assert argv[-1] in plain(result.output)


@pytest.mark.parametrize("argv", DUPLEX_EVAL_COMMANDS, ids=lambda argv: " ".join(argv))
def test_duplex_eval_commands_registered(argv: tuple[str, ...]) -> None:
    """Every listed (sub)command answers --help with its own usage line."""
    result = runner.invoke(duplex_eval_app, [*argv, "--help"])
    assert result.exit_code == 0, result.output
    assert "Usage" in plain(result.output)
    assert argv[-1] in plain(result.output)


@pytest.mark.parametrize(
    ("argv", "epic"),
    DUPLEX_EVAL_PLANNED,
    ids=[argv[0] for argv, _ in DUPLEX_EVAL_PLANNED],
)
def test_duplex_eval_planned_commands(argv: tuple[str, ...], epic: str) -> None:
    check_planned_command(duplex_eval_app, argv, epic)


def test_a_finished_command_passes_without_touching_the_list() -> None:
    """Finishing a command means removing its ``stub()`` call, nothing here."""
    app = typer.Typer()
    ran: list[str] = []

    def finished() -> None:
        ran.append("finished")

    def unfinished() -> None:
        stub("unfinished", "09")

    app.command("finished")(finished)
    app.command("unfinished")(unfinished)

    assert not is_unfinished(app, "finished")
    assert is_unfinished(app, "unfinished")
    check_planned_command(app, ("finished",), "09")
    check_planned_command(app, ("unfinished",), "09")
    assert ran == [], "checking a finished command must not run it"


def test_duplex_options_match_the_prd() -> None:
    """Option names match the PRD spelling exactly (later agents fill bodies)."""
    result = runner.invoke(duplex_app, ["models", "pull", "--help"])
    assert "--profile" in plain(result.output)

    result = runner.invoke(duplex_app, ["recordings", "purge", "--help"])
    assert "--older-than" in plain(result.output)

    result = runner.invoke(duplex_eval_app, ["run", "--help"])
    help_text = plain(result.output)
    for option in (
        "--suite",
        "--engines",
        "--llm",
        "--transport",
        "--sessions",
        "--seed",
        "--out",
        "--repeat",
        "--caller-hears",
    ):
        assert option in help_text, option

    result = runner.invoke(duplex_eval_app, ["asr-bench", "--help"])
    help_text = plain(result.output)
    for option in ("--dataset", "--n", "--seed", "--max-wer"):
        assert option in help_text, option


def test_cli_import_does_not_pull_heavy_modules() -> None:
    """Importing either CLI must not import numpy, livekit, pydantic or MLX."""
    code = (
        "import sys\n"
        "import duplex.cli, duplex_eval.cli\n"
        "heavy = [m for m in sys.modules if m.split('.')[0] in "
        "{'numpy', 'livekit', 'pydantic', 'mlx', 'mlx_lm', 'onnxruntime', 'soundfile', 'soxr'}]\n"
        "assert not heavy, heavy\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_help_stays_cheap_relative_to_a_bare_typer_app() -> None:
    """``duplex --help`` renders like any typer help, not like an engine import.

    Relative on purpose (decision K32): absolute wall-clock bounds flake on the
    loaded single-core runner. Both apps run in this process after a warm-up,
    so machine load moves both numbers together; a help path that imported a
    heavy module would be two orders of magnitude slower than the bare app.
    The structural guarantee (no heavy modules in ``sys.modules``) is asserted
    by :func:`test_cli_import_does_not_pull_heavy_modules` above.
    """
    bare_app = typer.Typer(add_completion=False, help="A bare app.")

    def ping() -> None:
        """Do nothing."""

    bare_app.command()(ping)

    def fastest(app: typer.Typer, runs: int = 5) -> float:
        best = float("inf")
        for _ in range(runs):
            start = time.perf_counter()
            outcome = runner.invoke(app, ["--help"])
            best = min(best, time.perf_counter() - start)
            assert outcome.exit_code == 0, outcome.output
        return best

    warm_up = runner.invoke(duplex_app, ["--help"])
    assert warm_up.exit_code == 0
    assert "Usage" in plain(warm_up.output)

    bare = fastest(bare_app)
    duplex = fastest(duplex_app)
    assert duplex <= 25 * bare, (
        f"duplex --help took {duplex * 1000:.1f} ms vs {bare * 1000:.1f} ms for a "
        "bare typer app; registration probably imports a heavy module"
    )
