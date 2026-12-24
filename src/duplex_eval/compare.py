"""One table across several runs, for ``duplex-eval compare``.

Each column is a results folder and each row something its ``summary.json``
holds.  A number that a run did not measure shows as a dash, never as zero.
Under the table, a note says when the runs are not like for like.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from duplex.schemas.eval_summary import EvalSummary
from duplex_eval.report import load_summary, metric_rows

__all__ = ["CompareError", "Run", "load_runs", "render_comparison"]


class CompareError(ValueError):
    """The folders can't be compared; the message has one line per problem."""


@dataclass(frozen=True, slots=True)
class Run:
    """One column: the folder's name and its summary."""

    name: str
    summary: EvalSummary


def load_runs(directories: Sequence[Path]) -> list[Run]:
    """Read ``summary.json`` from two or more results folders."""
    if len(directories) < 2:
        raise CompareError("give two or more results folders")
    problems: list[str] = []
    loaded: list[tuple[Path, EvalSummary]] = []
    for directory in directories:
        path = directory / "summary.json"
        if not path.is_file():
            problems.append(f"no summary.json in {directory}")
            continue
        try:
            loaded.append((directory, load_summary(path)))
        except (OSError, ValueError) as exc:
            problems.append(f"{path} is not a run summary: {str(exc).splitlines()[0]}")
    if problems:
        raise CompareError("\n".join(problems))
    names = Counter(directory.resolve().name for directory, _ in loaded)
    return [
        Run(
            directory.resolve().name if names[directory.resolve().name] == 1 else str(directory),
            summary,
        )
        for directory, summary in loaded
    ]


def _setup_rows(summary: EvalSummary) -> list[tuple[str, str]]:
    """What was run, on what, and how busy the machine was."""
    engines = summary.engines
    return [
        ("Suite", summary.suite),
        ("Calls", str(len(summary.per_scenario) or summary.n_runs)),
        ("Calls at once", ", ".join(str(level) for level in summary.sessions)),
        ("Speech to text", engines.asr),
        ("Language model", engines.llm),
        ("Text to speech", engines.tts),
        ("Transport", engines.transport),
        ("Commit", summary.git_sha[:7] or "—"),
        (
            "Load average at start",
            " / ".join(f"{value:.2f}" for value in summary.load_avg[:3]) or "—",
        ),
    ]


def _differences(runs: Sequence[Run]) -> list[str]:
    """Why the columns should not be read as like for like."""
    notes: list[str] = []
    calls = [Counter(result.scenario_id for result in run.summary.per_scenario) for run in runs]
    if any(other != calls[0] for other in calls[1:]):
        notes.append(
            "The runs did not play the same calls, so their numbers are not like for like."
        )
    if len({tuple(run.summary.sessions) for run in runs}) > 1:
        notes.append("The runs had different numbers of calls at once, which changes latency.")
    return notes


def _line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"


def render_comparison(runs: Sequence[Run]) -> str:
    """The comparison as a markdown table, with any notes under it."""
    columns = [_setup_rows(run.summary) + metric_rows(run.summary) for run in runs]
    lines = [_line(["", *(run.name for run in runs)]), "|" + "---|" * (len(runs) + 1)]
    lines.extend(
        _line([label, *(column[row][1] for column in columns)])
        for row, (label, _) in enumerate(columns[0])
    )
    notes = _differences(runs)
    if notes:
        lines.extend(["", *notes])
    return "\n".join(lines)
