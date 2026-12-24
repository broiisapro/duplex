"""The comparison runs: ``make bench-s2s``, ``bench-lk-agents``, ``bench-speculative``.

Each one starts another agent on the usual port, lets the same test callers call
it, one call at a time, and writes ``evals/results/<name>/summary.json``. Put them
next to Duplex's own full run (``make eval-full``) with

    uv run duplex-eval compare evals/results/p1 evals/results/<name> ...

The times are only worth something on a quiet Mac, so the runs start and stop
under the same conditions as ``make eval-concurrency`` (``calls_at_once.py``).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from calls_at_once import ROOT, run

from duplex_eval.official import SystemMachine
from duplex_eval.runner import load_suite_plan

#: What a model without tools can be asked: nothing to look up, nothing to book.
WITHOUT_TOOLS: Final = frozenset({"guardrail"})


@dataclass(frozen=True)
class Subject:
    """An agent to compare Duplex with."""

    title: str
    #: Starts the agent on the usual port; from the repository's folder.
    agent: tuple[str, ...]
    #: Kinds of scenarios to play; empty means the whole suite.
    families: frozenset[str] = frozenset()
    #: Settings that replace the ones in ``config/agent.toml``.
    settings: str = ""


def _tool(name: str) -> str:
    return str(Path(sys.executable).parent / name)


SUBJECTS: Final = {
    "s2s": Subject(
        "Moshi, one model from sound to sound, without tools",
        (sys.executable, "-m", "duplex.s2s"),
        families=WITHOUT_TOOLS,
    ),
    "lk-agents": Subject(
        "The same agent built with LiveKit Agents",
        ("uv", "run", "--directory", "baselines/livekit_agents", "--frozen", "python", "serve.py"),
    ),
    "speculative": Subject(
        "Duplex, starting its reply before the turn is over",
        (_tool("duplex"), "serve", "--engines", "real"),
        settings="[session]\nspeculative = true\n",
    ),
}


def scenario_ids(subject: Subject) -> list[str]:
    """The scenarios of the full suite that this agent can be asked."""
    return [
        scenario.id
        for scenario in load_suite_plan("full").scenarios
        if not subject.families or scenario.family in subject.families
    ]


def calls(subject: Subject) -> list[str]:
    """The options of ``duplex-eval run`` for this agent."""
    options = ["--suite", "full", "--llm", "mlx"]
    if subject.families:
        options += ["--only", ",".join(scenario_ids(subject))]
    return options


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Let the test callers call another agent")
    parser.add_argument("subject", choices=list(SUBJECTS))
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args(argv)
    subject = SUBJECTS[arguments.subject]
    out = arguments.out or ROOT / "evals" / "results" / arguments.subject
    with tempfile.TemporaryDirectory() as folder:
        agent = list(subject.agent)
        if subject.settings:
            settings = Path(folder) / f"{arguments.subject}.toml"
            settings.write_text(subject.settings, encoding="utf-8")
            agent += ["--config", str(settings)]
        machine = SystemMachine(agent_command=agent, dataset_problem=lambda: None)
        return run(
            out.resolve(), ["1"], machine, title=subject.title, calls=calls(subject), limits=None
        )


if __name__ == "__main__":
    sys.exit(main())
