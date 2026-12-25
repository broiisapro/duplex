"""``make bench-*``: which agent is started and what it is asked."""

from __future__ import annotations

import importlib
import subprocess
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from duplex.agent.settings_file import load_agent_config
from duplex_eval.runner import _names_from_server, load_suite_plan

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("comparisons")


def _started(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, *argv: str
) -> tuple[list[str], dict[str, Any], Path]:
    """What ``main`` would run: the agent's command, the options, the folder."""
    seen: dict[str, Any] = {}

    def machine(*, agent_command: Sequence[str], **_: Any) -> list[str]:
        if "--config" in agent_command:
            overlay = Path(agent_command[-1])
            seen["speculative"] = load_agent_config(overlay=overlay).session.speculative
        return list(agent_command)

    def run(out: Path, sessions: Sequence[str], agent: list[str], **options: Any) -> int:
        seen.update(options, out=out, sessions=sessions, agent=agent)
        return 0

    monkeypatch.setattr(script, "SystemMachine", machine)
    monkeypatch.setattr(script, "run", run)
    assert script.main(list(argv)) == 0
    return seen["agent"], seen, seen["out"]


def test_moshi_is_asked_only_what_needs_no_tools(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, options, out = _started(script, monkeypatch, "s2s")
    assert agent[1:] == ["-m", "duplex.s2s"]
    assert out == ROOT / "evals" / "results" / "s2s"
    asked = set(options["calls"][options["calls"].index("--only") + 1].split(","))
    full = {scenario.id: scenario for scenario in load_suite_plan("full").scenarios}
    assert len(asked) == 6
    assert {full[scenario].family for scenario in asked} == {"guardrail"}


def test_the_livekit_version_gets_the_full_suite(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, options, _ = _started(script, monkeypatch, "lk-agents")
    assert "baselines/livekit_agents" in agent
    assert "--only" not in options["calls"]
    assert options["limits"] is None


def test_early_replies_are_switched_on_for_the_run_only(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, options, out = _started(script, monkeypatch, "speculative", "--out", str(tmp_path / "x"))
    assert options["speculative"] is True
    assert load_agent_config().session.speculative is False
    assert out == (tmp_path / "x").resolve()


@pytest.mark.parametrize("name", ["s2s", "lk-agents", "speculative"])
def test_each_has_a_make_target(name: str) -> None:
    plan = subprocess.run(
        ["make", "-n", f"bench-{name}"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    assert plan.strip().endswith(f"scripts/comparisons.py {name}")


def test_a_run_names_the_engines_that_really_answered() -> None:
    assumed = {"asr": "parakeet", "llm": "mlx", "tts": "kokoro", "transport": "livekit"}
    assert _names_from_server(assumed, {"llm": "openai_compat"})["llm"] == "openai_compat"
    moshi = _names_from_server({**assumed, "vad": "silero"}, {"s2s": "moshi"})
    assert (moshi["asr"], moshi["llm"], moshi["tts"]) == ("moshi", "moshi", "moshi")
    assert "vad" not in moshi
