"""The rules for ``src`` that ``make lint`` checks with ``scripts/source_rules.py``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _check(*folders: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "source_rules.py"), *map(str, folders)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "line",
    [
        "q = asyncio.Queue()",
        "q: asyncio.Queue[int] = asyncio.Queue(maxsize=0)",
        "q = asyncio.Queue[int]()",
        "q = asyncio.PriorityQueue(-1)",
        "q = aio.LifoQueue()",
        "q = Line()",
        "start = time.time()",
        "start = now()",
    ],
)
def test_a_broken_rule_is_found_with_its_line(tmp_path: Path, line: str) -> None:
    (tmp_path / "planted.py").write_text(
        "import asyncio\nimport asyncio as aio\nimport time\n"
        f"from asyncio import Queue as Line\nfrom time import time as now\n{line}\n"
    )
    result = _check(tmp_path)
    assert result.returncode == 1
    assert "planted.py:6: " in result.stdout


@pytest.mark.parametrize(
    "line",
    [
        "q = asyncio.Queue(maxsize=SIZE)",
        "q = asyncio.Queue(8)",
        "q = asyncio.Queue(**options)",
        "q = queue.Queue()",
        "start = time.monotonic_ns()",
        "start = clock.time()",
        "text = 'time.time() and asyncio.Queue()'",
    ],
)
def test_everything_else_is_left_alone(tmp_path: Path, line: str) -> None:
    (tmp_path / "fine.py").write_text(f"import asyncio\nimport queue\nimport time\n{line}\n")
    assert _check(tmp_path).returncode == 0


def test_an_empty_folder_is_not_a_pass(tmp_path: Path) -> None:
    assert _check(tmp_path).returncode == 1


def test_lint_checks_the_rules_here_and_in_ci() -> None:
    plan = subprocess.run(
        ["make", "-n", "lint"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout
    assert "scripts/source_rules.py" in plan
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())["jobs"]
    assert any(step.get("run") == "make lint" for step in jobs["lint"]["steps"])
