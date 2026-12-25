"""Lets tests here use the session harness and helpers of ``tests/agent``.

That folder is loaded as the package ``agent``, the name it has when pytest
collects it. Putting ``tests`` on ``sys.path`` would do it too, but then
``tests/clinic`` would hide the real ``clinic`` package.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

if "agent" not in sys.modules:
    _FOLDER = Path(__file__).parents[1] / "agent"
    _spec = importlib.util.spec_from_file_location(
        "agent", _FOLDER / "__init__.py", submodule_search_locations=[str(_FOLDER)]
    )
    assert _spec is not None
    assert _spec.loader is not None
    sys.modules["agent"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["agent"])


@pytest.fixture
def make_harness() -> Callable[..., Any]:
    from agent.conftest import Harness

    return Harness
