"""ToolBackend contract (frozen semantics: dict results, ToolError for failures).

Parameterized over :data:`IMPLEMENTATIONS`; the clinic HTTP client joins later.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from duplex.core.protocols import ToolBackend
from duplex.core.types import ToolError
from duplex.testing.fakes import FakeToolBackend

RESULTS: dict[str, Any] = {
    "find_slots": {"slots": [{"day": "tuesday", "hour": 14}]},
    "propose_booking": ToolError("no_slot", "that slot was just taken"),
}

IMPLEMENTATIONS: list[tuple[str, Callable[[], ToolBackend]]] = [
    ("fake", lambda: FakeToolBackend(RESULTS)),
]


@pytest.fixture(
    params=[factory for _, factory in IMPLEMENTATIONS], ids=[name for name, _ in IMPLEMENTATIONS]
)
def backend(request: pytest.FixtureRequest) -> ToolBackend:
    factory: Callable[[], ToolBackend] = request.param
    return factory()


def test_fake_satisfies_the_tool_backend_protocol() -> None:
    implementation: ToolBackend = FakeToolBackend(RESULTS)
    assert implementation is not None


async def test_result_dict_is_returned(backend: ToolBackend) -> None:
    result = await backend.call("find_slots", {"service": "initial_assessment"})
    assert result == {"slots": [{"day": "tuesday", "hour": 14}]}


async def test_domain_failures_raise_tool_error(backend: ToolBackend) -> None:
    with pytest.raises(ToolError) as excinfo:
        await backend.call("propose_booking", {})
    assert excinfo.value.code == "no_slot"
    assert "taken" in excinfo.value.message


async def test_unknown_tools_raise_tool_error(backend: ToolBackend) -> None:
    with pytest.raises(ToolError) as excinfo:
        await backend.call("does_not_exist", {})
    assert excinfo.value.code == "unknown_tool"


async def test_calls_are_recorded_in_order(backend: ToolBackend) -> None:
    await backend.call("find_slots", {"a": 1})
    with pytest.raises(ToolError):
        await backend.call("propose_booking", {"b": 2})
    assert isinstance(backend, FakeToolBackend)
    assert backend.calls == [("find_slots", {"a": 1}), ("propose_booking", {"b": 2})]


async def test_scripted_result_sequences_advance_and_repeat_the_last() -> None:
    backend = FakeToolBackend({"get_booking": [{"id": "b1"}, {"id": "b2"}]})
    assert await backend.call("get_booking", {}) == {"id": "b1"}
    assert await backend.call("get_booking", {}) == {"id": "b2"}
    assert await backend.call("get_booking", {}) == {"id": "b2"}
