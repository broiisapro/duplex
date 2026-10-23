"""ToolBackend contract (frozen semantics: dict results, ToolError for failures).

Parameterized over :data:`IMPLEMENTATIONS`; the clinic HTTP client is exercised
by its own suite (``tests/tools/test_clinic_client.py``) because its results are
clinic payloads, not the scripted values the contract asserts here. A new
backend adds one entry, with its scripted result values in ``expects``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import pytest

from duplex.core.protocols import ToolBackend
from duplex.core.types import ToolError
from duplex.testing.fakes import FakeToolBackend

RESULTS: dict[str, Any] = {
    "find_slots": {"slots": [{"day": "tuesday", "hour": 14}]},
    "propose_booking": ToolError("no_slot", "that slot was just taken"),
}


@dataclass(frozen=True)
class ToolBackendCase:
    """One backend plus the scripted results it answers with."""

    name: str
    make: Callable[[], ToolBackend]
    expects: Mapping[str, Any] = field(default_factory=dict)
    marks: tuple[Any, ...] = ()


IMPLEMENTATIONS: list[ToolBackendCase] = [
    ToolBackendCase(
        "fake",
        lambda: FakeToolBackend(RESULTS),
        {
            "slots_result": {"slots": [{"day": "tuesday", "hour": 14}]},
            "domain_error": ("no_slot", "taken"),
            "records_calls": True,
        },
    ),
]


@pytest.fixture(
    params=[pytest.param(case, id=case.name, marks=case.marks) for case in IMPLEMENTATIONS]
)
def case(request: pytest.FixtureRequest) -> ToolBackendCase:
    entry: ToolBackendCase = request.param
    return entry


@pytest.fixture
def backend(case: ToolBackendCase) -> ToolBackend:
    return case.make()


def test_fake_satisfies_the_tool_backend_protocol() -> None:
    implementation: ToolBackend = FakeToolBackend(RESULTS)
    assert implementation is not None


async def test_result_dict_is_returned(case: ToolBackendCase, backend: ToolBackend) -> None:
    result = await backend.call("find_slots", {"service": "initial_assessment"})
    assert result == case.expects["slots_result"]


async def test_domain_failures_raise_tool_error(
    case: ToolBackendCase, backend: ToolBackend
) -> None:
    with pytest.raises(ToolError) as excinfo:
        await backend.call("propose_booking", {})
    expected_code, expected_message = case.expects["domain_error"]
    assert excinfo.value.code == expected_code
    assert expected_message in excinfo.value.message


async def test_unknown_tools_raise_tool_error(backend: ToolBackend) -> None:
    with pytest.raises(ToolError) as excinfo:
        await backend.call("does_not_exist", {})
    assert excinfo.value.code == "unknown_tool"


async def test_calls_are_recorded_in_order(case: ToolBackendCase, backend: ToolBackend) -> None:
    await backend.call("find_slots", {"a": 1})
    with pytest.raises(ToolError):
        await backend.call("propose_booking", {"b": 2})
    if case.expects.get("records_calls"):
        assert cast("Any", backend).calls == [
            ("find_slots", {"a": 1}),
            ("propose_booking", {"b": 2}),
        ]


# -- per-implementation expectations (direct fake tests) ---------------------


async def test_fake_scripted_result_sequences_advance_and_repeat_the_last() -> None:
    backend = FakeToolBackend({"get_booking": [{"id": "b1"}, {"id": "b2"}]})
    assert await backend.call("get_booking", {}) == {"id": "b1"}
    assert await backend.call("get_booking", {}) == {"id": "b2"}
    assert await backend.call("get_booking", {}) == {"id": "b2"}
