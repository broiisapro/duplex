"""Tool registry: the FR-1.16 names and their schemas vs the clinic OpenAPI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from clinic.seed import SERVICES
from duplex.tools.clinic_client import TOOL_ROUTES
from duplex.tools.registry import (
    LOCAL_TOOLS,
    SLOW_TOOLS,
    TOOL_NAMES,
    TOOL_SPECS,
    tool_names,
    tool_specs,
)

ROOT = Path(__file__).resolve().parents[2]
OPENAPI: dict[str, Any] = json.loads((ROOT / "schemas" / "clinic.openapi.json").read_text("utf-8"))
PATHS: dict[str, Any] = OPENAPI["paths"]

PRD_TOOLS = (
    "get_services",
    "find_slots",
    "propose_booking",
    "confirm_booking",
    "get_booking",
    "propose_cancellation",
    "confirm_cancellation",
    "clinic_faq",
    "end_call",
)

#: Registry parameter -> the OpenAPI parameter/property it feeds. Client-side
#: composition is explicit: ``find_slots.day`` becomes the ``from``/``to``
#: bounds, ``after`` narrows ``from``, and ``time`` picks from the day's slots.
#: ``moving_booking_id`` is the booking whose cancellation is proposed as well.
PARAM_MAPPING: dict[str, dict[str, str]] = {
    "get_services": {},
    "find_slots": {
        "service": "service",
        "day": "from",
        "after": "from",
        "time": "from",
        "practitioner": "practitioner",
        "moving_booking_id": "booking_id",
    },
    "propose_booking": {
        "service": "service",
        "slot_id": "slot_id",
        "caller_name": "caller_name",
        "phone": "phone",
    },
    "confirm_booking": {"proposal_id": "proposal_id"},
    "get_booking": {"booking_id": "booking_id"},
    "propose_cancellation": {"booking_id": "booking_id"},
    "confirm_cancellation": {"booking_id": "booking_id", "proposal_id": "proposal_id"},
    "clinic_faq": {"q": "q"},
    "end_call": {},
}


def test_registry_has_exactly_the_prd_tools_in_order() -> None:
    assert TOOL_NAMES == PRD_TOOLS
    assert tool_names() == PRD_TOOLS
    assert [spec.name for spec in tool_specs()] == list(PRD_TOOLS)


def test_every_tool_has_a_description_and_an_object_schema() -> None:
    for spec in TOOL_SPECS:
        assert spec.description.strip()
        parameters = spec.parameters
        assert parameters.get("type") == "object"
        assert isinstance(parameters.get("properties"), dict)
        for name, schema in parameters["properties"].items():
            assert schema.get("type") == "string", f"{spec.name}.{name} must be a string"
        required = parameters.get("required", [])
        assert set(required) <= set(parameters["properties"])


def test_local_and_slow_sets_are_consistent() -> None:
    assert {"end_call"} == LOCAL_TOOLS
    assert set(PRD_TOOLS) - LOCAL_TOOLS == SLOW_TOOLS
    assert "end_call" not in SLOW_TOOLS


def _endpoint_params(method: str, path: str) -> dict[str, str]:
    operation = PATHS[path][method.lower()]
    params: dict[str, str] = {}
    for parameter in operation.get("parameters") or ():
        schema = parameter.get("schema") or {}
        if "type" in schema:
            params[parameter["name"]] = schema["type"]
        elif isinstance(schema.get("anyOf"), list):
            types = {item.get("type") for item in schema["anyOf"] if isinstance(item, dict)}
            params[parameter["name"]] = str(next(iter(types - {None, "null"}), "string"))
    body = operation.get("requestBody")
    if body is not None:
        ref = body["content"]["application/json"]["schema"]["$ref"]
        schema = OPENAPI["components"]["schemas"][ref.rsplit("/", 1)[-1]]
        for name, prop in (schema.get("properties") or {}).items():
            params[name] = prop.get("type", "string")
    return params


def _endpoint_required(method: str, path: str) -> set[str]:
    operation = PATHS[path][method.lower()]
    required = {p["name"] for p in operation.get("parameters") or () if p.get("required")}
    body = operation.get("requestBody")
    if body is not None and body.get("required", True):
        ref = body["content"]["application/json"]["schema"]["$ref"]
        schema = OPENAPI["components"]["schemas"][ref.rsplit("/", 1)[-1]]
        required |= set(schema.get("required") or ())
    return required


@pytest.mark.parametrize("tool", PRD_TOOLS)
def test_routes_exist_in_the_openapi_document(tool: str) -> None:
    for method, path in TOOL_ROUTES[tool]:
        assert path in PATHS, f"{tool}: {path} is not in the OpenAPI document"
        assert method.lower() in PATHS[path], f"{tool}: {method} {path} is not documented"


@pytest.mark.parametrize("tool", PRD_TOOLS)
def test_tool_parameters_map_to_compatible_endpoint_fields(tool: str) -> None:
    spec = next(spec for spec in TOOL_SPECS if spec.name == tool)
    mapping = PARAM_MAPPING[tool]
    available: dict[str, str] = {}
    for method, path in TOOL_ROUTES[tool]:
        available.update(_endpoint_params(method, path))
    for parameter, schema in spec.parameters["properties"].items():
        target = mapping.get(parameter)
        assert target is not None, f"{tool}.{parameter} has no endpoint mapping"
        assert target in available, f"{tool}.{parameter} -> {target} is not in {available}"
        assert schema["type"] == available[target]


@pytest.mark.parametrize("tool", PRD_TOOLS)
def test_required_endpoint_fields_are_covered_by_the_tool(tool: str) -> None:
    mapped = set(PARAM_MAPPING[tool].values())
    for method, path in TOOL_ROUTES[tool]:
        uncovered = _endpoint_required(method, path) - mapped
        assert not uncovered, f"{tool} does not cover required endpoint fields {uncovered}"


def test_end_call_and_get_services_have_no_http_body_arguments() -> None:
    for name in ("end_call", "get_services"):
        spec = next(spec for spec in TOOL_SPECS if spec.name == name)
        assert spec.parameters["properties"] == {}


def test_find_slots_takes_an_exact_time() -> None:
    spec = next(spec for spec in TOOL_SPECS if spec.name == "find_slots")
    assert "time" in spec.parameters["properties"]
    assert spec.parameters["required"] == ["service", "day"]


def test_the_model_is_told_every_service_id() -> None:
    for name in ("find_slots", "propose_booking"):
        spec = next(spec for spec in TOOL_SPECS if spec.name == name)
        assert spec.parameters["properties"]["service"]["enum"] == [s.id for s in SERVICES]
