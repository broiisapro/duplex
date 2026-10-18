"""``make schemas`` export behaviour: determinism, shape and key contents.

The full drift check (committed files vs a fresh export) runs in ``make
schemas-check`` inside ``make lint``; these tests pin the properties that make
that check meaningful: byte-identical output across runs, sorted keys, no
titles below the root, a trailing newline, and no environment- or
time-dependent content.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from duplex.schemas.export import (
    SCHEMA_BUILDERS,
    build_events_schema,
    build_schemas,
    export_schemas,
    render_schema,
)

# Root model names live in the schema's title; nested models in $defs.
REQUIRED_TITLES = {
    "events.v1.json": "DataChannelEvent",
    "trace.v1.json": "TraceFile",
    "scenario.v1.json": "Scenario",
    "eval-summary.v1.json": "EvalSummary",
}

REQUIRED_DEFS = {
    "events.v1.json": {"ServerEvent", "ClientEvent", "SessionReadyEvent", "TurnMetricsEvent"},
    "trace.v1.json": {"TurnTrace", "TurnMarks", "ToolCallTrace"},
    "scenario.v1.json": {"ScenarioTurn", "ScenarioExpect", "BookingExpect"},
    "eval-summary.v1.json": {"EvalMetrics", "Percentiles", "ScenarioResult"},
}


def test_export_is_byte_identical_across_runs(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    export_schemas(first)
    export_schemas(second)
    for filename in SCHEMA_BUILDERS:
        assert (first / filename).read_bytes() == (second / filename).read_bytes()


def test_export_writes_exactly_the_four_schemas(tmp_path: Path) -> None:
    written = export_schemas(tmp_path)
    assert {path.name for path in written} == set(SCHEMA_BUILDERS)
    assert {path.name for path in tmp_path.iterdir()} == set(SCHEMA_BUILDERS)


def test_rendered_schemas_are_sorted_and_end_with_a_newline(tmp_path: Path) -> None:
    export_schemas(tmp_path)
    for path in tmp_path.iterdir():
        text = path.read_text(encoding="utf-8")
        assert text.endswith("\n")
        schema = json.loads(text)
        assert text == json.dumps(schema, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def test_schemas_have_no_titles_below_the_root() -> None:
    """Field titles would become TypeScript alias noise (see export docstring)."""

    def titles_below_root(node: object, *, root: bool) -> list[str]:
        found: list[str] = []
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "title" and not root:
                    found.append(str(value))
                found.extend(titles_below_root(value, root=False))
        elif isinstance(node, list):
            for item in node:
                found.extend(titles_below_root(item, root=False))
        return found

    for filename, schema in build_schemas().items():
        assert titles_below_root(schema, root=True) == [], filename


def test_every_schema_has_its_expected_definitions() -> None:
    for filename, schema in build_schemas().items():
        assert schema["title"] == REQUIRED_TITLES[filename]
        defs = set(schema.get("$defs", {}))
        assert REQUIRED_DEFS[filename] <= defs, filename


def test_events_schema_unions_server_and_client() -> None:
    schema = build_events_schema()
    assert schema["oneOf"] == [
        {"$ref": "#/$defs/ServerEvent"},
        {"$ref": "#/$defs/ClientEvent"},
    ]
    server = schema["$defs"]["ServerEvent"]
    assert {entry["$ref"] for entry in server["oneOf"]} >= {
        "#/$defs/SessionReadyEvent",
        "#/$defs/TurnMetricsEvent",
    }
    client = schema["$defs"]["ClientEvent"]
    assert {entry["$ref"] for entry in client["oneOf"]} == {
        "#/$defs/ConsentUpdateEvent",
        "#/$defs/ClientHelloEvent",
    }


def test_trace_scenario_summary_roots_match_the_models() -> None:
    schemas = build_schemas()
    assert schemas["trace.v1.json"]["title"] == "TraceFile"
    assert schemas["scenario.v1.json"]["title"] == "Scenario"
    assert schemas["eval-summary.v1.json"]["title"] == "EvalSummary"


def test_rendered_schema_carries_no_environment_or_time_details() -> None:
    repo_path = str(Path(__file__).resolve().parents[2])
    rendered = render_schema(build_schemas()["trace.v1.json"])
    assert repo_path not in rendered
    assert "/Users/" not in rendered
    assert "20" + "26-" not in rendered


@pytest.mark.parametrize("filename", sorted(SCHEMA_BUILDERS))
def test_schema_files_are_valid_json_objects(filename: str) -> None:
    text = render_schema(build_schemas()[filename])
    assert isinstance(json.loads(text), dict)
