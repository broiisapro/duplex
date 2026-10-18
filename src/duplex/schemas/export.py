"""Deterministic JSON Schema export for the frozen contracts.

``make schemas`` runs this module (``python -m duplex.schemas.export``) and
then regenerates the web TypeScript types from the emitted files with
``json-schema-to-typescript``.  The four schemas are:

* ``schemas/events.v1.json`` — the data-channel events: ``ServerEvent``,
  ``ClientEvent`` and a root ``DataChannelEvent`` union (agent A's
  ``duplex.core.events``);
* ``schemas/trace.v1.json`` — ``TraceFile``;
* ``schemas/scenario.v1.json`` — ``Scenario``;
* ``schemas/eval-summary.v1.json`` — ``EvalSummary``.

Determinism contract (asserted by the tests and by ``make schemas-check``):
sorted keys at every level, stable ``$defs`` names (pydantic class names),
two-space indent, a trailing newline, and no timestamps or environment
strings anywhere.  Running the export twice produces byte-identical files,
and the same pydantic output is produced on macOS and Linux.

Normalization: every ``title`` below the root is removed before writing.
pydantic titles each field, and json-schema-to-typescript turns any titled
node into its own exported alias (``Seq1``, ``Text2``, ...), which would bury
the real interfaces.  Definitions keep their names through the ``$defs`` key;
the root keeps its title, which names the generated TypeScript type.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from duplex.core.events import ClientEvent, ServerEvent
from duplex.schemas.eval_summary import EvalSummary
from duplex.schemas.scenario import Scenario
from duplex.schemas.trace import TraceFile

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO_ROOT / "schemas"

# Root title of the combined data-channel schema; the per-event classes keep
# their own names, so the generated TS exports ServerEvent and ClientEvent.
EVENTS_TITLE = "DataChannelEvent"


def build_events_schema() -> dict[str, Any]:
    """The combined data-channel schema: a union of ServerEvent and ClientEvent.

    The two per-direction unions are exposed as named ``$defs`` entries so the
    generated TypeScript has ``ServerEvent`` and ``ClientEvent`` aliases.
    """
    server = TypeAdapter(ServerEvent).json_schema()
    client = TypeAdapter(ClientEvent).json_schema()
    definitions: dict[str, Any] = dict(server["$defs"])
    definitions.update(client["$defs"])
    definitions["ServerEvent"] = {
        "discriminator": server["discriminator"],
        "oneOf": server["oneOf"],
        "title": "ServerEvent",
    }
    definitions["ClientEvent"] = {
        "discriminator": client["discriminator"],
        "oneOf": client["oneOf"],
        "title": "ClientEvent",
    }
    return {
        "$defs": definitions,
        "title": EVENTS_TITLE,
        "oneOf": [
            {"$ref": "#/$defs/ServerEvent"},
            {"$ref": "#/$defs/ClientEvent"},
        ],
    }


def build_trace_schema() -> dict[str, Any]:
    """The trace file schema (PRD section 9)."""
    return TraceFile.model_json_schema()


def build_scenario_schema() -> dict[str, Any]:
    """The scenario file schema (PRD FR-1.20)."""
    return Scenario.model_json_schema()


def build_eval_summary_schema() -> dict[str, Any]:
    """The eval summary schema (PRD FR-1.22)."""
    return EvalSummary.model_json_schema()


# File name -> builder, in the order files are listed in help output.
SCHEMA_BUILDERS: dict[str, Callable[[], dict[str, Any]]] = {
    "events.v1.json": build_events_schema,
    "trace.v1.json": build_trace_schema,
    "scenario.v1.json": build_scenario_schema,
    "eval-summary.v1.json": build_eval_summary_schema,
}

# TypeScript output: schema file -> generated file under web/src/gen/.
TS_FILES: dict[str, str] = {
    "events.v1.json": "events.ts",
    "trace.v1.json": "trace.ts",
    "eval-summary.v1.json": "eval-summary.ts",
}


def _strip_titles(node: Any, *, root: bool = False) -> Any:
    """Remove every ``title`` below the root (see the module docstring)."""
    if isinstance(node, dict):
        return {key: _strip_titles(value) for key, value in node.items() if key != "title" or root}
    if isinstance(node, list):
        return [_strip_titles(item) for item in node]
    return node


def build_schemas() -> dict[str, dict[str, Any]]:
    """Every schema in its final normalized form: file name -> schema object."""
    return {
        filename: _strip_titles(builder(), root=True)
        for filename, builder in SCHEMA_BUILDERS.items()
    }


def render_schema(schema: dict[str, Any]) -> str:
    """Serialize a normalized schema to its canonical, deterministic text form."""
    return json.dumps(schema, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def export_schemas(out_dir: Path = SCHEMAS_DIR) -> list[Path]:
    """Write every schema file under ``out_dir``; return the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, schema in build_schemas().items():
        path = out_dir / filename
        path.write_text(render_schema(schema), encoding="utf-8")
        written.append(path)
    return written


def main() -> None:
    """Export every schema and print the files written."""
    for path in export_schemas():
        print(f"schemas: wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
