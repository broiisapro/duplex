"""Shared pydantic v2 models for Duplex's JSON contracts.

One source of truth for the data-channel events, traces, scenarios and eval
summaries.  ``make schemas`` exports JSON Schema into ``schemas/`` and the web
types are generated from those files.  The shapes here are a shared
contract; changing one needs a ``contract:`` pull request of its own.
"""

from __future__ import annotations

from duplex.schemas.eval_summary import (
    EvalEngines,
    EvalMetrics,
    EvalSummary,
    Percentiles,
    ScenarioResult,
    SessionStats,
    StagesMs,
    validate_summary,
)
from duplex.schemas.scenario import (
    BookingExpect,
    CancellationExpect,
    ClinicStateExpect,
    Persona,
    Scenario,
    ScenarioExpect,
    ScenarioFamily,
    ScenarioTurn,
    dump_scenario_yaml,
    load_scenario_file,
    load_scenario_yaml,
)
from duplex.schemas.trace import (
    PIPELINE_ORDER,
    ToolCallTrace,
    TraceFile,
    TurnMarks,
    TurnTrace,
    validate_trace,
)

__all__ = [
    "PIPELINE_ORDER",
    "BookingExpect",
    "CancellationExpect",
    "ClinicStateExpect",
    "EvalEngines",
    "EvalMetrics",
    "EvalSummary",
    "Percentiles",
    "Persona",
    "Scenario",
    "ScenarioExpect",
    "ScenarioFamily",
    "ScenarioResult",
    "ScenarioTurn",
    "SessionStats",
    "StagesMs",
    "ToolCallTrace",
    "TraceFile",
    "TurnMarks",
    "TurnTrace",
    "dump_scenario_yaml",
    "load_scenario_file",
    "load_scenario_yaml",
    "validate_summary",
    "validate_trace",
]
