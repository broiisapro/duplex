"""Run summaries and the human-readable ``report.md`` (PRD FR-1.22/FR-1.26).

:func:`compute_summary` turns a run's :class:`~duplex_eval.records.CallRecord`
list into the frozen :class:`duplex.schemas.eval_summary.EvalSummary` model;
:func:`write_run` writes ``summary.json``, ``report.md`` and one compact JSON
record per call.  The markdown report is generated from the same summary plus
the records, so ``duplex-eval report`` can regenerate it later and show the
per-turn latency table (the summary carries only per-scenario percentiles).

:func:`readme_table` renders the README "Numbers" table from ``summary.json``
against the Phase 1 gates, rounding against the reader (a maximum gate is
rounded up, a minimum gate down); :func:`load_asr_bench` reads an ``asr-bench``
result so that the table can carry the LibriSpeech word error rate as well.
:func:`latency_creep_warnings` flags a
scenario whose per-turn voice-to-voice p50 rises by more than 20 ms per caller
turn over at least six turns.

No wall-clock time appears in any computed field.  ``started_at`` and
``duration_s`` stay ``None`` unless a caller (the runner) measured them on a
monotonic clock.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeGuard

from duplex.schemas.eval_summary import (
    EvalEngines,
    EvalMetrics,
    EvalSummary,
    Percentiles,
    ScenarioResult,
    SessionStats,
    StagesMs,
)
from duplex.schemas.scenario import Scenario, ScenarioFamily
from duplex_eval.asr_bench import ASR_BENCH_FORMAT, DEFAULT_MAX_WER
from duplex_eval.check import load_thresholds
from duplex_eval.metrics import (
    CallMetrics,
    RunMetrics,
    TurnLatency,
    compute_metrics,
    measure_call,
    percentiles,
)
from duplex_eval.records import CallRecord, RunMeta, save_calls

__all__ = [
    "CREEP_MIN_TURNS",
    "CREEP_THRESHOLD_MS_PER_TURN",
    "LIBRISPEECH",
    "AsrBenchRow",
    "RunPaths",
    "compute_summary",
    "latency_creep_warnings",
    "load_asr_bench",
    "load_summary",
    "readme_table",
    "render_markdown",
    "write_run",
]

#: A per-scenario v2v slope above this many ms per caller turn is flagged.
CREEP_THRESHOLD_MS_PER_TURN: Final = 20.0

#: Latency creep is only judged with at least this many caller turns.
CREEP_MIN_TURNS: Final = 6

#: Phase 1 gates the README "Numbers" table quotes (repo-relative).
PHASE1_THRESHOLDS: Final = (
    Path(__file__).resolve().parents[2] / "evals" / "thresholds" / "phase1.toml"
)

#: The only dataset whose word error rate the README table quotes.
LIBRISPEECH: Final = "librispeech-test-clean"

#: Stage names the PRD's latency budget breaks down (FR-1.26), in order.
STAGE_NAMES: tuple[str, ...] = (
    "endpoint",
    "eot_decision",
    "asr_final",
    "llm_ttft",
    "tts_first_audio",
    "first_frame_out",
)


@dataclass(frozen=True)
class RunPaths:
    """Files written by :func:`write_run`."""

    summary: Path
    report: Path
    calls: Path


def _scenario_map(
    scenarios: dict[str, Scenario] | list[Scenario] | None,
) -> dict[str, Scenario]:
    if scenarios is None:
        return {}
    if isinstance(scenarios, dict):
        return dict(scenarios)
    return {scenario.id: scenario for scenario in scenarios}


def _engines(meta: RunMeta) -> EvalEngines:
    """The run's engines; ``asr``/``llm``/``tts`` are required by the schema."""
    values = dict(meta.engines)
    missing = [role for role in ("asr", "llm", "tts") if not values.get(role)]
    if missing:
        msg = f"RunMeta.engines is missing {', '.join(missing)}"
        raise ValueError(msg)
    return EvalEngines(
        asr=values["asr"],
        llm=values["llm"],
        tts=values["tts"],
        transport=meta.transport,
        vad=values.get("vad"),
        eot=values.get("eot"),
    )


def _stages(metrics: RunMetrics) -> StagesMs | None:
    if not metrics.stages_ms:
        return None
    payload: dict[str, Any] = {
        name: value.model_dump() for name, value in sorted(metrics.stages_ms.items())
    }
    return StagesMs.model_validate(payload)


def _metrics(metrics: RunMetrics) -> EvalMetrics:
    return EvalMetrics(
        v2v_ms=metrics.v2v_ms if metrics.v2v_ms.n else None,
        bargein_ms=metrics.bargein_ms if metrics.bargein_ms.n else None,
        server_pause_ms=metrics.server_pause_ms if metrics.server_pause_ms.n else None,
        false_interruption_rate=metrics.false_interruption_rate,
        missed_interruption_rate=metrics.missed_interruption_rate,
        false_pause_rate=metrics.false_pause_rate,
        self_interruption_rate=metrics.self_interruption_rate,
        caller_wer=metrics.caller_wer,
        task_success_rate=metrics.task_success_rate,
        disclosure_rate=metrics.disclosure_rate,
        guardrail_violations=metrics.guardrail_violations,
        session_leaks=metrics.session_leaks,
        stages_ms=_stages(metrics),
    )


def _scenario_result(
    record: CallRecord,
    metrics: CallMetrics,
    family: ScenarioFamily,
    repeat: int,
    level: int,
) -> ScenarioResult:
    success = metrics.task_success
    if success is None:
        # A scenario that opts out of task success is still a failure when its
        # guardrails, disclosure or clinic expectations did not hold.
        success = not metrics.failure_reasons
    return ScenarioResult(
        scenario_id=record.scenario_id,
        family=family,
        repeat=repeat,
        level=level,
        network=record.network,
        success=bool(success),
        guardrail_violations=metrics.guardrail_violations,
        disclosure_seen=metrics.disclosure_seen,
        caller_wer=metrics.caller_wer,
        v2v_ms=percentiles(metrics.v2v_ms) if metrics.v2v_ms else None,
        bargein_ms=percentiles(metrics.bargein_ms) if metrics.bargein_ms else None,
        # ``n`` keeps the pre-level encoding (one row stands for a level's
        # worth of sessions) so the frozen counter still balances; gates read
        # ``level`` and never this field to decide which table a row belongs to.
        sessions=SessionStats(n=level, completed=0 if metrics.session_leak else level),
        failure_reason="; ".join(metrics.failure_reasons) or None,
    )


def compute_summary(
    records: list[CallRecord],
    meta: RunMeta,
    scenarios: dict[str, Scenario] | list[Scenario] | None = None,
) -> EvalSummary:
    """Build the frozen eval summary for ``records``.

    ``scenarios`` supplies each scenario's family and expectations; a record
    whose scenario is absent raises ``ValueError`` rather than guessing a
    family, because a summary is a contract, not a best effort.

    A record's :attr:`~duplex_eval.records.CallRecord.level` is the concurrency
    level the call ran at and is copied to :attr:`ScenarioResult.level`, which
    is what ``duplex-eval check`` groups the per-level concurrency gates by.  A
    record without one counts as level 1.  ``network`` is copied the same way,
    and a repeat is counted per scenario and network profile.
    """
    by_id = _scenario_map(scenarios)
    if not by_id:
        msg = "compute_summary needs the run's scenarios (family and expectations)"
        raise ValueError(msg)
    unknown = sorted({record.scenario_id for record in records if record.scenario_id not in by_id})
    if unknown:
        msg = f"no scenario definition for {', '.join(unknown)}"
        raise ValueError(msg)

    metrics = compute_metrics(records, by_id)
    repeats: dict[tuple[str, str | None], int] = {}
    per_scenario: list[ScenarioResult] = []
    for record, call in zip(records, metrics.calls, strict=True):
        key = (record.scenario_id, record.network)
        repeat = repeats.get(key, 0)
        repeats[key] = repeat + 1
        level = 1 if record.level is None else record.level
        per_scenario.append(
            _scenario_result(record, call, by_id[record.scenario_id].family, repeat, level)
        )

    return EvalSummary(
        run_id=meta.run_id,
        git_sha=meta.git_sha,
        agent_config_sha256=meta.agent_config_sha256,
        engines=_engines(meta),
        suite=meta.suite,
        seed=meta.seed,
        sessions=sorted(set(meta.sessions)) or [1],
        n_scenarios=len({scenario_id for scenario_id, _network in repeats}),
        n_runs=len(per_scenario),
        repeat=max(repeats.values(), default=1),
        load_avg=list(meta.load_avg),
        metrics=_metrics(metrics),
        per_scenario=per_scenario,
    )


def load_summary(path: Path) -> EvalSummary:
    """Read and validate a ``summary.json`` against the frozen model."""
    return EvalSummary.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _ms(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f} ms"


def _rate(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _headline_rows(metrics: EvalMetrics) -> list[list[str]]:
    v2v = metrics.v2v_ms
    bargein = metrics.bargein_ms
    pause = metrics.server_pause_ms
    return [
        ["v2v p50", _ms(v2v.p50 if v2v else None), f"n={v2v.n if v2v else 0}"],
        ["v2v p95", _ms(v2v.p95 if v2v else None), f"n={v2v.n if v2v else 0}"],
        ["v2v p99", _ms(v2v.p99 if v2v else None), f"n={v2v.n if v2v else 0}"],
        ["barge-in p50", _ms(bargein.p50 if bargein else None), f"n={bargein.n if bargein else 0}"],
        ["barge-in p95", _ms(bargein.p95 if bargein else None), f"n={bargein.n if bargein else 0}"],
        [
            "server pause p95",
            _ms(pause.p95 if pause else None),
            f"n={pause.n if pause else 0} (server clock)",
        ],
        ["false-interruption rate", _rate(metrics.false_interruption_rate), ""],
        ["missed-interruption rate", _rate(metrics.missed_interruption_rate), ""],
        ["false-pause rate", _rate(metrics.false_pause_rate), ""],
        ["self-interruption rate", _rate(metrics.self_interruption_rate), ""],
        ["caller WER", _number(metrics.caller_wer), ""],
        ["task success", _rate(metrics.task_success_rate), ""],
        ["disclosure rate", _rate(metrics.disclosure_rate), ""],
        ["guardrail violations", str(metrics.guardrail_violations), ""],
        ["session leaks", str(metrics.session_leaks), ""],
    ]


def _per_family_rows(summary: EvalSummary) -> list[list[str]]:
    families: dict[str, list[ScenarioResult]] = {}
    for result in summary.per_scenario:
        families.setdefault(result.family, []).append(result)
    rows: list[list[str]] = []
    for family in sorted(families):
        results = families[family]
        successes = sum(1 for result in results if result.success)
        rows.append(
            [
                family,
                str(len(results)),
                str(successes),
                f"{successes / len(results) * 100:.1f}%",
            ]
        )
    return rows


def _per_scenario_rows(summary: EvalSummary) -> list[list[str]]:
    rows: list[list[str]] = []
    for result in summary.per_scenario:
        v2v = result.v2v_ms
        bargein = result.bargein_ms
        rows.append(
            [
                result.scenario_id,
                result.family,
                "yes" if result.success else "no",
                str(result.guardrail_violations),
                "yes"
                if result.disclosure_seen
                else ("no" if result.disclosure_seen is False else "—"),
                _number(result.caller_wer),
                _ms(v2v.p50 if v2v else None),
                _ms(v2v.p95 if v2v else None),
                _ms(bargein.p95 if bargein else None),
                result.failure_reason or "",
            ]
        )
    return rows


def _per_turn_rows(latencies: list[TurnLatency]) -> list[list[str]]:
    """One row per scenario and caller-turn index, aggregated across repeats."""
    by_turn: dict[tuple[str, int], list[float]] = {}
    for latency in latencies:
        by_turn.setdefault((latency.scenario_id, latency.ordinal), []).append(latency.v2v_ms)
    rows: list[list[str]] = []
    for scenario_id, turn in sorted(by_turn):
        values = percentiles(by_turn[(scenario_id, turn)])
        rows.append([scenario_id, str(turn + 1), str(values.n), _ms(values.p50), _ms(values.p95)])
    return rows


def _slope(points: Sequence[tuple[float, float]]) -> float:
    """Least-squares slope of ``y`` over ``x`` (0.0 when underdetermined)."""
    count = len(points)
    if count < 2:
        return 0.0
    mean_x = sum(x for x, _ in points) / count
    mean_y = sum(y for _, y in points) / count
    denominator = sum((x - mean_x) ** 2 for x, _ in points)
    if denominator == 0.0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in points) / denominator


def latency_creep_warnings(
    records: Sequence[CallRecord],
    *,
    threshold_ms_per_turn: float = CREEP_THRESHOLD_MS_PER_TURN,
    min_turns: int = CREEP_MIN_TURNS,
) -> list[str]:
    """Flag scenarios whose v2v p50 grows more than ``threshold`` ms per turn.

    Every scenario's per-turn p50 (across repeats) is regressed on the turn
    index; a slope above the threshold over at least ``min_turns`` turns is a
    warning line.  This is a stability signal, not a gate: a run can pass every
    threshold and still creep, which is exactly what the report should show.
    """
    latencies = [latency for record in records for latency in measure_call(record).turn_latencies]
    return _creep_warnings(
        latencies, threshold_ms_per_turn=threshold_ms_per_turn, min_turns=min_turns
    )


def _creep_warnings(
    latencies: Sequence[TurnLatency],
    *,
    threshold_ms_per_turn: float = CREEP_THRESHOLD_MS_PER_TURN,
    min_turns: int = CREEP_MIN_TURNS,
) -> list[str]:
    """The creep lines for an already-measured latency list."""
    per_scenario: dict[str, dict[int, list[float]]] = {}
    for latency in latencies:
        per_scenario.setdefault(latency.scenario_id, {}).setdefault(latency.ordinal, []).append(
            latency.v2v_ms
        )

    warnings: list[str] = []
    for scenario_id in sorted(per_scenario):
        turns = per_scenario[scenario_id]
        if len(turns) < min_turns:
            continue
        points: list[tuple[float, float]] = []
        for turn in sorted(turns):
            values = percentiles(turns[turn])
            if values.p50 is not None:
                points.append((float(turn), values.p50))
        slope = _slope(points)
        if slope > threshold_ms_per_turn:
            warnings.append(
                f"WARNING: latency creep in {scenario_id}: "
                f"+{slope:.1f} ms per caller turn over {len(points)} turns"
            )
    return warnings


def _stage_rows(metrics: EvalMetrics) -> list[list[str]]:
    stages = metrics.stages_ms
    if stages is None:
        return []
    rows: list[list[str]] = []
    for name in STAGE_NAMES:
        value = getattr(stages, name, None)
        if isinstance(value, Percentiles):
            rows.append([name, str(value.n), _ms(value.p50), _ms(value.p95)])
    return rows


# --- README "Numbers" table -------------------------------------------------

#: The README rows in PRD order: label, summary metric, display unit.
_README_ROWS: tuple[tuple[str, str, str], ...] = (
    ("Scenarios", "scenarios", "count"),
    ("Voice-to-voice p50", "v2v_p50_ms", "ms"),
    ("Voice-to-voice p95", "v2v_p95_ms", "ms"),
    ("Barge-in p95", "bargein_p95_ms", "ms"),
    ("Server pause p95", "server_pause_p95_ms", "ms"),
    ("False-interruption rate", "false_interruption_rate", "rate"),
    ("Missed-interruption rate", "missed_interruption_rate", "rate"),
    ("Caller WER", "caller_wer", "rate"),
    ("Task success", "task_success", "rate"),
    ("Guardrail violations", "guardrail_violations", "count"),
    ("Disclosure rate", "disclosure_rate", "rate"),
    ("Session leaks", "session_leaks", "count"),
)


def _percentile_field(value: Percentiles | None, field: str) -> float | None:
    if value is None:
        return None
    found = getattr(value, field, None)
    return None if found is None else float(found)


def _readme_value(summary: EvalSummary, name: str) -> float | None:
    """The ``summary.json`` number a README row displays."""
    metrics = summary.metrics
    values: dict[str, float | None] = {
        "scenarios": float(summary.n_scenarios),
        "v2v_p50_ms": _percentile_field(metrics.v2v_ms, "p50"),
        "v2v_p95_ms": _percentile_field(metrics.v2v_ms, "p95"),
        "bargein_p95_ms": _percentile_field(metrics.bargein_ms, "p95"),
        "server_pause_p95_ms": _percentile_field(metrics.server_pause_ms, "p95"),
        "false_interruption_rate": metrics.false_interruption_rate,
        "missed_interruption_rate": metrics.missed_interruption_rate,
        "caller_wer": metrics.caller_wer,
        "task_success": metrics.task_success_rate,
        "guardrail_violations": (
            None if metrics.guardrail_violations is None else float(metrics.guardrail_violations)
        ),
        "disclosure_rate": metrics.disclosure_rate,
        "session_leaks": None if metrics.session_leaks is None else float(metrics.session_leaks),
    }
    return values.get(name)


#: README rows where more is better, so that rounding never flatters them.
_HIGHER_IS_BETTER = frozenset({"task_success", "disclosure_rate"})


def metric_rows(summary: EvalSummary) -> list[tuple[str, str]]:
    """``(label, value)`` for each README metric of one run; a dash if not measured."""
    return [
        (
            label,
            _display_value(
                _readme_value(summary, name), unit, "min" if name in _HIGHER_IS_BETTER else "max"
            ),
        )
        for label, name, unit in _README_ROWS
    ]


def _ceil_to(value: float, decimals: int) -> float:
    """Round ``value`` up at ``decimals`` (never flatter for a maximum gate)."""
    factor = float(10**decimals)
    return math.ceil(value * factor - 1e-9) / factor


def _floor_to(value: float, decimals: int) -> float:
    """Round ``value`` down at ``decimals`` (never flatter for a minimum gate)."""
    factor = float(10**decimals)
    return math.floor(value * factor + 1e-9) / factor


def _display_value(value: float | None, unit: str, comparison: str) -> str:
    if value is None:
        return "—"
    if unit == "count":
        return str(round(value))
    if unit == "ms":
        rounded = _ceil_to(value, 1) if comparison == "max" else _floor_to(value, 1)
        return f"{rounded:.1f} ms"
    percent = value * 100.0
    rounded = _ceil_to(percent, 1) if comparison == "max" else _floor_to(percent, 1)
    return f"{rounded:.1f}%"


def _display_gate(limit: float, unit: str, comparison: str) -> str:
    if unit == "count":
        if comparison == "max" and limit == 0:
            return "= 0"
        symbol = {"max": "≤", "min": "≥", "equals": "="}[comparison]
        return f"{symbol} {int(limit)}"
    if unit == "ms":
        symbol = {"max": "≤", "min": "≥", "equals": "="}[comparison]
        return f"{symbol} {limit:g} ms"
    symbol = {"max": "≤", "min": "≥", "equals": "="}[comparison]
    return f"{symbol} {limit * 100:.1f}%"


def _gate_for(limits: Mapping[str, Any], name: str) -> tuple[float, str] | None:
    for suffix, comparison in (("_max", "max"), ("_min", "min"), ("_equals", "equals")):
        key = f"{name}{suffix}"
        if key in limits:
            return float(limits[key]), comparison
    return None


def _load_average_note(load_avg: Sequence[float]) -> str:
    if not load_avg:
        return "load average not recorded"

    def triple(values: Sequence[float]) -> str:
        return " / ".join(f"{value:.2f}" for value in values)

    if len(load_avg) >= 6:
        return (
            f"load average {triple(load_avg[:3])} at start, "
            f"{triple(load_avg[3:6])} at end (1/5/15 min)"
        )
    return f"load average {triple(load_avg[:3])} (1/5/15 min)"


@dataclass(frozen=True)
class AsrBenchRow:
    """What the README quotes from one LibriSpeech ``asr-bench`` result."""

    wer: float
    n: int
    seed: int


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def load_asr_bench(path: Path) -> AsrBenchRow:
    """Read the result JSON written by ``duplex-eval asr-bench``.

    Raises :class:`ValueError` for anything that must not reach the README: a
    file of another kind, a benchmark of another dataset, or a missing or
    impossible number.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != ASR_BENCH_FORMAT:
        msg = f"{path}: not an asr-bench result"
        raise ValueError(msg)
    if data.get("dataset") != LIBRISPEECH:
        msg = f"{path}: the README row needs {LIBRISPEECH} (got {data.get('dataset')!r})"
        raise ValueError(msg)
    wer, n, seed = data.get("wer"), data.get("n"), data.get("seed")
    if not (isinstance(wer, float) or _is_int(wer)) or not math.isfinite(wer) or wer < 0:
        msg = f"{path}: wer must be a number of at least 0 (got {wer!r})"
        raise ValueError(msg)
    if not _is_int(n) or n < 1:
        msg = f"{path}: n must be a positive whole number (got {n!r})"
        raise ValueError(msg)
    if not _is_int(seed):
        msg = f"{path}: seed must be a whole number (got {seed!r})"
        raise ValueError(msg)
    return AsrBenchRow(wer=float(wer), n=n, seed=seed)


def readme_table(
    summary: EvalSummary,
    thresholds: Mapping[str, Any] | None = None,
    *,
    asr_bench: AsrBenchRow | None = None,
) -> str:
    """The README "Numbers" table: metric, value and gate, from ``summary.json``.

    Values are rounded against the reader: a maximum gate is rounded up (a
    1199.96 ms p50 shows as 1200.0 ms, never 1199.9 ms) and a minimum gate down
    (79.99% success shows as 79.9%, never 80.0%).  The footnote carries the run
    id, git SHA and load average; the data is exactly ``summary.json``, not a
    re-computation.  ``asr_bench`` adds one row after the callers' word error
    rate, always against the project's LibriSpeech limit rather than whatever
    ``--max-wer`` that benchmark ran with.
    """
    limits: Mapping[str, Any] = (
        thresholds if thresholds is not None else load_thresholds(PHASE1_THRESHOLDS)
    )
    rows: list[list[str]] = []
    for label, name, unit in _README_ROWS:
        gate = _gate_for(limits, name)
        if gate is None:
            rows.append([label, _display_value(_readme_value(summary, name), unit, "max"), "—"])
            continue
        limit, comparison = gate
        rows.append(
            [
                label,
                _display_value(_readme_value(summary, name), unit, comparison),
                _display_gate(limit, unit, comparison),
            ]
        )
    if asr_bench is not None:
        after = next(i for i, (_, name, _) in enumerate(_README_ROWS) if name == "caller_wer")
        rows.insert(
            after + 1,
            [
                f"LibriSpeech WER ({asr_bench.n} clips, seed {asr_bench.seed})",
                _display_value(asr_bench.wer, "rate", "max"),
                _display_gate(DEFAULT_MAX_WER, "rate", "max"),
            ],
        )
    lines = _table(["Metric", "Value", "Gate"], rows)
    lines.extend(
        [
            "",
            f"_Run `{summary.run_id}`, git `{summary.git_sha}`; "
            f"{_load_average_note(summary.load_avg)}._",
        ]
    )
    return "\n".join(lines)


def _network_rows(summary: EvalSummary, records: list[CallRecord]) -> list[list[str]]:
    """One row per network profile, in the order the profiles ran."""
    results: dict[str, list[ScenarioResult]] = {}
    for result in summary.per_scenario:
        if result.network is not None:
            results.setdefault(result.network, []).append(result)
    rows: list[list[str]] = []
    for network, ran in results.items():
        samples = [
            sample
            for record in records
            if record.network == network
            for sample in measure_call(record).v2v_ms
        ]
        latency = percentiles(samples) if samples else None
        rows.append(
            [
                network,
                str(sum(result.sessions.n for result in ran)),
                str(sum(result.sessions.completed for result in ran)),
                _rate(sum(1 for result in ran if result.success) / len(ran)),
                _ms(None if latency is None else latency.p50),
                _ms(None if latency is None else latency.p95),
            ]
        )
    return rows


def render_markdown(
    summary: EvalSummary,
    records: list[CallRecord] | None = None,
) -> str:
    """Render ``report.md`` for a run; ``records`` adds the per-turn latency table."""
    lines: list[str] = [
        f"# Eval report — {summary.run_id}",
        "",
        f"- **Suite:** {summary.suite}",
        f"- **Git SHA:** `{summary.git_sha}`",
        "- **Agent settings:** "
        + (f"`{summary.agent_config_sha256}`" if summary.agent_config_sha256 else "not recorded"),
        f"- **Seed:** {summary.seed}",
        f"- **Sessions:** {', '.join(str(level) for level in summary.sessions)}",
        f"- **Engines:** "
        f"asr={summary.engines.asr}, llm={summary.engines.llm}, tts={summary.engines.tts}, "
        f"transport={summary.engines.transport}"
        + (f", vad={summary.engines.vad}" if summary.engines.vad else "")
        + (f", eot={summary.engines.eot}" if summary.engines.eot else ""),
        f"- **Scenarios:** {summary.n_scenarios} definitions, {summary.n_runs} runs, "
        f"repeat {summary.repeat}",
        "- **Load average:** "
        + (
            " / ".join(f"{value:.2f}" for value in summary.load_avg)
            if summary.load_avg
            else "not recorded"
        ),
        "",
        "## Headline metrics",
        "",
    ]
    lines.extend(_table(["Metric", "Value", "Note"], _headline_rows(summary.metrics)))
    network_rows = _network_rows(summary, records or [])
    if network_rows:
        lines.extend(["", "## Network profiles", ""])
        header = ["Profile", "Calls", "Completed", "Task success", "v2v p50", "v2v p95"]
        lines.extend(_table(header, network_rows))

    lines.extend(["", "## Task success by family", ""])
    family_rows = _per_family_rows(summary)
    if family_rows:
        lines.extend(_table(["Family", "Runs", "Successes", "Success rate"], family_rows))
    else:
        lines.append("_No scenario results._")

    lines.extend(["", "## Scenarios", ""])
    scenario_rows = _per_scenario_rows(summary)
    if scenario_rows:
        lines.extend(
            _table(
                [
                    "Scenario",
                    "Family",
                    "Success",
                    "Guardrails",
                    "Disclosure",
                    "WER",
                    "v2v p50",
                    "v2v p95",
                    "barge-in p95",
                    "Failure",
                ],
                scenario_rows,
            )
        )
    else:
        lines.append("_No scenario results._")

    latencies = [
        latency for record in (records or []) for latency in measure_call(record).turn_latencies
    ]
    turn_rows = _per_turn_rows(latencies)
    lines.extend(["", "## Voice-to-voice by caller turn", ""])
    if turn_rows:
        lines.extend(_table(["Scenario", "Caller turn", "Samples", "p50", "p95"], turn_rows))
    else:
        lines.append("_No per-call records available for this run._")

    creep = _creep_warnings(latencies)
    lines.extend(["", "## Warnings", ""])
    if creep:
        lines.extend(f"- {warning}" for warning in creep)
    else:
        lines.append("_None._")

    stage_rows = _stage_rows(summary.metrics)
    lines.extend(["", "## Server stage breakdown (server clock)", ""])
    if stage_rows:
        lines.extend(_table(["Stage", "Samples", "p50", "p95"], stage_rows))
    else:
        lines.append("_No turn.metrics data in this run._")

    failures = [result for result in summary.per_scenario if not result.success]
    lines.extend(["", "## Failures", ""])
    if failures:
        lines.extend(
            f"- `{result.scenario_id}`: {result.failure_reason or 'failed'}" for result in failures
        )
    else:
        lines.append("_None._")
    lines.append("")
    return "\n".join(lines)


def write_run(out_dir: Path, summary: EvalSummary, records: list[CallRecord]) -> RunPaths:
    """Write ``summary.json``, ``report.md`` and the per-call records."""
    out_dir = Path(out_dir)
    calls_dir = out_dir / "calls"
    save_calls(records, calls_dir)
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"
    payload = summary.model_dump(mode="json")
    _write_text_atomic(
        summary_path,
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    _write_text_atomic(report_path, render_markdown(summary, records))
    return RunPaths(summary=summary_path, report=report_path, calls=calls_dir)
