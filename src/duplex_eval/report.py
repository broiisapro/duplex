"""Run summaries and the human-readable ``report.md`` (PRD FR-1.22/FR-1.26).

:func:`compute_summary` turns a run's :class:`~duplex_eval.records.CallRecord`
list into the frozen :class:`duplex.schemas.eval_summary.EvalSummary` model;
:func:`write_run` writes ``summary.json``, ``report.md`` and one compact JSON
record per call.  The markdown report is generated from the same summary plus
the records, so ``duplex-eval report`` can regenerate it later and show the
per-turn latency table (the summary carries only per-scenario percentiles).

No wall-clock time appears in any computed field.  ``started_at`` and
``duration_s`` stay ``None`` unless a caller (the runner) measured them on a
monotonic clock.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    "RunPaths",
    "compute_summary",
    "load_summary",
    "render_markdown",
    "write_run",
]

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
    *,
    levels: dict[str, int] | None = None,
) -> EvalSummary:
    """Build the frozen eval summary for ``records``.

    ``scenarios`` supplies each scenario's family and expectations; a record
    whose scenario is absent raises ``ValueError`` rather than guessing a
    family, because a summary is a contract, not a best effort.

    A record's :attr:`~duplex_eval.records.CallRecord.level` is the concurrency
    level the call ran at and is copied to :attr:`ScenarioResult.level`, which
    is what ``duplex-eval check`` groups the per-level concurrency gates by.
    ``levels`` maps a session id to its level for callers that cannot stamp the
    record yet (the wave-05 runner migration); it is consulted only when the
    record carries no level.  When neither is set the call is level 1.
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
    repeats: dict[str, int] = {}
    per_scenario: list[ScenarioResult] = []
    for record, call in zip(records, metrics.calls, strict=True):
        repeat = repeats.get(record.scenario_id, 0)
        repeats[record.scenario_id] = repeat + 1
        level = record.level
        if level is None:
            level = (levels or {}).get(record.session_id, 1)
        per_scenario.append(
            _scenario_result(record, call, by_id[record.scenario_id].family, repeat, level)
        )

    return EvalSummary(
        run_id=meta.run_id,
        git_sha=meta.git_sha,
        engines=_engines(meta),
        suite=meta.suite,
        seed=meta.seed,
        sessions=sorted(set(meta.sessions)) or [1],
        n_scenarios=len(repeats),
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
    by_turn: dict[int, list[float]] = {}
    for latency in latencies:
        by_turn.setdefault(latency.ordinal, []).append(latency.v2v_ms)
    rows: list[list[str]] = []
    for turn in sorted(by_turn):
        values = percentiles(by_turn[turn])
        rows.append([str(turn + 1), str(values.n), _ms(values.p50), _ms(values.p95)])
    return rows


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

    turn_rows = _per_turn_rows(
        [latency for record in (records or []) for latency in measure_call(record).turn_latencies]
    )
    lines.extend(["", "## Voice-to-voice by caller turn", ""])
    if turn_rows:
        lines.extend(_table(["Caller turn", "Samples", "p50", "p95"], turn_rows))
    else:
        lines.append("_No per-call records available for this run._")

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
