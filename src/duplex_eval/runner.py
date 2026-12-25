"""Running suites: concurrency levels, clinic resets and results.

``duplex-eval run`` executes a named suite through simulated callers and writes
one run directory via :func:`duplex_eval.report.write_run`: ``summary.json``,
``report.md`` and one compact JSON record per call.

Transports:

* ``livekit`` talks to a running agent server (``POST /api/session``); the
  server's ``GET /api/health`` is probed before the run so a missing server
  fails with a readable message instead of a pile of failed calls.
* ``loopback`` builds the agent sessions in-process (see
  :mod:`duplex_eval.loopback_caller`), so no server or network is needed. With
  ``--engines fake --llm mlx`` only the caller's words are scripted: the audio
  is real speech, and the voice detector, the end-of-turn model, the local
  language model and the clinic are the real ones. The run holds the GPU lock.
  ``--llm recorded`` is the same call with recorded answers and needs no GPU;
  a request without a recorded answer is named and fails the call.

``--only`` runs part of a suite. ``--repeat`` runs every scenario that many
times, and every run counts in the result.

Concurrency: ``--sessions 1,4,8`` runs the whole suite once per level, with
``level`` concurrent callers per scenario. Every record carries the level it
ran at, and the summary's per-scenario ``SessionStats.n`` records it so
``duplex-eval check`` can evaluate the per-level gates. A supplementary
``concurrency.json`` reports the per-level latency percentiles and the frame
accounting (see :func:`compute_level_stats` for what is measured and what is
explicitly "not reported").

Calibration: the clinic is reset before every scenario with the suite's pinned
calendar (``clinic_seed``/``clinic_today``) through ``POST /admin/reset``; a
missing clinic is reported as a run warning and the calls still run. With
``DUPLEX_EVAL_DETERMINISTIC_IDS=1`` the clinic this run starts also gives the
same booking ids and times on every run.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import urlparse

import httpx

from duplex.core.clock import Clock, MonotonicClock
from duplex.core.config import Settings
from duplex.core.protocols import LLMProvider
from duplex.schemas.eval_summary import EvalSummary
from duplex.schemas.scenario import Scenario, load_scenario_file
from duplex.server.tokens import LiveKitCredentials
from duplex_eval.caller import LiveKitCaller, fetch_clinic_state
from duplex_eval.cloud import CALLS_AT_ONCE, CloudError, HostedDemo
from duplex_eval.driver import Hearer, TurnSource
from duplex_eval.loopback_caller import (
    LoopbackCaller,
    LoopbackEngines,
    ReplayLLM,
    SlowClock,
    fake_engines_for,
    load_live_engines,
)
from duplex_eval.metrics import measure_call
from duplex_eval.records import CallRecord, RunMeta
from duplex_eval.report import RunPaths, compute_summary, write_run
from duplex_eval.sip_caller import SipCaller
from duplex_eval.synth import CallerSynth, CallerSynthesizer, FakeCallerSynth

__all__ = [
    "DEFAULT_AGENT_URL",
    "DEFAULT_CLINIC_TODAY",
    "DEFAULT_CLINIC_URL",
    "CallRun",
    "ClinicProcess",
    "GpuLockHeld",
    "LevelStats",
    "RunError",
    "RunOptions",
    "RunResult",
    "SessionRuntimeStats",
    "SuitePlan",
    "build_synth",
    "compute_level_stats",
    "ensure_clinic",
    "fetch_session_stats",
    "gpu_lock_holder",
    "hold_model_lock",
    "load_suite_plan",
    "parse_levels",
    "parse_only",
    "reset_clinic",
    "run_suite",
    "select_scenarios",
    "server_health",
    "validate_options",
]

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_SUITES_DIR: Final = REPO_ROOT / "evals" / "suites"
DEFAULT_SCENARIOS_DIR: Final = REPO_ROOT / "evals" / "scenarios"
DEFAULT_EXPORT_DIR: Final = REPO_ROOT / "evals" / "fixtures" / "audio" / "ci"
DEFAULT_CACHE_DIR: Final = REPO_ROOT / ".cache" / "duplex-eval" / "synth"
#: Starts the clinic with ids and times that repeat (see ``FIXED_IDS_ENV``).
FIXED_IDS_CLINIC: Final = (
    REPO_ROOT / "evals" / "fixtures" / "llm" / "support" / "clinic_fixed_ids.py"
)
#: Set to 1 to make the clinic this run starts give the same ids every time.
FIXED_IDS_ENV: Final = "DUPLEX_EVAL_DETERMINISTIC_IDS"
#: The clinic calendar pinned by the eval suites (a Monday).
DEFAULT_CLINIC_TODAY: Final = "2026-11-02"
DEFAULT_SEED: Final = 1234
#: How long the server may take to end calls whose callers hung up. It gives
#: one call two seconds, so this is only reached when something hangs.
SESSION_END_WAIT_S: Final = 30.0
SESSION_END_POLL_S: Final = 0.25
#: Caller frame duration, for the received-gap drop estimate.
FRAME_NS: Final = 20_000_000
#: Gaps longer than this are turn boundaries, not dropped frames.
MAX_INTRA_TURN_GAP_NS: Final = 400_000_000

logger = logging.getLogger("duplex_eval.runner")

type EngineProfile = Literal["fake", "real"]
type TransportName = Literal["livekit", "loopback", "sip"]


def _default_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


_settings = Settings.from_env()
DEFAULT_AGENT_URL: Final = _default_url(_settings.ports.agent)
DEFAULT_CLINIC_URL: Final = _default_url(_settings.ports.clinic)


class RunError(RuntimeError):
    """A run could not start or a suite could not be loaded."""


@dataclass(frozen=True, slots=True)
class SuitePlan:
    """A suite resolved to concrete scenario definitions and clinic settings."""

    name: str
    scenarios: tuple[Scenario, ...]
    seed: int = DEFAULT_SEED
    clinic_seed: int = DEFAULT_SEED
    clinic_today: str = DEFAULT_CLINIC_TODAY
    description: str = ""

    def by_id(self) -> dict[str, Scenario]:
        return {scenario.id: scenario for scenario in self.scenarios}


@dataclass(frozen=True, slots=True)
class RunOptions:
    """Everything one ``duplex-eval run`` invocation controls."""

    suite: str
    engines: EngineProfile = "fake"
    llm: str = "mlx"
    transport: TransportName = "livekit"
    sessions: tuple[int, ...] = (1,)
    seed: int = DEFAULT_SEED
    out: Path = Path("evals/results/latest")
    repeat: int = 1
    caller_hears: Literal["audio", "text"] = "audio"
    agent_url: str | None = None
    clinic_url: str | None = None
    timeout_s: float = 120.0
    suites_dir: Path | None = None
    scenarios_dir: Path | None = None
    reset_clinic: bool = True
    start_clinic: bool = True
    llm_fixtures_dir: Path | None = None
    require_gpu_free: bool = False
    #: How many times slower than real time a loopback call runs (:class:`SlowClock`).
    slowdown: float = 1.0
    #: ``cloud`` calls the hosted demo instead of a local agent server.
    target: str = "local"
    #: Scenario ids to run; empty runs the whole suite.
    only: tuple[str, ...] = ()
    #: Whether the callers' devices cancel echo. Without it the agent's voice comes
    #: back in every call; ``None`` leaves that to the ``echo_leak`` scenarios.
    client_aec: bool | None = None
    #: The agent's ``server_aec``. A loopback call gets it; a server must have it.
    server_aec: bool | None = None

    @property
    def echo(self) -> bool | None:
        """Whether the agent's voice comes back; ``None``: as the scenario says."""
        return None if self.client_aec is None else not self.client_aec

    @property
    def live_model(self) -> bool:
        """The local language model behind an otherwise scripted loopback call."""
        return self.engines == "fake" and self.llm == "mlx" and self.transport == "loopback"

    @property
    def replay(self) -> bool:
        """Recorded answers behind the same loopback call as :attr:`live_model`.

        The detection models decide where a turn ends and so what the model is
        asked. A replay with other ones would ask for answers nobody recorded.
        """
        return self.engines == "fake" and self.llm == "recorded" and self.transport == "loopback"

    @property
    def real_detection(self) -> bool:
        """A scripted loopback call with the real voice and end-of-turn models."""
        return self.live_model or self.replay


@dataclass(frozen=True, slots=True)
class SessionRuntimeStats:
    """One session's server-side runtime counters.

    Fetched from ``GET /api/sessions/{id}/stats`` after the call. ``outbound``
    counts frames handed to the transport; ``late`` those handed over more than
    20 ms after their play slot; ``dropped`` frames lost other than by an
    intentional ``clear_playback`` (those are ``cleared``).
    """

    session_id: str
    ended: bool = False
    outbound_frames: int = 0
    late_frames: int = 0
    late_frame_rate: float = 0.0
    dropped_frames: int = 0
    cleared_frames: int = 0
    host_queue_wait_p95_ms: dict[str, float] = field(default_factory=dict)
    loop_lag_p99_ms: float = 0.0
    rss_mb: float = 0.0
    #: Agent audio the caller got to hear, per turn (without cleared frames).
    played_ms_by_turn: dict[int, float] = field(default_factory=dict)
    #: The same without the silence before and after the voice.
    heard_ms_by_turn: dict[int, float] = field(default_factory=dict)
    #: Only the audible frames, so without the pauses inside the turn either.
    loud_ms_by_turn: dict[int, float] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SessionRuntimeStats:
        """Validate one stats response; raises ``ValueError`` on a bad shape."""
        raw_wait = payload.get("host_queue_wait_p95_ms") or {}
        if not isinstance(raw_wait, Mapping):
            msg = "host_queue_wait_p95_ms must be an object"
            raise ValueError(msg)
        return cls(
            session_id=str(payload["session_id"]),
            ended=bool(payload.get("ended", False)),
            outbound_frames=int(payload.get("outbound_frames", 0)),
            late_frames=int(payload.get("late_frames", 0)),
            late_frame_rate=float(payload.get("late_frame_rate", 0.0)),
            dropped_frames=int(payload.get("dropped_frames", 0)),
            cleared_frames=int(payload.get("cleared_frames", 0)),
            host_queue_wait_p95_ms={
                str(role): float(value)
                for role, value in raw_wait.items()
                if isinstance(value, (int, float))
            },
            played_ms_by_turn={
                int(turn["turn_id"]): float(turn["played_ms"])
                for turn in payload.get("turns") or []
            },
            heard_ms_by_turn={
                int(turn["turn_id"]): float(turn["heard_ms"])
                for turn in payload.get("turns") or []
                if "heard_ms" in turn
            },
            loud_ms_by_turn={
                int(turn["turn_id"]): float(turn["loud_ms"])
                for turn in payload.get("turns") or []
                if "loud_ms" in turn
            },
            loop_lag_p99_ms=float(payload.get("loop_lag_p99_ms", 0.0)),
            rss_mb=float(payload.get("rss_mb", 0.0)),
        )

    @property
    def dropped_frame_rate(self) -> float | None:
        total = self.outbound_frames + self.dropped_frames
        return self.dropped_frames / total if total else None

    @property
    def host_wait_p95_ms(self) -> float | None:
        return max(self.host_queue_wait_p95_ms.values(), default=None)


@dataclass(frozen=True, slots=True)
class CallRun:
    """One call's record plus its (optional) server runtime stats."""

    record: CallRecord
    stats: SessionRuntimeStats | None = None
    stats_error: str | None = None


@dataclass(frozen=True, slots=True)
class LevelStats:
    """Per-concurrency-level report (latency and frame accounting)."""

    level: int
    calls: int
    v2v_p50_ms: float | None = None
    v2v_p95_ms: float | None = None
    dropped_frame_rate: float | None = None
    late_frame_rate: float | None = None
    host_wait_p95_ms: float | None = None
    peak_rss_mb: float | None = None
    loop_lag_p99_ms: float | None = None
    notes: list[str] = field(default_factory=list)
    #: Calls that ended without a crash, a timeout or a noted error, which is
    #: what the ``sessions_completed_rate`` gate counts.
    completed: int = 0
    #: The longest p95 wait of any call for each model (asr, llm, tts).
    wait_p95_ms_by_model: dict[str, float] = field(default_factory=dict)
    #: The one-minute load average before and after the level.
    load_avg: tuple[float, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "calls": self.calls,
            "v2v_p50_ms": self.v2v_p50_ms,
            "v2v_p95_ms": self.v2v_p95_ms,
            "dropped_frame_rate": self.dropped_frame_rate,
            "late_frame_rate": self.late_frame_rate,
            "host_wait_p95_ms": self.host_wait_p95_ms,
            "peak_rss_mb": self.peak_rss_mb,
            "loop_lag_p99_ms": self.loop_lag_p99_ms,
            "completed": self.completed,
            "wait_p95_ms_by_model": dict(self.wait_p95_ms_by_model),
            "load_avg": list(self.load_avg),
            "notes": self.notes,
        }


@dataclass
class RunResult:
    """The outcome of one ``run_suite`` call."""

    options: RunOptions
    plan: SuitePlan
    records: list[CallRecord]
    summary: Any
    paths: Any
    levels: dict[int, LevelStats]
    warnings: list[str] = field(default_factory=list)
    output_dir: Path = Path("evals/results/latest")
    load_avg_start: list[float] = field(default_factory=list)
    load_avg_end: list[float] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for result in self.summary.per_scenario if result.success)

    @property
    def total(self) -> int:
        return len(self.summary.per_scenario)

    @property
    def exit_code(self) -> int:
        return 0 if self.passed == self.total else 1

    def lines(self) -> list[str]:
        """The human-readable run summary, including every failure."""
        state = "PASS" if self.passed == self.total else "FAIL"
        lines = [f"SUITE {self.plan.name}: {self.passed}/{self.total} {state}"]
        for record, result in zip(self.records, self.summary.per_scenario, strict=True):
            if not result.success:
                reason = result.failure_reason or "failed"
                if record.ended_reason == "error" and record.errors:
                    # A call that broke fails its checks too; say what broke.
                    reason = record.errors[0]
                lines.append(f"FAIL {result.scenario_id}: {reason}")
        # A call can pass its checks although the agent left a turn unanswered.
        lines.extend(
            f"  warning: {record.scenario_id}: {error}"
            for record in self.records
            for error in record.errors
            if error.startswith("the agent didn't ")
        )
        if self.options.only:
            lines.append(f"  part of the suite only: {', '.join(self.options.only)}")
        lines.extend(f"  warning: {warning}" for warning in self.warnings)
        if self.load_avg_start or self.load_avg_end:
            start = _format_load(self.load_avg_start)
            end = _format_load(self.load_avg_end)
            lines.append(f"  load_avg: {start} -> {end}")
        high = [value for value in (self.load_avg_start[:1] + self.load_avg_end[:1]) if value > 2.0]
        if high:
            lines.append(
                f"  WARNING: load1 reached {max(high):.2f} (> 2); this is not an "
                "official idle-machine measurement"
            )
        lines.append(f"  results: {self.output_dir}")
        return lines


def _format_load(values: Sequence[float]) -> str:
    if not values:
        return "not recorded"
    return " ".join(f"{value:.2f}" for value in values)


# --- suite loading ----------------------------------------------------------


def _fallback_suite(suite_file: Path, *, scenarios_dir: Path) -> SuitePlan:
    """Read a suite YAML without the scenario catalogue (temporary until it lands)."""
    import yaml

    try:
        data = yaml.safe_load(suite_file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RunError(f"cannot read suite {suite_file}: {exc}") from exc
    if not isinstance(data, dict):
        raise RunError(f"suite {suite_file} must be a mapping")
    ids = data.get("scenarios")
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise RunError(f"suite {suite_file}: scenarios must be a list of scenario ids")
    scenarios: list[Scenario] = []
    for identifier in ids:
        path = scenarios_dir / f"{identifier}.yaml"
        if not path.is_file():
            raise RunError(f"scenario {identifier!r} not found at {path}")
        scenarios.append(load_scenario_file(str(path)))
    clinic_today = str(data.get("clinic_today", DEFAULT_CLINIC_TODAY))
    return SuitePlan(
        name=str(data.get("name") or suite_file.stem),
        scenarios=tuple(scenarios),
        seed=int(data.get("seed", DEFAULT_SEED)),
        clinic_seed=int(data.get("clinic_seed", DEFAULT_SEED)),
        clinic_today=clinic_today,
        description=str(data.get("description", "")),
    )


def load_suite_plan(
    name: str,
    *,
    suites_dir: Path | None = None,
    scenarios_dir: Path | None = None,
) -> SuitePlan:
    """Load a suite by name (or YAML path) and resolve its scenarios.

    Uses the loader in :mod:`duplex_eval.scenarios` when it can be imported;
    otherwise a minimal reader understands the same suite file shape. A
    ``name`` that is an existing YAML path is accepted (tests and ad-hoc
    suites), and its scenarios resolve from ``scenarios_dir``.
    """
    suites = Path(suites_dir) if suites_dir is not None else DEFAULT_SUITES_DIR
    scenario_root = Path(scenarios_dir) if scenarios_dir is not None else DEFAULT_SCENARIOS_DIR
    candidate = Path(name)
    suite_file = candidate if candidate.is_file() else suites / f"{name}.yaml"
    if not suite_file.is_file():
        raise RunError(f"no suite named {name!r} in {suites}")

    try:
        from duplex_eval import scenarios as catalog

        loader = getattr(catalog, "load_suite", None)
        all_loader = getattr(catalog, "load_scenarios", None)
        if callable(loader) and callable(all_loader):
            suite = loader(name, directory=suites)
            ids = list(suite.scenarios)
            catalogue = all_loader([scenario_root] if scenarios_dir is not None else None)
            by_id = {scenario.id: scenario for scenario in catalogue}
            missing = [identifier for identifier in ids if identifier not in by_id]
            if missing:
                raise RunError(f"suite {suite.name!r} names unknown scenarios: {missing}")
            return SuitePlan(
                name=suite.name,
                scenarios=tuple(by_id[identifier] for identifier in ids),
                seed=int(getattr(suite, "seed", DEFAULT_SEED)),
                clinic_seed=int(getattr(suite, "clinic_seed", DEFAULT_SEED)),
                clinic_today=str(getattr(suite, "clinic_today", DEFAULT_CLINIC_TODAY)),
                description=str(getattr(suite, "description", "")),
            )
    except ImportError:
        pass
    except (OSError, ValueError) as exc:
        raise RunError(str(exc)) from exc
    return _fallback_suite(suite_file, scenarios_dir=scenario_root)


def parse_on_off(option: str, raw: str | None) -> bool | None:
    """Parse ``on`` or ``off``; an option that isn't given stays ``None``."""
    if raw is None:
        return None
    if raw not in ("on", "off"):
        raise RunError(f"{option} must be on or off (got {raw!r})")
    return raw == "on"


def parse_only(raw: str | None) -> tuple[str, ...]:
    """Parse ``--only`` (``faq_hours,booking_basic_tuesday``) into unique ids."""
    if raw is None:
        return ()
    ids = tuple(dict.fromkeys(part.strip() for part in raw.split(",") if part.strip()))
    if not ids:
        raise RunError("--only needs at least one scenario id")
    return ids


def select_scenarios(plan: SuitePlan, only: Sequence[str]) -> SuitePlan:
    """The part of ``plan`` that ``--only`` names, in suite order."""
    if not only:
        return plan
    known = [scenario.id for scenario in plan.scenarios]
    unknown = [identifier for identifier in only if identifier not in known]
    if unknown:
        raise RunError(
            f"--only names scenarios that suite {plan.name!r} doesn't have: "
            f"{', '.join(unknown)} (it has: {', '.join(known)})"
        )
    return replace(plan, scenarios=tuple(s for s in plan.scenarios if s.id in only))


def parse_levels(raw: str) -> tuple[int, ...]:
    """Parse ``--sessions`` (``1``, ``1,4,8``) into sorted unique positive levels."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise RunError("--sessions needs at least one positive integer")
    levels: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise RunError(f"--sessions values must be integers (got {part!r})") from exc
        if value < 1:
            raise RunError(f"--sessions values must be positive (got {value})")
        levels.append(value)
    return tuple(sorted(set(levels)))


def validate_options(options: RunOptions) -> None:
    """Reject impossible combinations before a single call is made."""
    if not options.suite.strip():
        raise RunError("--suite must not be empty")
    if options.engines not in ("fake", "real"):
        raise RunError(f"--engines must be fake or real (got {options.engines!r})")
    if options.transport not in ("livekit", "loopback", "sip"):
        raise RunError(f"--transport must be livekit, loopback or sip (got {options.transport!r})")
    if options.llm not in ("mlx", "recorded", "scripted", "openai_compat"):
        raise RunError(
            f"--llm must be mlx, recorded, scripted or openai_compat (got {options.llm!r})"
        )
    if options.caller_hears not in ("audio", "text"):
        raise RunError(f"--caller-hears must be audio or text (got {options.caller_hears!r})")
    if options.slowdown < 1:
        raise RunError(f"--slowdown must be at least 1 (got {options.slowdown:g})")
    if options.slowdown > 1 and options.transport != "loopback":
        raise RunError("--slowdown needs --transport loopback; a server has its own clock")
    if options.target not in ("local", "cloud"):
        raise RunError(f"--target must be local or cloud (got {options.target!r})")
    if options.target == "cloud":
        if options.engines != "real":
            raise RunError("--target cloud needs --engines real; that is what answers there")
        if options.transport != "livekit":
            raise RunError("--target cloud needs --transport livekit")
        if max(options.sessions, default=1) > CALLS_AT_ONCE:
            raise RunError(f"--target cloud takes at most {CALLS_AT_ONCE} calls at once")
        if options.server_aec is not None:
            raise RunError("--server-aec can't be checked with --target cloud")
    if options.transport == "sip" and options.client_aec is not None:
        raise RunError("--client-aec is for a browser; a phone can't say what it cancels")
    if options.repeat < 1:
        raise RunError(f"--repeat must be at least 1 (got {options.repeat})")
    if not options.sessions or any(level < 1 for level in options.sessions):
        raise RunError("--sessions values must be positive integers")
    if options.llm_fixtures_dir is not None and not Path(options.llm_fixtures_dir).exists():
        raise RunError(f"--llm-fixtures-dir {options.llm_fixtures_dir} does not exist")


# --- synthesis --------------------------------------------------------------


def build_synth(options: RunOptions) -> CallerSynthesizer:
    """Choose caller audio for the run's engine profile.

    Fake-engine LiveKit runs need real speech for the server's Silero VAD, so
    the committed FLAC export is preferred. Loopback fake runs use the fast
    deterministic fake (their VAD is the energy fake). Real engines and live
    model runs need real speech too: cached clips are used first, and Kokoro
    loads only when a clip is missing.
    """
    if options.engines == "real" or options.live_model:
        from duplex.tts.kokoro_mlx import KokoroTTS

        return CallerSynth(KokoroTTS(), DEFAULT_CACHE_DIR)
    if (options.replay or options.transport != "loopback") and (
        DEFAULT_EXPORT_DIR / "manifest.json"
    ).is_file():
        return CallerSynth(None, DEFAULT_CACHE_DIR)
    return FakeCallerSynth()


# --- clinic -----------------------------------------------------------------


async def reset_clinic(
    client: httpx.AsyncClient, clinic_url: str, *, seed: int, today: str
) -> str | None:
    """Reset the clinic calendar; returns an error string when unavailable."""
    try:
        response = await client.post(
            f"{clinic_url}/admin/reset", json={"seed": seed, "today": today}
        )
    except httpx.HTTPError as exc:
        return f"clinic reset failed: {exc}"
    if response.status_code != 200:
        return f"clinic reset returned HTTP {response.status_code} (is CLINIC_ADMIN=1?)"
    return None


async def _read_clinic(
    client: httpx.AsyncClient, clinic_url: str
) -> tuple[dict[str, Any], str | None]:
    return await fetch_clinic_state(clinic_url, client=client)


@dataclass
class ClinicProcess:
    """A clinic the runner may have started for this run.

    ``started`` is true only when this process launched the clinic; a clinic
    that was already healthy is never stopped by the runner, because
    somebody else may be using it.
    """

    url: str
    started: bool = False
    pid: int | None = None
    error: str | None = None
    _process: subprocess.Popen[bytes] | None = field(default=None, repr=False)

    def stop(self) -> None:
        """Terminate the clinic this handle started; idempotent and never raises."""
        process = self._process
        self._process = None
        if not self.started or process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=5.0)
        if process.stdin is not None:
            process.stdin.close()


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


async def _clinic_healthy(client: httpx.AsyncClient, clinic_url: str) -> bool:
    try:
        response = await client.get(f"{clinic_url}/health", timeout=1.0)
    except httpx.HTTPError:
        return False
    return response.status_code == 200


#: Runs first in the clinic's process. Its input is a pipe that only this process
#: holds, and it closes however this process ends, even when it is killed.
_END_WITH_THE_RUN: Final = """
import os, signal, threading
def wait():
    while os.read(0, 1): pass
    os.kill(os.getpid(), signal.SIGTERM)
threading.Thread(target=wait, daemon=True).start()
"""


def _spawn_clinic(
    command: Sequence[str], env: Mapping[str, str], log_path: Path | None
) -> subprocess.Popen[bytes]:
    """Start the clinic process (sync so the caller can run it in a worker thread)."""
    kwargs: dict[str, Any] = {
        "cwd": REPO_ROOT,
        "env": dict(env),
        "stdin": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "start_new_session": True,
    }
    if log_path is None:
        return subprocess.Popen(command, stdout=subprocess.DEVNULL, **kwargs)
    with open(log_path, "wb") as log:
        return subprocess.Popen(command, stdout=log, **kwargs)


async def ensure_clinic(
    clinic_url: str,
    *,
    seed: int = DEFAULT_SEED,
    today: str = DEFAULT_CLINIC_TODAY,
    start: bool = True,
    timeout_s: float = 20.0,
    log_path: Path | None = None,
) -> ClinicProcess:
    """Return a healthy clinic, starting the local one when needed.

    The clinic is started on the URL's own host and port (the shared port
    scheme by default) with ``CLINIC_ADMIN=1`` so the runner can reset it, and
    with ``CLINIC_TODAY`` pinned to the suite's calendar so the agent and the
    scenarios agree on what "next Tuesday" means. A remote URL is never
    started; an unreachable one is reported in ``ClinicProcess.error`` and the
    run continues with a warning (the caller-side measurements still work, but
    clinic-state task success cannot be judged).
    """
    url = clinic_url.rstrip("/")
    async with httpx.AsyncClient(timeout=5.0) as client:
        fixed_ids = os.environ.get(FIXED_IDS_ENV, "").strip() == "1"
        if await _clinic_healthy(client, url):
            if fixed_ids:
                logger.warning(
                    "%s=1 has no effect: the clinic at %s was already running", FIXED_IDS_ENV, url
                )
            return ClinicProcess(url=url)
        if not _is_loopback_url(url):
            return ClinicProcess(
                url=url, error=f"clinic at {url} is not reachable and is not a local address"
            )
        if not start:
            return ClinicProcess(url=url, error=f"clinic at {url} is not running")

        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8100
        start_clinic = (
            f"import runpy; runpy.run_path({str(FIXED_IDS_CLINIC)!r}, run_name='__main__')"
            if fixed_ids
            else "from clinic.cli import main; main()"
        )
        command = [
            sys.executable,
            "-c",
            _END_WITH_THE_RUN + start_clinic,
            "serve",
            "--seed",
            str(seed),
            "--host",
            host,
            "--port",
            str(port),
        ]
        env = os.environ.copy()
        env["CLINIC_ADMIN"] = "1"
        env["CLINIC_TODAY"] = today
        try:
            process = await asyncio.to_thread(_spawn_clinic, command, env, log_path)
        except OSError as exc:
            return ClinicProcess(url=url, error=f"could not start the clinic: {exc}")
        handle = ClinicProcess(url=url, started=True, pid=process.pid, _process=process)
        deadline = asyncio.get_running_loop().time() + timeout_s
        while asyncio.get_running_loop().time() < deadline:
            if await _clinic_healthy(client, url):
                return handle
            code = process.poll()
            if code is not None:
                handle.stop()
                return ClinicProcess(
                    url=url,
                    error=f"the clinic exited with status {code} before becoming healthy",
                )
            await asyncio.sleep(0.1)
        handle.stop()
        return ClinicProcess(
            url=url, error=f"the clinic did not become healthy within {timeout_s:.0f} s"
        )


# --- engine metadata --------------------------------------------------------


def _engine_names(options: RunOptions) -> dict[str, str]:
    asr = "fake" if options.engines == "fake" else os.environ.get("DUPLEX_ASR", "parakeet")
    return {
        "asr": asr,
        "llm": options.llm,
        "tts": "fake" if options.engines == "fake" else "kokoro",
        "transport": options.transport,
        "vad": "energy"
        if options.engines == "fake"
        and options.transport == "loopback"
        and not options.real_detection
        else "silero",
        "eot": "scripted"
        if options.engines == "fake" and not options.real_detection
        else "smart-turn",
    }


def _local_config_sha256(server_aec: bool | None = None) -> str:
    """The fingerprint of the agent settings this process would use."""
    from duplex.agent.settings_file import ConfigFileError, load_agent_config

    try:
        config = load_agent_config(env=os.environ)
        if server_aec is not None:
            config = replace(config, audio=replace(config.audio, server_aec=server_aec))
        return config.fingerprint()
    except (ConfigFileError, OSError) as exc:
        raise RunError(f"the agent settings can't be read: {exc}") from exc


def _server_config_sha256(health: Mapping[str, Any]) -> str | None:
    """The settings fingerprint in ``GET /api/health``, if there is a valid one."""
    config = health.get("config")
    value = config.get("sha256") if isinstance(config, dict) else None
    if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
        return value
    return None


def _echo_label(side: str, aec: bool | None) -> str:
    """Tells runs apart that differ only in who cancels the echo."""
    return "" if aec is None else f"-{side}-aec-{'on' if aec else 'off'}"


def _require_server_aec(health: Mapping[str, Any], wanted: bool) -> None:
    """Refuse a server whose ``server_aec`` isn't the one this run is about."""
    found: Any = health
    for key in ("config", "values", "audio", "server_aec"):
        found = found.get(key) if isinstance(found, dict) else None
    if found is not wanted:
        state = "on" if found is True else "off" if found is False else "unknown"
        raise RunError(
            f"--server-aec {'on' if wanted else 'off'}: it is {state} in the agent server. "
            "Start the server with server_aec in the [audio] section of its settings"
        )


def _names_from_server(assumed: dict[str, str], reported: dict[str, Any]) -> dict[str, str]:
    """The engines the server says it runs, over the ones assumed from the options."""
    names = {str(role): str(name) for role, name in reported.items()}
    if "s2s" in names:
        # One model from sound to sound does everything; there is no other.
        only = names["s2s"]
        return {"asr": only, "llm": only, "tts": only, "transport": assumed["transport"], **names}
    return {**assumed, **names}


async def server_health(client: httpx.AsyncClient, agent_url: str) -> dict[str, Any] | None:
    """The body of ``GET /api/health``; ``None`` when the server doesn't answer."""
    try:
        response = await client.get(f"{agent_url}/api/health")
    except httpx.HTTPError:
        return None
    if response.status_code != 200:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _open_calls(health: Mapping[str, Any] | None) -> int:
    """The live calls in ``GET /api/health``; 0 when it doesn't say."""
    sessions = (health or {}).get("sessions")
    active = sessions.get("active") if isinstance(sessions, dict) else None
    return active if isinstance(active, int) else 0


async def _wait_until_ended(client: httpx.AsyncClient, agent_url: str, others: int) -> int:
    """Wait until the server ended the calls that just finished.

    Calls it still holds would take part in the next scenario: they use the
    models, change the clinic and count towards the server's limit. ``others``
    were open before the run. Returns how many calls are left after the wait.
    """
    deadline = time.monotonic() + SESSION_END_WAIT_S
    while True:
        left = _open_calls(await server_health(client, agent_url)) - others
        if left <= 0:
            return 0
        if time.monotonic() >= deadline:
            return left
        await asyncio.sleep(SESSION_END_POLL_S)


async def fetch_session_stats(
    agent_url: str,
    session_id: str,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 5.0,
) -> tuple[SessionRuntimeStats | None, str | None]:
    """Read one session's server runtime counters (10 minutes after it ends).

    Returns ``(stats, error)``; a 404 means the server does not expose the
    endpoint (or the session is older than the retention window), which is a
    reported gap rather than a failed call.
    """
    url = f"{agent_url.rstrip('/')}/api/sessions/{session_id}/stats"
    owned = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        response = await http.get(url)
    except httpx.HTTPError as exc:
        return None, f"session stats unavailable: {exc}"
    finally:
        if owned:
            await http.aclose()
    if response.status_code == 404:
        return None, "session stats unavailable: HTTP 404 (server exposes none)"
    if response.status_code != 200:
        return None, f"session stats unavailable: HTTP {response.status_code}"
    try:
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("stats body is not an object")
        return SessionRuntimeStats.from_payload(payload), None
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"session stats malformed: {exc}"


def gpu_lock_holder(path: Path | None = None) -> int | None:
    """The pid holding ``~/.cache/duplex/gpu.lock``, or ``None`` when it is free.

    Probes with a non-blocking exclusive flock and releases it immediately; no
    process is signalled and no lock file is removed. A held-but-unreadable
    lock reports ``-1`` so callers can still refuse to start.
    """
    from duplex.models.gpu_lock import GpuLock, GpuLockTimeout

    lock = GpuLock(path)
    try:
        lock.acquire(timeout=0.01)
    except GpuLockTimeout:
        try:
            first = lock.path.read_text(encoding="utf-8").splitlines()[0].strip()
            return int(first)
        except (OSError, ValueError, IndexError):
            return -1
    finally:
        lock.release()
    return None


class GpuLockHeld(RunError):
    """A real-engine run was asked to start while another process holds the GPU."""


@contextlib.asynccontextmanager
async def hold_model_lock(path: Path | None = None) -> AsyncIterator[None]:
    """Hold ``~/.cache/duplex/gpu.lock``, waiting for whoever has it.

    A lock this process already holds is enough: ``flock`` would make a second
    handle in the same process wait for the first one forever.
    """
    from duplex.models.gpu_lock import GpuLock

    holder = gpu_lock_holder(path)
    if holder == os.getpid():
        yield
        return
    if holder is not None:
        logger.warning("waiting for gpu.lock held by pid %s", holder)
    async with GpuLock(path):
        yield


def _git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return proc.stdout.strip() or "unknown"


def _load_avg() -> list[float]:
    try:
        one, five, fifteen = os.getloadavg()
    except OSError:
        return []
    return [one, five, fifteen]


# --- per-level stats --------------------------------------------------------


def _dropped_frame_rate(record: CallRecord) -> float | None:
    """Estimate dropped outbound frames from gaps between voiced received frames.

    A missing frame shows up as a >20 ms gap between two voiced frames inside
    the same agent turn (gaps up to 400 ms are still intra-turn). This is a
    caller-side lower bound: it sees audio that never arrived, not audio the
    server sent late. Server-side playback stats are not exposed by the agent
    API, so this is the documented source.
    """
    frames = sorted(record.frames, key=lambda frame: frame.t_ns)
    expected = 0
    missing = 0
    for before, after in itertools.pairwise(frames):
        gap = after.t_ns - before.t_ns
        if gap <= FRAME_NS or gap > MAX_INTRA_TURN_GAP_NS:
            continue
        if before.rms_dbfs <= -45.0 or after.rms_dbfs <= -45.0:
            continue
        in_gap = max(0, round(gap / FRAME_NS) - 1)
        expected += in_gap + 1
        missing += in_gap
    if expected == 0:
        return None
    return missing / expected


def compute_level_stats(
    level: int,
    records: Sequence[CallRecord],
    scenarios: Mapping[str, Scenario],
    *,
    session_stats: Sequence[SessionRuntimeStats] = (),
    stats_errors: Sequence[str] = (),
    health: Mapping[str, Any] | None = None,
) -> LevelStats:
    """Aggregate one concurrency level's latency and frame accounting.

    Server counters (when the API exposes them) are authoritative for late and
    dropped frames, host queue wait and RSS. The caller-side gap estimate stays
    as the fallback for a server without the stats endpoint and is labelled as
    such in the notes, never silently mixed with server numbers.
    """
    from duplex_eval.metrics import percentiles

    v2v: list[float] = []
    caller_drops: list[float] = []
    completed = 0
    for record in records:
        call = measure_call(record, scenarios.get(record.scenario_id))
        completed += not call.session_leak
        v2v.extend(call.v2v_ms)
        rate = _dropped_frame_rate(record)
        if rate is not None:
            caller_drops.append(rate)

    notes: list[str] = []
    outbound = sum(stat.outbound_frames for stat in session_stats)
    late = sum(stat.late_frames for stat in session_stats)
    dropped = sum(stat.dropped_frames for stat in session_stats)
    late_rate: float | None = None
    dropped_rate: float | None = None
    host_wait: float | None = None
    rss: float | None = None
    loop_lag: float | None = None
    by_model: dict[str, float] = {}
    for stat in session_stats:
        for model, wait_ms in stat.host_queue_wait_p95_ms.items():
            by_model[model] = max(by_model.get(model, 0.0), wait_ms)
    if session_stats:
        late_rate = late / outbound if outbound else None
        total_outbound = outbound + dropped
        dropped_rate = dropped / total_outbound if total_outbound else None
        waits = [
            stat.host_wait_p95_ms for stat in session_stats if stat.host_wait_p95_ms is not None
        ]
        host_wait = max(waits) if waits else None
        rss = max((stat.rss_mb for stat in session_stats), default=None)
        lag = [stat.loop_lag_p99_ms for stat in session_stats if stat.loop_lag_p99_ms]
        loop_lag = max(lag) if lag else None
        if not outbound:
            notes.append("server reported no outbound frames for this level")
    else:
        dropped_rate = (sum(caller_drops) / len(caller_drops)) if caller_drops else None
        if dropped_rate is not None:
            notes.append(
                "dropped_frame_rate is a caller-side lower bound: "
                "the server exposed no session stats"
            )
        detail = "; ".join(dict.fromkeys(stats_errors)) or "no session stats returned"
        notes.append(f"session stats not reported: {detail}")

    if health:
        runtime = health.get("runtime") or health.get("sessions", {}).get("runtime")
        if isinstance(runtime, dict):
            raw_wait = runtime.get("host_wait_p95_ms")
            raw_rss = runtime.get("peak_rss_mb") or runtime.get("rss_mb")
            raw_lag = runtime.get("loop_lag_p99_ms")
            if host_wait is None and isinstance(raw_wait, (int, float)):
                host_wait = float(raw_wait)
            if isinstance(raw_rss, (int, float)):
                rss = max(rss or 0.0, float(raw_rss))
            if loop_lag is None and isinstance(raw_lag, (int, float)):
                loop_lag = float(raw_lag)
    if host_wait is None:
        notes.append("host_wait_p95_ms not reported")
    if rss is None:
        notes.append("peak_rss_mb not reported")
    pct = percentiles(v2v) if v2v else None
    return LevelStats(
        level=level,
        calls=len(records),
        v2v_p50_ms=pct.p50 if pct else None,
        v2v_p95_ms=pct.p95 if pct else None,
        dropped_frame_rate=dropped_rate,
        late_frame_rate=late_rate,
        host_wait_p95_ms=host_wait,
        peak_rss_mb=rss,
        loop_lag_p99_ms=loop_lag,
        notes=notes,
        completed=completed,
        wait_p95_ms_by_model=dict(sorted(by_model.items())),
    )


# --- the run ----------------------------------------------------------------


async def run_suite(
    options: RunOptions,
    *,
    clock: Clock | None = None,
    synth: CallerSynthesizer | None = None,
    engines_factory: Callable[[Scenario], LoopbackEngines] | None = None,
    live_llm_factory: Callable[[], LLMProvider] | None = None,
) -> RunResult:
    """Run one suite at every requested concurrency level and write the results.

    What is finished is also written to ``partial/`` in the output folder after
    every level but the last, and removed at the end. So a run that is stopped
    keeps its finished levels, but no gate takes them for the whole run.

    ``engines_factory`` replaces the loopback engines. ``live_llm_factory``
    replaces only the local language model of a live run, once per call.
    """
    validate_options(options)
    plan = select_scenarios(
        load_suite_plan(
            options.suite, suites_dir=options.suites_dir, scenarios_dir=options.scenarios_dir
        ),
        options.only,
    )
    if not plan.scenarios:
        raise RunError(f"suite {plan.name!r} has no scenarios")
    clock = clock or (SlowClock(options.slowdown) if options.slowdown > 1 else MonotonicClock())
    built_synth = synth is None
    synth = synth or build_synth(options)
    agent_url = (options.agent_url or DEFAULT_AGENT_URL).rstrip("/")
    clinic_url = (options.clinic_url or DEFAULT_CLINIC_URL).rstrip("/")
    settings = Settings.from_env()
    loopback_settings = settings.model_copy(update={"llm_provider": options.llm})

    warnings: list[str] = []
    if options.slowdown > 1:
        warnings.append(
            f"the calls ran {options.slowdown:g} times slower than real time; "
            "no time in this result says how fast the agent is"
        )
    llm_fixtures_dir = options.llm_fixtures_dir
    if options.llm == "recorded" and llm_fixtures_dir is None:
        candidate = REPO_ROOT / "evals" / "fixtures" / "llm" / plan.name
        if candidate.exists():
            llm_fixtures_dir = candidate
        else:
            warnings.append(
                f"no recorded LLM fixtures for suite {plan.name!r} at {candidate}; "
                "the server's default fake provider will answer"
            )
    options = replace(options, llm_fixtures_dir=llm_fixtures_dir)
    factory = engines_factory
    live = factory is None and options.live_model
    replay = factory is None and options.replay
    if replay:
        live_llm_factory = _replay_factory(llm_fixtures_dir)
    if factory is None and options.transport == "loopback" and not live and not replay:
        factory = _default_engines_factory(
            options,
            loopback_settings,
            clinic_url=clinic_url,
            clinic_today=plan.clinic_today,
            llm_fixtures_dir=llm_fixtures_dir,
        )
    if (
        built_synth
        and options.transport != "loopback"
        and options.engines == "fake"
        and not (DEFAULT_EXPORT_DIR / "manifest.json").is_file()
    ):
        warnings.append(
            "no exported caller audio at evals/fixtures/audio/ci; the server's Silero VAD "
            "may ignore the synthetic fake caller"
        )
    pinned = os.environ.get("CLINIC_TODAY", "").strip()
    if options.transport != "loopback" and pinned and pinned != plan.clinic_today:
        warnings.append(
            f"CLINIC_TODAY is {pinned} but the suite pins {plan.clinic_today}; "
            "the server's calendar will not match the scenario expectations"
        )
    out_dir = Path(options.out)
    partial_dir = out_dir / "partial"
    records: list[CallRecord] = []
    stats: dict[int, LevelStats] = {}
    session_stats_by_id: dict[str, SessionRuntimeStats] = {}
    health_payload: dict[str, Any] | None = None
    demo: HostedDemo | None = None
    local_server = options.transport != "loopback" and options.target == "local"
    # Read before the first call, so an edit during the run can't change it.
    agent_config_sha256 = (
        _local_config_sha256(options.server_aec) if options.transport == "loopback" else None
    )

    if options.require_gpu_free:
        holder = gpu_lock_holder()
        if holder is not None:
            who = f"pid {holder}" if holder > 0 else "an unknown process"
            raise GpuLockHeld(
                f"~/.cache/duplex/gpu.lock is held by {who}; "
                "stop the other model process before a real-engine run"
            )

    def write_results(
        directory: Path, load_end: list[float], notes: Sequence[str]
    ) -> tuple[EvalSummary, RunPaths]:
        """Write everything about the levels that are finished."""
        engines = _engine_names(options)
        if isinstance(health_payload, dict) and isinstance(health_payload.get("engines"), dict):
            engines = _names_from_server(engines, health_payload["engines"])
        meta = RunMeta(
            run_id=f"{plan.name}-s{options.seed}-l{'-'.join(str(level) for level in stats)}"
            + (f"-{options.slowdown:g}x-slower" if options.slowdown > 1 else "")
            + _echo_label("client", options.client_aec)
            + _echo_label("server", options.server_aec),
            git_sha=_git_sha(),
            engines=engines,
            sessions=list(stats),
            seed=options.seed,
            load_avg=[*load_start, *load_end],
            transport=options.transport,
            suite=plan.name,
            agent_config_sha256=agent_config_sha256,
        )
        summary = compute_summary(records, meta, list(plan.scenarios))
        _apply_level_stats(summary, records, stats, session_stats_by_id)
        paths = write_run(directory, summary, records)
        _write_run_files(directory, options, plan, stats, notes, load_start, load_end)
        _append_runtime_section(paths.report, stats, session_stats_by_id, load_start, load_end)
        return summary, paths

    # A livekit run's models belong to the server, which holds the lock itself.
    loads_models = options.transport == "loopback" and (
        options.engines == "real" or (live and live_llm_factory is None)
    )
    async with contextlib.AsyncExitStack() as cleanup:
        if loads_models:
            await cleanup.enter_async_context(hold_model_lock())
        if live or replay:
            try:
                live_engines = await load_live_engines(
                    loopback_settings,
                    clinic_url=clinic_url,
                    clinic_today=plan.clinic_today,
                    llm_factory=live_llm_factory,
                    slowdown=options.slowdown,
                )
            except Exception as exc:
                raise RunError(f"the live model engines did not load: {exc}") from exc
            cleanup.push_async_callback(live_engines.aclose)
            live_engines.echo = options.echo
            factory = live_engines.for_scenario
        if options.reset_clinic and options.start_clinic:
            clinic_handle = await ensure_clinic(
                clinic_url, seed=plan.clinic_seed, today=plan.clinic_today
            )
            cleanup.push_async_callback(asyncio.to_thread, clinic_handle.stop)
            if clinic_handle.error:
                warnings.append(f"clinic: {clinic_handle.error}")
        async with httpx.AsyncClient(timeout=10.0) as client:
            if options.target == "cloud":
                try:
                    demo = HostedDemo.from_env()
                    await demo.require_live()
                except CloudError as exc:
                    raise RunError(str(exc)) from exc
            elif options.transport != "loopback":
                health_payload = await server_health(client, agent_url)
                if health_payload is None:
                    raise RunError(
                        f"no agent server at {agent_url} (GET /api/health failed); "
                        "start one with `duplex serve`"
                    )
                if options.server_aec is not None:
                    _require_server_aec(health_payload, options.server_aec)
                agent_config_sha256 = _server_config_sha256(health_payload)
                if agent_config_sha256 is None:
                    warnings.append(
                        "the agent server doesn't report its settings (config.sha256 in "
                        "GET /api/health); this run can't be told apart by them"
                    )
            open_before = _open_calls(health_payload)
            stopped = ""
            load_start = _load_avg()
            for level in options.sessions:
                level_records: list[CallRecord] = []
                level_stats: list[SessionRuntimeStats] = []
                level_stats_errors: list[str] = []
                load_before = _load_avg()[:1]
                for repeat in range(options.repeat):
                    for scenario in plan.scenarios:
                        if stopped:
                            level_records.extend(
                                _with_level(
                                    _failed_record(
                                        scenario,
                                        f"eval-{scenario.id}-l{level}-r{repeat}-n{copy_index}",
                                        f"not run: {stopped}",
                                    ),
                                    level,
                                )
                                for copy_index in range(level)
                            )
                            continue
                        if options.reset_clinic:
                            reset_error = await reset_clinic(
                                client,
                                clinic_url,
                                seed=plan.clinic_seed,
                                today=plan.clinic_today,
                            )
                            if reset_error:
                                message = f"clinic: {reset_error}"
                                if message not in warnings:
                                    warnings.append(message)
                        tasks = [
                            _one_call(
                                options,
                                scenario,
                                synth,
                                clock,
                                agent_url=agent_url,
                                clinic_url=clinic_url,
                                clinic_today=plan.clinic_today,
                                settings=loopback_settings,
                                engines_factory=factory,
                                level=level,
                                repeat=repeat,
                                ordinal=copy_index,
                                demo=demo,
                            )
                            for copy_index in range(level)
                        ]
                        results = await asyncio.gather(*tasks, return_exceptions=True)
                        for copy_index, result in enumerate(results):
                            if isinstance(result, BaseException):
                                level_records.append(
                                    _with_level(
                                        _failed_record(
                                            scenario,
                                            f"eval-{scenario.id}-l{level}-r{repeat}-n{copy_index}",
                                            f"{type(result).__name__}: {result}",
                                        ),
                                        level,
                                    )
                                )
                                continue
                            level_records.append(_with_level(result.record, level))
                            if result.stats is not None:
                                level_stats.append(result.stats)
                                session_stats_by_id[result.record.session_id] = result.stats
                            if result.stats_error:
                                level_stats_errors.append(result.stats_error)
                        if local_server:
                            left = await _wait_until_ended(client, agent_url, open_before)
                            if left:
                                stopped = (
                                    f"the server had {left} calls still open "
                                    f"{SESSION_END_WAIT_S:.0f} s after {scenario.id} at "
                                    f"{level} at once, although the callers had hung up"
                                )
                                warnings.append(f"the run stopped early: {stopped}")
                level_health = health_payload
                if local_server:
                    level_health = await server_health(client, agent_url) or health_payload
                stats[level] = replace(
                    compute_level_stats(
                        level,
                        level_records,
                        plan.by_id(),
                        session_stats=level_stats,
                        stats_errors=level_stats_errors,
                        health=level_health,
                    ),
                    load_avg=(*load_before, *_load_avg()[:1]),
                )
                records.extend(level_records)
                missing = [str(other) for other in options.sessions if other not in stats]
                if missing:
                    unfinished = f"unfinished: {', '.join(missing)} at once had not finished yet"
                    _remove_partial(partial_dir)
                    write_results(partial_dir, _load_avg(), [*warnings, unfinished])
            load_end = _load_avg()

    summary, paths = write_results(out_dir, load_end, warnings)
    _remove_partial(partial_dir)
    return RunResult(
        options=options,
        plan=plan,
        records=records,
        summary=summary,
        paths=paths,
        levels=stats,
        warnings=warnings,
        output_dir=out_dir,
        load_avg_start=list(load_start),
        load_avg_end=list(load_end),
    )


def _remove_partial(directory: Path) -> None:
    """Remove the finished levels of a run, but no folder that isn't one."""
    if (directory / "concurrency.json").is_file():
        shutil.rmtree(directory)


async def _one_call(
    options: RunOptions,
    scenario: Scenario,
    synth: CallerSynthesizer,
    clock: Clock,
    *,
    agent_url: str,
    clinic_url: str,
    clinic_today: str,
    settings: Settings,
    engines_factory: Callable[[Scenario], LoopbackEngines] | None,
    level: int,
    repeat: int,
    ordinal: int,
    demo: HostedDemo | None = None,
) -> CallRun:
    """Run one simulated call and return its record (errors become a record)."""
    session_id = f"eval-{scenario.id}-l{level}-r{repeat}-n{ordinal}"
    turn_source, hearer = _persona_hooks(options, scenario, synth, settings)
    if options.transport == "sip":
        phone_caller = SipCaller(
            LiveKitCredentials.from_settings(settings),
            clock=clock,
            clinic_base_url=clinic_url,
            port=int(os.environ.get("SIP_PORT") or 5060),
        )
        record = await phone_caller.run(
            scenario, synth, turn_source=turn_source, hearer=hearer, timeout_s=options.timeout_s
        )
        stats, stats_error = await fetch_session_stats(agent_url, record.session_id)
        return CallRun(record=record, stats=stats, stats_error=stats_error)
    if options.transport == "livekit":
        live_caller = LiveKitCaller(
            agent_url,
            clock=clock,
            clinic_base_url=clinic_url,
            llm_fixtures_dir=options.llm_fixtures_dir,
            eval_scripts=options.engines == "fake",
            ask=None if demo is None else partial(demo.ask, suite=True),
        )
        record = await live_caller.run(
            scenario,
            synth,
            turn_source=turn_source,
            hearer=hearer,
            timeout_s=options.timeout_s,
            echo=options.echo,
        )
        if demo is not None:
            # The computer behind the demo shows its numbers to nobody.
            return CallRun(record=record)
        stats, stats_error = await fetch_session_stats(agent_url, record.session_id)
        return CallRun(record=record, stats=stats, stats_error=stats_error)

    loop_caller = LoopbackCaller(
        clock,
        engines_factory=engines_factory,
        engine_profile=options.engines,
        settings=settings,
        echo=options.echo,
        server_aec=options.server_aec,
    )
    # The limit for a whole call is the only one that isn't on the call's clock.
    call = await loop_caller.run_call(
        scenario,
        synth,
        turn_source=turn_source,
        hearer=hearer,
        timeout_s=options.timeout_s * options.slowdown,
        session_id=session_id,
    )
    record = call.record
    async with httpx.AsyncClient(timeout=5.0) as client:
        state, error = await _read_clinic(client, clinic_url)
    record.clinic_state = state
    if error:
        record.errors.append(error)
    return CallRun(record=record)


def _with_level(record: CallRecord, level: int) -> CallRecord:
    """Stamp the record with how many calls ran at once when it was made."""
    record.level = level
    return record


def _clinic_tools(clinic_url: str, today: str) -> Any:
    """A real clinic tool backend for fake-engine loopback sessions."""
    from duplex.tools.clinic_client import ClinicClient

    return ClinicClient(clinic_url, today=date.fromisoformat(today))


def _replay_factory(fixtures: Path | None) -> Callable[[], LLMProvider]:
    """The recorded answers, with a fresh list of missing ones for every call."""
    from duplex.llm.factory import DEFAULT_SAMPLING
    from duplex.llm.recorded import RecordedProvider

    if fixtures is None or not fixtures.exists():
        raise RunError(f"--llm recorded needs recorded answers; there are none at {fixtures}")
    try:
        recorded = RecordedProvider(fixtures, **DEFAULT_SAMPLING)
    except (OSError, ValueError) as exc:
        raise RunError(f"the recorded answers can't be read: {exc}") from exc
    return lambda: ReplayLLM(recorded)


def _default_engines_factory(
    options: RunOptions,
    settings: Settings,
    *,
    clinic_url: str,
    clinic_today: str,
    llm_fixtures_dir: Path | None,
) -> Callable[[Scenario], LoopbackEngines]:
    """Build the loopback fake engines with the provider selected by ``--llm``."""
    if options.engines != "fake":
        return fake_engines_for

    from duplex.llm.factory import make_provider

    if options.llm == "scripted":
        from duplex.testing.fakes import ScriptedProvider

        def scripted(scenario: Scenario) -> LoopbackEngines:
            return fake_engines_for(
                scenario,
                llm=ScriptedProvider([]),
                tools=_clinic_tools(clinic_url, clinic_today),
            )

        return scripted

    env = dict(os.environ)
    if llm_fixtures_dir is not None:
        env["DUPLEX_LLM_FIXTURES"] = str(llm_fixtures_dir)
    provider = make_provider(settings, env=env)

    def shared(scenario: Scenario) -> LoopbackEngines:
        return fake_engines_for(
            scenario,
            llm=provider,
            tools=_clinic_tools(clinic_url, clinic_today),
        )

    return shared


def _persona_hooks(
    options: RunOptions,
    scenario: Scenario,
    synth: CallerSynthesizer,
    settings: Settings,
) -> tuple[TurnSource | None, Hearer | None]:
    """Wire the LLM persona caller for persona scenarios (issue #134)."""
    if scenario.persona is None:
        return None, None
    try:
        from duplex_eval import personas
    except ImportError as exc:
        raise RunError("persona scenarios need duplex_eval.personas") from exc
    persona_cls = getattr(personas, "PersonaCaller", None)
    if persona_cls is None:
        raise RunError("persona scenarios need the persona caller (issue #134)")
    from duplex.llm.factory import make_provider

    provider = make_provider(settings.model_copy(update={"llm_provider": options.llm}))
    asr = None
    if options.caller_hears == "audio":
        from duplex.asr.parakeet import ParakeetASR

        asr = ParakeetASR() if options.engines == "real" else None
        if asr is None:
            raise RunError(
                "persona --caller-hears audio needs the real ASR engine; "
                "use --caller-hears text in fake runs"
            )
    persona = persona_cls(
        scenario.persona,
        provider,
        asr,
        synth,
        seed=scenario.seed,
        hears=options.caller_hears,
    )
    hearing = persona.hearing()
    hearer = hearing.transcribe if hearing is not None else None
    return persona.next_turn, hearer


def _failed_record(scenario: Scenario, session_id: str, error: str) -> CallRecord:
    return CallRecord(
        scenario_id=scenario.id,
        session_id=session_id,
        caller_voice=scenario.caller_voice,
        ended_reason="error",
        errors=[error],
    )


def _apply_level_stats(
    summary: Any,
    records: Sequence[CallRecord],
    stats: Mapping[int, LevelStats],
    session_stats: Mapping[str, SessionRuntimeStats],
) -> None:
    """Copy per-session frame accounting into the summary's per-scenario rows.

    A call with server stats gets its own numbers; a call without them (an
    older server, or loopback) falls back to its level's aggregate so the
    summary still reports what was measured.
    """
    for record, result in zip(records, summary.per_scenario, strict=True):
        level_stat = stats.get(record.level or 1)
        own = session_stats.get(record.session_id)
        late = own.late_frame_rate if own is not None else None
        dropped = own.dropped_frame_rate if own is not None else None
        host_wait = own.host_wait_p95_ms if own is not None else None
        rss = own.rss_mb if own is not None else None
        if level_stat is not None:
            late = level_stat.late_frame_rate if late is None else late
            dropped = level_stat.dropped_frame_rate if dropped is None else dropped
            host_wait = level_stat.host_wait_p95_ms if host_wait is None else host_wait
            rss = level_stat.peak_rss_mb if rss is None else rss
        result.sessions.late_frame_rate = late
        result.sessions.dropped_frame_rate = dropped
        result.sessions.host_wait_p95_ms = host_wait
        result.sessions.peak_rss_mb = rss


def runtime_table(stats: Mapping[int, LevelStats]) -> list[str]:
    """One Markdown row per concurrency level, header first."""
    lines = [
        "| Level | Calls | Completed | Late frames | Dropped frames | Wait p95 per model "
        "| Peak RSS | Loop lag p99 | Load average |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for level, stat in sorted(stats.items()):
        waits = ", ".join(f"{name} {ms:.0f} ms" for name, ms in stat.wait_p95_ms_by_model.items())
        cells = [
            str(level),
            str(stat.calls),
            str(stat.completed),
            _fmt_rate(stat.late_frame_rate),
            _fmt_rate(stat.dropped_frame_rate),
            waits or _fmt_ms(stat.host_wait_p95_ms),
            "—" if stat.peak_rss_mb is None else f"{stat.peak_rss_mb:.0f} MB",
            _fmt_ms(stat.loop_lag_p99_ms),
            " -> ".join(f"{load:.1f}" for load in stat.load_avg) or "—",
        ]
        lines.append(f"| {' | '.join(cells)} |")
    return lines


def _append_runtime_section(
    report_path: Path,
    stats: Mapping[int, LevelStats],
    session_stats: Mapping[str, SessionRuntimeStats],
    load_start: Sequence[float],
    load_end: Sequence[float],
) -> None:
    """Append the server's numbers per level to the report that was just written.

    They let a failed gate be understood from the report alone, without opening
    ``summary.json``.
    """
    if not stats:
        return
    lines = [
        "",
        "## Server runtime and concurrency",
        "",
        f"- **Load average:** {_format_load(load_start)} -> {_format_load(load_end)}",
        "",
        *runtime_table(stats),
    ]
    notes = sorted({note for stat in stats.values() for note in stat.notes})
    if notes:
        lines.extend(["", "Notes:"])
        lines.extend(f"- {note}" for note in notes)
    if session_stats:
        lines.extend(["", "Per-session stats: `calls/*.json` + `concurrency.json` (server clock)."])
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _fmt_rate(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def _fmt_ms(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f} ms"


def _write_run_files(
    out_dir: Path,
    options: RunOptions,
    plan: SuitePlan,
    stats: Mapping[int, LevelStats],
    warnings: Sequence[str],
    load_start: Sequence[float],
    load_end: Sequence[float],
) -> None:
    """Write ``concurrency.json`` and ``run.json`` next to the summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": plan.name,
        "description": plan.description,
        "clinic_seed": plan.clinic_seed,
        "clinic_today": plan.clinic_today,
        "suite_seed": plan.seed,
        "run_seed": options.seed,
        "engines": options.engines,
        "llm": options.llm,
        "transport": options.transport,
        "slowdown": options.slowdown,
        "target": options.target,
        "sessions": list(options.sessions),
        "repeat": options.repeat,
        "only": list(options.only),
        "caller_hears": options.caller_hears,
        "llm_fixtures_dir": None
        if options.llm_fixtures_dir is None
        else str(options.llm_fixtures_dir),
        "load_avg_start": list(load_start),
        "load_avg_end": list(load_end),
        "warnings": list(warnings),
        "levels": {str(level): stat.as_dict() for level, stat in sorted(stats.items())},
    }
    (out_dir / "concurrency.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "run.json").write_text(
        json.dumps(
            {k: v for k, v in payload.items() if k not in {"levels"}}
            | {
                "level_stats": {str(level): stat.as_dict() for level, stat in sorted(stats.items())}
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
