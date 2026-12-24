"""``duplex-eval soak``: call after call on one server, watching what grows.

A server that leaks a little with every call works in every test and fails
after a day. The soak makes one call after the other for half an hour. Once a
minute, while no call is open, it reads the server's memory, open files and
tasks, and the share of agent audio that was sent late since the last reading.

The run is cut into thirds, and the lowest reading of each is compared. What
counts is the smaller of the two rises, taken over the whole run. So files that
are closed late, many at once, are no leak, and neither is one step up that
stays, such as a cache that fills. The first calls are left out, because the
server opens files and buffers for them that it then keeps. The memory is the
process's highest so far, so it never falls.

Half an hour is the length to judge by. In a much shorter run a third may be
too short to hold a moment when the files were closed.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

if TYPE_CHECKING:
    from duplex_eval.records import CallRecord

__all__ = [
    "MIN_MINUTES",
    "CallOutcome",
    "Sample",
    "SoakError",
    "SoakResult",
    "Trend",
    "judge_call",
    "run_soak",
    "write_soak",
]

#: Calls before the first sample.
WARM_UP_CALLS: Final = 5
#: The shortest soak that has enough samples to judge a trend.
MIN_MINUTES: Final = 10.0
SAMPLE_EVERY_S: Final = 60.0
#: How long the server may take to end a call after its caller hung up.
END_WAIT_S: Final = 30.0
END_POLL_S: Final = 0.25

#: What is watched: its name, its field in :class:`Sample`, its unit, and how
#: much it may rise over the whole run.
WATCHED: Final = (
    ("memory", "rss_mb", "MB", 20.0),
    ("open files", "open_files", "", 3.0),
    ("tasks", "tasks", "", 3.0),
    ("late frames", "late_percent", "%", 1.0),
)


class SoakError(RuntimeError):
    """The soak could not start or go on."""


class SoakClock(Protocol):
    """The part of the clock the soak needs."""

    def now_ns(self) -> int: ...

    async def sleep(self, seconds: float) -> None: ...


@dataclass(frozen=True, slots=True)
class CallOutcome:
    """What one call left behind; ``error`` is set when the call broke."""

    error: str | None = None
    late_frames: int = 0
    outbound_frames: int = 0


def judge_call(
    record: CallRecord,
    *,
    frames: tuple[int, int] | None,
    why: str | None = None,
) -> CallOutcome:
    """Turn a finished call into its outcome; the scoring decides whether it broke.

    ``frames`` is the late and the sent frames; ``None`` when the server didn't
    give them, for the reason ``why``. Such a call counts as broken, because
    its audio may have been late.
    """
    from duplex_eval.metrics import measure_call

    late, sent = frames or (0, 0)
    error = None
    if measure_call(record).session_leak:
        error = ": ".join([record.scenario_id, record.ended_reason, *record.errors])
    elif frames is None:
        error = f"{record.scenario_id}: no numbers from the server: {why or 'no reason given'}"
    return CallOutcome(error=error, late_frames=late, outbound_frames=sent)


@dataclass(frozen=True, slots=True)
class Sample:
    """The server between two calls."""

    minute: float
    calls: int
    rss_mb: float
    open_files: int
    tasks: int
    #: Agent audio sent late since the sample before, in percent.
    late_percent: float


@dataclass(frozen=True, slots=True)
class Trend:
    """How one number moved over the run."""

    name: str
    unit: str
    first: float
    last: float
    #: The lowest reading in each third of the run.
    lows: tuple[float, float, float]
    #: Three times the smaller rise between those lows.
    rise: float
    limit: float

    @property
    def leaks(self) -> bool:
        return self.rise > self.limit


@dataclass(slots=True)
class SoakResult:
    """Everything one soak found."""

    minutes: float
    calls: int = 0
    samples: list[Sample] = field(default_factory=list)
    #: Calls the server still held after the wait; the soak ends there.
    open_calls: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def trends(self) -> list[Trend]:
        """Every watched number's trend; empty with too few samples."""
        if len(self.samples) < 3:
            return []
        return [_trend(self.samples, *watched) for watched in WATCHED]

    @property
    def leaks(self) -> list[Trend]:
        return [trend for trend in self.trends if trend.leaks]

    @property
    def exit_code(self) -> int:
        return 1 if self.leaks or self.open_calls or self.errors else 0

    def lines(self) -> list[str]:
        """The result as text, the verdict last."""
        lines = [f"SOAK: {self.calls} calls in {self.minutes:.0f} minutes"]
        lines.extend(
            f"  {t.name}: {t.first:.1f} -> {t.last:.1f}{t.unit and ' ' + t.unit}, "
            f"lowest in each third {' / '.join(f'{low:.1f}' for low in t.lows)}, "
            f"rise {t.rise:.1f} (limit {t.limit:g})"
            for t in self.trends
        )
        lines.extend(
            f"LEAK {t.name}: rises by {t.rise:.1f}{t.unit and ' ' + t.unit} over the run"
            for t in self.leaks
        )
        if self.open_calls:
            calls = "1 call" if self.open_calls == 1 else f"{self.open_calls} calls"
            lines.append(
                f"LEAK calls: {calls} still open {END_WAIT_S:.0f} s after the caller hung up; "
                "the soak stopped there"
            )
        lines.extend(f"BROKEN {error}" for error in self.errors[:5])
        if len(self.errors) > 5:
            lines.append(f"  and {len(self.errors) - 5} more broken calls")
        lines.append("SOAK PASS" if self.exit_code == 0 else "SOAK FAIL")
        return lines


def _trend(samples: Sequence[Sample], name: str, attribute: str, unit: str, limit: float) -> Trend:
    values = [float(getattr(sample, attribute)) for sample in samples]
    one, two = len(values) // 3, 2 * len(values) // 3
    lows = (min(values[:one]), min(values[one:two]), min(values[two:]))
    return Trend(
        name=name,
        unit=unit,
        first=values[0],
        last=values[-1],
        lows=lows,
        rise=3.0 * min(lows[1] - lows[0], lows[2] - lows[1]),
        limit=limit,
    )


async def run_soak(
    minutes: float,
    *,
    call: Callable[[int], Awaitable[CallOutcome]],
    health: Callable[[], Awaitable[dict[str, Any] | None]],
    clock: SoakClock,
    on_sample: Callable[[Sample], None] | None = None,
) -> SoakResult:
    """Make calls for ``minutes`` and sample the server between them.

    ``call`` makes the n-th call and never raises for a call that broke;
    ``health`` returns ``GET /api/health``, or ``None`` without an answer.
    """
    if minutes < MIN_MINUTES:
        msg = f"a soak needs at least {MIN_MINUTES:.0f} minutes to show a trend"
        raise SoakError(msg)
    result = SoakResult(minutes=minutes)
    started = clock.now_ns()
    others = _active(await _healthy(health, result.calls))
    late = outbound = 0
    next_sample_s = 0.0

    def elapsed_s() -> float:
        return (clock.now_ns() - started) / 1e9

    while elapsed_s() < minutes * 60.0:
        outcome = await call(result.calls)
        result.calls += 1
        late += outcome.late_frames
        outbound += outcome.outbound_frames
        if outcome.error is not None:
            result.errors.append(f"call {result.calls}: {outcome.error}")
        payload = await _healthy(health, result.calls)
        deadline = clock.now_ns() + round(END_WAIT_S * 1e9)
        while _active(payload) > others and clock.now_ns() < deadline:
            await clock.sleep(END_POLL_S)
            payload = await _healthy(health, result.calls)
        result.open_calls = max(0, _active(payload) - others)
        if result.open_calls:
            break
        if result.calls < WARM_UP_CALLS or elapsed_s() < next_sample_s:
            continue
        runtime = payload.get("runtime") or {}
        sample = Sample(
            minute=elapsed_s() / 60.0,
            calls=result.calls,
            rss_mb=float(runtime.get("rss_mb", 0.0)),
            open_files=int(runtime.get("open_files", 0)),
            tasks=int(runtime.get("tasks", 0)),
            late_percent=100.0 * late / outbound if outbound else 0.0,
        )
        result.samples.append(sample)
        late = outbound = 0
        next_sample_s = elapsed_s() + SAMPLE_EVERY_S
        if on_sample is not None:
            on_sample(sample)
    return result


async def _healthy(
    health: Callable[[], Awaitable[dict[str, Any] | None]], calls: int
) -> dict[str, Any]:
    payload = await health()
    if payload is None:
        msg = f"the server stopped answering after {calls} calls"
        raise SoakError(msg)
    return payload


def _active(payload: dict[str, Any]) -> int:
    sessions = payload.get("sessions")
    active = sessions.get("active") if isinstance(sessions, dict) else None
    return active if isinstance(active, int) else 0


def write_soak(result: SoakResult, out: Path) -> Path:
    """Write ``soak.json`` into ``out`` and return its path."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "soak.json"
    data = {
        "minutes": result.minutes,
        "calls": result.calls,
        "open_calls": result.open_calls,
        "errors": result.errors,
        "leaks": [trend.name for trend in result.leaks],
        "trends": {trend.name: asdict(trend) for trend in result.trends},
        "samples": [asdict(sample) for sample in result.samples],
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path
