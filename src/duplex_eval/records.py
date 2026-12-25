"""Eval call records: the caller-side truth of one simulated call.

A :class:`CallRecord` is what one simulated caller observed during one call
(PRD FR-1.19/FR-1.22):

* the utterances it injected, each with the **ground-truth** first and last
  speech sample on the caller's monotonic clock;
* every agent frame it received, timestamped on the same caller clock;
* every data-channel event the agent sent, with the caller's receipt time;
* the final clinic state and the reason the call ended;
* the concurrency ``level`` the call ran at, when the runner knows it.

The record is deliberately caller-side only.  Server times appear nowhere
except inside the raw events (``turn.metrics``), and evaluation code never
subtracts a server time from a caller time (PRD section 5, "one clock per
measurement").

Files are deterministic JSON: sorted keys, no whitespace, a trailing newline,
and frames stored columnar (``t_ns``/``rms_dbfs``/``n_samples``/
``sample_rate`` arrays) so a three-minute call stays a few hundred kilobytes
instead of one JSON object per frame.  :func:`load_call` also accepts a
list-of-objects ``frames`` array for hand-written fixtures.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "CALL_FORMAT",
    "CallRecord",
    "InjectedUtterance",
    "ReceivedFrame",
    "RunMeta",
    "UtteranceKind",
    "caller_language",
    "load_call",
    "load_calls",
    "save_call",
    "save_calls",
]

#: Value of the ``format`` field written by :func:`save_call`.
CALL_FORMAT: Literal["duplex.call.v1"] = "duplex.call.v1"

#: What a caller injected: a normal turn, a barge-in, a backchannel or noise.
type UtteranceKind = Literal["turn", "interruption", "backchannel", "noise"]

_UTTERANCE_KINDS: frozenset[str] = frozenset({"turn", "interruption", "backchannel", "noise"})


@dataclass(frozen=True, slots=True)
class InjectedUtterance:
    """One utterance the caller sent, with its ground-truth speech boundaries.

    ``last_sample_ns`` is the caller-clock timestamp of the **last speech
    sample**, not the end of the synthesized buffer: trailing silence or a
    low-energy tail sent after the words is excluded.  Eval metrics use this
    field, never the agent's VAD output, so endpointing delay is measured
    rather than hidden.
    """

    index: int
    text: str
    kind: UtteranceKind
    first_sample_ns: int
    last_sample_ns: int

    def __post_init__(self) -> None:
        if self.index < 0:
            msg = f"utterance index must be >= 0 (got {self.index})"
            raise ValueError(msg)
        if self.kind not in _UTTERANCE_KINDS:
            msg = f"unknown utterance kind {self.kind!r}"
            raise ValueError(msg)
        if self.last_sample_ns < self.first_sample_ns:
            msg = (
                f"utterance {self.index}: last_sample_ns ({self.last_sample_ns}) is before "
                f"first_sample_ns ({self.first_sample_ns})"
            )
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class ReceivedFrame:
    """One agent audio frame as the caller received it, on the caller clock."""

    t_ns: int
    rms_dbfs: float
    n_samples: int
    sample_rate: int

    def __post_init__(self) -> None:
        if self.n_samples < 0:
            msg = f"n_samples must be >= 0 (got {self.n_samples})"
            raise ValueError(msg)
        if self.sample_rate <= 0:
            msg = f"sample_rate must be > 0 (got {self.sample_rate})"
            raise ValueError(msg)
        if not math.isfinite(self.rms_dbfs):
            msg = f"rms_dbfs must be finite (got {self.rms_dbfs})"
            raise ValueError(msg)

    @property
    def duration_ns(self) -> int:
        """Frame duration in nanoseconds: ``n_samples / sample_rate`` exactly."""
        return round(self.n_samples * 1_000_000_000 / self.sample_rate)


@dataclass
class CallRecord:
    """Everything one simulated caller observed during one call.

    ``events`` holds the raw server events (already decoded) each wrapped as
    ``{"t_ns": <caller receipt time>, "event": {<server event JSON>}}``.
    Server timestamps inside ``event`` are never comparable with ``t_ns``.
    """

    scenario_id: str
    session_id: str
    caller_voice: str
    level: int | None = None
    #: The network profile the caller ran under, when the run sets one.
    network: str | None = None
    utterances: list[InjectedUtterance] = field(default_factory=list)
    frames: list[ReceivedFrame] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    agent_audio_path: str | None = None
    clinic_state: dict[str, Any] = field(default_factory=dict)
    ended_reason: str = ""
    errors: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.level is not None and self.level < 1:
            msg = f"level must be >= 1 when set (got {self.level})"
            raise ValueError(msg)

    def event_payloads(self, event_type: str) -> list[dict[str, Any]]:
        """The raw ``event`` objects of one type, in caller receipt order."""
        return [
            entry["event"]
            for entry in self.events
            if isinstance(entry.get("event"), dict) and entry["event"].get("type") == event_type
        ]

    def event_times(self, event_type: str) -> list[int]:
        """Caller receipt times of one event type, in order."""
        return [
            int(entry["t_ns"])
            for entry in self.events
            if isinstance(entry.get("event"), dict) and entry["event"].get("type") == event_type
        ]


@dataclass
class RunMeta:
    """Provenance of one eval run, copied into ``summary.json``.

    ``started_at`` is deliberately absent: wall-clock time never takes part in
    a duration (PRD section 5).  ``load_avg`` is recorded so an official run
    under load is recognisable from its results alone.
    ``agent_config_sha256`` fingerprints the agent's effective settings, so two
    runs can be told apart by configuration as well as by commit.
    """

    run_id: str
    git_sha: str
    engines: dict[str, str] = field(default_factory=dict)
    sessions: list[int] = field(default_factory=lambda: [1])
    seed: int = 1234
    load_avg: list[float] = field(default_factory=list)
    transport: str = "livekit"
    suite: str = "full"
    agent_config_sha256: str | None = None


# --- serialization ----------------------------------------------------------


def caller_language(voice: str) -> Literal["en", "fr"]:
    """The language of a call, told by the caller voice: ``ff_``/``fm_`` are French."""
    return "fr" if voice.startswith(("ff_", "fm_")) else "en"


def _utterance_to_json(utterance: InjectedUtterance) -> dict[str, Any]:
    return {
        "index": utterance.index,
        "text": utterance.text,
        "kind": utterance.kind,
        "first_sample_ns": utterance.first_sample_ns,
        "last_sample_ns": utterance.last_sample_ns,
    }


def _frame_columns(frames: list[ReceivedFrame]) -> dict[str, list[Any]]:
    """Frames as columnar arrays (sorted keys keep the layout deterministic)."""
    return {
        "t_ns": [frame.t_ns for frame in frames],
        "rms_dbfs": [frame.rms_dbfs for frame in frames],
        "n_samples": [frame.n_samples for frame in frames],
        "sample_rate": [frame.sample_rate for frame in frames],
    }


def _record_to_dict(record: CallRecord) -> dict[str, Any]:
    return {
        "format": CALL_FORMAT,
        "scenario_id": record.scenario_id,
        "session_id": record.session_id,
        "caller_voice": record.caller_voice,
        "level": record.level,
        "network": record.network,
        "utterances": [_utterance_to_json(item) for item in record.utterances],
        "frames": _frame_columns(record.frames),
        "events": record.events,
        "agent_audio_path": record.agent_audio_path,
        "clinic_state": record.clinic_state,
        "ended_reason": record.ended_reason,
        "errors": list(record.errors),
    }


def _frames_from_json(payload: Any) -> list[ReceivedFrame]:
    if isinstance(payload, dict):
        columns = payload
        times = columns.get("t_ns", [])
        levels = columns.get("rms_dbfs", [])
        counts = columns.get("n_samples", [])
        rates = columns.get("sample_rate", [])
        if not (len(times) == len(levels) == len(counts) == len(rates)):
            msg = "frames columns have different lengths"
            raise ValueError(msg)
        return [
            ReceivedFrame(
                t_ns=int(time),
                rms_dbfs=float(level),
                n_samples=int(count),
                sample_rate=int(rate),
            )
            for time, level, count, rate in zip(times, levels, counts, rates, strict=True)
        ]
    if isinstance(payload, list):
        return [
            ReceivedFrame(
                t_ns=int(frame["t_ns"]),
                rms_dbfs=float(frame["rms_dbfs"]),
                n_samples=int(frame["n_samples"]),
                sample_rate=int(frame["sample_rate"]),
            )
            for frame in payload
        ]
    msg = f"frames must be a column mapping or a list (got {type(payload).__name__})"
    raise ValueError(msg)


def save_call(record: CallRecord, path: Path) -> None:
    """Write ``record`` to ``path`` as deterministic compact JSON.

    The write is atomic (temporary file in the same directory + ``os.replace``),
    so an interrupted run never leaves a half-written record behind.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        _record_to_dict(record),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_call(path: Path) -> CallRecord:
    """Read a record written by :func:`save_call`.

    Raises :class:`ValueError` for a missing/unknown ``format`` marker so a
    stale or unrelated JSON file can never be silently measured.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"{path}: a call record must be a JSON object"
        raise ValueError(msg)
    if data.get("format") != CALL_FORMAT:
        msg = f"{path}: expected format {CALL_FORMAT!r}, got {data.get('format')!r}"
        raise ValueError(msg)
    return CallRecord(
        scenario_id=str(data["scenario_id"]),
        session_id=str(data["session_id"]),
        caller_voice=str(data["caller_voice"]),
        level=None if data.get("level") is None else int(data["level"]),
        network=None if data.get("network") is None else str(data["network"]),
        utterances=[
            InjectedUtterance(
                index=int(item["index"]),
                text=str(item["text"]),
                kind=item["kind"],
                first_sample_ns=int(item["first_sample_ns"]),
                last_sample_ns=int(item["last_sample_ns"]),
            )
            for item in data.get("utterances", [])
        ],
        frames=_frames_from_json(data.get("frames", {})),
        events=[
            {"t_ns": int(entry["t_ns"]), "event": entry["event"]}
            for entry in data.get("events", [])
        ],
        agent_audio_path=data.get("agent_audio_path"),
        clinic_state=dict(data.get("clinic_state") or {}),
        ended_reason=str(data.get("ended_reason", "")),
        errors=[str(error) for error in data.get("errors", [])],
    )


def _call_name(record: CallRecord) -> str:
    """A stable file name: scenario plus session, safe on every filesystem."""
    safe = "".join(char if char.isalnum() or char in "-_." else "_" for char in record.session_id)
    return f"{record.scenario_id}__{safe}.json"


def save_calls(records: list[CallRecord], directory: Path) -> list[Path]:
    """Write every record under ``directory`` (one file each); return the paths."""
    directory = Path(directory)
    paths: list[Path] = []
    for record in sorted(records, key=lambda item: (item.scenario_id, item.session_id)):
        path = directory / _call_name(record)
        save_call(record, path)
        paths.append(path)
    return paths


def load_calls(directory: Path) -> list[CallRecord]:
    """Load every ``*.json`` record under ``directory``, sorted by file name."""
    return [load_call(path) for path in sorted(Path(directory).glob("*.json"))]
