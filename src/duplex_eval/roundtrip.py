"""Roundtrip audio check: does the agent's audio arrive intelligible and intact?

This is the check ORCHESTRATOR's "what verified means" asks for: it catches
sample-rate and format bugs on the agent's outbound path -- chipmunk audio
(played at the wrong rate), slow audio, clipped or dropped audio.

Three measurements:

* **intelligibility** -- the received agent audio is transcribed with an ASR
  and compared with the text the agent says it played (``agent.text``), via
  :func:`duplex.asr.normalize.normalize_en` and ``jiwer``. WER above 10% fails.
* **duration** -- the received audio's duration is compared with what the server
  played. For the fake engine the TTS cadence is exactly 60 ms per word; for
  loopback real-engine runs the transport's ``played_samples`` is the exact
  server-side reference; over LiveKit each turn is compared with its
  ``heard_ms`` from the session stats: the time from its first to its last
  audible frame, by the same -45 dBFS rule as here. A voice adds silence around
  its words that ``played_ms`` counts and a caller can't hear. The tolerance is
  2%.

* **gaps** -- silence in place of voice inside a turn doesn't change its length,
  so the amount of loud audio is compared as well (``loud_ms``, LiveKit only).
  More than 5% missing fails the turn.

The command prints exactly one summary line::

    ROUNDTRIP: WER <x>% duration_err <y>% PASS|FAIL

and names the offending turn and ratio when it fails.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import jiwer
import numpy as np
from numpy.typing import NDArray

from duplex.asr.normalize import normalize_en
from duplex.core.clock import Clock
from duplex.core.protocols import StreamingASR
from duplex.core.types import Done, LLMEvent, TextDelta
from duplex.schemas.scenario import Scenario
from duplex_eval.records import CallRecord

if TYPE_CHECKING:
    from duplex_eval.synth import CallerSynthesizer

__all__ = [
    "DEFAULT_WER_MAX",
    "DURATION_TOLERANCE",
    "FAKE_TTS_MS_PER_WORD",
    "LOUD_LOSS_MAX",
    "RoundtripReport",
    "TurnAudio",
    "TurnCheck",
    "agent_turns_from_record",
    "duration_error",
    "evaluate",
    "expected_ms_from_words",
    "report_line",
    "run_roundtrip",
    "word_error_rate",
    "wrong_words",
]

#: WER gate (PRD roundtrip check).
DEFAULT_WER_MAX: Final = 0.10
#: Duration gate (PRD roundtrip check).
DURATION_TOLERANCE: Final = 0.02
#: Largest share of a turn's loud audio that may be missing. Good calls with the
#: real models lost up to 3.6 %.
LOUD_LOSS_MAX: Final = 0.05
#: FakeTTS cadence: 60 ms of audio per word.
FAKE_TTS_MS_PER_WORD: Final = 60.0
#: Silence threshold for segmenting the agent's audio into turns.
SILENCE_DBFS: Final = -45.0
#: A silence gap longer than this separates two agent utterances.
TURN_GAP_MS: Final = 300.0
#: A chunk's ``agent.text`` event is emitted after its audio has played. The
#: lead tolerance is small (a chunk cannot meaningfully precede its audio); the
#: trail tolerance covers a real TTS that takes a moment to finish the chunk
#: before the event is sent.
CHUNK_LEAD_MS: Final = 200.0
CHUNK_TRAIL_MS: Final = 1_500.0
AGENT_SAMPLE_RATE: Final = 24_000


@dataclass(frozen=True, slots=True)
class TurnAudio:
    """One agent utterance's received audio plus the text the agent played."""

    pcm: NDArray[np.int16]
    sample_rate: int
    text: str
    turn_id: int | None = None
    start_ns: int = 0
    #: Wall span of the turn's voiced runs, including silence between them.
    #: The server's played duration counts every frame, so duration checks use
    #: this rather than the concatenated voiced PCM.
    span_ms: float | None = None
    #: Part of the text was never played, because the caller spoke over it.
    interrupted: bool = False
    #: Audible audio received, and the server's count of what it sent.
    loud_ms: float | None = None
    sent_loud_ms: float | None = None

    @property
    def duration_ms(self) -> float:
        if self.span_ms is not None:
            return self.span_ms
        return len(self.pcm) * 1000.0 / self.sample_rate


@dataclass(frozen=True, slots=True)
class TurnCheck:
    """One turn's intelligibility and duration result."""

    turn_id: int | None
    reference: str
    hypothesis: str
    wer: float
    received_ms: float
    expected_ms: float | None = None
    duration_error: float | None = None
    ok: bool = True
    reason: str | None = None
    #: Audible audio without the pauses. A gap inside a turn shows only here,
    #: since silence in place of voice doesn't change the turn's length.
    received_loud_ms: float | None = None
    sent_loud_ms: float | None = None


@dataclass(frozen=True, slots=True)
class RoundtripReport:
    """The whole roundtrip result (all turns across all calls)."""

    turns: list[TurnCheck]
    wer: float
    duration_error: float | None
    passed: bool
    notes: list[str] = field(default_factory=list)

    @property
    def failures(self) -> list[TurnCheck]:
        return [turn for turn in self.turns if not turn.ok]

    def line(self) -> str:
        """The one-line summary the command prints."""
        duration = "n/a" if self.duration_error is None else f"{self.duration_error * 100:.1f}%"
        state = "PASS" if self.passed else "FAIL"
        return f"ROUNDTRIP: WER {self.wer * 100:.1f}% duration_err {duration} {state}"

    def table(self) -> list[str]:
        """What was sent and heard, in ms, for every turn with a reference."""
        rows = [
            f"{'turn':>4} {'sent':>8} {'heard':>8} {'diff':>7} {'error':>7} "
            f"{'loud sent':>10} {'heard':>6} {'error':>7}"
        ]
        for turn in self.turns:
            if turn.expected_ms is None or turn.duration_error is None:
                continue
            name = "-" if turn.turn_id is None else str(turn.turn_id)
            sent, got = turn.sent_loud_ms, turn.received_loud_ms
            loud = ""
            if sent and got is not None:
                loud = f"{sent:>10.0f} {got:>6.0f} {(got - sent) / sent:>+7.1%}"
            rows.append(
                f"{name:>4} {turn.expected_ms:>8.0f} {turn.received_ms:>8.0f} "
                f"{turn.received_ms - turn.expected_ms:>+7.0f} {turn.duration_error:>+7.1%} {loud}"
            )
        return rows if len(rows) > 1 else []

    def word_lines(self) -> list[str]:
        """The wrong words of every turn that has any."""
        return [
            f"turn {turn.turn_id}: {'; '.join(words)}"
            for turn in self.turns
            if (words := wrong_words(turn.reference, turn.hypothesis))
        ]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word error rate after :func:`normalize_en`; 0 for two empty strings."""
    ref = normalize_en(reference).strip()
    hyp = normalize_en(hypothesis).strip()
    if not ref and not hyp:
        return 0.0
    if not ref:
        return 1.0
    try:
        return float(jiwer.wer(ref, hyp))
    except ValueError:  # pragma: no cover - jiwer edge case
        return 1.0


def wrong_words(reference: str, hypothesis: str) -> list[str]:
    """The differences behind :func:`word_error_rate`, as readable phrases."""
    said = normalize_en(reference).split()
    got = normalize_en(hypothesis).split()
    found: list[str] = []
    for tag, a, b, c, d in SequenceMatcher(None, said, got, autojunk=False).get_opcodes():
        before, after = " ".join(said[a:b]), " ".join(got[c:d])
        if tag == "replace":
            found.append(f"'{before}' heard as '{after}'")
        elif tag == "delete":
            found.append(f"'{before}' not heard")
        elif tag == "insert":
            found.append(f"'{after}' heard, never said")
    return found


def duration_error(expected_ms: float, received_samples: int, sample_rate: int) -> float:
    """Signed relative duration error: ``(received - expected) / expected``."""
    if expected_ms <= 0:
        msg = f"expected duration must be positive (got {expected_ms})"
        raise ValueError(msg)
    if sample_rate <= 0:
        msg = f"sample rate must be positive (got {sample_rate})"
        raise ValueError(msg)
    received_ms = received_samples * 1000.0 / sample_rate
    return (received_ms - expected_ms) / expected_ms


def expected_ms_from_words(text: str, *, ms_per_word: float = FAKE_TTS_MS_PER_WORD) -> float:
    """Server-side duration for the fake TTS: 60 ms per word."""
    return len(text.split()) * ms_per_word


def agent_turns_from_record(
    record: CallRecord,
    agent_pcm: NDArray[np.int16],
    *,
    sample_rate: int = AGENT_SAMPLE_RATE,
    silence_dbfs: float = SILENCE_DBFS,
    gap_ms: float = TURN_GAP_MS,
) -> list[TurnAudio]:
    """Segment one call's received audio into agent turns.

    Frames are concatenated in receipt order (``agent_pcm`` is that
    concatenation). A voiced run ends at the last frame before at least
    ``gap_ms`` of silence. Runs are then grouped by the server's ``turn_id``:
    a chunk's ``agent.text`` event is emitted *after* its audio has played, so
    the first chunk event at or after a run's end identifies the turn, and runs
    of the same turn (a sentence pause, a filler and its answer) are merged.
    Without chunk events the run's text falls back to a time-window match.
    """
    frames = list(record.frames)
    if not frames:
        return []
    gap_ns = int(gap_ms * 1_000_000)
    lead_ns = int(CHUNK_LEAD_MS * 1_000_000)
    chunk_times = sorted(
        (
            int(entry["t_ns"]),
            entry["event"],
        )
        for entry in record.events
        if isinstance(entry.get("event"), dict) and entry["event"].get("type") == "agent.text"
    )

    runs: list[tuple[int, int, int, int]] = []
    offset = 0
    start_sample: int | None = None
    start_ns = 0
    end_sample = 0
    end_ns = 0
    previous_end_ns = 0
    for frame in frames:
        length = frame.n_samples
        if frame.rms_dbfs > silence_dbfs:
            if start_sample is None:
                start_sample = offset
                start_ns = frame.t_ns
            end_sample = offset + length
            end_ns = frame.t_ns + round(length * 1_000_000_000 / frame.sample_rate)
            previous_end_ns = end_ns
        elif start_sample is not None and frame.t_ns - previous_end_ns >= gap_ns:
            runs.append((start_sample, end_sample, start_ns, end_ns))
            start_sample = None
        offset += length
    if start_sample is not None:
        runs.append((start_sample, end_sample, start_ns, end_ns))

    groups: list[tuple[int | None, list[tuple[int, int, int, int]]]] = []
    for run in runs:
        turn_id: int | None = None
        for chunk_ns, payload in chunk_times:
            if chunk_ns >= run[3] - lead_ns and isinstance(payload.get("turn_id"), int):
                turn_id = int(payload["turn_id"])
                break
        if groups and turn_id is not None and groups[-1][0] == turn_id:
            groups[-1][1].append(run)
        else:
            groups.append((turn_id, [run]))

    turns: list[TurnAudio] = []
    for turn_id, group_runs in groups:
        pieces = [
            np.asarray(agent_pcm[start:end], dtype=np.int16)
            for start, end, _s_ns, _e_ns in group_runs
        ]
        pcm = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int16)
        if turn_id is not None:
            chunks = [
                payload for _chunk_ns, payload in chunk_times if payload.get("turn_id") == turn_id
            ]
        else:
            chunks = [
                payload
                for chunk_ns, payload in chunk_times
                if group_runs[0][2] - lead_ns
                <= chunk_ns
                <= group_runs[-1][3] + int(CHUNK_TRAIL_MS * 1_000_000)
            ]
        texts = [str(payload.get("text", "")) for payload in chunks]
        turns.append(
            TurnAudio(
                pcm=pcm,
                sample_rate=sample_rate,
                text=" ".join(text.strip() for text in texts if text.strip()).strip(),
                turn_id=turn_id,
                start_ns=group_runs[0][2],
                span_ms=(group_runs[-1][3] - group_runs[0][2]) / 1_000_000.0,
                interrupted=any(payload.get("played") is False for payload in chunks),
                loud_ms=sum(
                    frame.n_samples * 1000.0 / frame.sample_rate
                    for frame in frames
                    if frame.rms_dbfs > silence_dbfs
                    and any(s_ns <= frame.t_ns < e_ns for _s, _e, s_ns, e_ns in group_runs)
                ),
            )
        )
    return turns


def _unheard_turn(record: CallRecord, turn_id: int, sample_rate: int) -> TurnAudio:
    """A turn the server played and the caller got no sound of."""
    chunks = [
        entry["event"]
        for entry in record.events
        if entry["event"].get("type") == "agent.text" and entry["event"].get("turn_id") == turn_id
    ]
    return TurnAudio(
        pcm=np.empty(0, dtype=np.int16),
        sample_rate=sample_rate,
        text=" ".join(str(chunk.get("text", "")).strip() for chunk in chunks).strip(),
        turn_id=turn_id,
        interrupted=any(chunk.get("played") is False for chunk in chunks),
    )


async def evaluate(
    turns: Sequence[TurnAudio],
    *,
    asr: StreamingASR | None = None,
    hypotheses: Sequence[str] | None = None,
    expected_ms: Sequence[float | None] | None = None,
    expected_total_ms: float | None = None,
    received_total_ms: float | None = None,
    wer_max: float = DEFAULT_WER_MAX,
    tolerance: float = DURATION_TOLERANCE,
    notes: Sequence[str] | None = None,
) -> RoundtripReport:
    """Measure every turn and build the report.

    ``hypotheses`` bypasses the ASR (used for fake-engine plumbing checks and
    synthetic tests); otherwise ``asr`` transcribes each turn's audio.
    ``expected_ms`` is per turn, and the total then covers the turns that have
    one. ``expected_total_ms`` and ``received_total_ms`` are for loopback calls
    with real engines, where only the whole call's duration is known.

    The report passes only when the length was measured, every measured turn is
    within ``tolerance`` and so is the total: a long turn can't make up for a
    short one. No turn may miss more than :data:`LOUD_LOSS_MAX` of its loud
    audio either. Interrupted turns are left out, because their text and length
    don't say what the caller should have heard.
    """
    if hypotheses is not None and len(hypotheses) != len(turns):
        msg = f"need one hypothesis per turn ({len(turns)} turns, {len(hypotheses)} hypotheses)"
        raise ValueError(msg)
    if expected_ms is not None and len(expected_ms) != len(turns):
        msg = f"need one expected duration per turn ({len(turns)} turns, {len(expected_ms)} values)"
        raise ValueError(msg)
    from duplex_eval.personas import PersonaHearing

    hearing = PersonaHearing(asr) if asr is not None else None
    checks: list[TurnCheck] = []
    references: list[str] = []
    measured: list[str] = []
    lengths_ok = True
    gaps_ok = True
    received_total = 0.0
    expected_total = 0.0
    all_notes = list(notes or [])
    for index, turn in enumerate(turns):
        if turn.interrupted:
            all_notes.append(f"turn {turn.turn_id} was interrupted; not checked")
            continue
        if hypotheses is not None:
            hypothesis = hypotheses[index]
        elif turn.pcm.size == 0:
            hypothesis = ""
        elif hearing is not None:
            hypothesis = await hearing.transcribe(turn.pcm, turn.sample_rate)
        else:
            hypothesis = turn.text
        expected = expected_ms[index] if expected_ms is not None else None
        error = (
            (turn.duration_ms - expected) / expected
            if expected is not None and expected > 0
            else None
        )
        wer = word_error_rate(turn.text, hypothesis)
        reasons: list[str] = []
        length_ok = error is None or abs(error) <= tolerance
        lengths_ok = lengths_ok and length_ok
        if wer > wer_max:
            reasons.append(f"WER {wer * 100:.1f}%")
        if error is not None and not length_ok:
            reasons.append(f"duration off by {error * 100:+.1f}%")
        if turn.sent_loud_ms and turn.loud_ms is not None:
            lost = (turn.sent_loud_ms - turn.loud_ms) / turn.sent_loud_ms
            if lost > LOUD_LOSS_MAX:
                gaps_ok = False
                reasons.append(f"{lost * 100:.1f}% of the loud audio is missing")
        checks.append(
            TurnCheck(
                turn_id=turn.turn_id,
                reference=turn.text,
                hypothesis=hypothesis,
                wer=wer,
                received_ms=turn.duration_ms,
                expected_ms=expected,
                duration_error=error,
                ok=not reasons,
                reason="; ".join(reasons) or None,
                received_loud_ms=turn.loud_ms,
                sent_loud_ms=turn.sent_loud_ms,
            )
        )
        references.append(turn.text)
        measured.append(hypothesis)
        if expected is not None:
            received_total += turn.duration_ms
            expected_total += expected
    overall_wer = word_error_rate(" ".join(references), " ".join(measured))
    if received_total_ms is not None:
        received_total = received_total_ms
    if expected_total > 0:
        aggregate_error: float | None = (received_total - expected_total) / expected_total
    elif expected_total_ms and received_total_ms is not None:
        aggregate_error = (received_total - expected_total_ms) / expected_total_ms
    else:
        aggregate_error = None
    passed = (
        overall_wer <= wer_max
        and lengths_ok
        and gaps_ok
        and aggregate_error is not None
        and abs(aggregate_error) <= tolerance
    )
    if aggregate_error is None:
        all_notes.append("duration not measured: no server-side reference for this profile")
    return RoundtripReport(
        turns=checks,
        wer=overall_wer,
        duration_error=aggregate_error,
        passed=passed,
        notes=all_notes,
    )


def report_line(report: RoundtripReport) -> str:
    """Public alias of :meth:`RoundtripReport.line` (for scripts)."""
    return report.line()


def trace_turn_durations(
    session_id: str, *, runs_dir: str | Path | None = None
) -> dict[int, float]:
    """Per-turn played audio durations from the local server trace, in ms.

    ``duplex serve`` writes ``runs/<session_id>/trace.v1.json`` with the
    monotonic marks of every turn. ``playback_done - first_frame_out`` is the
    exact server-side duration of that turn's played audio, including any
    inter-chunk gaps, which is the reference the 2% duration gate needs.
    Missing traces (a server on another machine, a disabled tracer) return an
    empty mapping; the caller falls back to the session stats.
    """
    root = (
        Path(runs_dir) if runs_dir is not None else Path(os.environ.get("DUPLEX_RUNS_DIR", "runs"))
    )
    path = root / session_id / "trace.v1.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    durations: dict[int, float] = {}
    for turn in payload.get("turns", []):
        marks = turn.get("t") or {}
        start = marks.get("first_frame_out")
        end = marks.get("playback_done")
        turn_id = turn.get("turn_id")
        if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end >= start:
            durations[int(turn_id)] = (end - start) / 1_000_000.0
    return durations


# --- running the check ------------------------------------------------------


ROUNDTRIP_TEXT: Final = "What are your opening hours?"
ROUNDTRIP_REPLY: Final = (
    "We are open from nine in the morning until one in the afternoon on Saturdays."
)


def roundtrip_scenario() -> Scenario:
    """The short one-turn scenario the command runs (and repeats)."""
    return Scenario.model_validate(
        {
            "id": "roundtrip_hours",
            "family": "faq",
            "caller_voice": "am_adam",
            "max_turns": 3,
            "turns": [{"say": ROUNDTRIP_TEXT, "after_agent_silence_ms": 800}],
        }
    )


async def run_roundtrip(
    *,
    transport: Literal["livekit", "loopback"] = "loopback",
    engines: Literal["real", "fake"] = "fake",
    n: int = 5,
    agent_url: str | None = None,
    clinic_url: str | None = None,
    out_dir: Path | None = None,
    synth: CallerSynthesizer | None = None,
    asr: StreamingASR | None = None,
    clock: Clock | None = None,
) -> RoundtripReport:
    """Run ``n`` short calls and check the received agent audio.

    Loopback fake runs use the deterministic fake engines and FakeTTS's exact
    60 ms/word cadence as the server-side duration. Loopback real runs use the
    transport's ``played_samples`` for the whole-call duration. LiveKit real
    runs compare each turn with the audio the server played for it (session
    stats, or the local trace of a server without them). Without either the
    duration is not measured, and the check fails.

    ``clock`` times the loopback calls; the default is the real clock.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1 (got {n})")
    if synth is None:
        synth = _default_synth(engines, transport)
    scenario = roundtrip_scenario()
    turns: list[TurnAudio] = []
    expected: list[float | None] = []
    notes: list[str] = []
    total_expected_ms: float | None = None
    received_total_ms = 0.0
    if transport == "loopback":
        from duplex.core.clock import MonotonicClock
        from duplex.testing.fakes import ScriptedProvider
        from duplex_eval.loopback_caller import LoopbackCaller, LoopbackEngines, fake_engines_for

        engine_factory: Callable[[Scenario], LoopbackEngines] | None = None
        if engines == "fake":
            scripts: list[list[LLMEvent]] = [
                [TextDelta(text=ROUNDTRIP_REPLY), Done(usage={}, finish_reason="stop")]
            ]

            def engine_factory(item: Scenario) -> LoopbackEngines:
                return fake_engines_for(item, llm=ScriptedProvider(scripts))

        real_engines = None
        if engines == "real":
            from duplex.agent.factory import load_engines
            from duplex.core.config import Settings

            # Load once for both calls: the models are warmed here, and a cold
            # load per call would outlast the driver's readiness grace.
            real_engines = await load_engines(Settings.from_env(), "real")
        try:
            loop_caller = LoopbackCaller(
                clock or MonotonicClock(),
                engines_factory=engine_factory,
                engine_profile=engines,
                real_engines=real_engines,
            )
            played_total = 0
            for index in range(n):
                call = await loop_caller.run_call(
                    scenario, synth, timeout_s=60.0, session_id=f"roundtrip-{index}"
                )
                if engines == "fake":
                    for utterance in call.outcome.agent_utterances:
                        if utterance.pcm.size == 0 or not utterance.text.strip():
                            continue
                        turns.append(
                            TurnAudio(
                                pcm=utterance.pcm,
                                sample_rate=24000,
                                text=utterance.text,
                                start_ns=utterance.start_ns,
                            )
                        )
                        expected.append(expected_ms_from_words(utterance.text))
                else:
                    for turn in agent_turns_from_record(call.record, call.outcome.agent_pcm):
                        if turn.pcm.size == 0 or not turn.text.strip():
                            continue
                        turns.append(turn)
                        expected.append(None)
                played_total += call.played_samples
                received_total_ms += call.outcome.agent_pcm.size * 1000.0 / 24000
            if engines == "real":
                total_expected_ms = played_total * 1000.0 / 24000
                notes.append("duration reference: loopback transport played_samples")
            else:
                notes.append("ASR not consulted in fake-engine mode; WER is a plumbing check")
        finally:
            if real_engines is not None:
                await real_engines.aclose()
    else:
        from duplex_eval.caller import LiveKitCaller
        from duplex_eval.runner import DEFAULT_AGENT_URL, fetch_session_stats

        target_url = agent_url or DEFAULT_AGENT_URL
        live_caller = LiveKitCaller(
            target_url, clinic_base_url=clinic_url, eval_scripts=engines == "fake"
        )
        base = Path(out_dir or "evals/results/roundtrip") / "audio"
        base.mkdir(parents=True, exist_ok=True)
        stats_error: str | None = None
        references: set[str] = set()
        for index in range(n):
            path = base / f"agent_{index}.wav"
            record = await live_caller.run(
                scenario,
                synth,
                agent_audio_path=path,
                timeout_s=60.0,
                tail_silence_ms=6_000.0,
            )
            stats, error = await fetch_session_stats(target_url, record.session_id)
            stats_error = error or stats_error
            if not path.is_file():
                notes.append(f"call {index}: no agent audio received")
                continue
            import soundfile as sf

            pcm, rate = sf.read(str(path), dtype="int16", always_2d=False)
            played = stats.played_ms_by_turn if stats is not None else {}
            if stats is not None and stats.heard_ms_by_turn:
                played = stats.heard_ms_by_turn
                references.add("audio audible per turn (GET /api/sessions/{id}/stats)")
            elif played:
                references.add("audio played per turn (GET /api/sessions/{id}/stats)")
            elif engines == "real":
                # The server writes the trace during teardown, just after the
                # caller disconnects; give it a moment before falling back.
                for _attempt in range(3):
                    played = trace_turn_durations(record.session_id)
                    if played:
                        references.add("server trace playback_done - first_frame_out per turn")
                        break
                    await asyncio.sleep(1.0)
            call_turns = agent_turns_from_record(record, np.asarray(pcm), sample_rate=rate)
            heard = {turn.turn_id for turn in call_turns}
            for turn_id, played_ms in played.items():
                if played_ms > 0 and turn_id not in heard:
                    turns.append(_unheard_turn(record, turn_id, rate))
                    expected.append(played_ms)
            caller_speech_ns = min(
                (utterance.first_sample_ns for utterance in record.utterances),
                default=None,
            )
            sent_loud = stats.loud_ms_by_turn if stats is not None else {}
            for turn in call_turns:
                opening = caller_speech_ns is not None and turn.start_ns < caller_speech_ns
                known = turn.turn_id is not None and not opening
                loud_ms = sent_loud.get(turn.turn_id or 0) if known else None
                turns.append(replace(turn, sent_loud_ms=loud_ms))
                if opening:
                    # The disclosure starts as soon as the server session
                    # exists; the caller may miss its first milliseconds while
                    # joining. Its WER is still checked, its duration and its
                    # loud audio are not.
                    notes.append(
                        "opening turn skipped for duration and gaps: it can start before the "
                        "caller's subscription completes"
                    )
                    expected.append(None)
                elif engines == "fake":
                    expected.append(expected_ms_from_words(turn.text))
                elif turn.turn_id is not None and turn.turn_id in played:
                    expected.append(played[turn.turn_id])
                else:
                    expected.append(None)
        if engines == "real":
            notes.extend(f"duration reference: {reference}" for reference in sorted(references))
            if not references:
                notes.append(f"duration not measured: {stats_error or 'no server stats'}")
        else:
            notes.append("ASR not consulted in fake-engine mode; WER is a plumbing check")

    if not turns:
        return RoundtripReport(
            turns=[],
            wer=1.0,
            duration_error=None,
            passed=False,
            notes=[*notes, "no agent audio was received"],
        )
    if engines == "fake":
        return await evaluate(
            turns,
            hypotheses=[turn.text for turn in turns],
            expected_ms=expected,
            expected_total_ms=total_expected_ms,
            received_total_ms=received_total_ms if received_total_ms else None,
            notes=notes,
        )
    if asr is None:
        from duplex.asr.parakeet import ParakeetASR

        asr = ParakeetASR()
    return await evaluate(
        turns,
        asr=asr,
        expected_ms=expected,
        expected_total_ms=total_expected_ms,
        received_total_ms=received_total_ms if received_total_ms else None,
        notes=notes,
    )


def _default_synth(engines: str, transport: str) -> CallerSynthesizer:
    from duplex_eval.synth import CallerSynth, FakeCallerSynth

    if transport == "livekit":
        from duplex_eval.cli.synth_cache import DEFAULT_EXPORT

        if (DEFAULT_EXPORT / "manifest.json").is_file():
            return CallerSynth(None, Path(".cache/duplex-eval/synth"), export_dir=DEFAULT_EXPORT)
    if engines == "real":
        from duplex.tts.kokoro_mlx import KokoroTTS

        return CallerSynth(KokoroTTS(), Path(".cache/duplex-eval/synth"))
    return FakeCallerSynth()
