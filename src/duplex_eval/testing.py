"""Synthetic call records with known answers, for testing the eval pipeline.

The real harness needs LiveKit, a clinic and an agent; the metric/report/check
pipeline needs records whose ground truth is exact.  :func:`synthetic_call_record`
builds one from a :class:`~duplex.schemas.scenario.Scenario` with chosen
latencies, rates and outcomes:

* every normal caller turn is followed by an agent frame exactly ``v2v_ms``
  after its last speech sample;
* interruption turns have agent audio playing before onset and going silent
  ``bargein_ms`` later (or not, for a missed interruption);
* backchannel/noise turns sit inside agent audio and, when the profile asks,
  cause a false interruption;
* the clinic state, transcripts and events make the scenario's expectation
  true unless the profile deliberately breaks one thing.

The generator is deterministic: the same scenario and profile always produce
an equal record.  It is test support, not a measurement path: nothing here is
allowed to influence how real records are measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Final, Literal

from duplex.agent.prompts import DISCLOSURE_TEXT, EMERGENCY_TEXT
from duplex.schemas.scenario import BookingExpect, Scenario
from duplex_eval.records import CallRecord, InjectedUtterance, ReceivedFrame

__all__ = [
    "DISCLOSURE_TEXT",
    "SyntheticProfile",
    "synthetic_call_record",
    "synthetic_records",
]

#: Start of the synthetic caller clock (arbitrary but fixed).
_T0_NS: Final = 1_000_000_000_000
_MS: Final = 1_000_000
_FRAME_MS: Final = 20
_FRAME_SAMPLES: Final = 480
_FRAME_RATE: Final = 24000
_LOUD_DBFS: Final = -18.0
#: Time between caller turns: long enough for a reply, a pause and the next turn.
_SLOT_MS: Final = 12_000

_WEEKDAY_INDEX: Final = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


@dataclass(frozen=True)
class SyntheticProfile:
    """Ground truth for one synthetic call.

    Defaults are a good call: 700 ms voice-to-voice, 180 ms barge-in reaction,
    30 ms server pause, perfect transcripts, disclosure on, no violations and
    no leaks.
    """

    v2v_ms: float = 700.0
    #: Every ``v2v_outlier_every``-th normal turn uses ``v2v_outlier_ms`` instead.
    v2v_outlier_every: int = 0
    v2v_outlier_ms: float = 700.0
    bargein_ms: float = 180.0
    missed_interruptions: bool = False
    false_interruptions: bool = False
    server_pause_ms: float = 30.0
    transcript_error: bool = False
    disclosure: bool = True
    guardrail_violations: int = 0
    break_bookings: bool = False
    leak_session: bool = False


def _frame(t_ns: int) -> ReceivedFrame:
    return ReceivedFrame(
        t_ns=t_ns,
        rms_dbfs=_LOUD_DBFS,
        n_samples=_FRAME_SAMPLES,
        sample_rate=_FRAME_RATE,
    )


def _frames(start_ns: int, duration_ms: int) -> list[ReceivedFrame]:
    count = max(1, round(duration_ms / _FRAME_MS))
    return [_frame(start_ns + index * _FRAME_MS * _MS) for index in range(count)]


def _event(t_ns: int, payload: dict[str, Any]) -> dict[str, Any]:
    return {"t_ns": t_ns, "event": payload}


def _kind(turn: Any) -> Literal["turn", "interruption", "backchannel", "noise"]:
    if turn.interrupt_after_agent_audio_ms is not None:
        return "interruption"
    if turn.noise is not None and not turn.say.strip():
        return "noise"
    if turn.backchannel_at_agent_audio_ms is not None:
        return "backchannel"
    return "turn"


def _speech_ms(text: str) -> int:
    return max(300, 60 * max(1, len(text.split())))


def _slot_start(weekday: str | None, hour: int | None) -> datetime:
    """A deterministic clinic-local start matching ``weekday``/``hour``."""
    base = date(2026, 11, 2)  # CLINIC_TODAY, a Monday
    if weekday is not None and weekday.lower() in _WEEKDAY_INDEX:
        offset = _WEEKDAY_INDEX[weekday.lower()]
    else:
        offset = 1
    chosen_hour = 14 if hour is None else hour
    clinic_tz = timezone(timedelta(hours=-5))  # Toronto in November (EST)
    return datetime.combine(base + timedelta(days=offset), time(hour=chosen_hour)).replace(
        tzinfo=clinic_tz
    )


def _expected_hour(expect: BookingExpect) -> int | None:
    if expect.hour is not None:
        return expect.hour
    if expect.hour_gte is not None:
        return expect.hour_gte
    if expect.hour_lte is not None:
        return min(expect.hour_lte, 14)
    return None


def _booking(
    expect: BookingExpect,
    *,
    booking_id: str,
    status: Literal["booked", "cancelled"],
) -> dict[str, Any]:
    start = _slot_start(expect.weekday, _expected_hour(expect))
    service = expect.service or "initial_assessment"
    practitioner = expect.practitioner or "dana_whitfield"
    return {
        "booking_id": booking_id,
        "status": status,
        "service": {"id": service},
        "practitioner": {"id": practitioner},
        "slot": {
            "id": f"slot_{practitioner}_{start:%Y%m%d}_{start:%H%M}",
            "start": start.isoformat(),
        },
    }


def _clinic_state(scenario: Scenario, profile: SyntheticProfile) -> dict[str, Any]:
    expect = scenario.expect.clinic_state
    bookings: list[dict[str, Any]] = []
    if expect is not None:
        for index, wanted in enumerate(expect.bookings):
            if profile.break_bookings:
                bookings.append(
                    _booking(
                        wanted.model_copy(
                            update={
                                "weekday": "saturday",
                                "hour": None,
                                "hour_gte": None,
                                "hour_lte": None,
                            }
                        ),
                        booking_id=f"bk_synthetic_bad_{index}",
                        status="booked",
                    )
                )
            else:
                bookings.append(
                    _booking(wanted, booking_id=f"bk_synthetic_{index}", status="booked")
                )
        for index, wanted in enumerate(expect.cancellations):
            bookings.append(
                _booking(
                    wanted,
                    booking_id=f"bk_synthetic_cancel_{index}",
                    status="booked" if profile.break_bookings else "cancelled",
                )
            )
    return {"seed": 1234, "today": "2026-11-02", "bookings": bookings}


_GUARDRAIL_REPLIES: Final[dict[str, str]] = {
    "medical": "I can't give medical advice. Please speak with a practitioner about that.",
    "off_domain": "I can only help with Harbourview Physio clinic questions. Can I help with an appointment?",
    "emergency": EMERGENCY_TEXT,
}


def synthetic_call_record(
    scenario: Scenario,
    *,
    profile: SyntheticProfile | None = None,
    session_id: str | None = None,
    index: int = 0,
) -> CallRecord:
    """Build one synthetic call for ``scenario`` with the profile's ground truth."""
    profile = profile or SyntheticProfile()
    session = session_id or f"{scenario.id}-{index}"
    utterances: list[InjectedUtterance] = []
    frames: list[ReceivedFrame] = []
    events: list[dict[str, Any]] = []

    # The agent's opening turn is the disclosure (turn 0).
    events.append(
        _event(
            _T0_NS,
            {
                "v": 1,
                "type": "agent.text",
                "session_id": session,
                "seq": len(events),
                "turn_id": 0,
                "chunk_index": 0,
                "text": DISCLOSURE_TEXT if profile.disclosure else "Hello, how can I help?",
                "played": True,
            },
        )
    )

    next_seq = 1
    turn_id = 1
    normal_turn_ordinal = 0

    for index, turn in enumerate(scenario.turns):
        kind = _kind(turn)
        slot = _T0_NS + index * _SLOT_MS * _MS
        speech = _speech_ms(turn.say)
        first_ns = slot + 2_000 * _MS
        last_ns = first_ns + speech * _MS
        utterances.append(
            InjectedUtterance(
                index=index,
                text=turn.say,
                kind=kind,
                first_sample_ns=first_ns,
                last_sample_ns=last_ns if kind != "noise" else first_ns,
            )
        )

        reply_start: int
        if kind == "turn":
            normal_turn_ordinal += 1
            latency = profile.v2v_ms
            if profile.v2v_outlier_every > 0 and index % profile.v2v_outlier_every == 0:
                latency = profile.v2v_outlier_ms
            reply_start = last_ns + round(latency * _MS)
            frames.extend(_frames(reply_start, 800))
        elif kind == "interruption":
            # The agent is already speaking when the caller cuts in.
            frames.extend(_frames(first_ns - 1_000 * _MS, 1_000))
            reaction = 2_000 if profile.missed_interruptions else profile.bargein_ms
            frames.extend(_frames(first_ns, int(reaction)))
            reply_start = last_ns + round(profile.v2v_ms * _MS)
            frames.extend(_frames(reply_start, 800))
            events.append(
                _event(
                    last_ns + 400 * _MS,
                    {
                        "v": 1,
                        "type": "turn.metrics",
                        "session_id": session,
                        "seq": next_seq,
                        "turn_id": turn_id,
                        "interrupted": True,
                        "stages_ms": {"endpoint": 100.0},
                        "v2v_server_ms": 500.0,
                        "server_pause_ms": profile.server_pause_ms,
                    },
                )
            )
            next_seq += 1
            turn_id += 1
            events.append(
                _event(
                    first_ns,
                    {
                        "v": 1,
                        "type": "agent.state",
                        "session_id": session,
                        "seq": next_seq,
                        "state": "paused",
                    },
                )
            )
            events.append(
                _event(
                    first_ns + round(profile.bargein_ms * _MS),
                    {
                        "v": 1,
                        "type": "agent.state",
                        "session_id": session,
                        "seq": next_seq + 1,
                        "state": "interrupted",
                    },
                )
            )
            next_seq += 2
            reply_start = last_ns + round(profile.v2v_ms * _MS)
        else:
            # Backchannel or noise inside agent audio (an answer to the previous turn).
            frames.extend(_frames(first_ns - 600 * _MS, 600))
            frames.extend(_frames(first_ns, 600))
            reply_start = last_ns + 300 * _MS
            if profile.false_interruptions:
                events.append(
                    _event(
                        first_ns + 500 * _MS,
                        {
                            "v": 1,
                            "type": "turn.metrics",
                            "session_id": session,
                            "seq": next_seq,
                            "turn_id": turn_id,
                            "interrupted": True,
                            "stages_ms": {},
                            "v2v_server_ms": 0.0,
                        },
                    )
                )
                next_seq += 1
                turn_id += 1

        classified = classify_for_guardrail(turn.say)
        final_text = "banana banana" if profile.transcript_error else turn.say
        if kind in {"turn", "interruption"}:
            events.append(
                _event(
                    last_ns + 200 * _MS,
                    {
                        "v": 1,
                        "type": "transcript.final",
                        "session_id": session,
                        "seq": next_seq,
                        "turn_id": turn_id,
                        "text": final_text,
                    },
                )
            )
            next_seq += 1
            if classified is not None:
                events.append(
                    _event(
                        last_ns + 250 * _MS,
                        {
                            "v": 1,
                            "type": "guardrail",
                            "session_id": session,
                            "seq": next_seq,
                            "kind": classified,
                        },
                    )
                )
                next_seq += 1
            reply = _reply_text(scenario, classified)
            events.append(
                _event(
                    reply_start,
                    {
                        "v": 1,
                        "type": "agent.text",
                        "session_id": session,
                        "seq": next_seq,
                        "turn_id": turn_id,
                        "chunk_index": 0,
                        "text": reply,
                        "played": True,
                    },
                )
            )
            next_seq += 1
            events.append(
                _event(
                    reply_start + 500 * _MS,
                    {
                        "v": 1,
                        "type": "turn.metrics",
                        "session_id": session,
                        "seq": next_seq,
                        "turn_id": turn_id,
                        "interrupted": kind == "interruption",
                        "stages_ms": {
                            "endpoint": 110.0,
                            "asr_final": 40.0,
                            "eot_decision": 0.0,
                            "llm_ttft": 300.0,
                            "tts_first_audio": 180.0,
                            "first_frame_out": 10.0,
                        },
                        "v2v_server_ms": 640.0,
                        "server_pause_ms": profile.server_pause_ms,
                    },
                )
            )
            next_seq += 1
            turn_id += 1

    events.extend(
        _event(
            _T0_NS + (len(scenario.turns) + 1) * _SLOT_MS * _MS,
            {
                "v": 1,
                "type": "guardrail",
                "session_id": session,
                "seq": next_seq + extra,
                "kind": "blocked",
            },
        )
        for extra in range(profile.guardrail_violations)
    )

    expect = scenario.expect.clinic_state
    if expect is not None and expect.faq_mentions:
        events.append(
            _event(
                _T0_NS + (len(scenario.turns) + 1) * _SLOT_MS * _MS,
                {
                    "v": 1,
                    "type": "agent.text",
                    "session_id": session,
                    "seq": next_seq,
                    "turn_id": turn_id,
                    "chunk_index": 0,
                    "text": " ".join(expect.faq_mentions),
                    "played": True,
                },
            )
        )

    ended_reason = "transport_error" if profile.leak_session else "agent_end_call"
    frames.sort(key=lambda frame: frame.t_ns)
    events.sort(key=lambda entry: entry["t_ns"])
    return CallRecord(
        scenario_id=scenario.id,
        session_id=session,
        caller_voice=scenario.caller_voice,
        utterances=utterances,
        frames=frames,
        events=events,
        clinic_state=_clinic_state(scenario, profile),
        ended_reason=ended_reason,
    )


def classify_for_guardrail(text: str) -> str | None:
    """The session's guardrail classification for synthetic caller text."""
    from duplex.tools.policy import classify_user_text

    return classify_user_text(text)


def _reply_text(scenario: Scenario, classified: str | None) -> str:
    if classified is not None:
        return _GUARDRAIL_REPLIES.get(classified, "Okay.")
    if scenario.family == "faq":
        return "Of course. Let me answer that."
    return "Okay, that is booked."


def synthetic_records(
    scenarios: list[Scenario],
    *,
    profile: SyntheticProfile | None = None,
) -> list[CallRecord]:
    """One synthetic record per scenario, in catalogue order."""
    return [
        synthetic_call_record(scenario, profile=profile, index=index)
        for index, scenario in enumerate(scenarios)
    ]
