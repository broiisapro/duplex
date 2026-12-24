"""The nine clinic tools exposed to the LLM (PRD FR-1.16).

Every :class:`~duplex.core.types.ToolSpec` here is taught to the model by the
system prompt and routed by :class:`duplex.tools.clinic_client.ClinicClient`.
``end_call`` is handled locally (the session stops the call; no HTTP);
:data:`SLOW_TOOLS` marks the calls the session speaks ``FILLER_TEXT`` before,
because any request to the clinic service may stall past 300 ms.

The JSON schemas are cross-checked against the committed
``schemas/clinic.openapi.json`` in ``tests/tools/test_registry.py``.
"""

from __future__ import annotations

from typing import Final

from duplex.core.types import ToolSpec

__all__ = ["LOCAL_TOOLS", "SLOW_TOOLS", "TOOL_NAMES", "TOOL_SPECS", "tool_names", "tool_specs"]

_DAY = {
    "type": "string",
    "description": "Weekday name ('tuesday') or ISO date ('2026-10-20').",
}

_SERVICE = {
    "type": "string",
    "enum": [
        "initial_assessment",
        "follow_up",
        "sports_massage",
        "vestibular_assessment",
        "acupuncture",
        "therapeutic_massage",
    ],
    "description": "Service id. A follow-up is follow_up, a first visit initial_assessment.",
}

TOOL_SPECS: Final[tuple[ToolSpec, ...]] = (
    ToolSpec(
        name="get_services",
        description=(
            "List the clinic's services (ids, names, durations, prices in CAD) and "
            "its practitioners. Only for a caller who asks what the clinic offers or "
            "what something costs. To book, call find_slots directly."
        ),
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    ToolSpec(
        name="find_slots",
        description=(
            "Find free appointment slots for one service on one day. Returns slot ids "
            "with the practitioner and start time. When the caller named a time, pass "
            "it as time: a free one comes back alone and already proposed, with a "
            "proposal_id and a summary to read back. Otherwise the nearest two do."
        ),
        parameters={
            "type": "object",
            "properties": {
                "service": _SERVICE,
                "day": _DAY,
                "practitioner": {
                    "type": "string",
                    "description": "Optional practitioner id to restrict the search.",
                },
                "time": {
                    "type": "string",
                    "description": (
                        "The start time the caller asked for, in the caller's own words, "
                        "such as 'half past three'. Do not convert it."
                    ),
                },
                "after": {
                    "type": "string",
                    "description": (
                        "Optional: 'morning', 'afternoon' or 'evening', or the earliest "
                        "start time. Not for an exact time."
                    ),
                },
                "moving_booking_id": {
                    "type": "string",
                    "description": (
                        "Only when the caller is moving a booking: the booking_id of the old one."
                    ),
                },
            },
            "required": ["service", "day"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="propose_booking",
        description=(
            "Hold one free slot and return a proposal with a summary the agent must "
            "read back to the caller before confirming."
        ),
        parameters={
            "type": "object",
            "properties": {
                "service": _SERVICE,
                "slot_id": {"type": "string", "description": "Free slot id from find_slots."},
                "caller_name": {
                    "type": "string",
                    "description": "Optional caller name for the booking.",
                },
                "phone": {
                    "type": "string",
                    "description": "Optional callback number; stored, never logged.",
                },
            },
            "required": ["service", "slot_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="confirm_booking",
        description=(
            "Finalise a booking. Only allowed after the caller has heard the "
            "proposal's summary and answered with a clear yes."
        ),
        parameters={
            "type": "object",
            "properties": {
                "proposal_id": {"type": "string", "description": "Id from propose_booking."}
            },
            "required": ["proposal_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="get_booking",
        description="Look up an existing booking (booked or cancelled) by its reference.",
        parameters={
            "type": "object",
            "properties": {
                "booking_id": {"type": "string", "description": "Booking reference, e.g. bk_... ."}
            },
            "required": ["booking_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="propose_cancellation",
        description=(
            "Prepare the cancellation of a booking; returns a proposal with a summary "
            "the agent must read back before confirming."
        ),
        parameters={
            "type": "object",
            "properties": {
                "booking_id": {"type": "string", "description": "Booking reference to cancel."}
            },
            "required": ["booking_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="confirm_cancellation",
        description=(
            "Finalise a cancellation. Only allowed after the caller has heard the "
            "proposal's summary and answered with a clear yes."
        ),
        parameters={
            "type": "object",
            "properties": {
                "booking_id": {"type": "string", "description": "Booking reference to cancel."},
                "proposal_id": {
                    "type": "string",
                    "description": "Id from propose_cancellation.",
                },
            },
            "required": ["booking_id", "proposal_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="clinic_faq",
        description=(
            "Answer an informational question about the clinic: parking, opening "
            "hours, insurance, late arrivals and similar."
        ),
        parameters={
            "type": "object",
            "properties": {
                "q": {"type": "string", "description": "The caller's question, verbatim."}
            },
            "required": ["q"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="end_call",
        description=(
            "Hang up the call. Call it after saying goodbye, or immediately after "
            "the emergency script."
        ),
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    ),
)

#: Tool names in registry order (the frozen FR-1.16 list).
TOOL_NAMES: Final[tuple[str, ...]] = tuple(spec.name for spec in TOOL_SPECS)

#: Tools that never touch the network; the session handles them itself.
LOCAL_TOOLS: Final[frozenset[str]] = frozenset({"end_call"})

#: Tools whose call may take longer than 300 ms, so the session speaks
#: ``FILLER_TEXT`` before invoking them (all HTTP-backed tools: any request to
#: the clinic service can stall under load).
SLOW_TOOLS: Final[frozenset[str]] = frozenset(set(TOOL_NAMES) - LOCAL_TOOLS)


def tool_specs() -> list[ToolSpec]:
    """The tool list handed to the LLM (a fresh list per call)."""
    return list(TOOL_SPECS)


def tool_names() -> tuple[str, ...]:
    """The registered tool names, in order."""
    return TOOL_NAMES
