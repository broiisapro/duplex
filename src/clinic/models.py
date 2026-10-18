"""Domain models for the Harbourview Physio mock clinic (fictional demo clinic).

Harbourview Physio does not exist. Every name, price, address and phone number
in this package is invented for the Duplex demo; the data exists only in
memory and is rebuilt on every start from ``clinic.seed.generate(seed, today)``.

Conventions:

* every wall-clock datetime in clinic data is timezone-aware and is normalised
  to ``America/Toronto`` by the validators below;
* domain entities are frozen (and therefore hashable) so a generated clinic
  can never be mutated in place — booked/cancelled state lives in the store's
  maps, not on the shared ``Slot`` objects;
* elapsed durations are never taken from these datetimes: latency-sensitive
  code uses ``time.monotonic_ns()`` (PRD section 5).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: The product name used on every surface, always labelled fictional.
CLINIC_NAME = "Harbourview Physio (fictional demo clinic)"

#: All clinic datetimes are expressed in this timezone.
CLINIC_TIMEZONE = "America/Toronto"

CLINIC_TZ = ZoneInfo(CLINIC_TIMEZONE)


def _to_clinic_tz(value: datetime, field: str) -> datetime:
    """Reject naive datetimes and normalise ``value`` to the clinic timezone."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(CLINIC_TZ)


class Service(BaseModel):
    """A bookable service offered by the fictional clinic, priced in CAD."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Stable slug, e.g. 'initial_assessment'.")
    name: str = Field(description="Display name shown to the caller.")
    duration_min: int = Field(ge=15, description="Appointment length in minutes.")
    price_cents: int = Field(ge=0, description="Price in Canadian cents, tax excluded.")
    description: str = Field(description="One-sentence description for the caller.")


class Practitioner(BaseModel):
    """A clinician working at the fictional clinic (invented person)."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Stable slug, e.g. 'dana_whitfield'.")
    name: str = Field(description="Invented display name, e.g. 'Dana Whitfield'.")
    title: str = Field(description="Role, e.g. 'Physiotherapist'.")
    service_ids: tuple[str, ...] = Field(
        description="Ids of the services this practitioner offers, in a fixed order."
    )


class Slot(BaseModel):
    """One bookable interval of one practitioner's time.

    A slot is dedicated to exactly one service (``service_ids`` has a single
    entry) and slots of one practitioner never overlap, so booking any free
    slot can never double-book that practitioner.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Stable id built from practitioner, date and start time.")
    practitioner_id: str
    service_ids: tuple[str, ...] = Field(
        min_length=1, description="The service this slot is for (exactly one)."
    )
    start: datetime = Field(description="Timezone-aware start in America/Toronto.")
    end: datetime = Field(description="Timezone-aware end in America/Toronto.")

    @field_validator("start", "end")
    @classmethod
    def _clinic_timezone(cls, value: datetime) -> datetime:
        return _to_clinic_tz(value, "slot start/end")

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start >= self.end:
            raise ValueError("slot start must be before slot end")
        return self


class Proposal(BaseModel):
    """A pending (expiring) read-back for a booking or cancellation.

    ``summary`` is the exact text the agent is expected to speak before the
    matching confirm call is accepted by ``ToolPolicy`` (wave 03). A proposal
    is valid while ``now < expires_at``; the store keeps confirmed proposals
    forever so a second confirm returns the same result (idempotency).
    """

    model_config = ConfigDict(frozen=True)

    proposal_id: str
    kind: Literal["book", "cancel"]
    slot_id: str | None = Field(
        default=None, description="Set for kind='book'; the slot the caller wants."
    )
    booking_id: str | None = Field(
        default=None, description="Set for kind='cancel'; the booking to cancel."
    )
    caller_name: str | None = None
    phone: str | None = Field(default=None, description="Stored, never logged or returned.")
    summary: str = Field(description="Read-back text the agent must speak.")
    expires_at: datetime

    @field_validator("expires_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return _to_clinic_tz(value, "expires_at")

    @model_validator(mode="after")
    def _reference_matches_kind(self) -> Self:
        if self.kind == "book" and self.slot_id is None:
            raise ValueError("a book proposal needs a slot_id")
        if self.kind == "cancel" and self.booking_id is None:
            raise ValueError("a cancel proposal needs a booking_id")
        return self


class Booking(BaseModel):
    """A confirmed appointment (or a cancelled one, kept for lookups)."""

    model_config = ConfigDict(frozen=True)

    booking_id: str
    slot: Slot
    service: Service
    practitioner: Practitioner
    status: Literal["booked", "cancelled"]
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return _to_clinic_tz(value, "created_at")

    @property
    def slot_id(self) -> str:
        """The booked slot's id (convenience for API and tool payloads)."""
        return self.slot.id

    @property
    def service_id(self) -> str:
        """The booked service's id."""
        return self.service.id

    @property
    def practitioner_id(self) -> str:
        """The booked practitioner's id."""
        return self.practitioner.id


class ClinicData(BaseModel):
    """The complete deterministic output of the seed generator."""

    model_config = ConfigDict(frozen=True)

    seed: int
    today: date = Field(description="First day of the 14-day slot window.")
    services: tuple[Service, ...]
    practitioners: tuple[Practitioner, ...]
    slots: tuple[Slot, ...] = Field(description="Sorted by start, then practitioner id.")
    bookings: tuple[Booking, ...] = Field(description="Pre-booked slots held by the seed.")


# --- API payload models -----------------------------------------------------
# These are shared with the FastAPI app (clinic.app) and the tool client in
# wave 03, so they are part of the committed OpenAPI contract.


class HealthResponse(BaseModel):
    """``GET /health``."""

    status: Literal["ok"] = "ok"
    name: str = CLINIC_NAME
    version: str
    seed: int
    today: date


class ErrorDetail(BaseModel):
    """The ``error`` object of every clinic API error."""

    code: str = Field(description="Stable machine-readable error code.")
    message: str = Field(description="Human-readable description.")


class ErrorResponse(BaseModel):
    """The single error shape of the clinic API: ``{error: {code, message}}``."""

    error: ErrorDetail


class FAQMatch(BaseModel):
    """One FAQ entry that matched a query."""

    id: str
    question: str
    answer: str
    score: float = Field(description="Match score; higher is better, only for ranking.")


class FAQResponse(BaseModel):
    """``GET /faq``."""

    query: str
    answer: str | None = Field(
        default=None, description="The best matching answer, or null when nothing matched."
    )
    matches: list[FAQMatch] = Field(default_factory=list)


class SlotAvailability(Slot):
    """A slot plus its current availability, as exposed by the admin state."""

    status: Literal["free", "booked"]


class ClinicStateCounts(BaseModel):
    """Summary counters of a clinic snapshot."""

    services: int
    practitioners: int
    slots: int
    free_slots: int
    bookings: int
    active_bookings: int


class ClinicState(BaseModel):
    """The full admin-visible state of the in-memory store."""

    seed: int
    today: date
    services: list[Service]
    practitioners: list[Practitioner]
    slots: list[SlotAvailability]
    bookings: list[Booking]
    counts: ClinicStateCounts


class ProposeBookingRequest(BaseModel):
    """``POST /bookings/propose``."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "service": "initial_assessment",
                    "slot_id": "slot_dana_whitfield_20261020_1400",
                    "caller_name": "Alex Morgan",
                    "phone": "+1 555 010 0134",
                }
            ]
        },
    )

    service: str = Field(description="Service id, e.g. 'initial_assessment'.")
    slot_id: str = Field(description="Free slot id returned by GET /slots.")
    caller_name: str | None = Field(default=None, max_length=120)
    phone: str | None = Field(default=None, max_length=40, description="Stored, never logged.")


class ProposalResponse(BaseModel):
    """The propose endpoints' response: the read-back the agent must speak."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "proposal_id": "prop_3f9c1a2b4d5e",
                    "summary": (
                        "an Initial Assessment with Dana Whitfield "
                        "on Tuesday, October 20 at 2:00 PM"
                    ),
                    "expires_at": "2026-10-19T08:35:00-04:00",
                }
            ]
        }
    )

    proposal_id: str
    summary: str = Field(description="Speak this text before confirming.")
    expires_at: datetime


class ConfirmRequest(BaseModel):
    """``POST /bookings/confirm`` and cancellation confirms."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"proposal_id": "prop_3f9c1a2b4d5e"}]},
    )

    proposal_id: str


class BookingConfirmed(BaseModel):
    """``POST /bookings/confirm`` response."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"booking_id": "bk_9d2f0e7a1c33"}]})

    booking_id: str


class CancellationConfirmed(BaseModel):
    """``POST /bookings/{booking_id}/cancel/confirm`` response."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"booking_id": "bk_9d2f0e7a1c33", "status": "cancelled"}]}
    )

    booking_id: str
    status: Literal["cancelled"] = "cancelled"


class AdminResetRequest(BaseModel):
    """``POST /admin/reset``: both fields optional; omitted means keep the current value."""

    model_config = ConfigDict(extra="forbid")

    seed: int | None = None
    today: date | None = None
