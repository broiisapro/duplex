"""FastAPI app for the Harbourview Physio mock clinic (fictional demo clinic).

Harbourview Physio does not exist: every service, practitioner, slot and
booking is invented, built deterministically from ``(seed, today)`` and held
in memory only (``clinic.store``). The app is created by :func:`create_app`,
which keeps the routes thin over the store.

Conventions:

* every error — domain failures, request validation, routing — uses the single
  shape ``{"error": {"code": ..., "message": ...}}``;
* the admin routes exist only when the app is built with ``admin=True`` or the
  environment variable ``CLINIC_ADMIN=1`` is set, and return 404 otherwise
  (the OpenAPI document is produced with them enabled);
* ``GET /slots`` returns at most :data:`MAX_SLOTS` free slots.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from datetime import date, datetime, time
from typing import Annotated, Literal

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

import clinic
from clinic.errors import ClinicError
from clinic.faq import top_answer
from clinic.models import (
    CLINIC_NAME,
    CLINIC_TZ,
    AdminResetRequest,
    Booking,
    BookingConfirmed,
    CancellationConfirmed,
    ClinicState,
    ConfirmRequest,
    ErrorDetail,
    ErrorResponse,
    FAQMatch,
    FAQResponse,
    HealthResponse,
    Practitioner,
    Proposal,
    ProposalResponse,
    ProposeBookingRequest,
    Service,
    Slot,
)
from clinic.seed import DEFAULT_SEED
from clinic.store import ClinicStore

#: ``GET /slots`` never returns more than this many entries.
MAX_SLOTS = 50

#: One line explaining the admin gate; used as the description of both routes
#: and present in the committed OpenAPI document.
ADMIN_ROUTE_DESCRIPTION = (
    "Test-only administration. This endpoint exists only when the app runs with "
    "`CLINIC_ADMIN=1` (or is built with `create_app(admin=True)`); otherwise the "
    "route is not mounted and the request returns 404."
)

_DESCRIPTION = (
    "Harbourview Physio is a **fictional demo clinic**. Every service, "
    "practitioner, slot and booking is invented for the Duplex demo, built "
    "deterministically from `(seed, today)` and kept in memory only. Admin "
    "endpoints exist only when `CLINIC_ADMIN=1`."
)

_STATUS_CODES: Mapping[int, str] = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    410: "gone",
    422: "invalid_request",
    429: "too_many_requests",
}


def admin_enabled(env: Mapping[str, str] | None = None) -> bool:
    """True when ``CLINIC_ADMIN`` is exactly ``1`` (whitespace trimmed)."""
    source = os.environ if env is None else env
    return source.get("CLINIC_ADMIN", "").strip() == "1"


def parse_boundary(raw: str, *, end_of_day: bool) -> datetime:
    """Parse an ISO date or datetime query parameter into clinic-local time.

    A date-only value (``2026-10-21``) means the start of that day, or its end
    when ``end_of_day`` is set (so ``to=2026-10-21`` includes that day's
    slots). Naive datetimes are interpreted as clinic-local time.
    """
    value = raw.strip()
    try:
        if len(value) == 10:
            day = date.fromisoformat(value)
            moment = time.max if end_of_day else time.min
            return datetime.combine(day, moment, tzinfo=CLINIC_TZ)
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ClinicError(
            422, "invalid_datetime", f"invalid ISO date or datetime: {raw!r}"
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=CLINIC_TZ)
    return parsed.astimezone(CLINIC_TZ)


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status_code, content=body.model_dump())


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ClinicError)
    async def _clinic_error(_: Request, exc: ClinicError) -> JSONResponse:
        return _error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        if errors:
            first = errors[0]
            location = ".".join(str(part) for part in first.get("loc", ()))
            message = f"{location}: {first.get('msg', 'invalid request')}"
        else:
            message = "invalid request"
        return _error_response(422, "invalid_request", message)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _STATUS_CODES.get(exc.status_code, "http_error")
        detail = exc.detail if isinstance(exc.detail, str) else "request failed"
        return _error_response(exc.status_code, code, detail)


def _register_read_routes(app: FastAPI, store: ClinicStore) -> None:
    @app.get("/health", response_model=HealthResponse, tags=["meta"], summary="Liveness")
    async def health() -> HealthResponse:
        """The app's liveness probe, including the loaded seed and window start."""
        return HealthResponse(version=clinic.__version__, seed=store.seed, today=store.today)

    @app.get("/services", response_model=list[Service], tags=["clinic"])
    async def list_services() -> list[Service]:
        """Every service of the fictional clinic, in a stable order."""
        return store.services()

    @app.get("/practitioners", response_model=list[Practitioner], tags=["clinic"])
    async def list_practitioners() -> list[Practitioner]:
        """Every (invented) practitioner and the services they offer."""
        return store.practitioners()

    @app.get(
        "/slots",
        response_model=list[Slot],
        tags=["scheduling"],
        responses={
            404: {"model": ErrorResponse, "description": "unknown service or practitioner id"},
            422: {"model": ErrorResponse, "description": "unparseable date or datetime"},
        },
    )
    async def list_slots(
        service: Annotated[
            str | None, Query(description="Service id to filter by; unknown ids are 404.")
        ] = None,
        from_: Annotated[
            str | None,
            Query(alias="from", description="ISO date or datetime; slots starting at or after."),
        ] = None,
        to: Annotated[
            str | None,
            Query(description="ISO date or datetime; slots starting at or before."),
        ] = None,
        practitioner: Annotated[
            str | None, Query(description="Practitioner id to filter by; unknown ids are 404.")
        ] = None,
    ) -> list[Slot]:
        """Free slots only, sorted by start time, at most 50 entries."""
        service_id = service or None
        practitioner_id = practitioner or None
        if service_id is not None:
            store.get_service(service_id)
        if practitioner_id is not None:
            store.get_practitioner(practitioner_id)
        start = parse_boundary(from_, end_of_day=False) if from_ else None
        end = parse_boundary(to, end_of_day=True) if to else None
        return store.find_slots(
            service_id=service_id,
            practitioner_id=practitioner_id,
            start=start,
            end=end,
            limit=MAX_SLOTS,
        )

    @app.get(
        "/faq",
        response_model=FAQResponse,
        tags=["faq"],
        responses={422: {"model": ErrorResponse, "description": "invalid request"}},
    )
    async def faq(
        q: Annotated[str | None, Query(description="The caller's question.")] = None,
        lang: Annotated[
            Literal["en", "fr"], Query(description="Language of the answers, not of the question.")
        ] = "en",
    ) -> FAQResponse:
        """Keyword/fuzzy match over the clinic's FAQ; the best answer first."""
        query = (q or "").strip()
        if not query:
            return FAQResponse(query="", answer=None, matches=[])
        answer, ranked = top_answer(query)
        matches = [
            FAQMatch(
                id=entry.id,
                question=entry.question,
                answer=entry.answer_fr if lang == "fr" else entry.answer,
                score=round(score, 3),
            )
            for entry, score in ranked
        ]
        if lang == "fr" and matches:
            answer = matches[0].answer
        return FAQResponse(query=query, answer=answer, matches=matches)


def _proposal_response(proposal: Proposal) -> ProposalResponse:
    return ProposalResponse(
        proposal_id=proposal.proposal_id,
        summary=proposal.summary,
        expires_at=proposal.expires_at,
    )


def _register_booking_routes(app: FastAPI, store: ClinicStore) -> None:
    @app.post(
        "/bookings/propose",
        response_model=ProposalResponse,
        tags=["bookings"],
        summary="Propose a booking",
        responses={
            404: {"model": ErrorResponse, "description": "unknown service or slot id"},
            409: {"model": ErrorResponse, "description": "the slot is already booked"},
            422: {
                "model": ErrorResponse,
                "description": "invalid request or service/slot mismatch",
            },
        },
    )
    async def propose_booking(payload: ProposeBookingRequest) -> ProposalResponse:
        """Create an expiring read-back for a free slot; the agent speaks ``summary``."""
        proposal = store.propose_booking(
            service_id=payload.service,
            slot_id=payload.slot_id,
            caller_name=payload.caller_name,
            phone=payload.phone,
        )
        return _proposal_response(proposal)

    @app.post(
        "/bookings/confirm",
        response_model=BookingConfirmed,
        tags=["bookings"],
        summary="Confirm a booking",
        responses={
            404: {"model": ErrorResponse, "description": "unknown proposal id"},
            409: {
                "model": ErrorResponse,
                "description": "wrong proposal kind or slot already taken",
            },
            410: {"model": ErrorResponse, "description": "the proposal expired"},
            422: {"model": ErrorResponse, "description": "invalid request"},
        },
    )
    async def confirm_booking(payload: ConfirmRequest) -> BookingConfirmed:
        """Confirm the proposal; repeating the same confirm returns the same booking."""
        booking = store.confirm_booking(payload.proposal_id)
        return BookingConfirmed(booking_id=booking.booking_id)

    @app.get(
        "/bookings/{booking_id}",
        response_model=Booking,
        tags=["bookings"],
        summary="Look up a booking",
        responses={
            404: {"model": ErrorResponse, "description": "unknown booking id"},
            422: {"model": ErrorResponse, "description": "invalid booking id"},
        },
    )
    async def get_booking(booking_id: str) -> Booking:
        """A booking by id (booked or cancelled), with its slot, service and practitioner."""
        return store.get_booking(booking_id)

    @app.post(
        "/bookings/{booking_id}/cancel/propose",
        response_model=ProposalResponse,
        tags=["bookings"],
        summary="Propose a cancellation",
        responses={
            404: {"model": ErrorResponse, "description": "unknown booking id"},
            409: {"model": ErrorResponse, "description": "the booking is already cancelled"},
            422: {"model": ErrorResponse, "description": "invalid booking id"},
        },
    )
    async def propose_cancellation(booking_id: str) -> ProposalResponse:
        """Create an expiring read-back for cancelling a booked appointment."""
        return _proposal_response(store.propose_cancellation(booking_id))

    @app.post(
        "/bookings/{booking_id}/cancel/confirm",
        response_model=CancellationConfirmed,
        tags=["bookings"],
        summary="Confirm a cancellation",
        responses={
            404: {"model": ErrorResponse, "description": "unknown booking or proposal id"},
            409: {
                "model": ErrorResponse,
                "description": "wrong proposal kind, booking mismatch or already cancelled",
            },
            410: {"model": ErrorResponse, "description": "the proposal expired"},
            422: {"model": ErrorResponse, "description": "invalid request"},
        },
    )
    async def confirm_cancellation(
        booking_id: str, payload: ConfirmRequest
    ) -> CancellationConfirmed:
        """Cancel the booking; repeating the same confirm changes nothing further."""
        booking = store.confirm_cancellation(booking_id, payload.proposal_id)
        return CancellationConfirmed(booking_id=booking.booking_id)


def _register_admin_routes(app: FastAPI, store: ClinicStore) -> None:
    @app.post(
        "/admin/reset",
        response_model=ClinicState,
        tags=["admin"],
        description=ADMIN_ROUTE_DESCRIPTION,
        responses={422: {"model": ErrorResponse, "description": "invalid seed or today"}},
    )
    async def admin_reset(payload: AdminResetRequest | None = None) -> ClinicState:
        """Reset the in-memory clinic; omitted fields keep their current values."""
        if payload is None:
            return store.reset()
        return store.reset(seed=payload.seed, today=payload.today)

    @app.get(
        "/admin/state",
        response_model=ClinicState,
        tags=["admin"],
        description=ADMIN_ROUTE_DESCRIPTION,
    )
    async def admin_state() -> ClinicState:
        """The full state of the in-memory clinic, including slot availability."""
        return store.snapshot()


def create_app(
    seed: int | None = None,
    today: date | None = None,
    admin: bool | None = None,
    clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    """Build the clinic app.

    ``seed`` and ``today`` default to the store's defaults (``CLINIC_TODAY``
    pins today when set). ``admin`` defaults to the ``CLINIC_ADMIN``
    environment check. ``clock`` is the injectable source of "now" used for
    proposal expiry (tests).
    """
    store = ClinicStore(seed=DEFAULT_SEED if seed is None else seed, today=today, clock=clock)
    app = FastAPI(
        title=f"{CLINIC_NAME} API",
        version=clinic.__version__,
        description=_DESCRIPTION,
        openapi_tags=[
            {"name": "meta", "description": "Liveness and configuration."},
            {"name": "clinic", "description": "Services and practitioners (invented)."},
            {"name": "scheduling", "description": "Free slot lookup."},
            {
                "name": "bookings",
                "description": (
                    "Booking and cancellation: propose a change, speak the read-back, confirm."
                ),
            },
            {"name": "faq", "description": "Informational questions about the fictional clinic."},
            {
                "name": "admin",
                "description": ("Test-only administration; only mounted when CLINIC_ADMIN=1."),
            },
        ],
    )
    app.state.store = store
    _register_error_handlers(app)
    _register_read_routes(app, store)
    _register_booking_routes(app, store)
    admin_on = admin_enabled() if admin is None else admin
    if admin_on:
        _register_admin_routes(app, store)
    return app
