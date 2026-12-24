"""The agent's tool backend: HTTP calls to the clinic service (PRD FR-1.15/1.16).

``ClinicClient`` implements :class:`~duplex.core.protocols.ToolBackend` over
the committed clinic API. Domain failures arrive as the clinic's error
envelope and are re-raised as :class:`~duplex.core.types.ToolError`; transport
failures become ``clinic_unreachable``. Phone numbers are masked in every log
line (the clinic's own ``mask_phone`` behaviour, reimplemented here so
``duplex`` does not depend on the ``clinic`` package at runtime).

``find_slots`` accepts a weekday name and resolves it against the clinic's own
``today`` (from ``GET /health``, cached) or an injected date, so the agent and
the clinic always agree on what "Tuesday" means.
"""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import httpx

from duplex.core.types import ToolError
from duplex.tools.answers import spoken_day, spoken_time
from duplex.tools.questions import asked_topics, faq_question, spoken_answer
from duplex.tools.registry import TOOL_NAMES, tool_specs

__all__ = ["TOOL_ROUTES", "ClinicClient"]

_logger = logging.getLogger("duplex.tools.clinic_client")

#: Every tool's endpoint(s), used for dispatch and cross-checked against the
#: committed OpenAPI document in the tests.
TOOL_ROUTES: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    "get_services": (("GET", "/services"), ("GET", "/practitioners")),
    "find_slots": (("GET", "/slots"), ("POST", "/bookings/{booking_id}/cancel/propose")),
    "propose_booking": (("POST", "/bookings/propose"),),
    "confirm_booking": (("POST", "/bookings/confirm"),),
    "get_booking": (("GET", "/bookings/{booking_id}"),),
    "propose_cancellation": (("POST", "/bookings/{booking_id}/cancel/propose"),),
    "confirm_cancellation": (("POST", "/bookings/{booking_id}/cancel/confirm"),),
    "clinic_faq": (("GET", "/faq"),),
    "end_call": (),
}

_PHONE_RE: Final[re.Pattern[str]] = re.compile(r"\+?\(?\d[\d\s().-]{7,}\d")
_NOON: Final = "12:00"
#: Where a part of the day starts, for "after".
_PARTS_OF_THE_DAY: Final = {"morning": "08:00", "afternoon": "12:00", "evening": "17:00"}
_MAX_NEARBY_SLOTS: Final[int] = 2
#: What the model should do with the slots it found. It says ``read_out``: left to
#: itself, it reads the whole day out or repeats the times of the prompt's examples.
_NOTHING_FREE: Final = {
    "read_out": "There's nothing free then. Shall I look at another day?",
    "next_step": "Say read_out word for word.",
}
_OFFER_TWO: Final = "Say read_out word for word. When the caller picks one of them or another time, call find_slots again with it."
_READ_IT_BACK: Final = (
    "The first slot is already proposed, but not booked. Say read_out word for word. After a "
    "clear yes, call confirm_booking with this proposal_id."
)
_BOOKED: Final = (
    "Say read_out word for word, and again if the caller says yes once more or asks about it. "
    "But if the caller's last words were a no or a wait, call propose_cancellation with "
    "booking_id {booking_id} instead, and read that out: the booking is already made. "
    "If the caller wants another day or time after this, they are moving this booking: call "
    "find_slots with the new time and moving_booking_id {booking_id}. If they want to cancel "
    "it, call propose_cancellation with booking_id {booking_id}."
)
_FINISH_THE_MOVE: Final = (
    "Only the new appointment is booked so far. Call confirm_cancellation with booking_id "
    "{booking_id} and proposal_id {old} now, before you say anything."
)
_SAY_IT: Final = "Say read_out word for word."
#: Below this no keyword of an answer was in the question, only a word like "offer".
_SURE_FAQ_SCORE: Final = 3.0
_NO_FAQ_ANSWER: Final = "I'm sorry, I don't have any information about that."
_ANSWER_IT: Final = (
    "Say read_out word for word, and add no fact of your own. If the caller asked for something "
    "else too, do that next."
)
_ANYTHING_ELSE: Final = "Is there anything else I can help with?"
#: The new half of a move may already be booked when the old half fails.
_NOT_CANCELLED: Final = (
    "The old appointment still stands: it was not cancelled and not moved. Tell the caller "
    "exactly that."
)
_MAYBE_CANCELLED: Final = (
    "It is not known whether the old appointment was cancelled. Tell the caller exactly that."
)
_BOTH_STAND: Final = (
    'Say this word for word: "You now have both: {new}, and {old}. I couldn\'t cancel the old one."'
)
_MOVE_LATER: Final = "Pass moving_booking_id {booking_id} again."
_READ_THE_MOVE: Final = (
    "Both changes are proposed, but nothing has changed yet. Say read_out word for word. After "
    "a clear yes, call confirm_booking with proposal_id {new}, then confirm_cancellation with "
    "booking_id {booking_id} and proposal_id {old}."
)
_MAX_FAQ_MATCHES_RETURNED: Final[int] = 3
#: How many proposals the client remembers, over all calls it serves.
_MAX_REMEMBERED: Final[int] = 256
_SUMMARY_RE: Final[re.Pattern[str]] = re.compile(
    r" with (?P<who>.+?) on (?P<day>\w+day), \w+ \d+ at (?P<time>.+)$"
)


@dataclass(frozen=True, slots=True)
class _Move:
    """The two halves of a move, as they were read back."""

    booking_id: str
    old_proposal: str
    new_summary: str
    old_summary: str


class ClinicClient:
    """Async HTTP client for the clinic API, exposed as the agent's tools."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8100",
        *,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 5.0,
        today: date | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._timeout = httpx.Timeout(timeout_s)
        self._owns_client = client is None
        self._today = today
        #: One sentence per service id with its price; the same for every caller.
        self._about_services: dict[str, str] | None = None
        # Keyed by random proposal and booking ids, so callers never see each other's.
        self._summaries: dict[str, str] = {}
        self._moves: dict[str, _Move] = {}
        self._half_moved: dict[str, _Move] = {}
        self._handlers = {
            "get_services": self._get_services,
            "find_slots": self._find_slots,
            "propose_booking": self._propose_booking,
            "confirm_booking": self._confirm_booking,
            "get_booking": self._get_booking,
            "propose_cancellation": self._propose_cancellation,
            "confirm_cancellation": self._confirm_cancellation,
            "clinic_faq": self._clinic_faq,
            "end_call": self._end_call,
        }

    @property
    def base_url(self) -> str:
        """The clinic base URL (no trailing slash)."""
        return self._base_url

    async def aclose(self) -> None:
        """Close the internally created HTTP client; idempotent."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run one tool call; domain failures raise :class:`ToolError`."""
        handler = self._handlers.get(name)
        if handler is None:
            known = ", ".join(TOOL_NAMES)
            raise ToolError("unknown_tool", f"there is no tool named {name!r} (known: {known})")
        try:
            return await handler(args)
        except ToolError:
            raise
        except httpx.HTTPError as exc:
            _logger.warning("clinic tool %s failed: %s", name, _mask_phone(str(exc)))
            msg = "the clinic system is not reachable right now"
            raise ToolError("clinic_unreachable", msg) from exc

    def tool_specs(self) -> list[dict[str, Any]]:
        """The registered tool specs as plain dicts (debug/telemetry helper)."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": dict(spec.parameters),
            }
            for spec in tool_specs()
        ]

    # -- HTTP plumbing -------------------------------------------------------

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout)
            self._owns_client = True
        return self._client

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json_body: Mapping[str, Any] | None = None,
    ) -> Any:
        client = await self._ensure_client()
        try:
            response = await client.request(method, path, params=params, json=json_body)
        except httpx.HTTPError as exc:
            _logger.warning("clinic request %s %s failed: %s", method, path, _mask_phone(str(exc)))
            msg = "the clinic system is not reachable right now"
            raise ToolError("clinic_unreachable", msg) from exc
        if response.status_code >= 400:
            raise _error_from(response)
        return response.json()

    async def _clinic_today(self) -> date:
        if self._today is None:
            health = await self._request("GET", "/health")
            self._today = date.fromisoformat(str(health["today"]))
        return self._today

    # -- tools ---------------------------------------------------------------

    async def _get_services(self, args: dict[str, Any]) -> dict[str, Any]:
        services = await self._request("GET", "/services")
        practitioners = await self._request("GET", "/practitioners")
        return {"services": services, "practitioners": practitioners}

    async def _find_slots(self, args: dict[str, Any]) -> dict[str, Any]:
        found = await self._search(args)
        if self._about_services is None:
            with contextlib.suppress(ToolError):  # the free times matter more
                services = await self._request("GET", "/services")
                self._about_services = {str(item["id"]): _about(item) for item in services}
        about = (self._about_services or {}).get(str(args["service"]).strip())
        return {**found, "about_service": about} if about else found

    async def _search(self, args: dict[str, Any]) -> dict[str, Any]:
        service = _required_string(args, "find_slots", "service")
        day = _required_string(args, "find_slots", "day")
        practitioner = _optional_string(args, "practitioner")
        after = _optional_string(args, "after")
        time = _optional_string(args, "time")
        moving = _optional_string(args, "moving_booking_id")
        wanted = _validated_time(time, "time") if time else None
        start_day = await self._resolve_day(day)
        params: dict[str, str] = {
            "service": service,
            "from": start_day.isoformat(),
            "to": start_day.isoformat(),
        }
        if practitioner:
            params["practitioner"] = practitioner
        if after and not wanted:
            params["from"] = f"{start_day.isoformat()}T{_validated_time(after, 'after')}"
        slots = await self._request("GET", "/slots", params=params)
        found: dict[str, Any] = {"slots": _two_of(slots), "more_times_free": len(slots) > 2}
        if wanted:
            found = _slots_at(slots, wanted)
        if not found["slots"]:
            return {**found, **_NOTHING_FREE}
        if found.get("requested_time_free", bool(after)):
            # Left to itself, the local model reads the slot out without proposing it,
            # and the caller's yes then has nothing to confirm.
            slot_id = str(found["slots"][0]["id"])
            proposal = None
            with contextlib.suppress(ToolError):  # taken in the meantime: offer the rest
                proposal = await self._propose_booking({"service": service, "slot_id": slot_id})
            if proposal is not None and moving:
                return {**found, **await self._propose_move(proposal, moving)}
            if proposal is not None:
                read_out = f"That's {proposal['summary']}. Shall I book it?"
                return {**found, **proposal, "read_out": read_out, "next_step": _READ_IT_BACK}
        offer = _offer(found["slots"], taken=bool(wanted))
        if moving:
            offer["next_step"] += " " + _MOVE_LATER.format(booking_id=moving)
        return {**found, **offer}

    async def _propose_move(self, proposal: dict[str, Any], booking_id: str) -> dict[str, Any]:
        """Both halves of a move, so that one read-back and one yes cover them."""
        old = await self._propose_cancellation({"booking_id": booking_id})
        move = _Move(
            booking_id, str(old["proposal_id"]), str(proposal["summary"]), str(old["summary"])
        )
        self._moves[str(proposal["proposal_id"])] = move
        return {
            **proposal,
            "cancellation": {**old, "booking_id": booking_id},
            "read_out": f"I'd book {proposal['summary']}, and {old['summary']}. Shall I go ahead?",
            "next_step": _READ_THE_MOVE.format(
                new=proposal["proposal_id"], booking_id=booking_id, old=old["proposal_id"]
            ),
        }

    async def _resolve_day(self, day: str) -> date:
        found = spoken_day(day, today=await self._clinic_today())
        if found is None:
            msg = (
                f"{day!r} is not one day. Ask the caller which day they mean, in your own words, "
                "and say nothing about formats"
            )
            raise ToolError("invalid_arguments", msg)
        return found

    async def _propose_booking(self, args: dict[str, Any]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "service": _required_string(args, "propose_booking", "service"),
            "slot_id": _required_string(args, "propose_booking", "slot_id"),
        }
        caller_name = _optional_string(args, "caller_name")
        phone = _optional_string(args, "phone")
        if caller_name:
            body["caller_name"] = caller_name
        if phone:
            body["phone"] = phone
        proposal = _as_object(await self._request("POST", "/bookings/propose", json_body=body))
        self._remember(proposal)
        return proposal

    def _remember(self, proposal: Mapping[str, Any]) -> None:
        """Keep what a proposal is about, by its id, for the sentence after the confirm."""
        self._summaries[str(proposal["proposal_id"])] = str(proposal["summary"])
        for kept in (self._summaries, self._moves, self._half_moved):
            while len(kept) > _MAX_REMEMBERED:
                del kept[next(iter(kept))]

    async def _confirm_booking(self, args: dict[str, Any]) -> dict[str, Any]:
        proposal_id = _required_string(args, "confirm_booking", "proposal_id")
        body = {"proposal_id": proposal_id}
        booked = _as_object(await self._request("POST", "/bookings/confirm", json_body=body))
        # Kept until the old one is cancelled: after an interruption this can come again.
        move = self._moves.get(proposal_id)
        if move is not None:
            self._half_moved[move.booking_id] = move
            finish = _FINISH_THE_MOVE.format(booking_id=move.booking_id, old=move.old_proposal)
            return {**booked, "next_step": finish}
        done = _done(self._summaries.get(proposal_id, ""), cancelled=False)
        said = {"read_out": f"{done} {_ANYTHING_ELSE}"} if done else {}
        return {**booked, **said, "next_step": _BOOKED.format(booking_id=booked["booking_id"])}

    async def _get_booking(self, args: dict[str, Any]) -> dict[str, Any]:
        booking_id = _required_string(args, "get_booking", "booking_id")
        return _as_object(await self._request("GET", f"/bookings/{booking_id}"))

    async def _propose_cancellation(self, args: dict[str, Any]) -> dict[str, Any]:
        booking_id = _required_string(args, "propose_cancellation", "booking_id")
        path = f"/bookings/{booking_id}/cancel/propose"
        proposal = _as_object(await self._request("POST", path))
        self._remember(proposal)
        return proposal

    async def _confirm_cancellation(self, args: dict[str, Any]) -> dict[str, Any]:
        booking_id = _required_string(args, "confirm_cancellation", "booking_id")
        proposal_id = _required_string(args, "confirm_cancellation", "proposal_id")
        path = f"/bookings/{booking_id}/cancel/confirm"
        move = self._half_moved.get(booking_id)
        try:
            body = {"proposal_id": proposal_id}
            cancelled = _as_object(await self._request("POST", path, json_body=body))
        except ToolError as error:
            stands = _MAYBE_CANCELLED if error.code == "clinic_unreachable" else _NOT_CANCELLED
            if move is not None and error.code == "clinic_unreachable":
                stands += f" The new one is certain: {_done(move.new_summary, cancelled=False)}"
            elif move is not None:
                old = move.old_summary.removeprefix("cancel ")
                stands += " " + _BOTH_STAND.format(new=move.new_summary, old=old)
            raise ToolError(error.code, f"{error.message}. {stands}") from error
        self._half_moved.pop(booking_id, None)
        for new, planned in list(self._moves.items()):
            if planned.booking_id == booking_id:
                del self._moves[new]
        parts = [_done(self._summaries.get(proposal_id, ""), cancelled=True)]
        if move is not None:
            parts.insert(0, _done(move.new_summary, cancelled=False))
        if not all(parts):
            return cancelled
        return {**cancelled, "read_out": " ".join([*parts, _ANYTHING_ELSE]), "next_step": _SAY_IT}

    async def _clinic_faq(self, args: dict[str, Any]) -> dict[str, Any]:
        query = _required_string(args, "clinic_faq", "q")
        if topics := asked_topics(query):
            answers = []
            for topic in topics[:_MAX_FAQ_MATCHES_RETURNED]:
                found = await self._request("GET", "/faq", params={"q": faq_question(topic)})
                if found.get("answer"):
                    answers.append(spoken_answer(topic, str(found["answer"]), query))
            if answers:
                return {"query": query, "read_out": " ".join(answers), "next_step": _ANSWER_IT}
        faq = await self._request("GET", "/faq", params={"q": query})
        # "Can I bring my dog?" isn't answered by what to bring; that topic was ruled out above.
        matches = [m for m in faq.get("matches") or [] if m.get("id") != "what_to_bring"]
        if not matches or matches[0].get("score", 0.0) < _SURE_FAQ_SCORE:
            return {
                "query": query,
                "answer": None,
                "matches": [],
                "read_out": _NO_FAQ_ANSWER,
                "next_step": _ANSWER_IT,
            }
        return {
            "query": faq.get("query", query),
            "answer": matches[0].get("answer"),
            "matches": matches[:_MAX_FAQ_MATCHES_RETURNED],
        }

    async def _end_call(self, args: dict[str, Any]) -> dict[str, Any]:
        # Local by design: the session ends the call, no HTTP is involved.
        return {"ok": True, "status": "ending"}


def _as_object(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        msg = "the clinic returned a non-object response"
        raise ToolError("clinic_protocol_error", msg)
    return dict(value)


def _error_from(response: httpx.Response) -> ToolError:
    code = "clinic_error"
    message = f"clinic returned HTTP {response.status_code}"
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping):
            code = str(error.get("code") or code)
            message = str(error.get("message") or message)
    return ToolError(code, _mask_phone(message))


def _mask_phone(text: str) -> str:
    """Mask every phone-like sequence in a log/message line (``***-***-1234``)."""

    def replace(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return f"***-***-{digits[-4:]}" if len(digits) >= 4 else "***"

    return _PHONE_RE.sub(replace, text)


def _required_string(args: Mapping[str, Any], tool: str, key: str) -> str:
    value = args.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    msg = f"{tool} requires a non-empty {key!r} string"
    raise ToolError("invalid_arguments", msg)


def _optional_string(args: Mapping[str, Any], key: str) -> str | None:
    value = args.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _validated_time(value: str, key: str) -> str:
    """``value`` as HH:MM; takes a clock time or the caller's own words."""
    time = spoken_time(value)
    if time is None and key == "after":
        time = _PARTS_OF_THE_DAY.get(value.lower().split()[-1])
    if time is None:
        msg = f"{key} must be one time, such as 'half past ten' or '15:30', got {value!r}"
        raise ToolError("invalid_arguments", msg)
    return time


def _done(summary: str, *, cancelled: bool) -> str:
    """The sentence that says a proposal went through, or "" for an unknown summary.

    It names the day, time and practitioner in at most twelve words: the voice cuts
    longer ones, and the claim guard judges each piece alone.
    """
    match = _SUMMARY_RE.search(summary)
    if match is None:
        return ""
    appointment = f"with {match['who']} on {match['day']} at {match['time']}"
    if cancelled:
        return f"The appointment {appointment} is cancelled."
    return f"You're booked {appointment}."


def _about(service: Mapping[str, Any]) -> str:
    """The length and price of a service, as the agent can say them."""
    dollars, cents = divmod(int(service["price_cents"]), 100)
    price = f"{dollars} dollars" + (f" and {cents} cents" if cents else "")
    return f"{service['name']} takes {service['duration_min']} minutes and costs {price}."


def _spoken_clock(slot: Mapping[str, Any]) -> str:
    """A slot's start the way the clinic's summaries write it ("2:00 PM")."""
    hour, minute = int(str(slot["start"])[11:13]), str(slot["start"])[14:16]
    return f"{hour % 12 or 12}:{minute} {'AM' if hour < 12 else 'PM'}"


def _offer(slots: list[dict[str, Any]], *, taken: bool) -> dict[str, str]:
    """The sentence that offers at most two of ``slots``, and what comes next."""
    times = list(dict.fromkeys(_spoken_clock(slot) for slot in slots))[:_MAX_NEARBY_SLOTS]
    sorry = "That time isn't free. " if taken else ""
    return {
        "read_out": f"{sorry}I have {' or '.join(times)}. Which suits you?",
        "next_step": _OFFER_TWO,
    }


def _two_of(slots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The earliest slot and the first after noon, or the first two.

    Given the whole day, the local model reads every time out.
    """
    afternoon = [slot for slot in slots[1:] if str(slot["start"])[11:16] >= _NOON]
    if slots and str(slots[0]["start"])[11:16] < _NOON and afternoon:
        return [slots[0], afternoon[0]]
    return slots[:2]


def _slots_at(slots: list[dict[str, Any]], wanted: str) -> dict[str, Any]:
    """The first slot that starts at ``wanted`` (HH:MM), or the nearest two."""

    def minutes(clock: str) -> int:
        return int(clock[:2]) * 60 + int(clock[3:5])

    def distance(slot: dict[str, Any]) -> int:
        return abs(minutes(str(slot["start"])[11:16]) - minutes(wanted))

    exact = [slot for slot in slots if distance(slot) == 0]
    if exact:
        return {"requested_time_free": True, "slots": exact[:1]}
    nearby = sorted(slots, key=distance)[:_MAX_NEARBY_SLOTS]
    return {
        "requested_time_free": False,
        "slots": sorted(nearby, key=lambda slot: str(slot["start"])),
    }
