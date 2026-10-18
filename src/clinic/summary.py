"""Spoken read-back summaries for the fictional clinic's booking flow.

The agent must speak a proposal's ``summary`` before ``ToolPolicy`` (wave 03)
accepts the matching confirm call, so the format is stable and covered by
tests. The booking read-back always contains the service name, the
practitioner name, the weekday, the date and the start time, for example:

    an Initial Assessment with Dana Whitfield on Tuesday, October 20 at 2:00 PM

The cancellation read-back uses the same fields:

    cancel the Initial Assessment with Dana Whitfield on Tuesday, October 20 at 2:00 PM
"""

from __future__ import annotations

from datetime import datetime

from clinic.models import Booking, Practitioner, Service, Slot


def format_time(moment: datetime) -> str:
    """A 12-hour clock time without a leading zero, e.g. ``2:00 PM``."""
    hour = moment.hour % 12 or 12
    meridiem = "AM" if moment.hour < 12 else "PM"
    return f"{hour}:{moment.minute:02d} {meridiem}"


def format_day(moment: datetime) -> str:
    """A weekday and date without the year, e.g. ``Tuesday, October 20``."""
    return f"{moment.strftime('%A, %B')} {moment.day}"


def with_article(name: str) -> str:
    """``Initial Assessment`` -> ``an Initial Assessment``; vowel-initial names take "an"."""
    article = "an" if name[:1].lower() in "aeiou" else "a"
    return f"{article} {name}"


def format_summary(service: Service, practitioner: Practitioner, slot: Slot) -> str:
    """The booking read-back the agent must speak before confirming."""
    return (
        f"{with_article(service.name)} with {practitioner.name} "
        f"on {format_day(slot.start)} at {format_time(slot.start)}"
    )


def format_cancellation_summary(booking: Booking) -> str:
    """The cancellation read-back the agent must speak before confirming."""
    return (
        f"cancel the {booking.service.name} with {booking.practitioner.name} "
        f"on {format_day(booking.slot.start)} at {format_time(booking.slot.start)}"
    )
