"""Deterministic clinic ids and clock for the eval gate.

The eval suites reset the clinic before every scenario, which makes the seeded
services, practitioners and free slots identical on every run. Two values are
not seeded by that reset: proposal/booking ids (``uuid4``) and the proposal
expiry time (the wall clock). Both end up in the JSON tool results the LLM
sees, so a recorded LLM interaction would never replay on a later run.

This module is loaded only when ``DUPLEX_EVAL_DETERMINISTIC_IDS=1`` is set for
the clinic process (``make e2e-fake`` puts this directory on ``PYTHONPATH``).
It replaces ``uuid4`` with a process-local counter and freezes "now" at the
suite's pinned calendar, so the same scenario produces byte-identical tool
results on every run. Normal ``clinic serve`` and ``duplex dev`` runs are
untouched: neither sets the variable nor loads this directory.
"""

from __future__ import annotations

import datetime as _datetime
import itertools
import os
import uuid
from zoneinfo import ZoneInfo

if os.environ.get("DUPLEX_EVAL_DETERMINISTIC_IDS") == "1":
    _counter = itertools.count(1)

    def _uuid4() -> uuid.UUID:
        """A distinct, increasing UUID whose first 12 hex digits are the counter."""
        return uuid.UUID(hex=f"{next(_counter):012x}" + "0" * 20)

    uuid.uuid4 = _uuid4  # type: ignore[assignment]

    #: The suite-pinned "today" at 09:00 America/Toronto, the clinic's timezone.
    _FIXED_NOW = _datetime.datetime(2026, 11, 2, 9, 0, tzinfo=ZoneInfo("America/Toronto"))

    class _FrozenDateTime(_datetime.datetime):
        @classmethod
        def now(cls, tz: _datetime.tzinfo | None = None) -> _datetime.datetime:
            return _FIXED_NOW if tz is None else _FIXED_NOW.replace(tzinfo=tz)

        @classmethod
        def utcnow(cls) -> _datetime.datetime:
            return _FIXED_NOW

    _datetime.datetime = _FrozenDateTime  # type: ignore[misc]
