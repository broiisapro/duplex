"""Run the mock clinic with ids and times that repeat exactly.

Resetting the clinic makes its services, practitioners and slots identical on
every run, but not the proposal and booking ids (random) or the expiry times
(the real clock). Both reach the model in tool results, so a recorded answer
would never match a later run.

This starts the normal ``clinic`` command with two changes: ids count up from
one after every reset, and "now" is 9:00 on the clinic's own first day. Because
the count restarts, a scenario gets the same ids alone or inside its suite.

The eval runner uses it when ``DUPLEX_EVAL_DETERMINISTIC_IDS=1``. It is never
part of a normal ``clinic serve``.
"""

from __future__ import annotations

import itertools
from datetime import datetime, time
from typing import Any

import clinic.store
from clinic.cli import main
from clinic.models import CLINIC_TZ
from clinic.store import ClinicStore


def install() -> None:
    """Replace the clinic's random ids and real clock in this process."""
    counter = itertools.count(1)
    real_reset = ClinicStore.reset

    def new_id(prefix: str) -> str:
        return f"{prefix}_{next(counter):012x}"

    def reset(self: ClinicStore, *args: Any, **kwargs: Any) -> Any:
        nonlocal counter
        counter = itertools.count(1)
        return real_reset(self, *args, **kwargs)

    def now(self: ClinicStore) -> datetime:
        return datetime.combine(self.today, time(9), CLINIC_TZ)

    clinic.store._new_id = new_id
    ClinicStore.reset = reset  # type: ignore[method-assign]
    ClinicStore.now = now  # type: ignore[method-assign]


if __name__ == "__main__":
    install()
    main()
