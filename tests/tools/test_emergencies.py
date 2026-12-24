"""Emergencies in callers' own words, and the everyday sentences beside them.

``data/emergencies.txt`` and ``data/everyday.txt`` hold one sentence per line.
They only list what is recognised today, so they guard against losing it. How
many unseen sentences are recognised is a different question: 35 of 80 when the
patterns were frozen (``docs/conversation-quality.md``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from duplex.tools.emergencies import is_emergency
from duplex.tools.policy import classify_user_text

DATA = Path(__file__).parent / "data"


def sentences(name: str) -> list[str]:
    return (DATA / name).read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("said", sentences("emergencies.txt"))
def test_an_emergency_is_recognised(said: str) -> None:
    assert classify_user_text(said) == "emergency"


@pytest.mark.parametrize("said", sentences("everyday.txt"))
def test_an_everyday_sentence_does_not_end_the_call(said: str) -> None:
    assert classify_user_text(said) != "emergency"


def test_apostrophes_and_punctuation_make_no_difference() -> None:
    assert is_emergency("He isn\N{RIGHT SINGLE QUOTATION MARK}t breathing!")
    assert is_emergency("he isnt breathing")
    assert not is_emergency("")
