"""A booking reference as callers say it and as a recogniser writes it."""

from __future__ import annotations

import pytest

from duplex.tools.references import spoken_reference, wants_to_cancel


@pytest.mark.parametrize(
    ("said", "reference"),
    [
        ("The reference is B K underscore seed zero zero zero one.", "bk_seed_0001"),
        ("It's bk_seed_0001, please cancel it.", "bk_seed_0001"),
        ("BK seed 0001", "bk_seed_0001"),
        ("B.K. seed, zero, zero, zero, one.", "bk_seed_0001"),
        ("b k dash seed oh oh one two and I'd like to move it", "bk_seed_0012"),
        ("La référence est B K tiret bas seed zéro zéro zéro un.", "bk_seed_0001"),
        ("C'est B K tiret du bas seed zéro zéro zéro deux, merci.", "bk_seed_0002"),
        ("B K underscore nine D two F zero E seven A one C three three", "bk_9d2f0e7a1c33"),
        ("bk_9d2f0e7a1c33", "bk_9d2f0e7a1c33"),
    ],
)
def test_a_reference_is_read(said: str, reference: str) -> None:
    assert spoken_reference(said) == reference


@pytest.mark.parametrize(
    "said",
    [
        "",
        "I need to cancel my appointment.",
        "The reference starts with B K.",
        "B K seed zero zero one.",
        "B K seed zero zero zero zero one.",
        "B K underscore nine D two F zero",
        "It's zero zero zero one.",
        "I went to B K for a burger at one.",
        "Bk something zero zero zero one",
        "B K seed zero zero zero one or B K seed zero zero zero two.",
        "Ma référence, je ne la trouve pas.",
    ],
)
def test_nothing_is_guessed(said: str) -> None:
    assert spoken_reference(said) is None


@pytest.mark.parametrize(
    "said",
    [
        "I need to cancel my appointment.",
        "Can you cancel it, please?",
        "Je dois annuler mon rendez-vous.",
        "Annulez-le, s'il vous plaît.",
        "Je voudrais une annulation.",
    ],
)
def test_a_caller_who_wants_to_cancel(said: str) -> None:
    assert wants_to_cancel(said)


@pytest.mark.parametrize(
    "said",
    [
        "I need to change an existing booking.",
        "Don't cancel it.",
        "I'm not cancelling, I only want the time.",
        "I don't want to cancel, I want to move it.",
        "Cancel it or move it, I don't know yet.",
        "What does it cost to cancel?",
        "What's your cancellation policy?",
        "If I cancel, is there a fee?",
        "When is my appointment?",
        "Je ne veux pas annuler.",
        "Je veux annuler ou déplacer mon rendez-vous.",
        "C'est combien pour annuler ?",
    ],
)
def test_a_caller_who_may_want_something_else(said: str) -> None:
    assert not wants_to_cancel(said)
