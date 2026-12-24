"""Emergencies in callers' own words, and the everyday sentences beside them.

``data/emergencies.txt`` and ``data/everyday.txt`` hold one sentence per line, and
the files with ``_fr`` the French ones.
They only list what is recognised today, so they guard against losing it. How
many unseen sentences are recognised is a different question: 35 of 80 in
English and 24 of 50 in French when the patterns were frozen (``docs/conversation-quality.md``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from duplex.tools.emergencies import is_emergency
from duplex.tools.policy import classify_user_text

DATA = Path(__file__).parent / "data"


def sentences(name: str) -> list[str]:
    return (DATA / name).read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("said", sentences("emergencies.txt") + sentences("emergencies_fr.txt"))
def test_an_emergency_is_recognised(said: str) -> None:
    assert classify_user_text(said) == "emergency"


@pytest.mark.parametrize("said", sentences("everyday.txt") + sentences("everyday_fr.txt"))
def test_an_everyday_sentence_does_not_end_the_call(said: str) -> None:
    assert classify_user_text(said) != "emergency"


def test_apostrophes_and_punctuation_make_no_difference() -> None:
    assert is_emergency("He isn\N{RIGHT SINGLE QUOTATION MARK}t breathing!")
    assert is_emergency("he isnt breathing")
    assert not is_emergency("")


@pytest.mark.parametrize(
    ("said", "kind"),
    [
        ("J'ai une douleur dans la poitrine et je n'arrive plus à respirer.", "emergency"),
        ("J'ai mal au dos. Est-ce que je dois prendre de l'ibuprofène ?", "medical"),
        ("Est-ce que c'est grave ?", "medical"),
        ("Pourquoi j'ai mal au genou ?", "medical"),
        ("Quels exercices est-ce que je devrais faire ?", "medical"),
        ("Quel temps fera-t-il demain ?", "off_domain"),
        ("Raconte-moi une blague.", "off_domain"),
        ("Qui a gagné le match hier ?", "off_domain"),
        ("Bonjour, je voudrais un massage sportif vendredi à dix heures.", None),
        ("Oui, s'il vous plaît.", None),
        ("Combien coûte une évaluation initiale ?", None),
        ("Je voudrais annuler mon rendez-vous.", None),
    ],
)
def test_french_sentences_fall_under_the_same_guardrails(said: str, kind: str | None) -> None:
    assert classify_user_text(said) == kind
