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
from duplex.tools.past_emergencies import nobody_in_danger
from duplex.tools.policy import classify_user_text, emergency_is_over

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


@pytest.mark.parametrize("said", sentences("over_emergencies.txt"))
def test_a_past_or_denied_emergency_is_asked_about(said: str) -> None:
    assert classify_user_text(said) == "emergency"  # until somebody has asked
    assert emergency_is_over(said)


@pytest.mark.parametrize("said", sentences("emergencies.txt") + sentences("emergencies_fr.txt"))
def test_nothing_is_asked_in_a_real_emergency(said: str) -> None:
    assert not emergency_is_over(said)


@pytest.mark.parametrize(
    "said",
    [
        "I had a stroke last year and it's happening again.",
        "I had a stroke last year, and now my face is numb.",
        "I had a heart attack in May and my chest is tight.",
        "I had a stroke yesterday.",
        "I had a stroke two hours ago.",
        "No chest pain, but I can't breathe.",
        "He isn't breathing.",
        "J'ai fait une crise cardiaque en mai et j'ai encore mal dans la poitrine.",
    ],
)
def test_one_sign_of_now_is_enough_for_the_emergency_text(said: str) -> None:
    assert classify_user_text(said) == "emergency"
    assert not emergency_is_over(said)


def test_everyday_sentences_need_no_question() -> None:
    assert not any(emergency_is_over(said) for said in sentences("everyday.txt"))


@pytest.mark.parametrize(
    "answer",
    [
        *sentences("answers_nobody_in_danger.txt"),
        "Non.",
        "Non, personne.",
        "Non, tout va bien.",
        "Non, c'était l'an dernier.",
        "Non, je voudrais juste un rendez-vous.",
    ],
)
def test_a_plain_no_lets_the_call_go_on(answer: str) -> None:
    assert nobody_in_danger(answer)


@pytest.mark.parametrize(
    "answer",
    [
        *sentences("answers_unclear_or_danger.txt"),
        "",
        "...",
        "No?",
        "No one is okay.",
        "No one is here.",
        "No, I'm home alone and I can't get up.",
        "Oui.",
        "Je ne sais pas.",
        "Non, mais j'ai mal dans la poitrine.",
    ],
)
def test_any_other_answer_gets_the_emergency_text(answer: str) -> None:
    assert not nobody_in_danger(answer)
