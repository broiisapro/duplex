"""classify_affirmation table and precedence tests (PRD FR-1.17c)."""

from __future__ import annotations

import pytest

from duplex.turn.affirm import Affirmation, classify_affirmation

YES = Affirmation.YES
NO = Affirmation.NO
UNCLEAR = Affirmation.UNCLEAR

CASES: list[tuple[str, str, Affirmation]] = [
    # --- affirmative ----------------------------------------------------------
    ("yes", "yes", YES),
    ("yes_please", "yes please", YES),
    ("yeah_book_it", "yeah, book it", YES),
    ("that_works", "that works", YES),
    ("works_for_me", "works for me", YES),
    ("sure", "sure", YES),
    ("sure_thing", "sure thing", YES),
    ("sounds_good", "sounds good", YES),
    ("sounds_great", "sounds great", YES),
    ("please_do", "please do", YES),
    ("correct", "correct", YES),
    ("thats_correct", "that's correct", YES),
    ("go_ahead", "go ahead", YES),
    ("go_ahead_book_it", "go ahead and book it", YES),
    ("perfect", "perfect", YES),
    ("perfect_thanks", "perfect, thanks", YES),
    ("okay", "okay", YES),
    ("ok", "ok", YES),
    ("yep", "yep", YES),
    ("absolutely", "absolutely", YES),
    ("of_course", "of course", YES),
    ("no_problem", "no problem", YES),
    ("no_worries", "no worries", YES),
    ("thats_fine", "that's fine", YES),
    ("fine_by_me", "fine by me", YES),
    ("yes_thats_right", "yes, that's right", YES),
    ("right", "right", YES),
    ("alright", "alright", YES),
    ("definitely", "definitely", YES),
    ("i_do", "i do", YES),
    ("lets_do_it", "let's do it", YES),
    ("book_it", "book it", YES),
    ("confirm", "confirm", YES),
    ("confirmed", "confirmed", YES),
    # --- negative -------------------------------------------------------------
    ("no", "no", NO),
    ("nope", "nope", NO),
    ("not_yet", "not yet", NO),
    ("wait", "wait", NO),
    ("hold_on", "hold on", NO),
    ("actually_no", "actually no", NO),
    ("no_thanks", "no thanks", NO),
    ("doesnt_work", "that doesn't work", NO),
    ("dont", "don't", NO),
    ("stop", "stop", NO),
    ("i_dont_think_so", "I don't think so", NO),
    ("negation_beats_affirmation", "yes, no", NO),
    ("negation_after_yes", "no, that works", NO),
    ("negation_after_sure", "sure, wait", NO),
    # --- unclear: hedges, changes, questions ---------------------------------
    ("maybe", "maybe", UNCLEAR),
    ("perhaps", "perhaps", UNCLEAR),
    ("i_think_so", "I think so", UNCLEAR),
    ("question_hedge", "I think so?", UNCLEAR),
    ("question_open", "what time was that?", UNCLEAR),
    ("change_request_with_yes", "yes but can we do three instead", UNCLEAR),
    ("change_could_we", "could we do Wednesday instead", UNCLEAR),
    ("change_how_about", "how about Thursday", UNCLEAR),
    ("question_confirmation", "is that right?", UNCLEAR),
    ("backchannel_mm_hm", "mm hm", UNCLEAR),
    ("backchannel_i_see", "i see", UNCLEAR),
    ("question_huh", "huh?", UNCLEAR),
    ("empty", "", UNCLEAR),
    ("blank", "   ", UNCLEAR),
    ("conditional_yes", "yes, if you can", UNCLEAR),
    ("hedge_possibly", "yes, possibly", UNCLEAR),
    ("no_with_change", "no, can we do Tuesday instead", UNCLEAR),
    ("maybe_later", "maybe later", UNCLEAR),
    ("question_with_but", "sure, but is Tuesday available?", UNCLEAR),
    ("what", "what?", UNCLEAR),
    ("sorry", "sorry?", UNCLEAR),
    ("pardon", "pardon?", UNCLEAR),
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [(c[1], c[2]) for c in CASES],
    ids=[c[0] for c in CASES],
)
def test_affirmation_table(text: str, expected: Affirmation) -> None:
    assert classify_affirmation(text) is expected


def test_affirmation_is_deterministic() -> None:
    for text in ("yes", "no but maybe", "sure, can we do Tuesday?", "perfect"):
        first = classify_affirmation(text)
        for _ in range(5):
            assert classify_affirmation(text) is first


def test_negation_beats_affirmation() -> None:
    assert classify_affirmation("yes, no") is NO
    assert classify_affirmation("sure, but no") is NO
    assert classify_affirmation("no, that's fine") is NO
    assert classify_affirmation("correct, not for me") is NO


def test_question_is_never_a_confirmation() -> None:
    assert classify_affirmation("yes?") is UNCLEAR
    assert classify_affirmation("no?") is UNCLEAR
    assert classify_affirmation("correct") is YES
    assert classify_affirmation("correct?") is UNCLEAR


def test_change_request_beats_affirmation() -> None:
    assert classify_affirmation("yes, book it") is YES
    assert classify_affirmation("yes, but book it for three instead") is UNCLEAR
    assert classify_affirmation("yeah, can we do Wednesday") is UNCLEAR


def test_bare_qualifier_is_unclear_but_negation_still_wins() -> None:
    assert classify_affirmation("yes, but book it for three") is UNCLEAR
    assert classify_affirmation("sure, but make it quick") is UNCLEAR
    assert classify_affirmation("sure, but no") is NO


def test_special_no_phrases_are_affirmative() -> None:
    assert classify_affirmation("no problem") is YES
    assert classify_affirmation("no worries at all") is YES
    assert classify_affirmation("no thanks") is NO
    assert classify_affirmation("no") is NO
