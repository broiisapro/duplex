"""BackchannelClassifier table and boundary tests (PRD FR-1.12)."""

from __future__ import annotations

import pytest

from duplex.turn.backchannel import BackchannelClassifier

CASES: list[tuple[str, str, float, bool]] = [
    ("yeah", "yeah", 0.8, True),
    ("yeah_repeat", "yeah yeah", 1.0, True),
    ("yep", "yep", 0.7, True),
    ("mm_hm", "mm-hm", 0.6, True),
    ("mm_hmm", "mm hmm", 0.9, True),
    ("mhm", "mhm", 0.5, True),
    ("uh_huh", "uh-huh", 0.9, True),
    ("uh_huh_spaced", "uh huh", 1.0, True),
    ("okay", "okay", 0.8, True),
    ("ok", "ok", 0.4, True),
    ("right", "right", 0.5, True),
    ("right_repeat", "right right", 1.1, True),
    ("sure", "sure", 0.6, True),
    ("got_it", "got it", 0.7, True),
    ("i_see", "i see", 0.8, True),
    ("bare_mm", "Mm.", 0.5, True),
    ("bare_hm", "Hm.", 0.5, True),
    ("aha", "Aha.", 0.5, True),
    ("ah_okay", "ah, okay", 0.8, True),
    ("mixed_items", "mm hm okay", 1.2, True),
    ("mixed_items_longer", "mm hm uh huh", 1.1, True),
    ("punctuated", "Yeah, sure!", 1.0, True),
    ("yeah_period", "yeah.", 0.5, True),
    ("uh_huh_period", "Uh-huh.", 0.6, True),
    ("repeated_with_comma", "mm-hm, mm-hm", 1.2, True),
    ("duration_exactly_max", "yeah", 1.2, True),
    ("yeah_but", "yeah but", 0.8, False),
    ("okay_so_i_want", "okay so I want", 0.9, False),
    ("right_that_works", "right, that works", 1.0, False),
    ("yeah_book_it", "yeah book it", 1.0, False),
    ("sure_thing", "sure thing", 0.8, False),
    ("i_see_what_you_mean", "i see what you mean", 1.2, False),
    ("got_it_thanks", "got it thanks", 0.9, False),
    ("bare_no", "no", 0.5, False),
    ("bare_uh", "uh", 0.5, False),  # often the start of a sentence
    ("bare_um", "um", 0.5, False),
    ("ah_no", "ah no", 0.7, False),
    ("mm_no", "mm, no", 0.8, False),
    ("bare_yes", "yes", 0.5, False),
    ("maybe", "maybe", 0.6, False),
    ("stretched_okaaay", "okaaay", 1.0, False),
    ("long_okaaay", "okaaay", 1.5, False),
    ("just_over_max", "yeah", 1.21, False),
    ("empty_short", "", 0.3, True),
    ("empty_boundary", "", 0.4, False),
    ("blank_short", "   ", 0.2, True),
    ("noise_only", "...", 0.3, True),
    ("long_non_lexicon", "yes definitely book it for me", 1.0, False),
]


@pytest.mark.parametrize(
    ("text", "duration_s", "expected"),
    [(c[1], c[2], c[3]) for c in CASES],
    ids=[c[0] for c in CASES],
)
def test_backchannel_table(text: str, duration_s: float, expected: bool) -> None:
    assert BackchannelClassifier().is_backchannel(text, duration_s) is expected


def test_duration_alone_is_not_enough() -> None:
    classifier = BackchannelClassifier()
    assert classifier.is_backchannel("yeah", 1.2) is True
    assert classifier.is_backchannel("yeah", 1.2001) is False


def test_empty_transcript_needs_to_be_very_short() -> None:
    classifier = BackchannelClassifier()
    assert classifier.is_backchannel("", 0.0) is True
    assert classifier.is_backchannel("", 0.399) is True
    assert classifier.is_backchannel("", 0.4) is False
    assert classifier.is_backchannel("", 0.8) is False


def test_backchannel_lexicon_uses_normalized_text() -> None:
    classifier = BackchannelClassifier()
    for text in ("mm-hm", "mm hmm", "mhm", "MM-HMM"):
        assert classifier.is_backchannel(text, 0.9) is True
    for text in ("uh-huh", "uh huh", "Uh-Huh!"):
        assert classifier.is_backchannel(text, 0.9) is True
    for text in ("ok", "okay", "OK"):
        assert classifier.is_backchannel(text, 0.9) is True
    for text in ("yep", "yup", "yeah"):
        assert classifier.is_backchannel(text, 0.9) is True
