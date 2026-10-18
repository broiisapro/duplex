"""Phone masking: only the last four digits survive, whatever the input shape."""

from __future__ import annotations

from clinic.pii import mask_phone


def test_mask_phone_keeps_only_the_last_four_digits() -> None:
    assert mask_phone("+1 555 010 0134") == "***-***-0134"
    assert mask_phone("(555) 010-0134") == "***-***-0134"
    assert mask_phone("5550100134") == "***-***-0134"
    assert mask_phone("555-0134") == "***-***-0134"


def test_mask_phone_hides_short_or_empty_values() -> None:
    assert mask_phone("123") == "***-***-****"
    assert mask_phone("") == "***-***-****"
    assert mask_phone(None) == "***-***-****"


def test_mask_phone_never_contains_more_than_four_digits() -> None:
    masked = mask_phone("416 555 0199")
    digits = "".join(char for char in masked if char.isdigit())
    assert masked == "***-***-0199"
    assert len(digits) <= 4
