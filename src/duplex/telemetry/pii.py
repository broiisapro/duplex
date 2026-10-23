"""PII masking for everything that leaves the process (PRD FR-1.18).

Durations and stage numbers are not sensitive; the text around them is.  The
agent sees phone numbers, email addresses and caller names in tool arguments,
transcripts and model output, and the project's rule is that none of those
leave the process unmasked -- logs, the ``tool.call`` data-channel event, OTel
span attributes and events, and ``trace.v1.json`` all use the helpers here.

Masking rules:

* **Phone numbers** (any common North American format -- ``+1``, parentheses,
  spaces, dots, dashes, or bare digits) become ``***-***-1234`` with the last
  four digits kept, matching the clinic's ``mask_phone`` convention.
* **Email addresses** become ``[email]``; the local part and the domain are
  both caller data.
* **Caller names** -- the ``caller_name`` tool argument -- become ``[name]``.
  This is key-driven: :func:`mask_text` handles ``caller_name=...`` and
  ``"caller_name": "..."`` fragments, and :func:`mask_attrs` replaces values
  whose attribute key ends in ``caller_name`` regardless of shape.

``mask_attrs`` is the entry point for span attributes and events: it walks
mappings and lists, masks every string value, and returns a new structure.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

__all__ = ["MASKED_EMAIL", "MASKED_NAME", "mask_attrs", "mask_phone", "mask_text"]

MASKED_EMAIL = "[email]"
MASKED_NAME = "[name]"

#: A North American phone number.  The lookarounds keep the match inside a
#: digit run; the optional ``1``/``+1`` prefix covers the international form.
_PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")

_EMAIL = re.compile(r"(?<![\w.%+-])[\w.%+-]+@[\w-]+(?:\.[\w-]+)+(?![\w-])")

#: ``"caller_name": "Jane Doe"`` / ``caller_name='Jane Doe'`` -- the value is
#: replaced, the key and its quoting style survive.
_CALLER_NAME_QUOTED = re.compile(
    r"(?i)(\"caller_name\"\s*[:=]\s*|'caller_name'\s*[:=]\s*|caller_name\s*[:=]\s*)"
    r"([\"'])(.*?)\2"
)

#: ``caller_name=Jane Doe`` / ``caller_name: Jane Doe`` up to a delimiter.
_CALLER_NAME_BARE = re.compile(r"(?i)\b(caller_name\s*[:=]\s*)(?![\[\"'])([^,;&\n}\][]+)")

_NAME_KEYS = frozenset({"caller_name", "callername", "caller-name"})


def mask_phone(phone: str) -> str:
    """Mask a phone number, keeping the last four digits (``***-***-1234``)."""
    digits = "".join(character for character in phone if character.isdigit())
    last_four = digits[-4:] if len(digits) >= 4 else "****"
    return f"***-***-{last_four}"


def mask_text(text: str) -> str:
    """Mask phone numbers, email addresses and ``caller_name`` fragments in ``text``.

    Idempotent: masking an already-masked string returns it unchanged (the
    masked forms contain no phone-shaped or email-shaped runs).
    """
    if not text:
        return text
    masked = _CALLER_NAME_QUOTED.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[name]{match.group(2)}", text
    )
    masked = _CALLER_NAME_BARE.sub(lambda match: f"{match.group(1)}[name]", masked)
    masked = _EMAIL.sub(MASKED_EMAIL, masked)
    return _PHONE.sub(lambda match: mask_phone(match.group(0)), masked)


def mask_attrs(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a copy of ``attributes`` with every value masked for export.

    Values under a ``caller_name`` key become ``[name]`` whatever their type;
    every other string is passed through :func:`mask_text`; mappings and lists
    are walked recursively.  The input is never mutated.
    """
    if not attributes:
        return {}
    return {str(key): _mask_attr_value(key, value) for key, value in attributes.items()}


def _mask_attr_value(key: str, value: Any) -> Any:
    if _is_name_key(key):
        return MASKED_NAME
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, Mapping):
        return {
            str(item_key): _mask_attr_value(str(item_key), item) for item_key, item in value.items()
        }
    if isinstance(value, list):
        return [_mask_attr_value(key, item) for item in value]
    if isinstance(value, tuple):
        return tuple(_mask_attr_value(key, item) for item in value)
    return value


def _is_name_key(key: str) -> bool:
    """True for ``caller_name`` and namespaced forms such as ``tool.caller_name``."""
    last = key.rsplit(".", 1)[-1].strip().lower()
    return last in _NAME_KEYS
