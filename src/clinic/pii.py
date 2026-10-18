"""PII masking for the fictional clinic's logs.

Names and phone numbers are stored with a proposal but are never logged and
never returned by the API. Any log line that ever needs a phone number must
use :func:`mask_phone`: only the last four digits survive, as ``***-***-1234``
(PRD FR-1.18 and the project's PII rules in PRD section 5).
"""

from __future__ import annotations

import re

_NON_DIGITS = re.compile(r"\D")


def mask_phone(phone: str | None) -> str:
    """Mask a phone number for logs, keeping at most the last four digits."""
    if not phone:
        return "***-***-****"
    digits = _NON_DIGITS.sub("", phone)
    last_four = digits[-4:] if len(digits) >= 4 else "****"
    return f"***-***-{last_four}"
