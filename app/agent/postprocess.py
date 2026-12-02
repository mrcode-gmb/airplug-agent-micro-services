"""Reply post-processing.

Ported 1:1 from the reference backend implementation so the open-source
service returns byte-identical reply formatting:

1. Guarantee bullet items start on fresh line breaks.
2. Guarantee a valid amount is shown when one was pre-resolved
   (repairs accidental "₦0.00" glitches in the model reply).
"""

import re

_BULLET_RE = re.compile(r"(?<!\n)\s*[•*]\s*\*\*")
_TAP_RE = re.compile(r"(?<!\n)\s*(Please tap|Tap \*\*Confirm)", re.IGNORECASE)
_AMOUNT_LABEL_RE = re.compile(r"(\*\s*\*\*Amount\*\*:?\s*₦)0(?:\.00)?", re.IGNORECASE)
_AMOUNT_IS_RE = re.compile(r"(amount is\s*₦)0(?:\.00)?", re.IGNORECASE)


def format_amount(value: float) -> str:
    """Format like the backend's number_format($value, 2): thousands separator + 2 decimals."""
    return f"{value:,.2f}"


def normalize_reply(reply: str) -> str:
    """Guarantee bullet items are on fresh line breaks."""
    reply = _BULLET_RE.sub("\n* **", reply)
    reply = _TAP_RE.sub("\n\n\\1", reply)
    return reply


def fix_zero_amount(reply: str, known_amount: float) -> str:
    """Repair accidental ₦0.00 glitches using the pre-resolved amount.

    Uses an explicit group reference (\\g<1>) so amounts beginning with a
    digit can never be mistaken for a backreference.
    """
    if known_amount <= 0:
        return reply

    formatted = format_amount(known_amount)
    reply = _AMOUNT_LABEL_RE.sub(r"\g<1>" + formatted, reply)
    reply = _AMOUNT_IS_RE.sub(r"\g<1>" + formatted, reply)
    return reply
