"""Money helpers.

All prices are :class:`~decimal.Decimal` quantized to cents so that line totals,
tax, and order totals add up exactly. JSON responses serialize as plain numbers
(``12.5``) which is what the demo UI and most POS webhooks expect.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Annotated

from pydantic import PlainSerializer

CENTS = Decimal("0.01")
ZERO = Decimal("0.00")

Numeric = int | float | str | Decimal


def to_money(value: Numeric) -> Decimal:
    """Coerce anything number-like into a Decimal rounded to cents."""
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return dec.quantize(CENTS, rounding=ROUND_HALF_UP)


#: Decimal that serializes to a JSON number instead of a string.
Money = Annotated[
    Decimal,
    PlainSerializer(float, return_type=float, when_used="json"),
]


def fmt_money(amount: Numeric) -> str:
    """Human/screen formatting: ``$12.50``."""
    return f"${to_money(amount):,.2f}"


def say_money(amount: Numeric) -> str:
    """Speech-friendly formatting.

    TTS engines read ``$12.50`` inconsistently across voices and languages, so
    prompts spoken to a caller use this instead: ``12 dollars and 50 cents``.
    """
    total = to_money(amount)
    dollars = int(total)
    cents = int((total - dollars) * 100)
    dollar_word = "dollar" if dollars == 1 else "dollars"
    if cents == 0:
        return f"{dollars} {dollar_word}"
    cent_word = "cent" if cents == 1 else "cents"
    if dollars == 0:
        return f"{cents} {cent_word}"
    return f"{dollars} {dollar_word} and {cents} {cent_word}"
