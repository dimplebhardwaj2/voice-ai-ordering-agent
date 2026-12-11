"""Small text-normalization helpers shared by the menu matcher and the NLU.

ASR output is lowercase-ish, unpunctuated, and occasionally creative
("i'll take a lardge pepperoni"). Everything downstream works on normalized
text produced here so matching rules stay simple.
"""

from __future__ import annotations

import re

_PUNCTUATION = re.compile(r"[^\w\s%$.-]+")
_WHITESPACE = re.compile(r"\s+")
#: A period that is not a decimal point ("thanks." but not "12.50").
_STRAY_PERIOD = re.compile(r"(?<!\d)\.|\.(?!\d)")

#: Contractions and ASR quirks worth flattening before rule matching.
_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("i'd", "i would"),
    ("i'll", "i will"),
    ("i'm", "i am"),
    ("that's", "that is"),
    ("what's", "what is"),
    ("thats", "that is"),
    ("whats", "what is"),
    ("gimme", "give me"),
    ("lemme", "let me"),
    ("kinda", "kind of"),
    ("gonna", "going to"),
    ("wanna", "want to"),
    ("cuz", "because"),
    ("ya", "you"),
    ("uh", " "),
    ("um", " "),
)

NUMBER_WORDS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "couple": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "dozen": 12,
}


def normalize(text: str) -> str:
    """Lowercase, expand contractions, strip punctuation, collapse whitespace."""
    lowered = (text or "").lower().strip()
    for source, target in _REPLACEMENTS:
        lowered = re.sub(rf"\b{re.escape(source)}\b", target, lowered)
    stripped = _STRAY_PERIOD.sub(" ", _PUNCTUATION.sub(" ", lowered))
    return _WHITESPACE.sub(" ", stripped).strip()


def tokenize(text: str) -> list[str]:
    return normalize(text).split()


def contains_any(text: str, phrases: tuple[str, ...] | list[str]) -> bool:
    """Whole-word/phrase containment check against already-normalized text."""
    return any(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) for phrase in phrases)


def alias_pattern(alias: str) -> re.Pattern[str]:
    """Word-boundary pattern for a menu alias, tolerating a plural ``s``/``es``."""
    escaped = re.escape(alias)
    suffix = "" if alias.endswith(("s", "x", "z")) else "(?:s|es)?"
    return re.compile(rf"(?<!\w){escaped}{suffix}(?!\w)")


def quantity_before(text: str, start: int, *, window: int = 4) -> int | None:
    """Find the quantity a caller put in front of an item mention.

    ``"can i get two large pepperoni pizzas"`` → ``2`` for the pepperoni hit.
    Returns ``None`` when no number word appears in the preceding ``window``
    tokens, so callers can apply their own default.
    """
    preceding = text[:start].split()
    if not preceding:
        return None
    for token in reversed(preceding[-window:]):
        if token.isdigit():
            value = int(token)
            return value if 1 <= value <= 50 else None
        if token in NUMBER_WORDS:
            return NUMBER_WORDS[token]
    return None


def strip_span(text: str, start: int, end: int) -> str:
    """Remove a matched span so later passes do not re-match the same words."""
    return _WHITESPACE.sub(" ", f"{text[:start]} {text[end:]}").strip()
