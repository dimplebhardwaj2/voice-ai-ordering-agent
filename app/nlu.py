"""Rule-based NLU: turn ASR text into an intent plus menu entities.

Deliberately boring and dependency-free so the whole ordering flow is testable
offline and deterministic. It is also the natural seam for an upgrade: replace
:func:`parse` with an LLM call (function/tool calling works well here) that
returns the same :class:`NLUResult`, and the state machine keeps working
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .menu import Category, ItemOption, Menu, MenuItem, Modifier
from .models import Intent, SelectedOption
from .text import contains_any, normalize, quantity_before

# --- phrase tables (tune these for your restaurant's callers) ---------------

HANDOFF_PHRASES = (
    "human",
    "real person",
    "actual person",
    "manager",
    "representative",
    "operator",
    "someone else",
    "talk to a person",
)
CANCEL_SCOPE_PHRASES = ("order", "everything", "all of it", "whole thing", "that", "it")
CANCEL_TRIGGER_PHRASES = ("cancel", "scrap", "forget", "start over", "start again", "nix")
GOODBYE_PHRASES = ("goodbye", "good bye", "bye", "bye bye", "hang up", "i have to go", "gotta go")
ASK_ORDER_PHRASES = (
    "what is my order",
    "what did i order",
    "what do i have",
    "what is on my order",
    "read back",
    "read me my order",
    "repeat my order",
    "repeat the order",
    "my order so far",
    "what is in my order",
)
REPEAT_PHRASES = (
    "repeat",
    "say that again",
    "one more time",
    "come again",
    "what did you say",
    "i did not hear",
    "i did not catch",
    "pardon",
    "sorry what",
)
LIST_MENU_PHRASES = (
    "menu",
    "what do you have",
    "what have you got",
    "what do you got",
    "what are my options",
    "what are the options",
    "what kind of",
    "what kinds of",
    "what type of",
    "what types of",
    "what sort of",
    "options",
    "specials",
    "what is good",
    "recommend",
)
ASK_TOTAL_PHRASES = (
    "how much",
    "what is my total",
    "the total",
    "my total",
    "what do i owe",
    "what will that cost",
    "what does that cost",
    "how expensive",
    "the damage",
)
REMOVE_PHRASES = (
    "remove",
    "take off",
    "take that off",
    "get rid of",
    "delete",
    "drop the",
    "scratch the",
    "lose the",
    "i do not want",
    "i changed my mind about",
)
DONE_PHRASES = (
    "that is all",
    "that is it",
    "that is everything",
    "nothing else",
    "no more",
    "i am done",
    "i am good",
    "we are good",
    "that will be it",
    "that will do",
    "all set",
    "place my order",
    "place the order",
    "submit my order",
    "complete my order",
    "check out",
    "checkout",
    "that is it thanks",
    "finish",
    "done",
)
AFFIRM_PHRASES = (
    "yes",
    "yeah",
    "yep",
    "yup",
    "sure",
    "ok",
    "okay",
    "correct",
    "that is right",
    "right",
    "sounds good",
    "sounds great",
    "please do",
    "please",
    "absolutely",
    "definitely",
    "of course",
    "go ahead",
    "do it",
    "confirm",
    "confirmed",
    "perfect",
    "great",
    "why not",
    "let us do it",
    "uh huh",
)
DENY_PHRASES = (
    "no",
    "nope",
    "nah",
    "no thanks",
    "no thank you",
    "not really",
    "i am fine",
    "i am ok",
    "that is wrong",
    "not right",
    "incorrect",
    "negative",
    "do not",
    "no i am good",
    "skip it",
    "pass",
)
ADD_VERB_PHRASES = (
    "add",
    "get",
    "give me",
    "i want",
    "i would like",
    "i will take",
    "i will have",
    "can i",
    "could i",
    "let me get",
    "throw in",
    "make it",
    "order",
)
#: Questions *about* an item ("what comes on the veggie supreme?") — the caller
#: is browsing, not ordering, so these must not add anything to the order.
ITEM_QUESTION_PHRASES = (
    "do you have",
    "do you guys have",
    "do you carry",
    "what is on",
    "what comes on",
    "what comes with",
    "is there",
    "tell me about",
    "how big is",
    "what is in",
)


@dataclass
class ItemMention:
    """A menu item the caller named, with anything they said about it."""

    item: MenuItem
    quantity: int = 1
    options: list[SelectedOption] = field(default_factory=list)
    modifiers: list[Modifier] = field(default_factory=list)
    alias: str = ""
    #: True when the caller actually said a number ("two cokes"). Lets removal
    #: distinguish "remove one pizza" from "remove the pizza".
    explicit_quantity: bool = False


@dataclass
class NLUResult:
    intent: Intent
    text: str
    raw_text: str
    mentions: list[ItemMention] = field(default_factory=list)
    #: Modifiers matched against the *context* item (the line being customized
    #: or the last line added) that are not part of a new item mention.
    modifiers: list[Modifier] = field(default_factory=list)
    category: Category | None = None
    confidence: float = 0.0

    @property
    def has_items(self) -> bool:
        return bool(self.mentions)

    @property
    def primary(self) -> ItemMention | None:
        return self.mentions[0] if self.mentions else None


def parse(
    text: str,
    menu: Menu,
    *,
    context_item: MenuItem | None = None,
    context_option: ItemOption | None = None,
) -> NLUResult:
    """Classify one caller utterance.

    ``context_item`` is the line item currently in focus. It lets the parser
    resolve modifiers ("no onions", "extra cheese") that only make sense
    relative to something already on the order. ``context_option`` is the option
    the agent just asked about, so a bare "large" is recognized as an answer
    rather than reported as unintelligible.
    """
    raw = text or ""
    norm = normalize(raw)
    if not norm:
        return NLUResult(intent=Intent.SILENCE, text="", raw_text=raw, confidence=1.0)

    mentions = _build_mentions(menu, norm)
    residual = _blank_spans(norm, menu, mentions)
    modifiers = context_item.match_modifiers(residual) if context_item else []
    category = menu.match_category(residual) if not mentions else None
    answers_option = context_option is not None and context_option.match(residual) is not None

    intent, confidence = _classify(
        norm,
        mentions=mentions,
        modifiers=modifiers,
        category=category,
        answers_option=answers_option,
    )
    return NLUResult(
        intent=intent,
        text=norm,
        raw_text=raw,
        mentions=mentions,
        modifiers=modifiers,
        category=category,
        confidence=confidence,
    )


def _classify(
    text: str,
    *,
    mentions: list[ItemMention],
    modifiers: list[Modifier],
    category: Category | None,
    answers_option: bool = False,
) -> tuple[Intent, float]:
    """Priority-ordered rules. Earlier rules win; order here is the whole design."""
    if contains_any(text, HANDOFF_PHRASES):
        return Intent.HANDOFF, 0.9

    # "cancel the pizza" removes a line; "cancel my order" ends the order.
    if contains_any(text, CANCEL_TRIGGER_PHRASES):
        if mentions:
            return Intent.REMOVE_ITEM, 0.8
        if contains_any(text, CANCEL_SCOPE_PHRASES) or contains_any(
            text, ("start over", "start again")
        ):
            return Intent.CANCEL_ORDER, 0.9

    if contains_any(text, ASK_ORDER_PHRASES):
        return Intent.ASK_ORDER, 0.9
    if contains_any(text, ASK_TOTAL_PHRASES):
        return Intent.ASK_TOTAL, 0.9
    if contains_any(text, REPEAT_PHRASES):
        return Intent.REPEAT, 0.9
    if contains_any(text, REMOVE_PHRASES):
        return Intent.REMOVE_ITEM, 0.85

    if mentions:
        if contains_any(text, ITEM_QUESTION_PHRASES):
            return Intent.LIST_MENU, 0.75
        return Intent.ADD_ITEM, 0.9 if contains_any(text, ADD_VERB_PHRASES) else 0.75

    # An answer to the option the agent just asked ("large", "in a can").
    if answers_option:
        return Intent.CUSTOMIZE, 0.85

    if contains_any(text, DONE_PHRASES):
        return Intent.DONE_ORDERING, 0.9
    # "do you have X?" with nothing matched is still a menu question, not noise.
    if (
        contains_any(text, LIST_MENU_PHRASES)
        or contains_any(text, ITEM_QUESTION_PHRASES)
        or category is not None
    ):
        return Intent.LIST_MENU, 0.8
    if modifiers:
        return Intent.CUSTOMIZE, 0.8
    if contains_any(text, GOODBYE_PHRASES):
        return Intent.GOODBYE, 0.85

    # Affirm/deny last: they are short and would otherwise swallow richer turns
    # like "no onions please" or "yes, a large pepperoni".
    affirm = contains_any(text, AFFIRM_PHRASES)
    deny = contains_any(text, DENY_PHRASES)
    if affirm and not deny:
        return Intent.AFFIRM, 0.85
    if deny and not affirm:
        return Intent.DENY, 0.85
    if deny and affirm:
        # "yeah no" / "no yeah" — trust whichever came first.
        return (Intent.AFFIRM, 0.5) if text.find("y") < text.find("n") else (Intent.DENY, 0.5)

    return Intent.UNKNOWN, 0.2


def _build_mentions(menu: Menu, text: str) -> list[ItemMention]:
    """Attach quantity, options, and modifiers to each item hit in ``text``."""
    hits = menu.scan_items(text)
    mentions: list[ItemMention] = []
    for index, hit in enumerate(hits):
        window_start = hits[index - 1].end if index else 0
        window_end = hits[index + 1].start if index + 1 < len(hits) else len(text)
        window = text[window_start:window_end]
        # Blank the item's own name inside its window: "a pepperoni pizza" must
        # not also register the "extra pepperoni" topping.
        local_start = hit.start - window_start
        modifier_window = (
            window[:local_start]
            + " " * (hit.end - hit.start)
            + window[local_start + (hit.end - hit.start) :]
        )

        options: list[SelectedOption] = []
        for option in hit.item.options:
            choice = option.match(window)
            if choice is not None:
                options.append(option.selection(choice))

        quantity = quantity_before(text, hit.start)
        mentions.append(
            ItemMention(
                item=hit.item,
                quantity=quantity or 1,
                options=options,
                modifiers=hit.item.match_modifiers(modifier_window),
                alias=hit.alias,
                explicit_quantity=quantity is not None,
            )
        )
    return mentions


def _blank_spans(text: str, menu: Menu, mentions: list[ItemMention]) -> str:
    """Blank out item-name spans so modifier matching cannot re-read them.

    Without this, "add pepperoni" against a Margherita would match both the
    Pepperoni Pizza item and the "add pepperoni" topping.
    """
    if not mentions:
        return text
    mentioned_ids = {mention.item.id for mention in mentions}
    blanked = list(text)
    for hit in menu.scan_items(text):
        if hit.item.id in mentioned_ids:
            for index in range(hit.start, hit.end):
                blanked[index] = " "
    return "".join(blanked)
