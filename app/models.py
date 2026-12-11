"""Domain models: conversation states, intents, and the order being built.

These are plain pydantic models with no menu or provider dependencies, so they
serialize straight to JSON for the demo UI, a POS webhook, or a test assertion.
"""

from __future__ import annotations

from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, Field, computed_field

from .money import ZERO, Money, to_money


class ConversationState(str, Enum):
    """The states of the ordering call.

    The happy path is::

        GREETING -> MENU_NAVIGATION -> ITEM_CUSTOMIZATION
                 -> UPSELL -> ORDER_CONFIRMATION -> CLOSING
    """

    GREETING = "greeting"
    MENU_NAVIGATION = "menu_navigation"
    ITEM_CUSTOMIZATION = "item_customization"
    UPSELL = "upsell"
    ORDER_CONFIRMATION = "order_confirmation"
    CLOSING = "closing"


#: Every legal edge in the state machine. Anything else raises
#: :class:`~app.state_machine.InvalidTransition`, which keeps prompt-writing
#: mistakes from silently corrupting a call.
ALLOWED_TRANSITIONS: dict[ConversationState, frozenset[ConversationState]] = {
    ConversationState.GREETING: frozenset(
        {
            ConversationState.GREETING,
            ConversationState.MENU_NAVIGATION,
            ConversationState.ITEM_CUSTOMIZATION,
            ConversationState.CLOSING,
        }
    ),
    ConversationState.MENU_NAVIGATION: frozenset(
        {
            ConversationState.MENU_NAVIGATION,
            ConversationState.ITEM_CUSTOMIZATION,
            ConversationState.UPSELL,
            ConversationState.ORDER_CONFIRMATION,
            ConversationState.CLOSING,
        }
    ),
    ConversationState.ITEM_CUSTOMIZATION: frozenset(
        {
            ConversationState.ITEM_CUSTOMIZATION,
            ConversationState.MENU_NAVIGATION,
            ConversationState.UPSELL,
            ConversationState.ORDER_CONFIRMATION,
            ConversationState.CLOSING,
        }
    ),
    ConversationState.UPSELL: frozenset(
        {
            ConversationState.UPSELL,
            ConversationState.ITEM_CUSTOMIZATION,
            ConversationState.MENU_NAVIGATION,
            ConversationState.ORDER_CONFIRMATION,
            ConversationState.CLOSING,
        }
    ),
    ConversationState.ORDER_CONFIRMATION: frozenset(
        {
            ConversationState.ORDER_CONFIRMATION,
            ConversationState.MENU_NAVIGATION,
            ConversationState.ITEM_CUSTOMIZATION,
            ConversationState.CLOSING,
        }
    ),
    # Terminal: a closed call only ever stays closed.
    ConversationState.CLOSING: frozenset({ConversationState.CLOSING}),
}

TERMINAL_STATES = frozenset({ConversationState.CLOSING})


class Intent(str, Enum):
    """Intents the rule-based NLU can recognize in a caller utterance."""

    ADD_ITEM = "add_item"
    REMOVE_ITEM = "remove_item"
    CUSTOMIZE = "customize"
    LIST_MENU = "list_menu"
    ASK_TOTAL = "ask_total"
    ASK_ORDER = "ask_order"
    AFFIRM = "affirm"
    DENY = "deny"
    DONE_ORDERING = "done_ordering"
    CANCEL_ORDER = "cancel_order"
    REPEAT = "repeat"
    HANDOFF = "handoff"
    GOODBYE = "goodbye"
    SILENCE = "silence"
    UNKNOWN = "unknown"


class OrderStatus(str, Enum):
    DRAFT = "draft"
    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"


class SelectedOption(BaseModel):
    """A resolved choice for a required/optional item option (size, crust...).

    ``position``/``spoken``/``quiet`` come from the menu and control how the
    choice is read back: "a **large** Pepperoni Pizza" (prefix), "a Cola **in a
    can**" (suffix), "a Margherita **with gluten-free crust**" (detail), and
    nothing at all for defaults marked quiet.
    """

    name: str
    value: str
    label: str
    price_delta: Money = ZERO
    position: str = "prefix"
    spoken: str | None = None
    quiet: bool = False

    @property
    def spoken_text(self) -> str:
        return self.spoken or (
            self.label if self.position == "detail" else self.value.replace("_", " ")
        )


class SelectedModifier(BaseModel):
    """An add-on or removal applied to a line item (extra cheese, no onions)."""

    id: str
    name: str
    price: Money = ZERO


class OrderItem(BaseModel):
    """One line on the order.

    Prices are copied off the menu at add time so an order can be repriced,
    persisted, or replayed without loading the menu again.
    """

    line_id: str
    item_id: str
    name: str
    quantity: int = Field(default=1, ge=1)
    base_price: Money = ZERO
    options: list[SelectedOption] = Field(default_factory=list)
    modifiers: list[SelectedModifier] = Field(default_factory=list)
    notes: str | None = None

    @computed_field
    @property
    def unit_price(self) -> Money:
        extras = sum((opt.price_delta for opt in self.options), ZERO)
        extras += sum((mod.price for mod in self.modifiers), ZERO)
        return to_money(self.base_price + extras)

    @computed_field
    @property
    def line_total(self) -> Money:
        return to_money(self.unit_price * self.quantity)

    def option_value(self, name: str) -> str | None:
        for opt in self.options:
            if opt.name == name:
                return opt.value
        return None

    def set_option(self, option: SelectedOption) -> None:
        """Add or replace an option by name (re-asking size overwrites it)."""
        self.options = [opt for opt in self.options if opt.name != option.name]
        self.options.append(option)

    def add_modifier(self, modifier: SelectedModifier) -> bool:
        """Attach a modifier; returns False when it was already present."""
        if any(mod.id == modifier.id for mod in self.modifiers):
            return False
        self.modifiers.append(modifier)
        return True

    def describe(
        self,
        *,
        with_quantity: bool = True,
        with_article: bool = False,
        with_modifiers: bool = True,
    ) -> str:
        """Spoken description: ``two large Pepperoni Pizzas with extra cheese``.

        ``with_article`` adds "a"/"an" for single items, which reads far more
        naturally over the phone ("Got it, a large Margherita").
        """
        spoken = [opt for opt in self.options if not opt.quiet]
        head = self.name
        for option in spoken:
            if option.position == "prefix":
                head = f"{option.spoken_text} {head}"
        if with_quantity and self.quantity > 1:
            head = f"{_number_word(self.quantity)} {head}{'' if head.endswith('s') else 's'}"
        elif with_article and not head.endswith("s"):
            head = f"{'an' if head[:1].lower() in 'aeiou' else 'a'} {head}"
        for option in spoken:
            if option.position == "suffix":
                head = f"{head} {option.spoken_text}"
        detail_bits = [opt.spoken_text for opt in spoken if opt.position == "detail"]
        if with_modifiers:
            detail_bits += [mod.name for mod in self.modifiers]
        if detail_bits:
            head = f"{head} with {join_spoken(detail_bits)}"
        return head


class Order(BaseModel):
    """The in-progress (or finished) order for one call."""

    order_id: str | None = None
    status: OrderStatus = OrderStatus.DRAFT
    items: list[OrderItem] = Field(default_factory=list)
    tax_rate: Money = ZERO
    fulfillment: str = "pickup"
    line_seq: int = 0

    @computed_field
    @property
    def subtotal(self) -> Money:
        return to_money(sum((item.line_total for item in self.items), ZERO))

    @computed_field
    @property
    def tax(self) -> Money:
        return to_money(self.subtotal * Decimal(self.tax_rate))

    @computed_field
    @property
    def total(self) -> Money:
        return to_money(self.subtotal + self.tax)

    @computed_field
    @property
    def item_count(self) -> int:
        return sum(item.quantity for item in self.items)

    @property
    def is_empty(self) -> bool:
        return not self.items

    def next_line_id(self) -> str:
        self.line_seq += 1
        return f"L{self.line_seq}"

    def add_item(self, item: OrderItem) -> OrderItem:
        self.items.append(item)
        return item

    def find_line(self, line_id: str) -> OrderItem | None:
        return next((item for item in self.items if item.line_id == line_id), None)

    def find_by_item_id(self, item_id: str) -> OrderItem | None:
        """Most recently added line for a menu item id."""
        return next((item for item in reversed(self.items) if item.item_id == item_id), None)

    def remove_line(self, line_id: str) -> OrderItem | None:
        line = self.find_line(line_id)
        if line is not None:
            self.items.remove(line)
        return line

    @property
    def last_line(self) -> OrderItem | None:
        return self.items[-1] if self.items else None

    def clear(self) -> None:
        self.items.clear()

    def describe_lines(self, *, with_article: bool = True) -> list[str]:
        return [item.describe(with_article=with_article) for item in self.items]


class AgentTurn(BaseModel):
    """One agent response: what to say, where the call now is, and why."""

    reply: str
    state: ConversationState
    previous_state: ConversationState
    intent: Intent = Intent.UNKNOWN
    order: Order
    transcript: str | None = None
    ended: bool = False
    handoff: bool = False
    #: Machine-readable trace of what the turn did, e.g. ``["item_added:pizza_cola"]``.
    #: Handy for analytics and for asserting behaviour in tests.
    events: list[str] = Field(default_factory=list)

    def has_event(self, prefix: str) -> bool:
        return any(event == prefix or event.startswith(f"{prefix}:") for event in self.events)


_NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}


def _number_word(value: int) -> str:
    return _NUMBER_WORDS.get(value, str(value))


def join_spoken(parts: list[str]) -> str:
    """``['a', 'b', 'c'] -> 'a, b, and c'`` — reads naturally over the phone."""
    parts = [part for part in parts if part]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return f"{', '.join(parts[:-1])}, and {parts[-1]}"
