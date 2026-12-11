"""Everything the agent says, in one place.

Prompts are pure functions of menu/order data — no randomness — so tests are
deterministic and so a prompt tweak never needs a state-machine change. Two
rules of thumb for editing these:

* Keep turns short. Callers interrupt anything longer than ~2 sentences.
* Always end with a question, so the caller knows it is their turn.
"""

from __future__ import annotations

from .menu import Category, ItemOption, Menu, MenuItem
from .models import Order, join_spoken
from .money import say_money


# --- opening ---------------------------------------------------------------
def greeting(menu: Menu) -> str:
    restaurant = menu.restaurant
    return (
        f"Thanks for calling {restaurant.name}! This is {restaurant.agent_name}, "
        "the automated ordering assistant. What can I get for you today?"
    )


def start_order() -> str:
    return "Sure thing. What would you like to order?"


# --- browsing --------------------------------------------------------------
def menu_overview(menu: Menu) -> str:
    names = [category.name.lower() for category in menu.categories]
    return f"We have {join_spoken(names)}. Which sounds good?"


def category_items(menu: Menu, category: Category, limit: int = 4) -> str:
    items = menu.items_in(category.id)[:limit]
    listed = join_spoken([f"{item.spoken_name} at {say_money(item.base_price)}" for item in items])
    return f"For {category.name.lower()}, we have {listed}. What would you like?"


def item_info(item: MenuItem) -> str:
    description = f" {item.description}" if item.description else ""
    return (
        f"The {item.spoken_name} is {say_money(item.base_price)}.{description} Would you like one?"
    )


def not_on_menu(menu: Menu) -> str:
    names = [category.name.lower() for category in menu.categories]
    return (
        f"Sorry, I do not think we have that. We do have {join_spoken(names)}. What would you like?"
    )


# --- building the order ----------------------------------------------------
def item_added(descriptions: list[str]) -> str:
    return f"Got it, {join_spoken(descriptions)}."


def quantity_updated(description: str, quantity: int) -> str:
    return f"Sure, that is now {quantity} {description}."


def item_removed(description: str) -> str:
    return f"Okay, I took the {description} off your order."


def nothing_to_remove() -> str:
    return "There is nothing on your order yet. What would you like?"


def modifiers_applied(description: str, modifier_names: list[str]) -> str:
    return f"Done — {join_spoken(modifier_names)} on the {description}."


def modifier_needs_item() -> str:
    return "Sure — which item should I put that on?"


def anything_else() -> str:
    return "Anything else?"


def option_question(item: MenuItem, option: ItemOption, prefix: str = "") -> str:
    prompt = option.prompt or f"Which {option.name} for the {item.spoken_name}?"
    lead = f"{prefix} " if prefix else ""
    return f"{lead}{prompt}"


def option_reprompt(item: MenuItem, option: ItemOption) -> str:
    return (
        f"Sorry, I did not catch the {option.name} for the {item.spoken_name}. "
        f"We have {option.spoken_choices()}."
    )


def option_defaulted(item: MenuItem, option: ItemOption, value: str) -> str:
    return f"I will put you down for a {value.replace('_', ' ')} {item.spoken_name}."


# --- upsell ----------------------------------------------------------------
def upsell(item: MenuItem) -> str:
    return f"Would you like to add {item.spoken_name} for {say_money(item.base_price)}?"


def upsell_declined() -> str:
    return "No problem."


# --- totals and confirmation ----------------------------------------------
def order_readback(order: Order) -> str:
    if order.is_empty:
        return "Your order is empty so far."
    return f"So far I have {join_spoken(order.describe_lines())}."


def total_line(order: Order) -> str:
    if order.is_empty:
        return "Your order is empty, so nothing yet."
    return (
        f"Your subtotal is {say_money(order.subtotal)}, "
        f"and with tax the total comes to {say_money(order.total)}."
    )


def confirmation(order: Order, prefix: str = "") -> str:
    lead = f"{prefix} " if prefix else ""
    return (
        f"{lead}Let me read that back: {join_spoken(order.describe_lines())}. "
        f"That is {say_money(order.total)} with tax. Is that correct?"
    )


def confirmation_reprompt() -> str:
    return "Should I go ahead and place that order? Please say yes or no."


def what_to_change() -> str:
    return "No problem — what would you like to change?"


def empty_order_prompt() -> str:
    return "I do not have anything on your order yet. What would you like?"


# --- closing ---------------------------------------------------------------
def order_placed(order: Order, menu: Menu) -> str:
    restaurant = menu.restaurant
    return (
        f"You are all set. Your order number is {_spell_order_id(order.order_id)}, "
        f"the total is {say_money(order.total)}, and it will be ready for "
        f"{order.fulfillment} in about {restaurant.est_prep_minutes} minutes. "
        f"Thanks for calling {restaurant.name}!"
    )


def order_cancelled(menu: Menu) -> str:
    return f"Okay, I have cancelled that order. Thanks for calling {menu.restaurant.name}. Goodbye!"


def goodbye_no_order(menu: Menu) -> str:
    return f"No problem. Thanks for calling {menu.restaurant.name} — have a great day!"


def handoff(menu: Menu) -> str:
    return (
        "Of course — let me get a team member on the line. "
        f"One moment please, and thanks for calling {menu.restaurant.name}."
    )


def call_already_closed() -> str:
    return "This call has already wrapped up. Thanks again, and goodbye!"


# --- error recovery --------------------------------------------------------
def did_not_understand() -> str:
    return "Sorry, I did not quite get that. Could you say it again?"


def did_not_understand_with_help(menu: Menu) -> str:
    names = [category.name.lower() for category in menu.categories]
    return (
        "Sorry, I am still not getting that. You can order from "
        f"{join_spoken(names)}, ask for our menu, or say 'human' to reach a person. "
        "What would you like?"
    )


def no_input() -> str:
    return "Sorry, I could not hear you."


def no_input_goodbye(menu: Menu) -> str:
    return (
        "I still cannot hear anything, so I will let you go. "
        f"Please call {menu.restaurant.name} back any time. Goodbye!"
    )


def _spell_order_id(order_id: str | None) -> str:
    """Read an order id digit-by-digit so callers can write it down."""
    if not order_id:
        return "pending"
    return " ".join(char if char.isalnum() else "dash" for char in order_id)
