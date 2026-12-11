"""Menu loading/matching and intent recognition."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from app.menu import MenuError, load_menu
from app.models import Intent
from app.money import fmt_money, say_money, to_money
from app.nlu import parse
from app.text import normalize, quantity_before


# --- menu loading -----------------------------------------------------------
def test_demo_menu_loads(menu):
    assert menu.restaurant.name == "Nova Slice Pizzeria"
    assert len(menu.items) >= 8
    assert menu.restaurant.tax_rate == Decimal("0.0875")


def test_option_presets_are_expanded(menu):
    pizza = menu.item("pizza_margherita")
    assert [option.name for option in pizza.options] == ["size", "crust"]
    assert [option.name for option in pizza.required_options] == ["size"]
    assert pizza.option("size").choice("large").price_delta == Decimal("6.00")


def test_modifier_groups_are_expanded(menu):
    pizza = menu.item("pizza_pepperoni")
    assert "extra_cheese" in {mod.id for mod in pizza.modifiers}
    assert menu.item("salad_caesar").modifiers  # dressings group


def test_prices_are_exact_decimals(menu):
    assert menu.item("pizza_margherita").base_price == Decimal("12.50")
    assert isinstance(menu.item("pizza_margherita").base_price, Decimal)


def test_unknown_item_id_raises(menu):
    with pytest.raises(MenuError):
        menu.item("pizza_does_not_exist")


def test_missing_menu_file_raises(tmp_path):
    with pytest.raises(MenuError, match="not found"):
        load_menu(tmp_path / "nope.json")


def test_malformed_menu_file_raises(tmp_path):
    path = tmp_path / "menu.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(MenuError, match="valid JSON"):
        load_menu(path)


def test_dangling_upsell_reference_raises(tmp_path, menu_path):
    raw = json.loads(menu_path.read_text())
    raw["default_upsell_ids"] = ["item_that_does_not_exist"]
    path = tmp_path / "menu.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(MenuError, match="unknown item id"):
        load_menu(path)


def test_unknown_category_raises(tmp_path, menu_path):
    raw = json.loads(menu_path.read_text())
    raw["items"][0]["category"] = "not_a_category"
    path = tmp_path / "menu.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(MenuError, match="unknown category"):
        load_menu(path)


# --- item matching ----------------------------------------------------------
@pytest.mark.parametrize(
    "utterance,expected_id",
    [
        ("margherita", "pizza_margherita"),
        ("a margarita pizza", "pizza_margherita"),  # common ASR spelling
        ("cheese pizza", "pizza_margherita"),
        ("pepperoni", "pizza_pepperoni"),
        ("peperoni pizza", "pizza_pepperoni"),  # misspelling alias
        ("garlic bread", "side_garlic_knots"),
        ("hot wings", "side_wings"),
        ("a coke", "drink_cola"),
        ("some soda", "drink_cola"),
        ("tirimisu", "dessert_tiramisu"),
        ("canolis", "dessert_cannoli"),
    ],
)
def test_alias_matching(menu, utterance, expected_id):
    hits = menu.scan_items(normalize(utterance))
    assert [hit.item.id for hit in hits] == [expected_id]


def test_longest_alias_wins(menu):
    hits = menu.scan_items(normalize("a veggie supreme pizza"))
    assert [hit.item.id for hit in hits] == ["pizza_veggie_supreme"]


def test_same_item_named_twice_counts_once(menu):
    hits = menu.scan_items(normalize("pepperoni pizza, the pepperoni one"))
    assert len(hits) == 1


def test_multiple_items_keep_utterance_order(menu):
    hits = menu.scan_items(normalize("garlic knots, a cola, and a cannoli"))
    assert [hit.item.id for hit in hits] == ["side_garlic_knots", "drink_cola", "dessert_cannoli"]


def test_item_name_does_not_match_its_own_topping(menu):
    """ "a pepperoni pizza" must not also add the "extra pepperoni" topping."""
    result = parse("i want a pepperoni pizza", menu)
    mention = result.mentions[0]
    assert mention.item.id == "pizza_pepperoni"
    assert mention.modifiers == []


def test_options_attach_to_the_right_item(menu):
    result = parse("a large pepperoni pizza and a two liter cola", menu)
    by_id = {mention.item.id: mention for mention in result.mentions}
    assert by_id["pizza_pepperoni"].options[0].value == "large"
    assert by_id["drink_cola"].options[0].value == "two_liter"


def test_modifiers_attach_to_the_item_that_owns_them(menu):
    result = parse("a large veggie supreme with no onions and extra cheese", menu)
    modifier_ids = {mod.id for mod in result.mentions[0].modifiers}
    assert modifier_ids == {"no_onions", "extra_cheese"}


# --- quantities -------------------------------------------------------------
@pytest.mark.parametrize(
    "utterance,expected",
    [
        ("two pepperoni pizzas", 2),
        ("3 cannolis", 3),
        ("a dozen garlic knots", 12),
        ("a couple of cannolis", 2),
        ("a cola", 1),
        ("cola", 1),
    ],
)
def test_quantity_extraction(menu, utterance, expected):
    result = parse(utterance, menu)
    assert result.mentions[0].quantity == expected


def test_quantity_before_ignores_far_away_numbers():
    text = "two things happened before i ordered the cola"
    assert quantity_before(text, text.index("cola")) is None


def test_explicit_quantity_is_flagged(menu):
    assert parse("two cannolis", menu).mentions[0].explicit_quantity is True
    assert parse("a cannoli", menu).mentions[0].explicit_quantity is True
    assert parse("cannoli", menu).mentions[0].explicit_quantity is False


# --- intents ----------------------------------------------------------------
@pytest.mark.parametrize(
    "utterance,expected",
    [
        ("yes please", Intent.AFFIRM),
        ("yeah that's right", Intent.AFFIRM),
        ("sure", Intent.AFFIRM),
        ("no thanks", Intent.DENY),
        ("nope", Intent.DENY),
        ("that's all", Intent.DONE_ORDERING),
        ("i'm done", Intent.DONE_ORDERING),
        ("nothing else", Intent.DONE_ORDERING),
        ("place my order", Intent.DONE_ORDERING),
        ("what do you have", Intent.LIST_MENU),
        ("what kind of pizzas are there", Intent.LIST_MENU),
        ("how much is that", Intent.ASK_TOTAL),
        ("what's my total", Intent.ASK_TOTAL),
        ("what's my order so far", Intent.ASK_ORDER),
        ("can you say that again", Intent.REPEAT),
        ("let me talk to a human", Intent.HANDOFF),
        ("cancel my order", Intent.CANCEL_ORDER),
        ("start over", Intent.CANCEL_ORDER),
        ("goodbye", Intent.GOODBYE),
        ("remove the pizza", Intent.REMOVE_ITEM),
        ("take off the wings", Intent.REMOVE_ITEM),
        ("a large pepperoni pizza", Intent.ADD_ITEM),
        ("", Intent.SILENCE),
        ("   ", Intent.SILENCE),
        ("mmm blorf zzz", Intent.UNKNOWN),
    ],
)
def test_intent_classification(menu, utterance, expected):
    assert parse(utterance, menu).intent is expected


def test_item_question_is_browsing_not_ordering(menu):
    assert parse("do you have gluten free crust", menu).intent is Intent.LIST_MENU
    assert parse("what comes on the veggie supreme", menu).intent is Intent.LIST_MENU


def test_negation_of_a_topping_is_not_a_denial(menu):
    pizza = menu.item("pizza_veggie_supreme")
    result = parse("no onions", menu, context_item=pizza)
    assert result.intent is Intent.CUSTOMIZE
    assert [mod.id for mod in result.modifiers] == ["no_onions"]


def test_bare_no_is_still_a_denial_with_context(menu):
    pizza = menu.item("pizza_veggie_supreme")
    assert parse("no thanks", menu, context_item=pizza).intent is Intent.DENY


def test_option_answer_is_recognized_as_customization(menu):
    pizza = menu.item("pizza_margherita")
    result = parse("large", menu, context_item=pizza, context_option=pizza.option("size"))
    assert result.intent is Intent.CUSTOMIZE


def test_option_answer_without_context_is_unknown(menu):
    assert parse("large", menu).intent is Intent.UNKNOWN


def test_cancel_with_an_item_is_a_removal(menu):
    assert parse("cancel the pepperoni pizza", menu).intent is Intent.REMOVE_ITEM


# --- normalization ----------------------------------------------------------
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("I'd like a PIZZA!", "i would like a pizza"),
        ("That's it, thanks.", "that is it thanks"),
        ("  extra   spaces  ", "extra spaces"),
        ("gimme two cokes", "give me two cokes"),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


# --- money ------------------------------------------------------------------
def test_money_rounding_is_half_up():
    assert to_money("1.005") == Decimal("1.01")
    assert to_money(2.675) == Decimal("2.68")


def test_money_formatting():
    assert fmt_money(Decimal("1234.5")) == "$1,234.50"


@pytest.mark.parametrize(
    "amount,spoken",
    [
        ("0.99", "99 cents"),
        ("1.00", "1 dollar"),
        ("1.01", "1 dollar and 1 cent"),
        ("12.50", "12 dollars and 50 cents"),
        ("20.00", "20 dollars"),
    ],
)
def test_say_money_is_speech_friendly(amount, spoken):
    assert say_money(Decimal(amount)) == spoken
