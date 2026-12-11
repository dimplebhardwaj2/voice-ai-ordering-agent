"""Order flow tests: building the cart, pricing, upsell, confirmation, closing."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.models import ConversationState, Intent, OrderStatus
from app.state_machine import OrderingAgent

S = ConversationState


def run(agent: OrderingAgent, ctx, utterances: list[str]):
    """Drive a whole conversation and return the final turn."""
    turn = None
    for utterance in utterances:
        turn = agent.handle(ctx, utterance)
    return turn


# --- the happy path ---------------------------------------------------------
def test_full_happy_path(agent, ctx):
    turn = run(
        agent,
        ctx,
        [
            "hi, I'd like a large pepperoni pizza",
            "that's all",
            "no thanks",
            "yes that's right",
        ],
    )
    assert turn.state is S.CLOSING
    assert turn.ended is True
    assert turn.order.status is OrderStatus.CONFIRMED
    assert turn.order.order_id
    assert turn.has_event("order_confirmed")
    assert [line.item_id for line in turn.order.items] == ["pizza_pepperoni"]


def test_states_visited_in_order(agent, ctx):
    visited = [ctx.state]
    for utterance in ["a large pepperoni pizza", "that's all", "no thanks", "yes"]:
        visited.append(agent.handle(ctx, utterance).state)
    assert visited == [
        S.GREETING,
        S.MENU_NAVIGATION,
        S.UPSELL,
        S.ORDER_CONFIRMATION,
        S.CLOSING,
    ]


def test_customization_is_visited_when_an_option_is_missing(agent, ctx):
    visited = [agent.handle(ctx, "a margherita pizza").state]
    visited.append(agent.handle(ctx, "medium").state)
    assert visited == [S.ITEM_CUSTOMIZATION, S.MENU_NAVIGATION]


# --- cart mechanics ---------------------------------------------------------
def test_multiple_items_in_one_utterance(say):
    turn = say("can I get garlic knots and a caesar salad")
    assert [line.item_id for line in turn.order.items] == ["side_garlic_knots", "salad_caesar"]


def test_quantity_words_are_understood(say):
    turn = say("two orders of garlic knots")
    assert turn.order.items[0].quantity == 2
    assert turn.order.item_count == 2


def test_identical_items_merge_into_one_line(say):
    say("garlic knots")
    turn = say("actually make it another garlic knots")
    assert len(turn.order.items) == 1
    assert turn.order.items[0].quantity == 2
    assert turn.has_event("item_quantity_updated")


def test_differently_customized_items_stay_separate(say):
    say("a large pepperoni pizza")
    turn = say("and a small pepperoni pizza")
    assert len(turn.order.items) == 2


def test_modifier_applies_to_the_last_item(say):
    say("a large pepperoni pizza")
    turn = say("extra cheese on that")
    assert [mod.id for mod in turn.order.items[0].modifiers] == ["extra_cheese"]
    assert turn.intent is Intent.CUSTOMIZE


def test_negative_modifier_is_not_read_as_a_refusal(say):
    say("a large veggie supreme")
    turn = say("no onions please")
    assert turn.intent is Intent.CUSTOMIZE
    assert [mod.id for mod in turn.order.items[0].modifiers] == ["no_onions"]
    assert turn.state is S.MENU_NAVIGATION


def test_duplicate_modifier_is_not_added_twice(say):
    say("a large pepperoni pizza")
    say("extra cheese")
    turn = say("extra cheese")
    assert len(turn.order.items[0].modifiers) == 1
    assert turn.has_event("modifier_duplicate")


def test_remove_item_by_name(say):
    say("garlic knots and a caesar salad")
    turn = say("actually remove the salad")
    assert [line.item_id for line in turn.order.items] == ["side_garlic_knots"]
    assert turn.has_event("item_removed:salad_caesar")


def test_remove_without_naming_removes_the_last_item(say):
    say("garlic knots")
    say("and a caesar salad")
    turn = say("take that off")
    assert [line.item_id for line in turn.order.items] == ["side_garlic_knots"]


def test_remove_unknown_item_leaves_the_order_alone(say):
    say("garlic knots")
    turn = say("remove the tiramisu")
    assert turn.order.item_count == 1
    assert turn.has_event("remove_failed:not_found")


def test_removing_everything_reopens_the_order(say):
    say("garlic knots")
    turn = say("remove the garlic knots")
    assert turn.order.is_empty
    assert turn.state is S.MENU_NAVIGATION


def test_cancelling_the_pizza_is_not_cancelling_the_order(say):
    say("garlic knots and a caesar salad")
    turn = say("cancel the caesar salad")
    assert turn.intent is Intent.REMOVE_ITEM
    assert turn.order.item_count == 1
    assert not turn.ended


# --- pricing ----------------------------------------------------------------
def test_line_pricing_includes_options_and_modifiers(say, menu):
    say("a large pepperoni pizza")
    turn = say("with extra cheese")
    line = turn.order.items[0]
    base = menu.item("pizza_pepperoni").base_price  # 14.00
    large = menu.item("pizza_pepperoni").option("size").choice("large").price_delta  # 6.00
    cheese = next(mod for mod in menu.item("pizza_pepperoni").modifiers if mod.id == "extra_cheese")
    assert line.unit_price == base + large + cheese.price
    assert line.line_total == line.unit_price


def test_quantity_multiplies_the_line_total(say):
    turn = say("three orders of garlic knots")
    assert turn.order.items[0].line_total == Decimal("18.00")


def test_totals_add_up_with_tax(say, menu):
    turn = say("garlic knots and a caesar salad")  # 6.00 + 8.50
    order = turn.order
    assert order.subtotal == Decimal("14.50")
    assert order.tax_rate == Decimal(str(menu.restaurant.tax_rate))
    assert order.tax == Decimal("1.27")  # 14.50 * 0.0875 = 1.26875, rounded
    assert order.total == Decimal("15.77")
    assert order.total == order.subtotal + order.tax


def test_money_never_drifts_over_many_items(say):
    turn = say("three orders of garlic knots and two caesar salads")
    order = turn.order
    assert order.subtotal == sum(line.line_total for line in order.items)
    assert order.total == order.subtotal + order.tax
    assert order.total.as_tuple().exponent == -2  # exactly two decimal places


# --- upsell -----------------------------------------------------------------
def test_upsell_is_offered_once_and_is_deterministic(agent, ctx):
    turn = run(agent, ctx, ["a large pepperoni pizza", "that's all"])
    assert turn.state is S.UPSELL
    assert turn.has_event("upsell_offered:side_garlic_knots")
    assert ctx.upsells_offered == ["side_garlic_knots"]


def test_upsell_suggestion_is_stable_across_runs(agent):
    offers = []
    for index in range(3):
        ctx = agent.new_context(f"stable-{index}")
        agent.greet(ctx)
        agent.handle(ctx, "a large pepperoni pizza and a cola in a can")
        offers.append(agent.handle(ctx, "that's all").reply)
    assert len(set(offers)) == 1


def test_accepted_upsell_lands_on_the_order(agent, ctx):
    turn = run(agent, ctx, ["a large pepperoni pizza", "that's all", "sure, why not"])
    assert turn.has_event("upsell_accepted:side_garlic_knots")
    assert "side_garlic_knots" in [line.item_id for line in turn.order.items]
    assert turn.state is S.ORDER_CONFIRMATION
    assert ctx.upsells_accepted == 1


def test_declined_upsell_goes_straight_to_confirmation(agent, ctx):
    turn = run(agent, ctx, ["a large pepperoni pizza", "that's all", "no thanks"])
    assert turn.has_event("upsell_declined:side_garlic_knots")
    assert turn.state is S.ORDER_CONFIRMATION
    assert turn.order.item_count == 1


def test_upsell_that_needs_an_option_detours_then_returns_to_confirmation(agent, menu, settings):
    """Accepting a drink means asking the size, then resuming checkout."""
    agent = OrderingAgent(menu, settings)
    ctx = agent.new_context("upsell-detour")
    agent.greet(ctx)
    agent.handle(ctx, "garlic knots")  # upsells a cola, which needs a size
    offer = agent.handle(ctx, "that's all")
    assert offer.has_event("upsell_offered:drink_cola")

    detour = agent.handle(ctx, "yes please")
    assert detour.state is S.ITEM_CUSTOMIZATION
    assert ctx.return_state is S.ORDER_CONFIRMATION

    resumed = agent.handle(ctx, "a can")
    assert resumed.state is S.ORDER_CONFIRMATION
    assert ctx.return_state is None
    assert "Cola in a can" in resumed.reply


def test_upsell_is_not_offered_twice(agent, ctx):
    """Going back to change the order must not re-pitch the same add-on."""
    run(agent, ctx, ["a large pepperoni pizza", "that's all", "no thanks", "no, that's wrong"])
    assert ctx.state is S.MENU_NAVIGATION

    agent.handle(ctx, "add a caesar salad")
    turn = agent.handle(ctx, "that's all")
    assert turn.state is S.ORDER_CONFIRMATION
    assert len(ctx.upsells_offered) == 1


def test_done_at_confirmation_places_the_order(agent, ctx):
    turn = run(agent, ctx, ["garlic knots", "that's all", "no thanks", "that's all"])
    assert turn.order.status is OrderStatus.CONFIRMED
    assert turn.ended


def test_upsell_can_be_disabled(menu, settings):
    settings.max_upsell_attempts = 0
    agent = OrderingAgent(menu, settings)
    ctx = agent.new_context("no-upsell")
    agent.greet(ctx)
    agent.handle(ctx, "a large pepperoni pizza")
    turn = agent.handle(ctx, "that's all")
    assert turn.state is S.ORDER_CONFIRMATION
    assert ctx.upsells_offered == []


def test_naming_a_different_item_at_the_upsell(agent, ctx):
    turn = run(agent, ctx, ["a large pepperoni pizza", "that's all", "no, but add a cannoli"])
    assert "dessert_cannoli" in [line.item_id for line in turn.order.items]
    assert turn.state is S.ORDER_CONFIRMATION


# --- confirmation -----------------------------------------------------------
def test_confirmation_reads_back_every_line_and_the_total(agent, ctx):
    turn = run(agent, ctx, ["a large pepperoni pizza and garlic knots", "that's all", "no thanks"])
    assert "large Pepperoni Pizza" in turn.reply
    assert "Garlic Knots" in turn.reply
    assert "dollars" in turn.reply
    assert turn.reply.rstrip().endswith("?")


def test_rejecting_the_readback_returns_to_ordering(agent, ctx):
    turn = run(
        agent, ctx, ["a large pepperoni pizza", "that's all", "no thanks", "no that's wrong"]
    )
    assert turn.state is S.MENU_NAVIGATION
    assert turn.has_event("confirmation_rejected")
    assert turn.order.status is OrderStatus.DRAFT


def test_adding_an_item_at_confirmation_re_confirms(agent, ctx):
    turn = run(
        agent,
        ctx,
        ["a large pepperoni pizza", "that's all", "no thanks", "oh wait, add a cannoli"],
    )
    assert turn.state is S.ORDER_CONFIRMATION
    assert turn.order.item_count == 2
    assert "Cannoli" in turn.reply


def test_removing_an_item_at_confirmation_re_confirms(agent, ctx):
    turn = run(
        agent,
        ctx,
        [
            "a large pepperoni pizza and garlic knots",
            "that's all",
            "no thanks",
            "take off the garlic knots",
        ],
    )
    assert turn.state is S.ORDER_CONFIRMATION
    assert [line.item_id for line in turn.order.items] == ["pizza_pepperoni"]


def test_removing_everything_at_confirmation_reopens_ordering(agent, ctx):
    turn = run(
        agent,
        ctx,
        ["garlic knots", "that's all", "no thanks", "actually remove the garlic knots"],
    )
    assert turn.state is S.MENU_NAVIGATION
    assert turn.order.is_empty


def test_unclear_answer_at_confirmation_re_asks(agent, ctx):
    turn = run(agent, ctx, ["a large pepperoni pizza", "that's all", "no thanks", "hmm well"])
    assert turn.state is S.ORDER_CONFIRMATION
    assert turn.has_event("confirmation_reprompt")
    assert "yes or no" in turn.reply.lower()


def test_place_the_order_shortcut_confirms(agent, ctx):
    turn = run(agent, ctx, ["a large pepperoni pizza", "that's all", "no thanks", "place my order"])
    assert turn.order.status is OrderStatus.CONFIRMED
    assert turn.ended


# --- closing ----------------------------------------------------------------
def test_closing_reads_the_order_id_and_pickup_time(agent, ctx, menu):
    turn = run(agent, ctx, ["garlic knots", "that's all", "no thanks", "yes"])
    assert turn.order.order_id.startswith("NS-")
    assert str(menu.restaurant.est_prep_minutes) in turn.reply
    assert menu.restaurant.name in turn.reply


def test_order_ids_are_unique_per_call(agent):
    ids = set()
    for index in range(5):
        ctx = agent.new_context(f"call-{index}")
        agent.greet(ctx)
        run(agent, ctx, ["garlic knots", "that's all", "no thanks", "yes"])
        ids.add(ctx.order.order_id)
    assert len(ids) == 5


def test_empty_order_cannot_be_confirmed(agent, ctx):
    turn = run(agent, ctx, ["hi", "that's all"])
    assert turn.state is S.MENU_NAVIGATION
    assert turn.has_event("finish_blocked:empty_order")
    assert turn.order.status is OrderStatus.DRAFT


def test_goodbye_with_an_empty_order_just_closes(say):
    turn = say("actually never mind, goodbye")
    assert turn.state is S.CLOSING
    assert turn.ended
    assert turn.order.status is OrderStatus.DRAFT


def test_goodbye_with_items_offers_to_finish_the_order(say):
    say("garlic knots")
    turn = say("ok I have to go")
    assert turn.state in (S.UPSELL, S.ORDER_CONFIRMATION)
    assert not turn.ended


@pytest.mark.parametrize(
    "script,expected_ids",
    [
        (["a margherita", "large", "that's all", "no", "yes"], ["pizza_margherita"]),
        (["two cannolis", "that's all", "no", "yes"], ["dessert_cannoli"]),
        (
            ["wings and a lemonade", "a can", "that's all", "no", "yes"],
            ["side_wings", "drink_lemonade"],
        ),
    ],
)
def test_scripted_orders_reach_confirmation(agent, ctx, script, expected_ids):
    turn = run(agent, ctx, script)
    assert turn.order.status is OrderStatus.CONFIRMED, turn.reply
    assert [line.item_id for line in turn.order.items] == expected_ids
