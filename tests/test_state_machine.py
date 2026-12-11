"""State machine tests: transitions, guards, and per-state behaviour."""

from __future__ import annotations

import pytest

from app.models import ALLOWED_TRANSITIONS, ConversationState, Intent
from app.state_machine import InvalidTransition, OrderingAgent

S = ConversationState


# --- transition table -------------------------------------------------------
def test_every_state_has_a_transition_entry():
    assert set(ALLOWED_TRANSITIONS) == set(S)


def test_closing_is_terminal():
    assert ALLOWED_TRANSITIONS[S.CLOSING] == frozenset({S.CLOSING})


def test_every_state_can_reach_closing():
    """A caller can always hang up, ask for a human, or cancel."""
    for state in S:
        assert S.CLOSING in ALLOWED_TRANSITIONS[state], state


def test_can_transition_matches_table():
    assert OrderingAgent.can_transition(S.GREETING, S.MENU_NAVIGATION)
    assert not OrderingAgent.can_transition(S.GREETING, S.UPSELL)
    assert not OrderingAgent.can_transition(S.CLOSING, S.MENU_NAVIGATION)


def test_illegal_transition_raises(agent, ctx):
    ctx.state = S.CLOSING
    with pytest.raises(InvalidTransition) as excinfo:
        agent._transition(ctx, S.MENU_NAVIGATION)
    assert excinfo.value.source is S.CLOSING
    assert excinfo.value.target is S.MENU_NAVIGATION


def test_no_handler_can_produce_an_illegal_transition(agent, menu):
    """Fuzz every state against a spread of utterances; guards must never trip."""
    utterances = [
        "hello",
        "large pepperoni pizza",
        "medium",
        "extra cheese",
        "what do you have",
        "how much is that",
        "remove the pizza",
        "that's all",
        "yes",
        "no",
        "",
        "cancel my order",
        "let me talk to a human",
        "asdf qwerty",
        "goodbye",
        "two cokes and garlic knots",
    ]
    for state in S:
        for text in utterances:
            ctx = agent.new_context(f"fuzz-{state.value}")
            agent.greet(ctx)
            # Drive into the target state through the real flow where possible.
            if state is not S.GREETING:
                agent.handle(ctx, "a large pepperoni pizza")
            if state in (S.UPSELL, S.ORDER_CONFIRMATION, S.CLOSING):
                agent.handle(ctx, "that's all")
            if state in (S.ORDER_CONFIRMATION, S.CLOSING):
                agent.handle(ctx, "no thanks")
            if state is S.CLOSING:
                agent.handle(ctx, "yes")
            if state is S.ITEM_CUSTOMIZATION:
                agent.handle(ctx, "and a cola")
            assert ctx.state is state, f"setup failed for {state}"
            agent.handle(ctx, text)  # must not raise


# --- greeting ---------------------------------------------------------------
def test_greeting_mentions_restaurant_and_is_a_question(agent, menu):
    ctx = agent.new_context("s1")
    turn = agent.greet(ctx)
    assert menu.restaurant.name in turn.reply
    assert turn.reply.rstrip().endswith("?")
    assert turn.state is S.GREETING
    assert turn.events == ["call_started"]


def test_greeting_moves_to_menu_navigation_on_smalltalk(say):
    turn = say("hi there")
    assert turn.state is S.MENU_NAVIGATION


def test_greeting_accepts_an_order_immediately(say):
    turn = say("yeah can I get garlic knots")
    assert turn.state is S.MENU_NAVIGATION
    assert turn.has_event("item_added")
    assert turn.order.item_count == 1


# --- menu navigation --------------------------------------------------------
def test_list_menu_reads_categories(say, menu):
    turn = say("what do you have")
    assert turn.intent is Intent.LIST_MENU
    assert turn.state is S.MENU_NAVIGATION
    for category in menu.categories:
        assert category.name.lower() in turn.reply.lower()


def test_category_question_lists_items(say):
    turn = say("what kind of pizza do you have")
    assert "Margherita" in turn.reply


def test_item_question_does_not_add_to_order(say):
    turn = say("what comes on the veggie supreme")
    assert turn.order.is_empty
    assert turn.state is S.MENU_NAVIGATION


def test_greeting_absorbs_noise_without_an_error_prompt(say):
    """Callers talk over the greeting constantly; that is not a failed turn."""
    turn = say("wibble wobble")
    assert turn.has_event("greeting_done")
    assert not turn.has_event("not_understood")


def test_unknown_input_reprompts_then_offers_help(say, menu):
    say("hi")  # step past the greeting
    first = say("wibble wobble")
    assert first.intent is Intent.UNKNOWN
    assert first.has_event("not_understood")
    assert first.state is S.MENU_NAVIGATION

    second = say("blorp")
    assert second.has_event("not_understood_help")
    assert "human" in second.reply.lower()


def test_repeated_confusion_escalates_to_a_human(say, agent):
    say("hi")
    for _ in range(agent.AUTO_HANDOFF_AFTER - 1):
        say("zzzzz")
    final = say("zzzzz")
    assert final.handoff is True
    assert final.ended is True
    assert final.state is S.CLOSING


# --- item customization -----------------------------------------------------
def test_required_option_moves_to_customization(say):
    turn = say("I'd like a margherita pizza")
    assert turn.state is S.ITEM_CUSTOMIZATION
    assert turn.has_event("option_asked:size")
    assert "size" in turn.reply.lower()


def test_answering_the_option_returns_to_menu_navigation(say):
    say("I'd like a margherita pizza")
    turn = say("large")
    assert turn.state is S.MENU_NAVIGATION
    assert turn.has_event("option_set:size=large")
    assert turn.order.items[0].option_value("size") == "large"


def test_option_mentioned_up_front_skips_customization(say):
    turn = say("a large margherita please")
    assert turn.state is S.MENU_NAVIGATION
    assert turn.order.items[0].option_value("size") == "large"


def test_optional_option_is_defaulted_not_asked(say):
    say("a small margherita")
    assert "crust" not in (say("that's all").reply.lower())


def test_unanswered_option_falls_back_to_default_after_retries(say, agent):
    say("a margherita pizza")
    for _ in range(agent.MAX_OPTION_RETRIES):
        turn = say("mmm hmm what")
        assert turn.state is S.ITEM_CUSTOMIZATION
    final = say("still not answering")
    assert final.has_event("option_defaulted:size=small")
    assert final.state is S.MENU_NAVIGATION


def test_new_item_during_customization_keeps_asking(say):
    say("a margherita pizza")
    turn = say("oh and a cola")
    assert turn.state is S.ITEM_CUSTOMIZATION
    assert turn.order.item_count == 2
    # The pizza still owes us a size, so that question comes first.
    assert turn.has_event("option_asked:size")
    assert "Cola" in turn.reply or "cola" in turn.reply


def test_option_in_a_new_mention_is_not_stolen_by_the_pending_line(say):
    say("a margherita pizza")
    turn = say("actually add a two liter cola")
    cola = next(line for line in turn.order.items if line.item_id == "drink_cola")
    pizza = next(line for line in turn.order.items if line.item_id == "pizza_margherita")
    assert cola.option_value("size") == "two_liter"
    assert pizza.option_value("size") is None


def test_modifier_and_option_in_one_breath(say):
    say("a pepperoni pizza")
    turn = say("large with extra cheese")
    line = turn.order.items[0]
    assert line.option_value("size") == "large"
    assert [mod.id for mod in line.modifiers] == ["extra_cheese"]


# --- global intents ---------------------------------------------------------
def test_repeat_replays_the_last_question(say):
    original = say("a margherita pizza")
    repeated = say("sorry what did you say")
    assert repeated.reply == original.reply
    assert repeated.state is S.ITEM_CUSTOMIZATION


def test_order_readback_does_not_change_state(say):
    say("garlic knots")
    turn = say("what's my order so far")
    assert turn.state is S.MENU_NAVIGATION
    assert "Garlic Knots" in turn.reply
    assert turn.has_event("order_readback")


def test_total_question_quotes_the_total(say):
    say("garlic knots")
    turn = say("how much is that")
    assert "6 dollars" in turn.reply
    assert turn.state is S.MENU_NAVIGATION


def test_item_price_question_quotes_the_item(say):
    turn = say("how much is a cannoli")
    assert "5 dollars and 50 cents" in turn.reply
    assert turn.order.is_empty


def test_handoff_ends_the_call(say):
    turn = say("can I talk to a human")
    assert turn.state is S.CLOSING
    assert turn.ended and turn.handoff
    assert turn.has_event("handoff_requested")


def test_cancel_clears_the_order_and_closes(say):
    say("a large pepperoni pizza")
    turn = say("actually cancel my order")
    assert turn.state is S.CLOSING
    assert turn.order.is_empty
    assert turn.order.status.value == "cancelled"
    assert turn.ended


def test_silence_reprompts_then_ends_the_call(say, settings):
    say("garlic knots")
    for _ in range(settings.max_no_input_retries):
        turn = say("")
        assert turn.intent is Intent.SILENCE
        assert turn.has_event("no_input")
        assert not turn.ended
    final = say("")
    assert final.ended
    assert final.state is S.CLOSING
    assert final.has_event("call_ended_no_input")


def test_speech_after_silence_resets_the_streak(say):
    say("")
    assert say("garlic knots").has_event("item_added:side_garlic_knots")
    turn = say("")
    assert not turn.ended


def test_turns_after_the_call_closed_are_inert(say):
    say("let me talk to a manager")
    turn = say("hello? are you there?")
    assert turn.state is S.CLOSING
    assert turn.has_event("call_already_closed")


# --- context bookkeeping ----------------------------------------------------
def test_transcript_records_both_sides(agent, ctx):
    agent.handle(ctx, "garlic knots")
    roles = [entry["role"] for entry in ctx.transcript]
    assert roles == ["agent", "caller", "agent"]


def test_snapshot_is_json_serializable(agent, ctx):
    import json

    agent.handle(ctx, "a large pepperoni pizza")
    json.dumps(ctx.snapshot())  # must not raise
