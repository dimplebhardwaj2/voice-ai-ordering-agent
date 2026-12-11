"""The conversation state machine.

    GREETING -> MENU_NAVIGATION -> ITEM_CUSTOMIZATION -> UPSELL
             -> ORDER_CONFIRMATION -> CLOSING

Design notes
------------
* **One place decides transitions.** Handlers return a :class:`_Plan` describing
  what to say and where to go; :meth:`OrderingAgent._transition` validates that
  edge against :data:`app.models.ALLOWED_TRANSITIONS` and raises
  :class:`InvalidTransition` on anything illegal. Bugs surface loudly instead of
  quietly corrupting a live call.
* **Pure and synchronous.** No I/O, no audio, no HTTP — the same engine drives
  the Twilio webhook, the web demo, the CLI, and the tests.
* **Only required options are asked.** Optional ones (crust, dressing) are
  filled from their ``default`` unless the caller volunteers them, which keeps
  phone calls short.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from time import time

from . import prompts
from .config import Settings, get_settings
from .menu import ItemOption, Menu, MenuItem
from .models import (
    ALLOWED_TRANSITIONS,
    TERMINAL_STATES,
    AgentTurn,
    ConversationState,
    Intent,
    Order,
    OrderItem,
    OrderStatus,
    SelectedModifier,
    SelectedOption,
)
from .nlu import ItemMention, NLUResult, parse

logger = logging.getLogger(__name__)


class InvalidTransition(RuntimeError):
    """Raised when a handler asks for a transition the state machine forbids."""

    def __init__(self, source: ConversationState, target: ConversationState) -> None:
        super().__init__(f"illegal transition: {source.value} -> {target.value}")
        self.source = source
        self.target = target


@dataclass
class ConversationContext:
    """Mutable per-call state. One instance per phone call / chat session."""

    session_id: str
    state: ConversationState = ConversationState.GREETING
    order: Order = field(default_factory=Order)

    #: Line item currently being customized, and which option we asked about.
    pending_line_id: str | None = None
    pending_option: str | None = None
    #: Where to go once customization finishes (set when we detour mid-upsell).
    return_state: ConversationState | None = None

    #: Last question asked — replayed on "sorry, what?" and on no-input.
    last_prompt: str = ""
    offered_upsell_id: str | None = None
    upsells_offered: list[str] = field(default_factory=list)
    upsells_accepted: int = 0

    turn_count: int = 0
    no_input_streak: int = 0
    misunderstood_streak: int = 0
    option_retry: int = 0

    ended: bool = False
    handoff: bool = False
    transcript: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time)
    updated_at: float = field(default_factory=time)

    def log_turn(self, role: str, text: str) -> None:
        self.transcript.append({"role": role, "text": text})

    def snapshot(self) -> dict:
        """JSON-friendly view for the demo UI and for debugging."""
        return {
            "session_id": self.session_id,
            "state": self.state.value,
            "order": self.order.model_dump(mode="json"),
            "pending_line_id": self.pending_line_id,
            "pending_option": self.pending_option,
            "turn_count": self.turn_count,
            "upsells_offered": list(self.upsells_offered),
            "upsells_accepted": self.upsells_accepted,
            "ended": self.ended,
            "handoff": self.handoff,
            "transcript": list(self.transcript),
        }


@dataclass
class _Plan:
    """A handler's decision: what to say, where to go, what happened."""

    reply: str
    state: ConversationState
    events: list[str] = field(default_factory=list)
    ended: bool = False
    handoff: bool = False
    #: False for filler turns (reprompts, readbacks) that should not overwrite
    #: the question the caller still has to answer.
    remember_prompt: bool = True


class OrderingAgent:
    """Drives one ordering conversation, one turn at a time."""

    #: How many times to re-ask a required option before choosing its default.
    MAX_OPTION_RETRIES = 2
    #: Consecutive unintelligible turns before offering a human.
    AUTO_HANDOFF_AFTER = 4

    def __init__(self, menu: Menu, settings: Settings | None = None) -> None:
        self.menu = menu
        self.settings = settings or get_settings()

    # ------------------------------------------------------------------ setup
    def new_context(self, session_id: str, **metadata: str) -> ConversationContext:
        order = Order(
            tax_rate=Decimal(str(self.menu.restaurant.tax_rate)),
            fulfillment=(self.menu.restaurant.fulfillment or ["pickup"])[0],
        )
        return ConversationContext(session_id=session_id, order=order, metadata=dict(metadata))

    def greet(self, ctx: ConversationContext) -> AgentTurn:
        """Produce the opening turn. Call once, at the start of a call."""
        reply = prompts.greeting(self.menu)
        ctx.state = ConversationState.GREETING
        ctx.last_prompt = reply
        ctx.log_turn("agent", reply)
        return AgentTurn(
            reply=reply,
            state=ctx.state,
            previous_state=ctx.state,
            intent=Intent.UNKNOWN,
            order=ctx.order,
            events=["call_started"],
        )

    # ------------------------------------------------------------------- turn
    def handle(self, ctx: ConversationContext, text: str) -> AgentTurn:
        """Process one caller utterance and return the agent's response."""
        previous = ctx.state
        if ctx.ended or ctx.state in TERMINAL_STATES:
            plan = _Plan(
                prompts.call_already_closed(),
                ConversationState.CLOSING,
                ["call_already_closed"],
                ended=True,
            )
            return self._commit(ctx, plan, previous, Intent.UNKNOWN, text)

        ctx.turn_count += 1
        ctx.log_turn("caller", text)
        result = parse(
            text,
            self.menu,
            context_item=self._context_item(ctx),
            context_option=self._context_option(ctx),
        )
        logger.debug(
            "session=%s state=%s intent=%s text=%r",
            ctx.session_id,
            ctx.state.value,
            result.intent.value,
            result.text,
        )
        plan = self._route(ctx, result)
        return self._commit(ctx, plan, previous, result.intent, text)

    def _commit(
        self,
        ctx: ConversationContext,
        plan: _Plan,
        previous: ConversationState,
        intent: Intent,
        transcript: str | None,
    ) -> AgentTurn:
        self._transition(ctx, plan.state)
        reply = re.sub(r"\s+", " ", plan.reply).strip()
        if plan.remember_prompt:
            ctx.last_prompt = reply
        ctx.ended = ctx.ended or plan.ended
        ctx.handoff = ctx.handoff or plan.handoff
        ctx.updated_at = time()
        ctx.log_turn("agent", reply)
        return AgentTurn(
            reply=reply,
            state=ctx.state,
            previous_state=previous,
            intent=intent,
            order=ctx.order,
            transcript=transcript,
            ended=ctx.ended,
            handoff=ctx.handoff,
            events=plan.events,
        )

    # ------------------------------------------------------------ transitions
    @staticmethod
    def can_transition(source: ConversationState, target: ConversationState) -> bool:
        return target in ALLOWED_TRANSITIONS[source]

    def _transition(self, ctx: ConversationContext, target: ConversationState) -> None:
        if not self.can_transition(ctx.state, target):
            raise InvalidTransition(ctx.state, target)
        if target is not ctx.state:
            logger.info(
                "session=%s transition %s -> %s", ctx.session_id, ctx.state.value, target.value
            )
        ctx.state = target

    # ---------------------------------------------------------------- routing
    def _route(self, ctx: ConversationContext, result: NLUResult) -> _Plan:
        if result.intent is Intent.SILENCE:
            ctx.no_input_streak += 1
            return self._handle_no_input(ctx)
        ctx.no_input_streak = 0
        if result.intent is not Intent.UNKNOWN:
            ctx.misunderstood_streak = 0

        # Intents that mean the same thing in every state.
        if result.intent is Intent.HANDOFF:
            return _Plan(
                prompts.handoff(self.menu),
                ConversationState.CLOSING,
                ["handoff_requested"],
                ended=True,
                handoff=True,
            )
        if result.intent is Intent.CANCEL_ORDER:
            return self._cancel_order(ctx)
        if result.intent is Intent.REPEAT:
            reply = ctx.last_prompt or prompts.did_not_understand()
            return _Plan(reply, ctx.state, ["prompt_repeated"], remember_prompt=False)
        if result.intent is Intent.ASK_ORDER:
            reply = f"{prompts.order_readback(ctx.order)} {ctx.last_prompt}"
            return _Plan(reply, ctx.state, ["order_readback"], remember_prompt=False)
        if result.intent is Intent.ASK_TOTAL:
            return self._answer_price(ctx, result)
        if result.intent is Intent.GOODBYE:
            if ctx.order.is_empty:
                return _Plan(
                    prompts.goodbye_no_order(self.menu),
                    ConversationState.CLOSING,
                    ["call_ended_no_order"],
                    ended=True,
                )
            return self._finish_ordering(ctx)

        handlers = {
            ConversationState.GREETING: self._handle_greeting,
            ConversationState.MENU_NAVIGATION: self._handle_menu_navigation,
            ConversationState.ITEM_CUSTOMIZATION: self._handle_item_customization,
            ConversationState.UPSELL: self._handle_upsell,
            ConversationState.ORDER_CONFIRMATION: self._handle_confirmation,
        }
        return handlers[ctx.state](ctx, result)

    # --------------------------------------------------------------- handlers
    def _handle_greeting(self, ctx: ConversationContext, result: NLUResult) -> _Plan:
        if result.intent is Intent.ADD_ITEM and result.has_items:
            return self._add_items(ctx, result.mentions)
        if result.intent is Intent.LIST_MENU:
            return self._list_menu(ctx, result)
        if result.intent is Intent.REMOVE_ITEM:
            return _Plan(
                prompts.nothing_to_remove(),
                ConversationState.MENU_NAVIGATION,
                ["remove_failed:empty_order"],
            )
        # "Yes", "hi", noise — move on and invite an order.
        return _Plan(prompts.start_order(), ConversationState.MENU_NAVIGATION, ["greeting_done"])

    def _handle_menu_navigation(self, ctx: ConversationContext, result: NLUResult) -> _Plan:
        if result.intent is Intent.ADD_ITEM and result.has_items:
            return self._add_items(ctx, result.mentions)
        if result.intent is Intent.REMOVE_ITEM:
            message, changed, events = self._remove_items(ctx, result)
            if ctx.order.is_empty and changed:
                return _Plan(
                    f"{message} {prompts.empty_order_prompt()}",
                    ConversationState.MENU_NAVIGATION,
                    events,
                )
            follow_up = prompts.anything_else() if changed else ""
            return _Plan(f"{message} {follow_up}", ConversationState.MENU_NAVIGATION, events)
        if result.intent is Intent.CUSTOMIZE:
            message, changed, events = self._apply_modifiers(ctx, result)
            follow_up = prompts.anything_else() if changed else ""
            return _Plan(f"{message} {follow_up}", ConversationState.MENU_NAVIGATION, events)
        if result.intent is Intent.LIST_MENU:
            return self._list_menu(ctx, result)
        if result.intent in (Intent.DONE_ORDERING, Intent.DENY):
            return self._finish_ordering(ctx)
        if result.intent is Intent.AFFIRM:
            return _Plan(
                "Great — what would you like to add?",
                ConversationState.MENU_NAVIGATION,
                ["awaiting_item"],
            )
        return self._not_understood(ctx, ConversationState.MENU_NAVIGATION)

    def _handle_item_customization(self, ctx: ConversationContext, result: NLUResult) -> _Plan:
        line = ctx.order.find_line(ctx.pending_line_id) if ctx.pending_line_id else None
        if line is None:
            # Defensive: the line vanished (removed mid-customization).
            ctx.pending_line_id = ctx.pending_option = None
            return self._handle_menu_navigation(ctx, result)

        item = self.menu.item(line.item_id)
        option = item.option(ctx.pending_option) if ctx.pending_option else None
        events: list[str] = []
        progressed = False

        # A new item can carry its own option ("make it a large margherita"):
        # in that case the word belongs to the new line, not the pending one.
        claimed_by_new_item = option is not None and any(
            any(selected.name == option.name for selected in mention.options)
            for mention in result.mentions
            if mention.item.id != line.item_id
        )

        # 1. Did they answer the option we asked about? ("large", "thin crust")
        if option is not None and not claimed_by_new_item:
            choice = option.match(result.text)
            if choice is not None:
                line.set_option(option.selection(choice))
                events.append(f"option_set:{option.name}={choice.value}")
                progressed = True

        # 2. Modifiers said in the same breath ("large, with extra cheese").
        for modifier in result.modifiers:
            if line.add_modifier(modifier.as_selection()):
                events.append(f"modifier_added:{modifier.id}")
                progressed = True

        # 3. A different item mentioned mid-customization — add it and carry on.
        prefix = ""
        new_mentions = [mention for mention in result.mentions if mention.item.id != line.item_id]
        if new_mentions:
            created = self._create_lines(ctx, new_mentions, events)
            prefix = prompts.item_added(
                [created_line.describe(with_article=True) for created_line in created]
            )
            progressed = True

        if progressed:
            ctx.option_retry = 0
            return self._advance_customization(ctx, events, prefix=prefix)

        # 4. Nothing usable. Re-ask, then fall back to the option's default.
        if option is not None:
            ctx.option_retry += 1
            if ctx.option_retry > self.MAX_OPTION_RETRIES:
                choice = option.default_choice() or option.choices[0]
                line.set_option(option.selection(choice))
                events.append(f"option_defaulted:{option.name}={choice.value}")
                ctx.option_retry = 0
                return self._advance_customization(
                    ctx, events, prefix=prompts.option_defaulted(item, option, choice.value)
                )
            return _Plan(
                prompts.option_reprompt(item, option),
                ConversationState.ITEM_CUSTOMIZATION,
                ["option_reprompt"],
                remember_prompt=False,
            )
        return self._not_understood(ctx, ConversationState.ITEM_CUSTOMIZATION)

    def _handle_upsell(self, ctx: ConversationContext, result: NLUResult) -> _Plan:
        offered = self.menu.get(ctx.offered_upsell_id) if ctx.offered_upsell_id else None

        if result.intent is Intent.AFFIRM and offered is not None:
            ctx.upsells_accepted += 1
            ctx.offered_upsell_id = None
            events = [f"upsell_accepted:{offered.id}"]
            created = self._create_lines(ctx, [ItemMention(item=offered)], events)
            return self._after_add_during_checkout(
                ctx,
                events,
                prompts.item_added([line.describe(with_article=True) for line in created]),
            )
        if result.intent is Intent.ADD_ITEM and result.has_items:
            events = []
            if offered and any(mention.item.id == offered.id for mention in result.mentions):
                ctx.upsells_accepted += 1
                events.append(f"upsell_accepted:{offered.id}")
            else:
                events.append(f"upsell_substituted:{ctx.offered_upsell_id}")
            ctx.offered_upsell_id = None
            created = self._create_lines(ctx, result.mentions, events)
            return self._after_add_during_checkout(
                ctx,
                events,
                prompts.item_added([line.describe(with_article=True) for line in created]),
            )
        if result.intent in (Intent.DENY, Intent.DONE_ORDERING):
            events = [f"upsell_declined:{ctx.offered_upsell_id or 'unknown'}"]
            ctx.offered_upsell_id = None
            return self._enter_confirmation(ctx, events, prefix=prompts.upsell_declined())
        if result.intent is Intent.REMOVE_ITEM:
            message, _changed, events = self._remove_items(ctx, result)
            if ctx.order.is_empty:
                return _Plan(
                    f"{message} {prompts.empty_order_prompt()}",
                    ConversationState.MENU_NAVIGATION,
                    events,
                )
            return self._enter_confirmation(ctx, events, prefix=message)
        if result.intent is Intent.CUSTOMIZE:
            message, _changed, events = self._apply_modifiers(ctx, result)
            return self._enter_confirmation(ctx, events, prefix=message)
        if result.intent is Intent.LIST_MENU:
            return self._list_menu(ctx, result)

        # Unintelligible: ask once more, then treat it as a "no" and move on.
        ctx.misunderstood_streak += 1
        if ctx.misunderstood_streak >= 2:
            events = [f"upsell_declined:{ctx.offered_upsell_id or 'unknown'}"]
            ctx.offered_upsell_id = None
            return self._enter_confirmation(ctx, events, prefix=prompts.upsell_declined())
        return _Plan(
            prompts.did_not_understand(),
            ConversationState.UPSELL,
            ["upsell_reprompt"],
            remember_prompt=False,
        )

    def _handle_confirmation(self, ctx: ConversationContext, result: NLUResult) -> _Plan:
        if result.intent in (Intent.AFFIRM, Intent.DONE_ORDERING):
            return self._place_order(ctx)
        if result.intent is Intent.DENY:
            return _Plan(
                prompts.what_to_change(),
                ConversationState.MENU_NAVIGATION,
                ["confirmation_rejected"],
            )
        if result.intent is Intent.ADD_ITEM and result.has_items:
            events: list[str] = []
            created = self._create_lines(ctx, result.mentions, events)
            return self._after_add_during_checkout(
                ctx,
                events,
                prompts.item_added([line.describe(with_article=True) for line in created]),
            )
        if result.intent is Intent.REMOVE_ITEM:
            message, changed, events = self._remove_items(ctx, result)
            if ctx.order.is_empty and changed:
                return _Plan(
                    f"{message} {prompts.empty_order_prompt()}",
                    ConversationState.MENU_NAVIGATION,
                    events,
                )
            return self._enter_confirmation(ctx, events, prefix=message)
        if result.intent is Intent.CUSTOMIZE:
            message, _changed, events = self._apply_modifiers(ctx, result)
            return self._enter_confirmation(ctx, events, prefix=message)
        if result.intent is Intent.LIST_MENU:
            return self._list_menu(ctx, result)

        ctx.misunderstood_streak += 1
        if ctx.misunderstood_streak >= self.AUTO_HANDOFF_AFTER:
            return _Plan(
                prompts.handoff(self.menu),
                ConversationState.CLOSING,
                ["auto_handoff"],
                ended=True,
                handoff=True,
            )
        return _Plan(
            prompts.confirmation_reprompt(),
            ConversationState.ORDER_CONFIRMATION,
            ["confirmation_reprompt"],
            remember_prompt=False,
        )

    def _handle_no_input(self, ctx: ConversationContext) -> _Plan:
        if ctx.no_input_streak > self.settings.max_no_input_retries:
            return _Plan(
                prompts.no_input_goodbye(self.menu),
                ConversationState.CLOSING,
                ["call_ended_no_input"],
                ended=True,
            )
        reply = f"{prompts.no_input()} {ctx.last_prompt}"
        return _Plan(reply, ctx.state, ["no_input"], remember_prompt=False)

    # ------------------------------------------------------- order operations
    def _add_items(self, ctx: ConversationContext, mentions: list[ItemMention]) -> _Plan:
        events: list[str] = []
        created = self._create_lines(ctx, mentions, events)
        prefix = prompts.item_added([line.describe(with_article=True) for line in created])
        incomplete_line, _ = self._next_incomplete(ctx)
        if incomplete_line is not None:
            return self._advance_customization(ctx, events, prefix=prefix)
        return _Plan(
            f"{prefix} {prompts.anything_else()}", ConversationState.MENU_NAVIGATION, events
        )

    def _create_lines(
        self,
        ctx: ConversationContext,
        mentions: list[ItemMention],
        events: list[str],
    ) -> list[OrderItem]:
        """Turn NLU mentions into order lines, merging exact duplicates."""
        created: list[OrderItem] = []
        for mention in mentions:
            item = mention.item
            options = list(mention.options)
            modifiers = [modifier.as_selection() for modifier in mention.modifiers]
            existing = self._matching_line(ctx.order, item.id, options, modifiers)
            if existing is not None:
                existing.quantity += mention.quantity
                events.append(f"item_quantity_updated:{item.id}")
                created.append(existing)
                continue
            line = OrderItem(
                line_id=ctx.order.next_line_id(),
                item_id=item.id,
                name=item.name,
                quantity=mention.quantity,
                base_price=item.base_price,
                options=options,
                modifiers=modifiers,
            )
            ctx.order.add_item(line)
            events.append(f"item_added:{item.id}")
            created.append(line)
        return created

    @staticmethod
    def _matching_line(
        order: Order,
        item_id: str,
        options: list[SelectedOption],
        modifiers: list[SelectedModifier],
    ) -> OrderItem | None:
        """An identical existing line, so "two cokes" becomes one line of two."""
        wanted_options = {(opt.name, opt.value) for opt in options}
        wanted_modifiers = {mod.id for mod in modifiers}
        for line in order.items:
            if line.item_id != item_id:
                continue
            if {(opt.name, opt.value) for opt in line.options} != wanted_options:
                continue
            if {mod.id for mod in line.modifiers} != wanted_modifiers:
                continue
            return line
        return None

    def _remove_items(
        self, ctx: ConversationContext, result: NLUResult
    ) -> tuple[str, bool, list[str]]:
        events: list[str] = []
        if ctx.order.is_empty:
            return prompts.nothing_to_remove(), False, ["remove_failed:empty_order"]

        targets = result.mentions
        if not targets and ctx.order.last_line is not None:
            # "take that off" — assume the most recent line.
            targets = [ItemMention(item=self.menu.item(ctx.order.last_line.item_id))]

        removed: list[str] = []
        for mention in targets:
            line = ctx.order.find_by_item_id(mention.item.id)
            if line is None:
                continue
            if mention.explicit_quantity and line.quantity > mention.quantity:
                line.quantity -= mention.quantity
                events.append(f"item_quantity_updated:{line.item_id}")
                removed.append(f"{mention.quantity} {mention.item.spoken_name}")
                continue
            ctx.order.remove_line(line.line_id)
            events.append(f"item_removed:{line.item_id}")
            removed.append(line.describe())
            if ctx.pending_line_id == line.line_id:
                ctx.pending_line_id = ctx.pending_option = None

        if not removed:
            return "I do not see that on your order.", False, ["remove_failed:not_found"]
        return prompts.item_removed(", ".join(removed)), True, events

    def _apply_modifiers(
        self, ctx: ConversationContext, result: NLUResult
    ) -> tuple[str, bool, list[str]]:
        line = self._focus_line(ctx)
        if line is None or not result.modifiers:
            return prompts.modifier_needs_item(), False, ["modifier_failed:no_target"]
        events: list[str] = []
        applied: list[str] = []
        # Describe the line before mutating it, so the reply is not "extra cheese
        # on the pizza with extra cheese".
        description = line.describe(with_modifiers=False)
        for modifier in result.modifiers:
            if line.add_modifier(modifier.as_selection()):
                events.append(f"modifier_added:{modifier.id}")
                applied.append(modifier.name)
        if not applied:
            return "That is already on there.", False, ["modifier_duplicate"]
        return prompts.modifiers_applied(description, applied), True, events

    # ------------------------------------------------------------ sub-dialogs
    def _advance_customization(
        self, ctx: ConversationContext, events: list[str], prefix: str = ""
    ) -> _Plan:
        """Ask the next required option, or wrap up customization."""
        line, option = self._next_incomplete(ctx)
        if line is not None and option is not None:
            ctx.pending_line_id = line.line_id
            ctx.pending_option = option.name
            item = self.menu.item(line.item_id)
            return _Plan(
                prompts.option_question(item, option, prefix),
                ConversationState.ITEM_CUSTOMIZATION,
                [*events, f"option_asked:{option.name}"],
            )

        finished = ctx.order.find_line(ctx.pending_line_id) if ctx.pending_line_id else None
        self._apply_option_defaults(ctx, events)
        ctx.pending_line_id = ctx.pending_option = None
        events.append("item_completed")

        if ctx.return_state is ConversationState.ORDER_CONFIRMATION:
            ctx.return_state = None
            return self._enter_confirmation(ctx, events, prefix=prefix)

        parts = [prefix]
        if finished is not None:
            parts.append(f"Perfect, {finished.describe(with_article=True)}.")
        parts.append(prompts.anything_else())
        return _Plan(
            " ".join(part for part in parts if part), ConversationState.MENU_NAVIGATION, events
        )

    def _next_incomplete(
        self, ctx: ConversationContext
    ) -> tuple[OrderItem | None, ItemOption | None]:
        """First line/option pair still missing a required answer."""
        for line in ctx.order.items:
            item = self.menu.get(line.item_id)
            if item is None:
                continue
            for option in item.required_options:
                if line.option_value(option.name) is None:
                    return line, option
        return None, None

    def _apply_option_defaults(self, ctx: ConversationContext, events: list[str]) -> None:
        """Fill unanswered optional options (crust, dressing) from their defaults."""
        for line in ctx.order.items:
            item = self.menu.get(line.item_id)
            if item is None:
                continue
            for option in item.options:
                if line.option_value(option.name) is not None:
                    continue
                choice = option.default_choice()
                if choice is not None:
                    line.set_option(option.selection(choice))
                    events.append(f"option_defaulted:{option.name}={choice.value}")

    def _after_add_during_checkout(
        self, ctx: ConversationContext, events: list[str], prefix: str
    ) -> _Plan:
        """Items added during upsell/confirmation return to confirmation."""
        incomplete_line, _ = self._next_incomplete(ctx)
        if incomplete_line is not None:
            ctx.return_state = ConversationState.ORDER_CONFIRMATION
            return self._advance_customization(ctx, events, prefix=prefix)
        return self._enter_confirmation(ctx, events, prefix=prefix)

    def _finish_ordering(self, ctx: ConversationContext) -> _Plan:
        """Caller says they are done: upsell once, then confirm."""
        if ctx.order.is_empty:
            return _Plan(
                prompts.empty_order_prompt(),
                ConversationState.MENU_NAVIGATION,
                ["finish_blocked:empty_order"],
            )
        incomplete_line, _ = self._next_incomplete(ctx)
        if incomplete_line is not None:
            ctx.return_state = ConversationState.ORDER_CONFIRMATION
            return self._advance_customization(ctx, [])
        upsell_item = self._next_upsell(ctx)
        if upsell_item is not None:
            ctx.offered_upsell_id = upsell_item.id
            ctx.upsells_offered.append(upsell_item.id)
            return _Plan(
                prompts.upsell(upsell_item),
                ConversationState.UPSELL,
                [f"upsell_offered:{upsell_item.id}"],
            )
        return self._enter_confirmation(ctx, [])

    def _next_upsell(self, ctx: ConversationContext) -> MenuItem | None:
        if len(ctx.upsells_offered) >= self.settings.max_upsell_attempts:
            return None
        # List, not set: the suggestion must be deterministic for a given order.
        ordered_ids = [line.item_id for line in ctx.order.items]
        for candidate in self.menu.upsell_candidates(ordered_ids):
            if candidate.id not in ctx.upsells_offered:
                return candidate
        return None

    def _enter_confirmation(
        self, ctx: ConversationContext, events: list[str], prefix: str = ""
    ) -> _Plan:
        if ctx.order.is_empty:
            return _Plan(
                prompts.empty_order_prompt(),
                ConversationState.MENU_NAVIGATION,
                [*events, "confirmation_blocked:empty_order"],
            )
        return _Plan(
            prompts.confirmation(ctx.order, prefix),
            ConversationState.ORDER_CONFIRMATION,
            [*events, "confirmation_requested"],
        )

    def _place_order(self, ctx: ConversationContext) -> _Plan:
        if ctx.order.is_empty:
            return _Plan(
                prompts.empty_order_prompt(),
                ConversationState.MENU_NAVIGATION,
                ["place_blocked:empty_order"],
            )
        ctx.order.status = OrderStatus.CONFIRMED
        ctx.order.order_id = self._new_order_id()
        # Hand off to your POS / kitchen display here (see README "Going live").
        logger.info(
            "session=%s order_confirmed id=%s total=%s items=%s",
            ctx.session_id,
            ctx.order.order_id,
            ctx.order.total,
            ctx.order.item_count,
        )
        return _Plan(
            prompts.order_placed(ctx.order, self.menu),
            ConversationState.CLOSING,
            [f"order_confirmed:{ctx.order.order_id}"],
            ended=True,
        )

    def _cancel_order(self, ctx: ConversationContext) -> _Plan:
        ctx.order.status = OrderStatus.CANCELLED
        ctx.order.clear()
        ctx.pending_line_id = ctx.pending_option = None
        return _Plan(
            prompts.order_cancelled(self.menu),
            ConversationState.CLOSING,
            ["order_cancelled"],
            ended=True,
        )

    # ----------------------------------------------------------------- helpers
    def _list_menu(self, ctx: ConversationContext, result: NLUResult) -> _Plan:
        target = ConversationState.MENU_NAVIGATION
        if result.has_items:
            item = result.mentions[0].item
            return _Plan(prompts.item_info(item), target, [f"item_info:{item.id}"])
        if result.category is not None:
            return _Plan(
                prompts.category_items(self.menu, result.category),
                target,
                [f"category_listed:{result.category.id}"],
            )
        return _Plan(prompts.menu_overview(self.menu), target, ["menu_listed"])

    def _answer_price(self, ctx: ConversationContext, result: NLUResult) -> _Plan:
        """ "How much is a large pepperoni?" vs "what's my total?"."""
        if result.has_items:
            item = result.mentions[0].item
            return _Plan(
                prompts.item_info(item),
                ctx.state,
                [f"price_quoted:{item.id}"],
                remember_prompt=False,
            )
        reply = f"{prompts.total_line(ctx.order)} {ctx.last_prompt}"
        return _Plan(reply, ctx.state, ["total_quoted"], remember_prompt=False)

    def _not_understood(self, ctx: ConversationContext, state: ConversationState) -> _Plan:
        ctx.misunderstood_streak += 1
        if ctx.misunderstood_streak >= self.AUTO_HANDOFF_AFTER:
            return _Plan(
                prompts.handoff(self.menu),
                ConversationState.CLOSING,
                ["auto_handoff"],
                ended=True,
                handoff=True,
            )
        if ctx.misunderstood_streak >= 2:
            return _Plan(
                prompts.did_not_understand_with_help(self.menu),
                state,
                ["not_understood_help"],
            )
        return _Plan(prompts.did_not_understand(), state, ["not_understood"], remember_prompt=False)

    def _focus_line(self, ctx: ConversationContext) -> OrderItem | None:
        """The line a bare modifier applies to: the one being customized, else the last."""
        if ctx.pending_line_id:
            line = ctx.order.find_line(ctx.pending_line_id)
            if line is not None:
                return line
        return ctx.order.last_line

    def _context_item(self, ctx: ConversationContext) -> MenuItem | None:
        line = self._focus_line(ctx)
        return self.menu.get(line.item_id) if line is not None else None

    def _context_option(self, ctx: ConversationContext) -> ItemOption | None:
        """The option the agent is waiting on, if any."""
        if ctx.state is not ConversationState.ITEM_CUSTOMIZATION or not ctx.pending_option:
            return None
        item = self._context_item(ctx)
        return item.option(ctx.pending_option) if item is not None else None

    def _new_order_id(self) -> str:
        initials = "".join(word[0] for word in self.menu.restaurant.name.split()[:2]).upper()
        return f"{initials or 'OD'}-{uuid.uuid4().hex[:4].upper()}"
