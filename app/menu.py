"""Menu loading, alias matching, and pricing.

``data/menu.json`` is the single source of truth for what the agent can sell.
Swapping in a different restaurant means editing that file only — no code
changes — which is the point of shipping this as a template.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

from .models import SelectedModifier, SelectedOption
from .money import ZERO, Money, to_money
from .text import alias_pattern, normalize


class MenuError(RuntimeError):
    """Raised when the menu file is missing, malformed, or internally inconsistent."""


class OptionChoice(BaseModel):
    value: str
    label: str
    price_delta: Money = ZERO
    aliases: list[str] = Field(default_factory=list)
    #: How to say this choice in a readback; defaults to the value/label.
    spoken: str | None = None
    #: Skip in readbacks — use for uninteresting defaults ("classic crust").
    quiet: bool = False

    def as_selection(self, option_name: str, position: str = "prefix") -> SelectedOption:
        return SelectedOption(
            name=option_name,
            value=self.value,
            label=self.label,
            price_delta=self.price_delta,
            position=position,
            spoken=self.spoken,
            quiet=self.quiet,
        )


class ItemOption(BaseModel):
    """A choice the caller must (or may) make: size, crust, ..."""

    name: str
    prompt: str
    required: bool = False
    default: str | None = None
    #: Readback placement for the chosen value: prefix ("large pizza"),
    #: suffix ("cola in a can"), or detail ("pizza with gluten-free crust").
    describe_as: str = "prefix"
    choices: list[OptionChoice] = Field(default_factory=list)

    def selection(self, choice: OptionChoice) -> SelectedOption:
        return choice.as_selection(self.name, self.describe_as)

    def choice(self, value: str) -> OptionChoice | None:
        return next((choice for choice in self.choices if choice.value == value), None)

    def default_choice(self) -> OptionChoice | None:
        return self.choice(self.default) if self.default else None

    def match(self, text: str) -> OptionChoice | None:
        """Longest-alias match for this option inside normalized ``text``."""
        best: tuple[int, OptionChoice] | None = None
        for choice in self.choices:
            for alias in [*choice.aliases, choice.value.replace("_", " ")]:
                if alias_pattern(alias).search(text) and (best is None or len(alias) > best[0]):
                    best = (len(alias), choice)
        return best[1] if best else None

    def spoken_choices(self) -> str:
        return ", ".join(choice.value.replace("_", " ") for choice in self.choices)


class Modifier(BaseModel):
    """An add-on or removal: extra cheese, no onions, dressing on the side."""

    id: str
    name: str
    price: Money = ZERO
    aliases: list[str] = Field(default_factory=list)

    def as_selection(self) -> SelectedModifier:
        return SelectedModifier(id=self.id, name=self.name, price=self.price)


class ModifierGroup(BaseModel):
    name: str
    max_selections: int = 99
    modifiers: list[Modifier] = Field(default_factory=list)


class MenuItem(BaseModel):
    id: str
    name: str
    category: str
    base_price: Money
    description: str = ""
    short_name: str | None = None
    aliases: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    options: list[ItemOption] = Field(default_factory=list)
    modifiers: list[Modifier] = Field(default_factory=list)
    upsell_ids: list[str] = Field(default_factory=list)

    @property
    def spoken_name(self) -> str:
        return self.short_name or self.name

    @property
    def required_options(self) -> list[ItemOption]:
        return [option for option in self.options if option.required]

    def option(self, name: str) -> ItemOption | None:
        return next((option for option in self.options if option.name == name), None)

    def match_modifiers(self, text: str) -> list[Modifier]:
        """All modifiers mentioned in ``text``, longest-alias-wins per position.

        Only the ``aliases`` are matched (falling back to ``name`` when a menu
        defines none). A bare ``name`` would over-match: the "pepperoni" topping
        would fire on "a pepperoni pizza".
        """
        hits: list[tuple[int, int, Modifier]] = []
        for modifier in self.modifiers:
            for alias in modifier.aliases or [modifier.name]:
                match = alias_pattern(alias).search(text)
                if match:
                    hits.append((match.start(), len(alias), modifier))
        hits.sort(key=lambda hit: (-hit[1], hit[0]))
        chosen: list[Modifier] = []
        claimed: set[int] = set()
        for start, length, modifier in hits:
            span = set(range(start, start + length))
            if span & claimed or any(existing.id == modifier.id for existing in chosen):
                continue
            claimed |= span
            chosen.append(modifier)
        return chosen


class Category(BaseModel):
    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)


class Restaurant(BaseModel):
    name: str = "Demo Restaurant"
    agent_name: str = "Ava"
    phone: str = "+15550100"
    address: str = ""
    hours: str = ""
    currency: str = "USD"
    tax_rate: Decimal = Decimal("0")
    fulfillment: list[str] = Field(default_factory=lambda: ["pickup"])
    est_prep_minutes: int = 20


@dataclass(frozen=True)
class ItemHit:
    """An item mention located inside an utterance."""

    item: MenuItem
    alias: str
    start: int
    end: int


class Menu(BaseModel):
    restaurant: Restaurant = Field(default_factory=Restaurant)
    categories: list[Category] = Field(default_factory=list)
    items: list[MenuItem] = Field(default_factory=list)
    default_upsell_ids: list[str] = Field(default_factory=list)

    _by_id: dict[str, MenuItem] = PrivateAttr(default_factory=dict)
    _alias_index: list[tuple[str, MenuItem]] = PrivateAttr(default_factory=list)

    def model_post_init(self, context: Any) -> None:  # noqa: ARG002 - pydantic hook
        self._by_id = {item.id: item for item in self.items}
        if len(self._by_id) != len(self.items):
            raise MenuError("duplicate item ids in menu")
        index: list[tuple[str, MenuItem]] = []
        for item in self.items:
            phrases = {normalize(item.name), *(normalize(alias) for alias in item.aliases)}
            if item.short_name:
                phrases.add(normalize(item.short_name))
            index.extend((phrase, item) for phrase in phrases if phrase)
        # Longest alias first: "veggie supreme pizza" must win over "pizza".
        self._alias_index = sorted(index, key=lambda pair: -len(pair[0]))
        for upsell_id in self.all_upsell_ids():
            if upsell_id not in self._by_id:
                raise MenuError(f"upsell references unknown item id: {upsell_id}")

    # --- lookups ------------------------------------------------------------
    def item(self, item_id: str) -> MenuItem:
        try:
            return self._by_id[item_id]
        except KeyError as exc:
            raise MenuError(f"unknown menu item id: {item_id}") from exc

    def get(self, item_id: str) -> MenuItem | None:
        return self._by_id.get(item_id)

    def items_in(self, category_id: str) -> list[MenuItem]:
        return [item for item in self.items if item.category == category_id]

    def category(self, category_id: str) -> Category | None:
        return next((cat for cat in self.categories if cat.id == category_id), None)

    def match_category(self, text: str) -> Category | None:
        for category in self.categories:
            for alias in [category.id, category.name, *category.aliases]:
                if alias_pattern(normalize(alias)).search(text):
                    return category
        return None

    def all_upsell_ids(self) -> list[str]:
        ids = list(self.default_upsell_ids)
        for item in self.items:
            ids.extend(item.upsell_ids)
        return ids

    # --- matching -----------------------------------------------------------
    def scan_items(self, text: str) -> list[ItemHit]:
        """Locate every distinct item mentioned in normalized ``text``.

        Overlapping matches resolve longest-first, so ``"veggie supreme"`` does
        not also register as a generic ``"pizza"`` hit.
        """
        hits: list[ItemHit] = []
        claimed: set[int] = set()
        seen_ids: set[str] = set()
        for alias, item in self._alias_index:
            for match in alias_pattern(alias).finditer(text):
                span = set(range(match.start(), match.end()))
                if span & claimed:
                    continue
                if item.id in seen_ids:
                    # Same item named twice ("pizza ... pizza") — count it once.
                    claimed |= span
                    continue
                claimed |= span
                seen_ids.add(item.id)
                hits.append(ItemHit(item=item, alias=alias, start=match.start(), end=match.end()))
        return sorted(hits, key=lambda hit: hit.start)

    def upsell_candidates(self, ordered_item_ids: Sequence[str]) -> list[MenuItem]:
        """Suggestions for the current order, most specific first.

        Item-level ``upsell_ids`` come first, in the order the caller added the
        items (a pizza suggests garlic knots), then the menu-wide defaults.
        Anything already on the order is skipped. Takes a sequence rather than a
        set so the suggestion is deterministic — a set would make the agent pitch
        a different item on identical orders.
        """
        already_ordered = set(ordered_item_ids)
        candidate_ids: list[str] = []
        for item_id in ordered_item_ids:
            candidate_ids.extend(self.item(item_id).upsell_ids)
        candidate_ids.extend(self.default_upsell_ids)
        seen: set[str] = set()
        candidates: list[MenuItem] = []
        for candidate_id in candidate_ids:
            if candidate_id in seen or candidate_id in already_ordered:
                continue
            seen.add(candidate_id)
            candidates.append(self.item(candidate_id))
        return candidates

    # --- pricing ------------------------------------------------------------
    def price_for(
        self,
        item: MenuItem,
        options: list[SelectedOption] | None = None,
        modifiers: list[SelectedModifier] | None = None,
    ) -> Money:
        extras = sum((opt.price_delta for opt in options or []), ZERO)
        extras += sum((mod.price for mod in modifiers or []), ZERO)
        return to_money(item.base_price + extras)


def _expand_item(
    raw: dict[str, Any],
    presets: dict[str, dict[str, Any]],
    groups: dict[str, ModifierGroup],
) -> MenuItem:
    """Resolve an item's ``option_preset_ids``/``modifier_group_ids`` references."""
    data = dict(raw)
    options: list[dict[str, Any]] = list(data.pop("options", []))
    for preset_id in data.pop("option_preset_ids", []):
        if preset_id not in presets:
            raise MenuError(
                f"item {data.get('id')!r} references unknown option preset {preset_id!r}"
            )
        options.append(presets[preset_id])

    modifiers: list[Modifier] = [Modifier(**mod) for mod in data.pop("modifiers", [])]
    for group_id in data.pop("modifier_group_ids", []):
        if group_id not in groups:
            raise MenuError(
                f"item {data.get('id')!r} references unknown modifier group {group_id!r}"
            )
        modifiers.extend(groups[group_id].modifiers)

    data["options"] = [ItemOption(**option) for option in options]
    data["modifiers"] = modifiers
    return MenuItem(**data)


def load_menu(path: str | Path) -> Menu:
    """Parse ``menu.json`` into a validated :class:`Menu`."""
    menu_path = Path(path)
    try:
        raw = json.loads(menu_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise MenuError(f"menu file not found: {menu_path}") from exc
    except json.JSONDecodeError as exc:
        raise MenuError(f"menu file is not valid JSON ({menu_path}): {exc}") from exc

    presets: dict[str, dict[str, Any]] = raw.get("option_presets", {})
    groups = {
        group_id: ModifierGroup(**group)
        for group_id, group in raw.get("modifier_groups", {}).items()
    }
    items = [_expand_item(item, presets, groups) for item in raw.get("items", [])]
    known_categories = {cat["id"] for cat in raw.get("categories", [])}
    for item in items:
        if known_categories and item.category not in known_categories:
            raise MenuError(f"item {item.id!r} has unknown category {item.category!r}")

    return Menu(
        restaurant=Restaurant(**raw.get("restaurant", {})),
        categories=[Category(**cat) for cat in raw.get("categories", [])],
        items=items,
        default_upsell_ids=raw.get("default_upsell_ids", []),
    )


@lru_cache
def _cached_menu(path_str: str, mtime: float) -> Menu:
    return load_menu(path_str)


def get_menu(path: str | Path) -> Menu:
    """Load (and cache) the menu, reloading automatically when the file changes."""
    resolved = Path(path)
    try:
        mtime = resolved.stat().st_mtime
    except OSError as exc:
        raise MenuError(f"menu file not readable: {resolved}") from exc
    return _cached_menu(str(resolved), mtime)
