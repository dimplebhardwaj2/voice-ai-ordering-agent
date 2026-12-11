"""Metrics collection — deliberately a placeholder, but a working one.

Everything is kept in memory in this process. It exists so the interesting
numbers are already being *measured* and named; wiring them to Prometheus,
StatsD, or OpenTelemetry is then a small, obvious change (see the README
"Metrics" section).

Counters come from the events the state machine already emits on every
:class:`~app.models.AgentTurn`, so instrumentation stays out of the dialog code.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from .models import AgentTurn, Order, OrderStatus
from .money import ZERO, to_money


@dataclass
class Timing:
    """A tiny latency series: enough for p50/p95 without a dependency."""

    name: str
    samples: list[float] = field(default_factory=list)
    #: Cap memory on a long-running process; percentiles stay representative.
    max_samples: int = 2000

    def observe(self, milliseconds: float) -> None:
        self.samples.append(milliseconds)
        if len(self.samples) > self.max_samples:
            del self.samples[: len(self.samples) - self.max_samples]

    @property
    def count(self) -> int:
        return len(self.samples)

    def percentile(self, fraction: float) -> float:
        if not self.samples:
            return 0.0
        ordered = sorted(self.samples)
        index = min(int(round(fraction * (len(ordered) - 1))), len(ordered) - 1)
        return round(ordered[index], 1)

    def summary(self) -> dict[str, float]:
        if not self.samples:
            return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        return {
            "count": self.count,
            "avg_ms": round(sum(self.samples) / self.count, 1),
            "p50_ms": self.percentile(0.50),
            "p95_ms": self.percentile(0.95),
            "max_ms": round(max(self.samples), 1),
        }


class MetricsRegistry:
    """Process-local counters and latency series."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._counters: dict[str, int] = {}
        self._timings: dict[str, Timing] = {}
        self._revenue = ZERO

    # --- recording ----------------------------------------------------------
    def incr(self, name: str, by: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + by

    def observe(self, name: str, milliseconds: float) -> None:
        with self._lock:
            self._timings.setdefault(name, Timing(name)).observe(milliseconds)

    def record_call_started(self) -> None:
        self.incr("calls_started")

    def record_turn(
        self,
        turn: AgentTurn,
        *,
        stt_ms: float | None = None,
        agent_ms: float | None = None,
        tts_ms: float | None = None,
    ) -> None:
        """Fold one agent turn into the counters, driven by its events."""
        self.incr("turns_total")
        if stt_ms is not None:
            self.observe("stt_latency", stt_ms)
        if agent_ms is not None:
            self.observe("agent_latency", agent_ms)
        if tts_ms is not None:
            self.observe("tts_latency", tts_ms)
        if None not in (stt_ms, agent_ms, tts_ms):
            # What the caller actually waits for: silence-to-speech.
            self.observe("turn_latency", (stt_ms or 0) + (agent_ms or 0) + (tts_ms or 0))

        for event in turn.events:
            name = event.split(":", 1)[0]
            self.incr(f"event.{name}")
        if turn.intent.value == "unknown":
            self.incr("turns_not_understood")
        if turn.handoff:
            self.incr("handoffs")
        if turn.has_event("order_confirmed"):
            self.record_order(turn.order)
        if turn.has_event("order_cancelled"):
            self.incr("orders_cancelled")

    def record_order(self, order: Order) -> None:
        with self._lock:
            self._counters["orders_confirmed"] = self._counters.get("orders_confirmed", 0) + 1
            self._counters["items_sold"] = self._counters.get("items_sold", 0) + order.item_count
            if order.status is OrderStatus.CONFIRMED:
                self._revenue = to_money(self._revenue + order.total)

    # --- reporting ----------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            counters = dict(self._counters)
            timings = {name: timing.summary() for name, timing in self._timings.items()}
            revenue = self._revenue

        calls = counters.get("calls_started", 0)
        confirmed = counters.get("orders_confirmed", 0)
        offered = counters.get("event.upsell_offered", 0)
        accepted = counters.get("event.upsell_accepted", 0)
        turns = counters.get("turns_total", 0)

        return {
            "counters": counters,
            "latency": timings,
            "derived": {
                # Share of calls that ended in a placed order without a human.
                "containment_rate": _ratio(confirmed, calls),
                "handoff_rate": _ratio(counters.get("handoffs", 0), calls),
                "upsell_acceptance_rate": _ratio(accepted, offered),
                "misunderstood_turn_rate": _ratio(counters.get("turns_not_understood", 0), turns),
                "avg_turns_per_call": round(turns / calls, 2) if calls else 0.0,
                "orders_confirmed": confirmed,
                "gross_revenue": float(revenue),
                "average_order_value": float(to_money(revenue / confirmed)) if confirmed else 0.0,
            },
            "note": (
                "In-memory placeholder metrics for this process only. "
                "See README > Metrics for exporting to Prometheus/OTel."
            ),
        }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._timings.clear()
            self._revenue = ZERO


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


#: Process-wide default registry.
METRICS = MetricsRegistry()
