"""In-memory conversation store.

Fine for a demo, a single worker, and tests. For production replace this class
with Redis (or any shared store) so that call state survives a restart and is
visible to every worker — the interface is small on purpose. See the README
section "Going live" for the exact swap.
"""

from __future__ import annotations

import logging
import threading
import uuid
from time import time

from .state_machine import ConversationContext, OrderingAgent

logger = logging.getLogger(__name__)


class SessionStore:
    """Keyed conversation contexts with lazy TTL eviction."""

    def __init__(self, agent: OrderingAgent, ttl_seconds: int = 900) -> None:
        self._agent = agent
        self._ttl = ttl_seconds
        self._sessions: dict[str, ConversationContext] = {}
        self._lock = threading.RLock()

    # --- lifecycle ----------------------------------------------------------
    def create(self, session_id: str | None = None, **metadata: str) -> ConversationContext:
        session_id = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        ctx = self._agent.new_context(session_id, **metadata)
        with self._lock:
            self._purge_locked()
            self._sessions[session_id] = ctx
        logger.info("session=%s created (%d active)", session_id, len(self._sessions))
        return ctx

    def get(self, session_id: str) -> ConversationContext | None:
        with self._lock:
            self._purge_locked()
            return self._sessions.get(session_id)

    def get_or_create(self, session_id: str, **metadata: str) -> ConversationContext:
        existing = self.get(session_id)
        if existing is not None:
            return existing
        return self.create(session_id, **metadata)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()

    # --- introspection ------------------------------------------------------
    @property
    def active_count(self) -> int:
        with self._lock:
            self._purge_locked()
            return len(self._sessions)

    def ids(self) -> list[str]:
        with self._lock:
            return list(self._sessions)

    # --- internals ----------------------------------------------------------
    def _purge_locked(self) -> None:
        if self._ttl <= 0:
            return
        cutoff = time() - self._ttl
        stale = [key for key, ctx in self._sessions.items() if ctx.updated_at < cutoff]
        for key in stale:
            self._sessions.pop(key, None)
        if stale:
            logger.info("evicted %d idle session(s)", len(stale))
