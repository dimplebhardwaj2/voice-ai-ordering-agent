"""Shared fixtures.

Tests always run in mock mode against the demo menu, so no API key, network
access, or phone number is ever needed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Set before importing app modules: settings are read at import/first-use time.
os.environ.setdefault("MOCK_MODE", "true")
os.environ.setdefault("MENU_PATH", str(PROJECT_ROOT / "data" / "menu.json"))
os.environ.setdefault("LOG_LEVEL", "WARNING")

from app.config import Settings  # noqa: E402
from app.menu import Menu, load_menu  # noqa: E402
from app.metrics import MetricsRegistry  # noqa: E402
from app.session import SessionStore  # noqa: E402
from app.state_machine import ConversationContext, OrderingAgent  # noqa: E402


@pytest.fixture(scope="session")
def menu_path() -> Path:
    return PROJECT_ROOT / "data" / "menu.json"


@pytest.fixture(scope="session")
def menu(menu_path: Path) -> Menu:
    return load_menu(menu_path)


@pytest.fixture
def settings(menu_path: Path) -> Settings:
    return Settings(
        mock_mode=True,
        menu_path=menu_path,
        max_upsell_attempts=1,
        max_no_input_retries=2,
        twilio_validate_signature=False,
    )


@pytest.fixture
def agent(menu: Menu, settings: Settings) -> OrderingAgent:
    return OrderingAgent(menu, settings)


@pytest.fixture
def ctx(agent: OrderingAgent) -> ConversationContext:
    """A greeted conversation, i.e. exactly where a real call starts."""
    context = agent.new_context("test-session")
    agent.greet(context)
    return context


@pytest.fixture
def sessions(agent: OrderingAgent) -> SessionStore:
    return SessionStore(agent, ttl_seconds=900)


@pytest.fixture
def metrics() -> MetricsRegistry:
    return MetricsRegistry()


@pytest.fixture
def say(agent: OrderingAgent, ctx: ConversationContext):
    """Helper: ``say("large pepperoni")`` returns the resulting AgentTurn."""

    def _say(text: str):
        return agent.handle(ctx, text)

    return _say


@pytest.fixture
def api_client():
    """FastAPI TestClient with fresh runtime singletons per test."""
    from fastapi.testclient import TestClient

    from app.config import reset_settings_cache
    from app.deps import reset_runtime
    from app.main import create_app
    from app.metrics import METRICS

    reset_settings_cache()
    reset_runtime()
    METRICS.reset()
    with TestClient(create_app()) as client:
        yield client
    reset_runtime()
    reset_settings_cache()
