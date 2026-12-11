"""Serves the single-page demo chat UI at ``/``."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["demo"])

DEMO_PAGE = Path(__file__).resolve().parent.parent / "web" / "demo.html"


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
@router.get("/demo", response_class=HTMLResponse, summary="Text-mode demo UI")
def demo_page() -> HTMLResponse:
    """Self-contained chat UI (no CDN assets) for driving the agent in mock mode."""
    return HTMLResponse(DEMO_PAGE.read_text(encoding="utf-8"))
