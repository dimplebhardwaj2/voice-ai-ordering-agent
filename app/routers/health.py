"""Service endpoints: health, metrics, and the raw menu."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from .. import __version__
from ..config import Settings
from ..deps import get_menu_instance, get_session_store, get_stt, get_tts, settings_dep
from ..metrics import METRICS

router = APIRouter(tags=["service"])


@router.get("/healthz", summary="Liveness and configuration check")
def healthz(settings: Settings = Depends(settings_dep)) -> dict:
    menu = get_menu_instance()
    return {
        "status": "ok",
        "version": __version__,
        "mode": "mock" if settings.mock_mode else "live",
        "providers": {
            "stt": get_stt().name,
            "tts": get_tts().name,
            "telephony": "twilio",
            "tts_playback": settings.tts_playback_enabled,
            "twilio_signature_validation": settings.validate_twilio_signature,
        },
        "menu": {
            "restaurant": menu.restaurant.name,
            "items": len(menu.items),
            "categories": [category.id for category in menu.categories],
        },
        "active_sessions": get_session_store().active_count,
    }


@router.get("/metrics", summary="Placeholder in-process metrics")
def metrics() -> dict:
    """Snapshot of call/order/latency counters. See README > Metrics."""
    return METRICS.snapshot()


@router.get("/menu", summary="The menu the agent is selling from")
def get_menu_payload() -> dict:
    menu = get_menu_instance()
    return {
        "restaurant": menu.restaurant.model_dump(mode="json"),
        "categories": [category.model_dump() for category in menu.categories],
        "items": [
            {
                "id": item.id,
                "name": item.name,
                "category": item.category,
                "base_price": float(item.base_price),
                "description": item.description,
                "tags": item.tags,
                "options": [
                    {
                        "name": option.name,
                        "required": option.required,
                        "choices": [choice.value for choice in option.choices],
                    }
                    for option in item.options
                ],
            }
            for item in menu.items
        ],
    }
