"""FastAPI application factory.

    uvicorn app.main:app --reload

Routes
------
``/``                     text-mode demo UI
``/chat/*``               demo/testing HTTP API for the ordering flow
``/twilio/voice``         inbound-call webhook  (point your Twilio number here)
``/twilio/collect``       speech-result webhook (used by <Gather action=...>)
``/twilio/status``        call status callback
``/twilio/fallback``      Twilio fallback URL
``/twilio/media-stream``  websocket for Twilio Media Streams (low-latency path)
``/healthz`` ``/metrics`` ``/menu``
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import __version__
from .config import get_settings
from .deps import get_menu_instance, get_pipeline
from .routers import chat, health, twilio_webhooks, web

logger = logging.getLogger(__name__)


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    menu = get_menu_instance()  # fail fast on a broken menu file
    pipeline = get_pipeline()
    logger.info(
        "%s v%s ready — %s mode, %d menu items, stt=%s tts=%s",
        settings.app_name,
        __version__,
        "MOCK" if settings.mock_mode else "LIVE",
        len(menu.items),
        pipeline.stt.name,
        pipeline.tts.name,
    )
    if settings.mock_mode:
        logger.info("mock mode: no telephony or speech API calls will be made")
    yield
    await pipeline.aclose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Voice AI Ordering Agent",
        version=__version__,
        summary="Voice ordering agent for restaurants: Twilio telephony, Deepgram STT, "
        "ElevenLabs TTS, and a mock mode that needs no API keys.",
        lifespan=lifespan,
    )
    app.include_router(web.router)
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(twilio_webhooks.router)

    @app.get("/config", tags=["service"], summary="Non-secret runtime configuration")
    def config_summary() -> dict:
        """Everything a deployment check needs, with no credentials in it."""
        return {
            "mock_mode": settings.mock_mode,
            "stt_provider": settings.effective_stt_provider,
            "tts_provider": settings.effective_tts_provider,
            "tts_playback": settings.tts_playback_enabled,
            "twilio_signature_validation": settings.validate_twilio_signature,
            "public_base_url": settings.public_base_url,
            "menu_path": str(settings.resolved_menu_path()),
            "max_upsell_attempts": settings.max_upsell_attempts,
            "session_ttl_seconds": settings.session_ttl_seconds,
            "credentials_present": {
                "deepgram": bool(settings.deepgram_api_key),
                "elevenlabs": bool(settings.elevenlabs_api_key),
                "twilio": bool(settings.twilio_auth_token),
            },
        }

    return app


app = create_app()
