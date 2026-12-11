"""Shared runtime objects and FastAPI dependencies.

Everything expensive (menu, agent, session store, speech clients) is built once
per process and handed out by these functions. :func:`reset_runtime` drops them,
which is what tests use after changing settings.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from functools import lru_cache

from .config import Settings, get_settings
from .integrations.base import SpeechAudio, SpeechToText, TextToSpeech
from .integrations.factory import build_stt, build_tts
from .menu import Menu, get_menu
from .pipeline import VoicePipeline
from .session import SessionStore
from .state_machine import OrderingAgent

logger = logging.getLogger(__name__)


class AudioClipCache:
    """Bounded store of synthesized clips served to Twilio via ``<Play>``.

    Twilio fetches the URL we hand it, so the audio has to live somewhere for a
    few seconds. In production put it on object storage (S3/GCS) with a short
    TTL instead — see the README.
    """

    def __init__(self, max_clips: int = 64) -> None:
        self._clips: OrderedDict[str, SpeechAudio] = OrderedDict()
        self._max_clips = max_clips

    def put(self, clip_id: str, audio: SpeechAudio) -> str:
        self._clips[clip_id] = audio
        self._clips.move_to_end(clip_id)
        while len(self._clips) > self._max_clips:
            self._clips.popitem(last=False)
        return clip_id

    def get(self, clip_id: str) -> SpeechAudio | None:
        return self._clips.get(clip_id)

    def __len__(self) -> int:
        return len(self._clips)


@lru_cache
def get_menu_instance() -> Menu:
    settings = get_settings()
    menu = get_menu(settings.resolved_menu_path())
    logger.info(
        "menu loaded: %s (%d items) from %s",
        menu.restaurant.name,
        len(menu.items),
        settings.resolved_menu_path(),
    )
    return menu


@lru_cache
def get_agent() -> OrderingAgent:
    return OrderingAgent(get_menu_instance(), get_settings())


@lru_cache
def get_session_store() -> SessionStore:
    settings = get_settings()
    return SessionStore(get_agent(), ttl_seconds=settings.session_ttl_seconds)


@lru_cache
def get_stt() -> SpeechToText:
    return build_stt(get_settings())


@lru_cache
def get_tts() -> TextToSpeech:
    return build_tts(get_settings())


@lru_cache
def get_pipeline() -> VoicePipeline:
    settings = get_settings()
    pipeline = VoicePipeline(
        agent=get_agent(),
        sessions=get_session_store(),
        stt=get_stt(),
        tts=get_tts(),
        settings=settings,
    )
    logger.info(
        "pipeline ready: mock_mode=%s stt=%s tts=%s",
        settings.mock_mode,
        pipeline.stt.name,
        pipeline.tts.name,
    )
    return pipeline


@lru_cache
def get_audio_cache() -> AudioClipCache:
    return AudioClipCache()


def settings_dep() -> Settings:
    """FastAPI dependency alias (keeps route signatures readable)."""
    return get_settings()


def reset_runtime() -> None:
    """Drop every cached singleton. Used by tests and by ``--reload`` reloads."""
    for cached in (
        get_menu_instance,
        get_agent,
        get_session_store,
        get_stt,
        get_tts,
        get_pipeline,
        get_audio_cache,
    ):
        cached.cache_clear()
