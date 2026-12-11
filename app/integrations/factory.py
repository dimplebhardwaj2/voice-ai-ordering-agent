"""Provider selection.

``MOCK_MODE=true`` (the default) wins over everything: the mocks are returned no
matter what ``STT_PROVIDER``/``TTS_PROVIDER`` say. That single rule is what makes
"clone the repo and run it" work.
"""

from __future__ import annotations

import logging

from ..config import Settings, get_settings
from .base import SpeechToText, TextToSpeech
from .mock import MockSTT, MockTTS

logger = logging.getLogger(__name__)


def build_stt(settings: Settings | None = None) -> SpeechToText:
    settings = settings or get_settings()
    provider = settings.effective_stt_provider
    if provider == "mock":
        return MockSTT()
    if provider == "deepgram":
        from .deepgram import DeepgramSTT  # imported lazily: needs credentials

        return DeepgramSTT(
            settings.deepgram_api_key,
            model=settings.deepgram_model,
            language=settings.deepgram_language,
            endpointing_ms=settings.deepgram_endpointing_ms,
        )
    raise ValueError(f"unknown STT provider: {provider!r}")


def build_tts(settings: Settings | None = None) -> TextToSpeech:
    settings = settings or get_settings()
    provider = settings.effective_tts_provider
    if provider == "mock":
        return MockTTS()
    if provider == "elevenlabs":
        from .elevenlabs import ElevenLabsTTS  # imported lazily: needs credentials

        return ElevenLabsTTS(
            settings.elevenlabs_api_key,
            voice_id=settings.elevenlabs_voice_id,
            model_id=settings.elevenlabs_model_id,
            output_format=settings.elevenlabs_output_format,
        )
    raise ValueError(f"unknown TTS provider: {provider!r}")
