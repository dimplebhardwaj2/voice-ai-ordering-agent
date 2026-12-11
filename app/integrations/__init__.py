"""Speech provider integrations.

The rest of the app only ever talks to the :class:`SpeechToText` /
:class:`TextToSpeech` interfaces in :mod:`app.integrations.base`, so the mock
providers (text in, silent WAV out) and the real ones (Deepgram, ElevenLabs)
are interchangeable. :func:`app.integrations.factory.build_stt` picks one from
settings.
"""

from .base import (
    ProviderNotConfigured,
    SpeechAudio,
    SpeechError,
    SpeechToText,
    TextToSpeech,
    Transcript,
)
from .factory import build_stt, build_tts
from .mock import MockSTT, MockTTS

__all__ = [
    "MockSTT",
    "MockTTS",
    "ProviderNotConfigured",
    "SpeechAudio",
    "SpeechError",
    "SpeechToText",
    "TextToSpeech",
    "Transcript",
    "build_stt",
    "build_tts",
]
