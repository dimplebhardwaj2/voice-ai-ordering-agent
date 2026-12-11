"""Mock speech providers — the reason this template runs with zero API keys.

The trick: in mock mode "audio" is just UTF-8 text. :class:`MockSTT` decodes the
payload it is handed, and :class:`MockTTS` returns a silent WAV of roughly the
right duration. Every layer above (state machine, pipeline, Twilio webhook,
metrics) runs exactly the same code path it would on a real call.
"""

from __future__ import annotations

import struct
from collections.abc import AsyncIterator

from .base import SpeechAudio, SpeechToText, TextToSpeech, Transcript, estimate_speech_ms

#: Optional marker so a payload is obviously fake when it shows up in a log.
MOCK_AUDIO_PREFIX = b"mock-audio:"


def encode_utterance(text: str) -> bytes:
    """Build a fake audio payload for ``text`` (used by the CLI, demo, tests)."""
    return MOCK_AUDIO_PREFIX + text.encode("utf-8")


def decode_utterance(audio: bytes) -> str:
    """Best-effort decode of a mock payload; real audio decodes to ``""``."""
    payload = audio[len(MOCK_AUDIO_PREFIX) :] if audio.startswith(MOCK_AUDIO_PREFIX) else audio
    try:
        return payload.decode("utf-8").strip()
    except UnicodeDecodeError:
        # Genuine audio bytes reached the mock recognizer — say so rather than crash.
        return ""


def silent_wav(duration_ms: int, sample_rate: int = 8000) -> bytes:
    """A valid mono 16-bit PCM WAV of silence, so players/Twilio accept it."""
    frames = max(int(sample_rate * duration_ms / 1000), 1)
    data_size = frames * 2
    header = b"".join(
        [
            b"RIFF",
            struct.pack("<I", 36 + data_size),
            b"WAVEfmt ",
            struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16),
            b"data",
            struct.pack("<I", data_size),
        ]
    )
    return header + b"\x00" * data_size


class MockSTT(SpeechToText):
    """Recognizer that reads text payloads instead of audio."""

    name = "mock"

    def __init__(self, *, confidence: float = 0.97) -> None:
        self.confidence = confidence
        #: Every payload it was asked to transcribe (assertion-friendly).
        self.calls: list[bytes] = []

    async def transcribe(self, audio: bytes, *, content_type: str = "audio/wav") -> Transcript:
        self.calls.append(audio)
        text = decode_utterance(audio)
        return Transcript(
            text=text,
            confidence=self.confidence if text else 0.0,
            provider=self.name,
            duration_ms=estimate_speech_ms(text) if text else 0,
        )

    async def stream(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[Transcript]:
        """Yield one transcript per chunk, mimicking utterance-by-utterance ASR."""
        async for chunk in chunks:
            transcript = await self.transcribe(chunk)
            if not transcript.is_empty:
                yield transcript


class MockTTS(TextToSpeech):
    """Synthesizer that returns silence of a plausible length."""

    name = "mock"

    def __init__(self, *, sample_rate: int = 8000) -> None:
        self.sample_rate = sample_rate
        #: Everything it was asked to say (assertion-friendly).
        self.calls: list[str] = []

    async def synthesize(self, text: str, *, voice_id: str | None = None) -> SpeechAudio:
        self.calls.append(text)
        duration_ms = estimate_speech_ms(text)
        return SpeechAudio(
            audio=silent_wav(duration_ms, self.sample_rate),
            content_type="audio/wav",
            text=text,
            provider=self.name,
            duration_ms=duration_ms,
        )
