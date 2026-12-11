"""Provider-agnostic speech interfaces.

Two small async interfaces is all the ordering flow needs:

* :class:`SpeechToText` — bytes (or a stream of them) in, text out.
* :class:`TextToSpeech` — text in, audio bytes out.

Implement these two and any vendor drops in. Nothing above this layer knows
whether it is talking to Deepgram, ElevenLabs, or the mocks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


class SpeechError(RuntimeError):
    """A provider call failed (network, auth, bad audio)."""


class ProviderNotConfigured(SpeechError):
    """A real provider was selected but its credentials are missing."""


@dataclass
class Transcript:
    """One recognition result."""

    text: str
    confidence: float = 1.0
    #: False for interim (partial) results from a streaming recognizer.
    is_final: bool = True
    provider: str = "mock"
    duration_ms: int = 0
    raw: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


@dataclass
class SpeechAudio:
    """Synthesized audio plus enough metadata to play or cache it."""

    audio: bytes = field(repr=False)
    content_type: str = "audio/wav"
    text: str = ""
    provider: str = "mock"
    duration_ms: int = 0

    @property
    def size_bytes(self) -> int:
        return len(self.audio)


class SpeechToText(ABC):
    """Speech recognition."""

    name: str = "unknown"

    @abstractmethod
    async def transcribe(self, audio: bytes, *, content_type: str = "audio/wav") -> Transcript:
        """Transcribe one complete utterance."""

    async def stream(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[Transcript]:
        """Transcribe a live audio stream, yielding results as they arrive.

        The default implementation buffers the whole stream and transcribes once
        at the end — correct, but it adds latency equal to the caller's turn.
        Providers with a realtime API (Deepgram) override this and yield interim
        results while the caller is still talking.
        """
        buffer = bytearray()
        async for chunk in chunks:
            buffer.extend(chunk)
        if buffer:
            yield await self.transcribe(bytes(buffer))

    async def aclose(self) -> None:  # noqa: B027 - optional hook, not abstract
        """Release network resources. Safe to call more than once."""


class TextToSpeech(ABC):
    """Speech synthesis."""

    name: str = "unknown"

    @abstractmethod
    async def synthesize(self, text: str, *, voice_id: str | None = None) -> SpeechAudio:
        """Render ``text`` to audio."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook, not abstract
        """Release network resources. Safe to call more than once."""


def estimate_speech_ms(text: str, words_per_minute: int = 165) -> int:
    """Rough spoken duration of ``text`` — used by mocks and by call metrics."""
    words = max(len(text.split()), 1)
    return max(int(words / words_per_minute * 60_000), 350)
