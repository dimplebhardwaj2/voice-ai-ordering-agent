"""ElevenLabs text-to-speech.

Two details matter for telephony:

* ``output_format=ulaw_8000`` matches what Twilio plays natively, so no
  transcode hop and no extra latency.
* Keep an HTTP client alive across turns — a fresh TLS handshake per prompt is
  a very audible pause on a phone call.
"""

from __future__ import annotations

import logging

import httpx

from .base import ProviderNotConfigured, SpeechAudio, SpeechError, TextToSpeech, estimate_speech_ms

logger = logging.getLogger(__name__)

#: ElevenLabs format name -> HTTP content type Twilio/browsers understand.
CONTENT_TYPES: dict[str, str] = {
    "ulaw_8000": "audio/basic",
    "mp3_22050_32": "audio/mpeg",
    "mp3_44100_128": "audio/mpeg",
    "pcm_16000": "audio/L16;rate=16000",
    "pcm_24000": "audio/L16;rate=24000",
}


class ElevenLabsTTS(TextToSpeech):
    name = "elevenlabs"

    BASE_URL = "https://api.elevenlabs.io/v1"

    def __init__(
        self,
        api_key: str | None,
        *,
        voice_id: str,
        model_id: str = "eleven_turbo_v2_5",
        output_format: str = "ulaw_8000",
        stability: float = 0.5,
        similarity_boost: float = 0.75,
        timeout: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise ProviderNotConfigured(
                "ELEVENLABS_API_KEY is not set. Set TTS_PROVIDER=mock to run without it."
            )
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.output_format = output_format
        self.stability = stability
        self.similarity_boost = similarity_boost
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def synthesize(self, text: str, *, voice_id: str | None = None) -> SpeechAudio:
        voice = voice_id or self.voice_id
        url = f"{self.BASE_URL}/text-to-speech/{voice}"
        try:
            response = await self._client.post(
                url,
                params={"output_format": self.output_format},
                headers={"xi-api-key": self.api_key, "accept": "*/*"},
                json={
                    "text": text,
                    "model_id": self.model_id,
                    "voice_settings": {
                        "stability": self.stability,
                        "similarity_boost": self.similarity_boost,
                    },
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise SpeechError(f"elevenlabs synthesis failed: {exc}") from exc

        return SpeechAudio(
            audio=response.content,
            content_type=CONTENT_TYPES.get(self.output_format, "application/octet-stream"),
            text=text,
            provider=self.name,
            duration_ms=estimate_speech_ms(text),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
