"""Deepgram speech-to-text.

Two paths, both optional at runtime:

* :meth:`DeepgramSTT.transcribe` — pre-recorded REST call. Used for Twilio
  ``<Record>`` flows and for testing with audio files.
* :meth:`DeepgramSTT.stream` — realtime websocket. Used with Twilio Media
  Streams for barge-in-capable, low-latency calls.

Nothing here executes in mock mode, so a missing API key never breaks the demo.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from urllib.parse import urlencode

import httpx

from .base import ProviderNotConfigured, SpeechError, SpeechToText, Transcript

logger = logging.getLogger(__name__)


class DeepgramSTT(SpeechToText):
    name = "deepgram"

    REST_URL = "https://api.deepgram.com/v1/listen"
    WS_URL = "wss://api.deepgram.com/v1/listen"

    def __init__(
        self,
        api_key: str | None,
        *,
        model: str = "nova-3",
        language: str = "en-US",
        endpointing_ms: int = 300,
        timeout: float = 10.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise ProviderNotConfigured(
                "DEEPGRAM_API_KEY is not set. Set STT_PROVIDER=mock to run without it."
            )
        self.api_key = api_key
        self.model = model
        self.language = language
        self.endpointing_ms = endpointing_ms
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    # --- pre-recorded --------------------------------------------------------
    async def transcribe(self, audio: bytes, *, content_type: str = "audio/wav") -> Transcript:
        params = {
            "model": self.model,
            "language": self.language,
            "smart_format": "true",
            "punctuate": "true",
        }
        try:
            response = await self._client.post(
                self.REST_URL,
                params=params,
                content=audio,
                headers={
                    "Authorization": f"Token {self.api_key}",
                    "Content-Type": content_type,
                },
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:  # network, timeout, non-2xx
            raise SpeechError(f"deepgram transcription failed: {exc}") from exc

        alternative = self._first_alternative(payload)
        return Transcript(
            text=alternative.get("transcript", ""),
            confidence=float(alternative.get("confidence", 0.0)),
            provider=self.name,
            duration_ms=int(payload.get("metadata", {}).get("duration", 0) * 1000),
            raw=payload,
        )

    @staticmethod
    def _first_alternative(payload: dict) -> dict:
        channels = payload.get("results", {}).get("channels", [])
        if not channels:
            return {}
        alternatives = channels[0].get("alternatives", [])
        return alternatives[0] if alternatives else {}

    # --- realtime ------------------------------------------------------------
    def live_ws_url(self, *, encoding: str = "mulaw", sample_rate: int = 8000) -> str:
        """Websocket URL for live transcription.

        The defaults match what Twilio Media Streams sends: 8 kHz mono mu-law.
        """
        query = urlencode(
            {
                "model": self.model,
                "language": self.language,
                "encoding": encoding,
                "sample_rate": sample_rate,
                "channels": 1,
                "punctuate": "true",
                "smart_format": "true",
                "interim_results": "true",
                "endpointing": self.endpointing_ms,
            }
        )
        return f"{self.WS_URL}?{query}"

    async def stream(  # noqa: C901 - one loop per direction keeps this readable
        self,
        chunks: AsyncIterator[bytes],
        *,
        encoding: str = "mulaw",
        sample_rate: int = 8000,
    ) -> AsyncIterator[Transcript]:
        """Stream audio to Deepgram, yielding interim and final transcripts.

        Requires the ``websockets`` package (installed with ``uvicorn[standard]``).
        """
        try:
            import websockets
        except ImportError as exc:  # pragma: no cover - depends on install extras
            raise SpeechError(
                "live transcription needs the 'websockets' package "
                "(pip install 'uvicorn[standard]')"
            ) from exc

        url = self.live_ws_url(encoding=encoding, sample_rate=sample_rate)
        headers = {"Authorization": f"Token {self.api_key}"}
        async with websockets.connect(url, additional_headers=headers) as socket:

            async def pump_audio() -> None:
                try:
                    async for chunk in chunks:
                        await socket.send(chunk)
                finally:
                    # CloseStream flushes whatever Deepgram is still holding.
                    await socket.send(json.dumps({"type": "CloseStream"}))

            pump = asyncio.create_task(pump_audio())
            try:
                async for message in socket:
                    event = json.loads(message)
                    if event.get("type") not in (None, "Results"):
                        continue
                    alternative = (event.get("channel", {}).get("alternatives") or [{}])[0]
                    text = alternative.get("transcript", "")
                    if not text:
                        continue
                    yield Transcript(
                        text=text,
                        confidence=float(alternative.get("confidence", 0.0)),
                        is_final=bool(event.get("is_final") or event.get("speech_final")),
                        provider=self.name,
                        raw=event,
                    )
            finally:
                pump.cancel()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
