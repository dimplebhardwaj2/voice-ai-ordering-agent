"""Application settings, loaded from the environment / ``.env``.

Every field has a default that works in mock mode, so ``import app.main`` and
``pytest`` both succeed on a machine with no API keys at all.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STTProvider = Literal["mock", "deepgram"]
TTSProvider = Literal["mock", "elevenlabs"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- core ---------------------------------------------------------------
    app_name: str = "voice-ai-ordering-agent"
    #: Master switch. While true, mock STT/TTS are used and Twilio signature
    #: validation is skipped no matter what the provider settings say.
    mock_mode: bool = True
    log_level: str = "INFO"
    menu_path: Path = Path("data/menu.json")
    public_base_url: str = "http://localhost:8000"

    # --- speech-to-text -----------------------------------------------------
    stt_provider: STTProvider = "mock"
    deepgram_api_key: str | None = None
    deepgram_model: str = "nova-3"
    deepgram_language: str = "en-US"
    deepgram_endpointing_ms: int = 300

    # --- text-to-speech -----------------------------------------------------
    tts_provider: TTSProvider = "mock"
    elevenlabs_api_key: str | None = None
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    elevenlabs_model_id: str = "eleven_turbo_v2_5"
    elevenlabs_output_format: str = "ulaw_8000"
    #: Return <Play> with synthesized audio instead of Twilio's built-in <Say>.
    use_tts_playback: bool = False

    # --- twilio -------------------------------------------------------------
    twilio_account_sid: str | None = None
    twilio_auth_token: str | None = None
    twilio_phone_number: str = "+15550100"
    twilio_validate_signature: bool = True
    #: Voice used by TwiML <Say> when TTS playback is off (Twilio/Polly voice name).
    twilio_say_voice: str = "Polly.Joanna"
    twilio_language: str = "en-US"

    # --- conversation tuning ------------------------------------------------
    session_ttl_seconds: int = 900
    max_upsell_attempts: int = Field(default=1, ge=0)
    max_no_input_retries: int = Field(default=2, ge=1)

    # --- derived ------------------------------------------------------------
    @property
    def effective_stt_provider(self) -> STTProvider:
        return "mock" if self.mock_mode else self.stt_provider

    @property
    def effective_tts_provider(self) -> TTSProvider:
        return "mock" if self.mock_mode else self.tts_provider

    @property
    def validate_twilio_signature(self) -> bool:
        """Signature checks need a real auth token; never enforced in mock mode."""
        return bool(
            self.twilio_validate_signature and not self.mock_mode and self.twilio_auth_token
        )

    @property
    def tts_playback_enabled(self) -> bool:
        return self.use_tts_playback and self.effective_tts_provider != "mock"

    def resolved_menu_path(self) -> Path:
        """Absolute menu path, tolerating being launched from another directory."""
        if self.menu_path.is_absolute():
            return self.menu_path
        cwd_candidate = Path.cwd() / self.menu_path
        if cwd_candidate.exists():
            return cwd_candidate
        return PROJECT_ROOT / self.menu_path


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton (FastAPI dependency-friendly)."""
    return Settings()


def reset_settings_cache() -> None:
    """Drop the cached settings — used by tests that patch the environment."""
    get_settings.cache_clear()
