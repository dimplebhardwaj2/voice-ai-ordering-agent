"""Speech provider interfaces, the mock implementations, and the voice pipeline."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.integrations import build_stt, build_tts
from app.integrations.base import (
    ProviderNotConfigured,
    SpeechToText,
    TextToSpeech,
    estimate_speech_ms,
)
from app.integrations.mock import MockSTT, MockTTS, decode_utterance, encode_utterance, silent_wav
from app.pipeline import VoicePipeline


# --- provider selection -----------------------------------------------------
def test_mock_mode_forces_mock_providers():
    settings = Settings(mock_mode=True, stt_provider="deepgram", tts_provider="elevenlabs")
    assert settings.effective_stt_provider == "mock"
    assert settings.effective_tts_provider == "mock"
    assert isinstance(build_stt(settings), MockSTT)
    assert isinstance(build_tts(settings), MockTTS)


def test_mocks_implement_the_interfaces():
    assert isinstance(MockSTT(), SpeechToText)
    assert isinstance(MockTTS(), TextToSpeech)


def test_real_stt_without_a_key_fails_loudly():
    settings = Settings(mock_mode=False, stt_provider="deepgram", deepgram_api_key=None)
    with pytest.raises(ProviderNotConfigured, match="DEEPGRAM_API_KEY"):
        build_stt(settings)


def test_real_tts_without_a_key_fails_loudly():
    settings = Settings(mock_mode=False, tts_provider="elevenlabs", elevenlabs_api_key=None)
    with pytest.raises(ProviderNotConfigured, match="ELEVENLABS_API_KEY"):
        build_tts(settings)


def test_real_providers_are_constructible_with_fake_keys():
    """Importing/constructing them must not perform any network I/O."""
    settings = Settings(
        mock_mode=False,
        stt_provider="deepgram",
        tts_provider="elevenlabs",
        deepgram_api_key="dg_test",
        elevenlabs_api_key="el_test",
    )
    stt = build_stt(settings)
    tts = build_tts(settings)
    assert stt.name == "deepgram"
    assert tts.name == "elevenlabs"
    assert "encoding=mulaw" in stt.live_ws_url()
    assert "sample_rate=8000" in stt.live_ws_url()


def test_tts_playback_requires_a_real_provider():
    assert Settings(mock_mode=True, use_tts_playback=True).tts_playback_enabled is False
    live = Settings(
        mock_mode=False,
        use_tts_playback=True,
        tts_provider="elevenlabs",
        elevenlabs_api_key="el_test",
    )
    assert live.tts_playback_enabled is True


def test_signature_validation_is_never_enforced_in_mock_mode():
    assert (
        Settings(
            mock_mode=True, twilio_validate_signature=True, twilio_auth_token="tok"
        ).validate_twilio_signature
        is False
    )
    assert (
        Settings(
            mock_mode=False, twilio_validate_signature=True, twilio_auth_token="tok"
        ).validate_twilio_signature
        is True
    )
    assert (
        Settings(
            mock_mode=False, twilio_validate_signature=True, twilio_auth_token=None
        ).validate_twilio_signature
        is False
    )


# --- mock behaviour ---------------------------------------------------------
async def test_mock_stt_round_trips_text():
    stt = MockSTT()
    transcript = await stt.transcribe(encode_utterance("a large pepperoni pizza"))
    assert transcript.text == "a large pepperoni pizza"
    assert transcript.provider == "mock"
    assert transcript.is_final
    assert transcript.confidence > 0


async def test_mock_stt_accepts_plain_text_bytes():
    assert (await MockSTT().transcribe(b"garlic knots")).text == "garlic knots"


async def test_mock_stt_handles_real_audio_bytes_without_crashing():
    transcript = await MockSTT().transcribe(silent_wav(200))
    assert transcript.text == ""
    assert transcript.is_empty
    assert transcript.confidence == 0.0


async def test_mock_tts_returns_a_valid_wav():
    audio = await MockTTS().synthesize("Anything else?")
    assert audio.audio.startswith(b"RIFF")
    assert b"WAVE" in audio.audio[:16]
    assert audio.content_type == "audio/wav"
    assert audio.duration_ms >= 350
    assert audio.text == "Anything else?"


async def test_mock_tts_records_what_it_said():
    tts = MockTTS()
    await tts.synthesize("hello")
    await tts.synthesize("goodbye")
    assert tts.calls == ["hello", "goodbye"]


async def test_mock_stt_stream_yields_per_chunk():
    async def chunks():
        yield encode_utterance("garlic knots")
        yield encode_utterance("that's all")
        yield b""  # silence is dropped

    results = [transcript.text async for transcript in MockSTT().stream(chunks())]
    assert results == ["garlic knots", "that's all"]


async def test_default_stream_falls_back_to_batch_transcription():
    """The base-class stream() buffers, so providers without a live API still work."""

    class BatchOnly(MockSTT):
        stream = SpeechToText.stream

    async def chunks():
        yield b"two "
        yield b"cannolis"

    results = [transcript.text async for transcript in BatchOnly().stream(chunks())]
    assert results == ["two cannolis"]


def test_decode_utterance_is_prefix_tolerant():
    assert decode_utterance(b"mock-audio:hi") == "hi"
    assert decode_utterance(b"hi") == "hi"
    assert decode_utterance(b"\xff\xfe\x00") == ""


def test_speech_duration_estimate_grows_with_text():
    assert estimate_speech_ms("hi") < estimate_speech_ms(" ".join(["word"] * 40))


# --- pipeline ---------------------------------------------------------------
@pytest.fixture
def pipeline(agent, sessions, settings, metrics) -> VoicePipeline:
    return VoicePipeline(
        agent=agent,
        sessions=sessions,
        stt=MockSTT(),
        tts=MockTTS(),
        settings=settings,
        metrics=metrics,
    )


async def test_pipeline_start_call_greets_and_registers_a_session(pipeline, sessions):
    ctx, result = await pipeline.start_call("call-1")
    assert "Nova Slice Pizzeria" in result.turn.reply
    assert sessions.get("call-1") is ctx


async def test_pipeline_text_turn_drives_the_order(pipeline):
    ctx, _ = await pipeline.start_call("call-2")
    result = await pipeline.handle_text(ctx, "a large pepperoni pizza")
    assert result.turn.order.item_count == 1
    assert "agent_ms" in result.latency_ms
    assert result.audio is None  # no synthesis unless asked


async def test_pipeline_synthesizes_when_requested(pipeline):
    ctx, _ = await pipeline.start_call("call-3")
    result = await pipeline.handle_text(ctx, "garlic knots", synthesize=True)
    assert result.audio is not None
    assert result.audio.size_bytes > 0
    assert "tts_ms" in result.latency_ms


async def test_pipeline_audio_turn_runs_the_whole_chain(pipeline):
    ctx, _ = await pipeline.start_call("call-4")
    result = await pipeline.handle_audio(ctx, encode_utterance("two cannolis"))
    assert result.transcript.text == "two cannolis"
    assert result.turn.order.item_count == 2
    assert result.audio is not None
    assert set(result.latency_ms) == {"stt_ms", "agent_ms", "tts_ms"}


async def test_empty_audio_is_treated_as_silence(pipeline):
    ctx, _ = await pipeline.start_call("call-5")
    result = await pipeline.handle_audio(ctx, silent_wav(120))
    assert result.turn.intent.value == "silence"
    assert result.turn.has_event("no_input")


async def test_full_call_through_the_audio_pipeline(pipeline):
    ctx, _ = await pipeline.start_call("call-6")
    for utterance in ["a large pepperoni pizza", "that's all", "no thanks", "yes"]:
        result = await pipeline.handle_audio(ctx, encode_utterance(utterance))
    assert result.turn.ended
    assert result.turn.order.status.value == "confirmed"


# --- metrics ----------------------------------------------------------------
async def test_metrics_capture_a_completed_call(pipeline, metrics):
    ctx, _ = await pipeline.start_call("call-7")
    for utterance in ["a large pepperoni pizza", "that's all", "yes", "yes"]:
        await pipeline.handle_text(ctx, utterance)

    snapshot = metrics.snapshot()
    counters = snapshot["counters"]
    assert counters["calls_started"] == 1
    assert counters["turns_total"] == 5  # greeting + 4 caller turns
    assert counters["orders_confirmed"] == 1
    assert counters["event.upsell_offered"] == 1
    assert counters["event.upsell_accepted"] == 1

    derived = snapshot["derived"]
    assert derived["containment_rate"] == 1.0
    assert derived["upsell_acceptance_rate"] == 1.0
    assert derived["average_order_value"] > 0
    assert derived["gross_revenue"] == float(ctx.order.total)


async def test_metrics_track_latency_percentiles(pipeline, metrics):
    ctx, _ = await pipeline.start_call("call-8")
    for _ in range(5):
        await pipeline.handle_audio(ctx, encode_utterance("garlic knots"))
    latency = metrics.snapshot()["latency"]
    assert latency["stt_latency"]["count"] == 5
    assert latency["turn_latency"]["p95_ms"] >= latency["turn_latency"]["p50_ms"]


def test_metrics_reset_clears_everything(metrics):
    metrics.incr("calls_started", 3)
    metrics.observe("stt_latency", 12.0)
    metrics.reset()
    assert metrics.snapshot()["counters"] == {}
    assert metrics.snapshot()["derived"]["containment_rate"] == 0.0


def test_metrics_ratios_never_divide_by_zero(metrics):
    derived = metrics.snapshot()["derived"]
    assert derived["upsell_acceptance_rate"] == 0.0
    assert derived["avg_turns_per_call"] == 0.0
    assert derived["average_order_value"] == 0.0


# --- session store ----------------------------------------------------------
def test_sessions_are_isolated(sessions):
    first = sessions.create("a")
    second = sessions.create("b")
    first.order.line_seq = 7
    assert second.order.line_seq == 0
    assert sessions.active_count == 2


def test_get_or_create_is_idempotent(sessions):
    assert sessions.get_or_create("x") is sessions.get_or_create("x")


def test_idle_sessions_are_evicted(agent):
    from app.session import SessionStore

    store = SessionStore(agent, ttl_seconds=1)
    ctx = store.create("old")
    ctx.updated_at -= 60
    assert store.get("old") is None
    assert store.active_count == 0


def test_delete_reports_whether_it_removed_anything(sessions):
    sessions.create("gone")
    assert sessions.delete("gone") is True
    assert sessions.delete("gone") is False
