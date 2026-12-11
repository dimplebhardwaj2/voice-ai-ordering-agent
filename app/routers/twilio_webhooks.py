"""Twilio Programmable Voice webhooks.

Call flow
---------
1. Twilio POSTs ``/twilio/voice`` when someone calls your number.
2. We answer with ``<Gather input="speech">`` wrapping the agent's prompt.
3. Twilio transcribes the caller and POSTs the text to ``/twilio/collect``.
4. Repeat until the state machine says the call is finished, then ``<Hangup/>``.

The ``CallSid`` is the session key, so conversation state survives across the
many separate HTTP requests that make up one phone call.

Every handler works with no Twilio account attached — the tests drive these
endpoints with plain form posts, which is the fastest way to iterate on a voice
flow. ``/twilio/media-stream`` is the lower-latency streaming alternative and is
documented inline.
"""

from __future__ import annotations

import base64
import json
import logging
import uuid
from contextlib import suppress

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)

from ..config import Settings
from ..deps import get_audio_cache, get_menu_instance, get_pipeline, get_session_store, settings_dep
from ..integrations.base import SpeechError
from ..models import AgentTurn
from ..telephony.twiml import gather, hangup, play, redirect, say, speech_hints, twiml_response
from ..telephony.verify import canonical_request_url, is_valid_twilio_request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/twilio", tags=["twilio"])

TWIML_MEDIA_TYPE = "application/xml"


# --------------------------------------------------------------------- security
async def verify_twilio_request(
    request: Request, settings: Settings = Depends(settings_dep)
) -> None:
    """Reject webhook calls that Twilio did not sign.

    Skipped in mock mode and whenever no auth token is configured, so the demo
    and the tests run unauthenticated while production does not.
    """
    if not settings.validate_twilio_signature:
        return
    form = await request.form()
    params = {key: str(value) for key, value in form.items()}
    url = canonical_request_url(settings.public_base_url, request.url.path, request.url.query)
    if not is_valid_twilio_request(
        settings.twilio_auth_token,
        url,
        params,
        request.headers.get("X-Twilio-Signature"),
    ):
        logger.warning("rejected unsigned Twilio request to %s", request.url.path)
        raise HTTPException(status_code=403, detail="invalid Twilio signature")


# ------------------------------------------------------------------- rendering
def _absolute_url(request: Request, path: str, settings: Settings) -> str:
    if settings.public_base_url:
        return f"{settings.public_base_url.rstrip('/')}{path}"
    return str(request.url.replace(path=path, query=""))


async def _voice_prompt(request: Request, text: str, settings: Settings) -> list[str]:
    """Render one spoken prompt as TwiML verbs.

    With ``USE_TTS_PLAYBACK=true`` the prompt is synthesized (ElevenLabs) and
    served from ``/twilio/audio/{clip_id}`` via ``<Play>``; otherwise Twilio's
    built-in ``<Say>`` does the talking, which needs no TTS provider at all.
    """
    if not settings.tts_playback_enabled:
        return [say(text, voice=settings.twilio_say_voice, language=settings.twilio_language)]
    try:
        audio = await get_pipeline().tts.synthesize(text)
    except SpeechError as exc:
        # Never drop a call because TTS is down — fall back to <Say>.
        logger.error("TTS failed, falling back to <Say>: %s", exc)
        return [say(text, voice=settings.twilio_say_voice, language=settings.twilio_language)]
    clip_id = uuid.uuid4().hex
    get_audio_cache().put(clip_id, audio)
    return [play(_absolute_url(request, f"/twilio/audio/{clip_id}", settings))]


async def _twiml_for_turn(request: Request, turn: AgentTurn, settings: Settings) -> Response:
    """Speak the agent's reply, then either listen again or hang up."""
    prompt = await _voice_prompt(request, turn.reply, settings)
    if turn.ended:
        # A real deployment would <Dial> a staff member here when turn.handoff.
        body = twiml_response(*prompt, hangup())
    else:
        collect_url = _absolute_url(request, "/twilio/collect", settings)
        body = twiml_response(
            gather(
                *prompt,
                action=collect_url,
                language=settings.twilio_language,
                hints=speech_hints(get_menu_instance()),
            ),
            # Safety net: if Gather returns without firing its action, keep the
            # call alive instead of letting Twilio hang up on silence.
            redirect(collect_url),
        )
    return Response(content=body, media_type=TWIML_MEDIA_TYPE)


# ---------------------------------------------------------------------- routes
@router.post(
    "/voice",
    dependencies=[Depends(verify_twilio_request)],
    summary="Inbound call — answer and greet",
)
async def voice(request: Request, settings: Settings = Depends(settings_dep)) -> Response:
    form = await request.form()
    call_sid = str(form.get("CallSid") or f"call_{uuid.uuid4().hex[:10]}")
    caller = str(form.get("From") or "unknown")
    logger.info("incoming call sid=%s from=%s", call_sid, _mask(caller))

    store = get_session_store()
    store.delete(call_sid)  # a repeated CallSid means a fresh call
    _ctx, result = await get_pipeline().start_call(
        call_sid, channel="twilio", call_sid=call_sid, from_number=_mask(caller)
    )
    return await _twiml_for_turn(request, result.turn, settings)


@router.post(
    "/collect",
    dependencies=[Depends(verify_twilio_request)],
    summary="Speech result from <Gather>",
)
async def collect(request: Request, settings: Settings = Depends(settings_dep)) -> Response:
    form = await request.form()
    call_sid = str(form.get("CallSid") or "")
    # SpeechResult is Twilio's transcription; Digits covers DTMF fallbacks.
    utterance = str(form.get("SpeechResult") or form.get("Digits") or "")
    confidence = form.get("Confidence")

    ctx = get_session_store().get(call_sid)
    if ctx is None:
        # State was lost (restart, TTL, or a stray webhook) — start over rather
        # than fail the call.
        logger.warning("no session for CallSid=%s; restarting the conversation", call_sid)
        _ctx, result = await get_pipeline().start_call(
            call_sid or None, channel="twilio", call_sid=call_sid
        )
        return await _twiml_for_turn(request, result.turn, settings)

    logger.info(
        "sid=%s speech=%r confidence=%s state=%s",
        call_sid,
        utterance,
        confidence,
        ctx.state.value,
    )
    result = await get_pipeline().handle_text(ctx, utterance)
    return await _twiml_for_turn(request, result.turn, settings)


@router.post(
    "/status",
    dependencies=[Depends(verify_twilio_request)],
    summary="Call status callback",
)
async def status_callback(request: Request) -> dict:
    """Clean up when the carrier tells us the call is over."""
    form = await request.form()
    call_sid = str(form.get("CallSid") or "")
    call_status = str(form.get("CallStatus") or "")
    duration = form.get("CallDuration")
    logger.info("call sid=%s status=%s duration=%ss", call_sid, call_status, duration)

    if call_status in {"completed", "busy", "failed", "no-answer", "canceled"}:
        ctx = get_session_store().get(call_sid)
        if ctx is not None and not ctx.ended and not ctx.order.is_empty:
            # Caller hung up mid-order: the place to alert staff or save a lead.
            logger.info(
                "sid=%s abandoned order with %d item(s) in state=%s",
                call_sid,
                ctx.order.item_count,
                ctx.state.value,
            )
        get_session_store().delete(call_sid)
    return {"ok": True, "call_sid": call_sid, "status": call_status}


@router.post("/fallback", summary="Twilio fallback URL")
async def fallback(request: Request, settings: Settings = Depends(settings_dep)) -> Response:
    """Configured as the number's Fallback URL: Twilio hits it if /voice errors."""
    body = twiml_response(
        say(
            "Sorry, our ordering system is having trouble right now. "
            "Please try again in a few minutes.",
            voice=settings.twilio_say_voice,
        ),
        hangup(),
    )
    return Response(content=body, media_type=TWIML_MEDIA_TYPE)


@router.get("/audio/{clip_id}", summary="Serve a synthesized prompt to Twilio")
async def get_audio(clip_id: str) -> Response:
    clip = get_audio_cache().get(clip_id)
    if clip is None:
        raise HTTPException(status_code=404, detail="clip expired")
    return Response(
        content=clip.audio,
        media_type=clip.content_type,
        headers={"Cache-Control": "no-store"},
    )


# --------------------------------------------------------------- media streams
@router.websocket("/media-stream")
async def media_stream(websocket: WebSocket) -> None:
    """Twilio Media Streams endpoint (streaming alternative to ``<Gather>``).

    Point a ``<Connect><Stream>`` verb at this URL to get 8 kHz mu-law frames as
    they are spoken, instead of waiting for Twilio to finish transcribing. That
    is what makes sub-second replies and barge-in possible.

    What is implemented here: the full Twilio frame protocol (``connected``,
    ``start``, ``media``, ``stop``), session wiring, and the agent turn.
    What is not: real mu-law recognition — the mock recognizer cannot decode
    telephone audio, so the buffered ``handle_audio`` call below transcribes to
    "". To go live, feed the decoded ``media`` payloads into
    :meth:`app.integrations.deepgram.DeepgramSTT.stream` and run a turn whenever
    a transcript arrives with ``is_final`` set, instead of waiting for ``stop``.

    For mock-mode demos and tests this endpoint also accepts a non-Twilio frame,
    ``{"event": "text", "text": "..."}``, which is treated as one caller turn.
    """
    await websocket.accept()
    pipeline = get_pipeline()
    store = get_session_store()
    ctx = None
    stream_sid = ""
    audio_buffer = bytearray()

    async def send_reply(text: str) -> None:
        """Stream a synthesized reply back to Twilio as media frames."""
        if not stream_sid:
            return
        audio = await pipeline.tts.synthesize(text)
        await websocket.send_text(
            json.dumps(
                {
                    "event": "media",
                    "streamSid": stream_sid,
                    "media": {"payload": base64.b64encode(audio.audio).decode("ascii")},
                }
            )
        )

    try:
        while True:
            frame = json.loads(await websocket.receive_text())
            event = frame.get("event")

            if event == "connected":
                logger.info("media stream connected: %s", frame.get("protocol"))

            elif event == "start":
                start = frame.get("start", {})
                stream_sid = frame.get("streamSid", "")
                call_sid = start.get("callSid") or stream_sid or uuid.uuid4().hex
                ctx = store.get_or_create(call_sid, channel="twilio_stream")
                turn = pipeline.agent.greet(ctx)
                await websocket.send_text(
                    json.dumps(
                        {"event": "mark", "streamSid": stream_sid, "mark": {"name": "greeting"}}
                    )
                )
                await send_reply(turn.reply)

            elif event == "media":
                audio_buffer.extend(base64.b64decode(frame["media"]["payload"]))

            elif event == "text" and ctx is not None:
                # Mock-mode convenience frame (not part of Twilio's protocol).
                result = await pipeline.handle_text(ctx, frame.get("text", ""))
                await send_reply(result.turn.reply)
                if result.turn.ended:
                    break

            elif event == "stop":
                logger.info("media stream stopped: %d audio bytes buffered", len(audio_buffer))
                if ctx is not None and audio_buffer:
                    result = await pipeline.handle_audio(
                        ctx, bytes(audio_buffer), content_type="audio/basic", synthesize=False
                    )
                    logger.info("final transcript: %r", result.transcript)
                break
    except WebSocketDisconnect:
        logger.info("media stream disconnected")
    finally:
        # The peer may already be gone; closing twice is not an error worth raising.
        with suppress(RuntimeError):
            await websocket.close()


def _mask(phone_number: str) -> str:
    """Keep the last two digits only — call logs should not hold full numbers."""
    digits = [char for char in phone_number if char.isdigit()]
    return f"***{''.join(digits[-2:])}" if len(digits) >= 2 else "***"
