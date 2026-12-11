"""Text-mode chat API — the demo/testing entry point.

Same agent, same pipeline, same session store as a phone call; only the
transport differs. ``POST /chat/session`` then ``POST /chat/message`` is enough
to drive an entire order, which is also how the tests exercise the HTTP layer.
"""

from __future__ import annotations

import base64

from fastapi import APIRouter, Body, HTTPException, Request
from pydantic import BaseModel, Field

from ..deps import get_pipeline, get_session_store
from ..pipeline import PipelineResult
from ..state_machine import ConversationContext

router = APIRouter(prefix="/chat", tags=["chat"])


class StartSessionRequest(BaseModel):
    session_id: str | None = Field(
        default=None, description="Reuse a known id, or omit to have one generated."
    )
    #: Synthetic caller label for the demo UI. Never put real customer data here.
    caller: str | None = None
    synthesize: bool = Field(default=False, description="Also return TTS audio for the greeting.")


class MessageRequest(BaseModel):
    session_id: str
    text: str = Field(description="What the caller said (or typed).")
    synthesize: bool = Field(default=False, description="Also return TTS audio for the reply.")


class TurnResponse(BaseModel):
    session_id: str
    reply: str
    state: str
    previous_state: str
    intent: str
    events: list[str]
    ended: bool
    handoff: bool
    order: dict
    transcript: str | None = None
    latency_ms: dict = Field(default_factory=dict)
    audio_base64: str | None = None
    audio_content_type: str | None = None


def _to_response(ctx: ConversationContext, result: PipelineResult) -> TurnResponse:
    turn = result.turn
    return TurnResponse(
        session_id=ctx.session_id,
        reply=turn.reply,
        state=turn.state.value,
        previous_state=turn.previous_state.value,
        intent=turn.intent.value,
        events=turn.events,
        ended=turn.ended,
        handoff=turn.handoff,
        order=turn.order.model_dump(mode="json"),
        transcript=result.transcript.text if result.transcript else None,
        latency_ms=result.latency_ms,
        audio_base64=(
            base64.b64encode(result.audio.audio).decode("ascii") if result.audio else None
        ),
        audio_content_type=result.audio.content_type if result.audio else None,
    )


def _require_session(session_id: str) -> ConversationContext:
    ctx = get_session_store().get(session_id)
    if ctx is None:
        raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")
    return ctx


@router.post("/session", response_model=TurnResponse, summary="Start a call and greet")
async def start_session(payload: StartSessionRequest | None = None) -> TurnResponse:
    payload = payload or StartSessionRequest()
    metadata = {"channel": "chat"}
    if payload.caller:
        metadata["caller"] = payload.caller
    ctx, result = await get_pipeline().start_call(
        payload.session_id, synthesize=payload.synthesize, **metadata
    )
    return _to_response(ctx, result)


@router.post("/message", response_model=TurnResponse, summary="Send one caller utterance")
async def send_message(payload: MessageRequest) -> TurnResponse:
    ctx = _require_session(payload.session_id)
    result = await get_pipeline().handle_text(ctx, payload.text, synthesize=payload.synthesize)
    return _to_response(ctx, result)


@router.post(
    "/session/{session_id}/audio",
    response_model=TurnResponse,
    summary="Send raw audio for one turn (exercises the STT path)",
)
async def send_audio(session_id: str, request: Request) -> TurnResponse:
    """POST raw audio bytes as the request body.

    In mock mode the "audio" is UTF-8 text (optionally prefixed with
    ``mock-audio:``), so this endpoint is a faithful rehearsal of the real
    Deepgram path without needing a microphone or an API key.
    """
    ctx = _require_session(session_id)
    audio = await request.body()
    if not audio:
        raise HTTPException(status_code=400, detail="empty audio body")
    result = await get_pipeline().handle_audio(
        ctx,
        audio,
        content_type=request.headers.get("content-type", "application/octet-stream"),
        synthesize=True,
    )
    return _to_response(ctx, result)


@router.get("/session/{session_id}", summary="Inspect conversation state and order")
async def get_session(session_id: str) -> dict:
    return _require_session(session_id).snapshot()


@router.delete("/session/{session_id}", summary="End and forget a session")
async def delete_session(session_id: str) -> dict:
    deleted = get_session_store().delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")
    return {"deleted": session_id}


@router.post("/simulate", summary="Replay a whole scripted conversation in one call")
async def simulate(
    utterances: list[str] = Body(
        ...,
        examples=[["large pepperoni pizza", "no that's all", "no thanks", "yes"]],
        description="Caller turns, in order.",
    ),
) -> dict:
    """Run a scripted call end to end — handy for demos, docs, and load checks."""
    pipeline = get_pipeline()
    ctx, first = await pipeline.start_call(None, channel="simulate")
    turns = [{"caller": None, "agent": first.turn.reply, "state": first.turn.state.value}]
    for utterance in utterances:
        result = await pipeline.handle_text(ctx, utterance)
        turns.append(
            {
                "caller": utterance,
                "agent": result.turn.reply,
                "state": result.turn.state.value,
                "events": result.turn.events,
            }
        )
        if result.turn.ended:
            break
    return {
        "session_id": ctx.session_id,
        "turns": turns,
        "order": ctx.order.model_dump(mode="json"),
        "ended": ctx.ended,
    }
