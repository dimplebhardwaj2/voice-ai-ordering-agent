"""The voice pipeline: audio in → transcript → agent turn → audio out.

This is the only place that knows about both speech providers and the state
machine, and it is where per-turn latency is measured. In mock mode the exact
same code runs — the "audio" is just text bytes — which is what makes the CLI
and web demo faithful rehearsals of a real call.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from time import perf_counter

from .config import Settings, get_settings
from .integrations.base import SpeechAudio, SpeechToText, TextToSpeech, Transcript
from .metrics import METRICS, MetricsRegistry
from .models import AgentTurn
from .session import SessionStore
from .state_machine import ConversationContext, OrderingAgent

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """One full turn through the pipeline, with timings."""

    turn: AgentTurn
    transcript: Transcript | None = None
    audio: SpeechAudio | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)

    @property
    def reply(self) -> str:
        return self.turn.reply


class VoicePipeline:
    """Wires speech providers, the session store, and the ordering agent."""

    def __init__(
        self,
        agent: OrderingAgent,
        sessions: SessionStore,
        stt: SpeechToText,
        tts: TextToSpeech,
        *,
        settings: Settings | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.agent = agent
        self.sessions = sessions
        self.stt = stt
        self.tts = tts
        self.settings = settings or get_settings()
        self.metrics = metrics or METRICS

    # --- call lifecycle -----------------------------------------------------
    async def start_call(
        self, session_id: str | None = None, *, synthesize: bool = False, **metadata: str
    ) -> tuple[ConversationContext, PipelineResult]:
        ctx = self.sessions.create(session_id, **metadata)
        self.metrics.record_call_started()
        turn = self.agent.greet(ctx)
        audio, tts_ms = await self._maybe_synthesize(turn.reply, synthesize)
        self.metrics.record_turn(turn, tts_ms=tts_ms)
        return ctx, PipelineResult(turn=turn, audio=audio, latency_ms=_timings(tts_ms=tts_ms))

    async def handle_text(
        self, ctx: ConversationContext, text: str, *, synthesize: bool = False
    ) -> PipelineResult:
        """Text in, text (and optionally audio) out — the mock/demo path."""
        started = perf_counter()
        turn = self.agent.handle(ctx, text)
        agent_ms = _elapsed_ms(started)
        audio, tts_ms = await self._maybe_synthesize(turn.reply, synthesize)
        self.metrics.record_turn(turn, agent_ms=agent_ms, tts_ms=tts_ms)
        return PipelineResult(
            turn=turn,
            transcript=Transcript(text=text, provider="text", confidence=1.0),
            audio=audio,
            latency_ms=_timings(agent_ms=agent_ms, tts_ms=tts_ms),
        )

    async def handle_audio(
        self,
        ctx: ConversationContext,
        audio: bytes,
        *,
        content_type: str = "audio/wav",
        synthesize: bool = True,
    ) -> PipelineResult:
        """Full voice turn: recognize, run the agent, synthesize the reply."""
        started = perf_counter()
        transcript = await self.stt.transcribe(audio, content_type=content_type)
        stt_ms = _elapsed_ms(started)

        agent_started = perf_counter()
        # An empty transcript is a real signal (silence / unintelligible), and the
        # state machine already knows how to reprompt on it.
        turn = self.agent.handle(ctx, transcript.text)
        agent_ms = _elapsed_ms(agent_started)

        reply_audio, tts_ms = await self._maybe_synthesize(turn.reply, synthesize)
        self.metrics.record_turn(turn, stt_ms=stt_ms, agent_ms=agent_ms, tts_ms=tts_ms)
        logger.info(
            "session=%s turn=%d stt=%.0fms agent=%.0fms tts=%.0fms state=%s",
            ctx.session_id,
            ctx.turn_count,
            stt_ms,
            agent_ms,
            tts_ms or 0.0,
            turn.state.value,
        )
        return PipelineResult(
            turn=turn,
            transcript=transcript,
            audio=reply_audio,
            latency_ms=_timings(stt_ms=stt_ms, agent_ms=agent_ms, tts_ms=tts_ms),
        )

    # --- helpers ------------------------------------------------------------
    async def _maybe_synthesize(
        self, text: str, synthesize: bool
    ) -> tuple[SpeechAudio | None, float | None]:
        if not synthesize or not text:
            return None, None
        started = perf_counter()
        audio = await self.tts.synthesize(text)
        return audio, _elapsed_ms(started)

    async def aclose(self) -> None:
        await self.stt.aclose()
        await self.tts.aclose()


def _elapsed_ms(started: float) -> float:
    return (perf_counter() - started) * 1000


def _timings(**values: float | None) -> dict[str, float]:
    return {name: round(value, 1) for name, value in values.items() if value is not None}
