"""Text-mode CLI for demoing and debugging a call without a phone.

    python -m app.cli                      # interactive
    python -m app.cli --audio              # route turns through mock STT/TTS
    python -m app.cli --script data/sample_dialogue.txt
    python -m app.cli --script - <<< "large pepperoni\nthat's all\nno\nyes"

In-call commands: /order /state /events /metrics /reset /help /quit
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import get_settings, reset_settings_cache
from .deps import get_pipeline, reset_runtime
from .integrations.mock import encode_utterance
from .metrics import METRICS
from .money import fmt_money
from .pipeline import PipelineResult, VoicePipeline
from .state_machine import ConversationContext


class Style:
    """ANSI colors, switched off when stdout is not a terminal."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def agent(self, text: str) -> str:
        return self._wrap("36", text)

    def caller(self, text: str) -> str:
        return self._wrap("32", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def warn(self, text: str) -> str:
        return self._wrap("33", text)


def _print_order(ctx: ConversationContext, style: Style) -> None:
    order = ctx.order
    if order.is_empty:
        print(style.dim("  (order is empty)"))
        return
    for line in order.items:
        description = line.describe(with_quantity=False)
        print(f"  {line.quantity} × {description:<52} {fmt_money(line.line_total):>9}")
    print(style.dim(f"  {'subtotal':<56} {fmt_money(order.subtotal):>9}"))
    print(style.dim(f"  {'tax':<56} {fmt_money(order.tax):>9}"))
    print(style.bold(f"  {'total':<56} {fmt_money(order.total):>9}"))
    if order.order_id:
        print(style.dim(f"  order id: {order.order_id} ({order.status.value})"))


def _print_turn(result: PipelineResult, style: Style, *, verbose: bool) -> None:
    print(f"{style.bold('agent  ')} {style.agent(result.turn.reply)}")
    if verbose:
        details = [f"state={result.turn.state.value}", f"intent={result.turn.intent.value}"]
        if result.turn.events:
            details.append(f"events={','.join(result.turn.events)}")
        if result.latency_ms:
            details.append(" ".join(f"{key}={value}ms" for key, value in result.latency_ms.items()))
        print(style.dim(f"         [{' | '.join(details)}]"))


HELP = """
commands:
  /order     show the current order and totals
  /state     show conversation state, pending question, and counters
  /events    show the full turn-by-turn transcript
  /metrics   show collected metrics for this process
  /reset     hang up and start a fresh call
  /help      this list
  /quit      exit
""".strip()


async def _turn(
    pipeline: VoicePipeline, ctx: ConversationContext, text: str, *, use_audio: bool
) -> PipelineResult:
    """One caller turn — optionally through the mock speech pipeline."""
    if use_audio:
        # Exactly the path a real call takes: bytes in, transcript, agent, audio out.
        return await pipeline.handle_audio(
            ctx, encode_utterance(text), content_type="audio/wav", synthesize=True
        )
    return await pipeline.handle_text(ctx, text)


async def run_script(
    lines: list[str], *, use_audio: bool, verbose: bool, as_json: bool, style: Style
) -> int:
    pipeline = get_pipeline()
    ctx, first = await pipeline.start_call(None, channel="cli")
    transcript: list[dict] = [{"role": "agent", "text": first.turn.reply}]
    if not as_json:
        _print_turn(first, style, verbose=verbose)

    for line in lines:
        if not as_json:
            print(f"{style.bold('caller ')} {style.caller(line)}")
        result = await _turn(pipeline, ctx, line, use_audio=use_audio)
        transcript.append({"role": "caller", "text": line})
        transcript.append(
            {
                "role": "agent",
                "text": result.turn.reply,
                "state": result.turn.state.value,
                "events": result.turn.events,
            }
        )
        if not as_json:
            _print_turn(result, style, verbose=verbose)
        if result.turn.ended:
            break

    if as_json:
        print(
            json.dumps(
                {
                    "session_id": ctx.session_id,
                    "transcript": transcript,
                    "order": ctx.order.model_dump(mode="json"),
                    "state": ctx.state.value,
                    "ended": ctx.ended,
                },
                indent=2,
            )
        )
    else:
        print()
        print(style.bold("final order"))
        _print_order(ctx, style)
    return 0


async def run_interactive(*, use_audio: bool, verbose: bool, style: Style) -> int:
    pipeline = get_pipeline()
    settings = get_settings()
    menu = pipeline.agent.menu

    print(style.bold(f"\n{menu.restaurant.name} — voice ordering agent (text mode)"))
    mode = "mock" if settings.mock_mode else "live"
    print(
        style.dim(
            f"mode={mode} stt={pipeline.stt.name} tts={pipeline.tts.name}"
            f"{' audio-pipeline' if use_audio else ''} · /help for commands\n"
        )
    )

    ctx, first = await pipeline.start_call(None, channel="cli")
    _print_turn(first, style, verbose=verbose)

    while True:
        try:
            raw = input(f"{style.bold('caller ')} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not raw:
            # Empty line simulates silence — the agent should reprompt.
            result = await _turn(pipeline, ctx, "", use_audio=use_audio)
            _print_turn(result, style, verbose=verbose)
            continue

        if raw.startswith("/"):
            command = raw[1:].strip().lower()
            if command in {"quit", "q", "exit"}:
                return 0
            if command == "help":
                print(style.dim(HELP))
            elif command == "order":
                _print_order(ctx, style)
            elif command == "state":
                print(
                    style.dim(
                        json.dumps(
                            {
                                key: value
                                for key, value in ctx.snapshot().items()
                                if key not in {"order", "transcript"}
                            },
                            indent=2,
                        )
                    )
                )
            elif command == "events":
                for entry in ctx.transcript:
                    print(style.dim(f"  {entry['role']:>6}: {entry['text']}"))
            elif command == "metrics":
                print(style.dim(json.dumps(METRICS.snapshot(), indent=2)))
            elif command == "reset":
                ctx, first = await pipeline.start_call(None, channel="cli")
                print(style.warn("— new call —"))
                _print_turn(first, style, verbose=verbose)
            else:
                print(style.warn(f"unknown command: /{command} (try /help)"))
            continue

        result = await _turn(pipeline, ctx, raw, use_audio=use_audio)
        _print_turn(result, style, verbose=verbose)
        if result.turn.ended:
            print(style.warn("— call ended —"))
            _print_order(ctx, style)
            print(style.dim("start another with /reset, or /quit to exit"))


def _read_script(source: str) -> list[str]:
    text = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Demo the restaurant ordering agent in text mode (no phone, no API keys).",
    )
    parser.add_argument("--script", help="File of caller lines to replay ('-' for stdin).")
    parser.add_argument(
        "--audio",
        action="store_true",
        help="Route every turn through the mock STT/TTS pipeline instead of plain text.",
    )
    parser.add_argument("--menu", help="Path to an alternative menu.json.")
    parser.add_argument("--json", action="store_true", help="Emit JSON (implies --script).")
    parser.add_argument("--quiet", action="store_true", help="Hide state/intent/latency details.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.menu:
        import os

        os.environ["MENU_PATH"] = args.menu
        reset_settings_cache()
        reset_runtime()

    style = Style(enabled=not args.no_color and sys.stdout.isatty())
    verbose = not args.quiet

    if args.script:
        lines = _read_script(args.script)
        return asyncio.run(
            run_script(lines, use_audio=args.audio, verbose=verbose, as_json=args.json, style=style)
        )
    return asyncio.run(run_interactive(use_audio=args.audio, verbose=verbose, style=style))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
