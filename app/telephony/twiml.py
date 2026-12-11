"""Minimal TwiML builders.

Only the verbs an ordering call needs: ``<Say>``, ``<Play>``, ``<Gather>``,
``<Pause>``, ``<Redirect>``, ``<Hangup>``. Each helper returns an XML string;
:func:`twiml_response` wraps children in ``<Response>``.
"""

from __future__ import annotations

from xml.sax.saxutils import escape, quoteattr

from ..menu import Menu

XML_DECLARATION = '<?xml version="1.0" encoding="UTF-8"?>'


def _attrs(values: dict[str, object]) -> str:
    parts = [
        f"{name}={quoteattr(str(value))}"
        for name, value in values.items()
        if value is not None and value != ""
    ]
    return (" " + " ".join(parts)) if parts else ""


def say(text: str, *, voice: str | None = None, language: str | None = None) -> str:
    """``<Say>`` — Twilio's built-in TTS. Free, instant, robotic."""
    return f"<Say{_attrs({'voice': voice, 'language': language})}>{escape(text)}</Say>"


def play(url: str, *, loop: int | None = None) -> str:
    """``<Play>`` — plays audio you synthesized (e.g. with ElevenLabs)."""
    return f"<Play{_attrs({'loop': loop})}>{escape(url)}</Play>"


def pause(length: int = 1) -> str:
    return f"<Pause{_attrs({'length': length})}/>"


def gather(
    *children: str,
    action: str,
    method: str = "POST",
    input: str = "speech",  # noqa: A002 - mirrors the TwiML attribute name
    speech_timeout: str | int = "auto",
    speech_model: str = "phone_call",
    timeout: int = 5,
    language: str = "en-US",
    hints: str | None = None,
    num_digits: int | None = None,
    action_on_empty_result: bool = True,
) -> str:
    """``<Gather>`` — speak a prompt, then listen.

    ``action_on_empty_result`` makes Twilio POST even when it heard nothing, so
    the state machine gets a turn and can reprompt instead of the call dying.
    """
    attributes = {
        "input": input,
        "action": action,
        "method": method,
        "speechTimeout": speech_timeout,
        "speechModel": speech_model,
        "timeout": timeout,
        "language": language,
        "hints": hints,
        "numDigits": num_digits,
        "actionOnEmptyResult": "true" if action_on_empty_result else None,
    }
    return f"<Gather{_attrs(attributes)}>{''.join(children)}</Gather>"


def redirect(url: str, *, method: str = "POST") -> str:
    return f"<Redirect{_attrs({'method': method})}>{escape(url)}</Redirect>"


def hangup() -> str:
    return "<Hangup/>"


def stream(url: str, *, track: str = "inbound_track") -> str:
    """``<Connect><Stream>`` — bidirectional media over a websocket."""
    return f"<Connect><Stream{_attrs({'url': url, 'track': track})}/></Connect>"


def twiml_response(*children: str) -> str:
    return f"{XML_DECLARATION}<Response>{''.join(children)}</Response>"


def speech_hints(menu: Menu, limit: int = 100) -> str:
    """Comma-separated ASR hints from the menu.

    Passing the words a caller is likely to say measurably improves recognition
    of item names — the single cheapest accuracy win in a voice ordering flow.
    """
    phrases: list[str] = []
    for item in menu.items:
        phrases.append(item.spoken_name)
        phrases.extend(item.aliases[:2])
        for option in item.options:
            phrases.extend(choice.value.replace("_", " ") for choice in option.choices)
    seen: set[str] = set()
    unique: list[str] = []
    for phrase in phrases:
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(phrase)
    return ", ".join(unique[:limit])
