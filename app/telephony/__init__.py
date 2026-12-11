"""Telephony glue: TwiML rendering and Twilio request authentication.

Written against Twilio's documented wire format with no vendor SDK, so the
template installs and tests cleanly without Twilio credentials. If you would
rather use the official helper library, ``pip install twilio`` and swap
:mod:`app.telephony.twiml` for ``twilio.twiml.voice_response.VoiceResponse`` —
the routers only depend on getting an XML string back.
"""

from .twiml import (
    gather,
    hangup,
    pause,
    play,
    redirect,
    say,
    speech_hints,
    twiml_response,
)
from .verify import compute_twilio_signature, is_valid_twilio_request

__all__ = [
    "compute_twilio_signature",
    "gather",
    "hangup",
    "is_valid_twilio_request",
    "pause",
    "play",
    "redirect",
    "say",
    "speech_hints",
    "twiml_response",
]
