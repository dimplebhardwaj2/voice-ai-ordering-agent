"""voice-ai-ordering-agent — a voice ordering agent template for restaurants.

Layout
------
``app.state_machine``  the conversation state machine (the heart of the template)
``app.nlu``            rule-based intent/entity extraction over ASR text
``app.menu``           menu loading, alias matching, pricing
``app.integrations``   STT/TTS provider interfaces + mock and real implementations
``app.telephony``      TwiML rendering and Twilio request-signature verification
``app.routers``        FastAPI routes (Twilio webhooks, chat/demo API, health, metrics)
``app.cli``            text-mode CLI for demoing a call without any phone or API key
"""

__version__ = "0.1.0"
