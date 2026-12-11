# voice-ai-ordering-agent

A production-shaped **voice AI phone-ordering agent** for restaurants:
Twilio for telephony, Deepgram for speech-to-text, ElevenLabs for text-to-speech, and a
deterministic conversation state machine in between.

The whole thing **runs with zero API keys**. Speech providers sit behind interfaces with a mock
implementation where "audio" is just text, so you can demo, test, and iterate on the entire
ordering flow — greeting through upsell through confirmation — from a terminal or a browser tab.
When you are ready for real calls, you fill in `.env` and flip `MOCK_MODE=false`; no dialog code
changes.

```
$ python -m app.cli
agent   Thanks for calling Nova Slice Pizzeria! This is Nova, the automated ordering
        assistant. What can I get for you today?
caller  hi, can I get a large pepperoni with extra cheese
agent   Got it, a large Pepperoni Pizza with extra cheese. Anything else?
caller  and a cola
agent   Got it, a Cola. Would you like that in a can or a two-liter bottle?
caller  a can
agent   Perfect, a Cola in a can. Anything else?
caller  that's it
agent   Would you like to add Garlic Knots for 6 dollars?
caller  sure
agent   Got it, Garlic Knots. Let me read that back: a large Pepperoni Pizza with extra
        cheese, a Cola in a can, and Garlic Knots. That is 32 dollars and 90 cents with
        tax. Is that correct?
caller  yep
agent   You are all set. Your order number is N S dash F C 0 8, the total is 32 dollars
        and 90 cents, and it will be ready for pickup in about 20 minutes.
```

> **Demo data only.** The menu, restaurant, phone number, and every order in this repository are
> synthetic. `Nova Slice Pizzeria` is fictional. No real customer or business data is included,
> and none should be committed.

---

## Contents

- [What you get](#what-you-get)
- [Conversation flow](#conversation-flow)
- [Setup](#setup)
- [Running in mock mode](#running-in-mock-mode)
- [Architecture](#architecture)
- [Editing the menu](#editing-the-menu)
- [Going live: Twilio, Deepgram, ElevenLabs](#going-live-twilio-deepgram-elevenlabs)
- [Metrics](#metrics)
- [Testing](#testing)
- [Extending the agent](#extending-the-agent)
- [Project layout](#project-layout)
- [License](#license)

---

## What you get

| Piece | Where | Notes |
| --- | --- | --- |
| Conversation state machine | `app/state_machine.py` | 6 states, validated transitions, pure and synchronous |
| Rule-based NLU | `app/nlu.py` | Intents + menu entities, no model or network needed |
| Menu engine | `app/menu.py`, `data/menu.json` | Aliases, options, modifiers, upsells, exact `Decimal` pricing |
| STT/TTS interfaces | `app/integrations/` | `mock`, `deepgram`, `elevenlabs` behind two small ABCs |
| Voice pipeline | `app/pipeline.py` | audio → transcript → agent turn → audio, with per-stage latency |
| Twilio webhooks | `app/routers/twilio_webhooks.py` | `<Gather>` flow, status callback, fallback, signature check, media-stream websocket |
| Demo chat API + web UI | `app/routers/chat.py`, `app/web/demo.html` | Self-contained page, no CDN assets |
| CLI | `app/cli.py` | Interactive or scripted, optionally through the mock audio path |
| Metrics placeholder | `app/metrics.py`, `GET /metrics` | Containment, upsell acceptance, AOV, latency percentiles |
| Tests | `tests/` | 220 tests, all offline |

---

## Conversation flow

```mermaid
stateDiagram-v2
    [*] --> GREETING: inbound call

    GREETING --> MENU_NAVIGATION: greeting done / browsing
    GREETING --> ITEM_CUSTOMIZATION: ordered an item that needs options

    MENU_NAVIGATION --> MENU_NAVIGATION: add · remove · modify · list menu · quote price
    MENU_NAVIGATION --> ITEM_CUSTOMIZATION: item needs a required option
    MENU_NAVIGATION --> UPSELL: caller is done ordering
    MENU_NAVIGATION --> ORDER_CONFIRMATION: done, and upsell already offered

    ITEM_CUSTOMIZATION --> ITEM_CUSTOMIZATION: next required option · modifier · new item
    ITEM_CUSTOMIZATION --> MENU_NAVIGATION: item complete
    ITEM_CUSTOMIZATION --> ORDER_CONFIRMATION: item complete during checkout

    UPSELL --> ORDER_CONFIRMATION: accepted or declined
    UPSELL --> ITEM_CUSTOMIZATION: accepted item needs an option
    UPSELL --> MENU_NAVIGATION: caller wants to browse more

    ORDER_CONFIRMATION --> CLOSING: confirmed → order placed
    ORDER_CONFIRMATION --> MENU_NAVIGATION: readback rejected / change the order
    ORDER_CONFIRMATION --> ITEM_CUSTOMIZATION: item added at confirmation needs an option

    CLOSING --> [*]: hang up

    note right of CLOSING
        Every state can also reach CLOSING:
        "cancel my order", "let me talk to a human",
        repeated no-input, or repeated misunderstanding.
    end note
```

Turn-level behaviour worth knowing:

- **Global intents** work in any state: repeat the question, read back the order, quote the
  total, ask for a human, cancel, say goodbye.
- **Only *required* options are asked.** Size is asked; crust falls back to its `default` unless
  the caller volunteers it. Fewer questions, shorter calls.
- **Recovery is built in.** Silence reprompts (`MAX_NO_INPUT_RETRIES`, then a polite close), a
  required option that stays unanswered falls back to its default after two retries, and repeated
  misunderstanding escalates to a human.
- **Illegal transitions raise.** `ALLOWED_TRANSITIONS` in `app/models.py` is enforced on every
  turn, so a prompt-editing mistake fails loudly in tests instead of silently on a live call.

---

## Setup

Requires Python 3.10+.

```bash
git clone <your-fork> voice-ai-ordering-agent
cd voice-ai-ordering-agent

python -m venv .venv && source .venv/bin/activate     # or: uv venv
pip install -e ".[dev]"                                # or: uv pip install -e ".[dev]"

cp .env.example .env      # optional: every default already works in mock mode
```

`.env` is optional because `MOCK_MODE=true` is the default. Nothing in the default path makes a
network call.

---

## Running in mock mode

### CLI

```bash
python -m app.cli                                    # interactive
python -m app.cli --script data/sample_dialogue.txt  # replay a scripted call
python -m app.cli --script data/sample_dialogue.txt --json   # machine-readable
python -m app.cli --audio                            # route every turn through mock STT/TTS
python -m app.cli --menu path/to/other-menu.json
```

In-call commands: `/order` `/state` `/events` `/metrics` `/reset` `/help` `/quit`.
An empty line simulates silence, which is how you exercise the no-input path.

`--audio` is worth understanding: it encodes your typed line into bytes, pushes them through
`MockSTT.transcribe`, runs the state machine, and synthesizes the reply with `MockTTS` — the exact
call path a phone call takes, including the latency numbers.

### Web demo

```bash
uvicorn app.main:app --reload
```

Open <http://localhost:8000> for a chat UI with the live conversation state, the order building
up, and the events each turn emitted. `Run scripted call` plays a full order end to end. API docs
are at `/docs`.

### HTTP API

```bash
# start a call
curl -s -X POST localhost:8000/chat/session -H 'content-type: application/json' -d '{}'

# one caller turn
curl -s -X POST localhost:8000/chat/message -H 'content-type: application/json' \
  -d '{"session_id":"<id>","text":"a large pepperoni pizza"}'

# a whole scripted call in one request
curl -s -X POST localhost:8000/chat/simulate -H 'content-type: application/json' \
  -d '["a large pepperoni pizza","that'\''s all","no thanks","yes"]'
```

### Twilio webhooks, without Twilio

The webhooks are plain form POSTs, so you can drive a whole "call" with curl:

```bash
curl -s -X POST localhost:8000/twilio/voice   -d 'CallSid=CA_demo&From=%2B15550100'
curl -s -X POST localhost:8000/twilio/collect -d 'CallSid=CA_demo&SpeechResult=a large pepperoni pizza'
curl -s -X POST localhost:8000/twilio/collect -d "CallSid=CA_demo&SpeechResult=that's all"
curl -s -X POST localhost:8000/twilio/collect -d 'CallSid=CA_demo&SpeechResult=no thanks'
curl -s -X POST localhost:8000/twilio/collect -d 'CallSid=CA_demo&SpeechResult=yes'
```

Each response is TwiML. This is the fastest way to iterate on a voice flow — no phone, no tunnel,
no per-minute charges.

---

## Architecture

```
         inbound call                         demo / tests
              │                                    │
        ┌─────▼──────────────────┐        ┌────────▼─────────┐
        │  /twilio/voice         │        │  /chat/message   │
        │  /twilio/collect       │        │  CLI, /demo      │
        └─────┬──────────────────┘        └────────┬─────────┘
              │           TwiML                    │  JSON
              └──────────────┬─────────────────────┘
                             │
                    ┌────────▼─────────┐
                    │  VoicePipeline   │  measures stt/agent/tts latency
                    └───┬─────────┬────┘
             ┌──────────▼──┐   ┌──▼───────────┐
             │ SpeechToText│   │ TextToSpeech │   mock | deepgram | elevenlabs
             └──────┬──────┘   └──────────────┘
                    │ transcript
            ┌───────▼────────┐    ┌──────────────┐
            │  OrderingAgent │◄──►│ SessionStore │  keyed by CallSid
            │ (state machine)│    └──────────────┘
            └───┬────────┬───┘
      ┌─────────▼──┐  ┌──▼──────┐  ┌──────────┐
      │    nlu     │  │  menu   │  │ prompts  │
      └────────────┘  └─────────┘  └──────────┘
```

Design decisions that matter if you build on this:

- **The state machine does no I/O.** It takes text and returns an `AgentTurn` (reply, new state,
  intent, order, events). That is why the same engine backs the phone, the web demo, the CLI, and
  the tests, and why the tests run in under a second.
- **Every turn emits events** (`item_added:pizza_pepperoni`, `upsell_offered:…`,
  `order_confirmed:…`). Metrics and analytics read those instead of being sprinkled through the
  dialog code.
- **Money is `Decimal` throughout**, quantized to cents, serialized to JSON as numbers. No float
  drift in a total a customer hears.
- **Prompts are pure functions** in `app/prompts.py`. Rewording the agent's voice never touches
  transition logic.
- **Sessions are keyed by `CallSid`,** because one phone call is many separate HTTP requests.

---

## Editing the menu

`data/menu.json` is the whole product catalog — items, aliases, options, modifiers, upsells, tax.
Editing it requires no code changes.

```jsonc
{
  "id": "pizza_margherita",
  "name": "Margherita Pizza",
  "short_name": "Margherita",          // used when speaking
  "category": "pizzas",
  "base_price": 12.5,
  "aliases": ["margherita", "margarita", "cheese pizza"],   // include ASR misspellings!
  "option_preset_ids": ["pizza_size", "pizza_crust"],       // shared option definitions
  "modifier_group_ids": ["pizza_toppings"],                 // shared add-on definitions
  "upsell_ids": ["side_garlic_knots", "drink_cola"]         // what to suggest with this item
}
```

Tips learned from building the demo menu:

- **Aliases are your ASR accuracy knob.** Add the misspellings a recognizer actually produces
  (`margarita`, `peperoni`, `tirimisu`). They also become Twilio `<Gather hints>` automatically.
- **`required: true` means the agent will ask.** Use it only where the order genuinely cannot be
  fulfilled without an answer; give everything else a `default`.
- **`describe_as` controls readback**: `prefix` → "a **large** Pepperoni Pizza", `suffix` → "a Cola
  **in a can**", `detail` → "a Margherita **with gluten-free crust**". Mark boring defaults
  `"quiet": true` so they are not read back.
- **Modifier matching uses `aliases` only.** A bare `name` would over-match: the "pepperoni"
  topping would fire on "a pepperoni pizza".
- Validation is strict at load time — unknown categories, duplicate ids, and dangling `upsell_ids`
  raise `MenuError` on startup rather than mid-call.

---

## Going live: Twilio, Deepgram, ElevenLabs

### 1. Fill in `.env`

```dotenv
MOCK_MODE=false                       # the single switch that turns the real providers on
PUBLIC_BASE_URL=https://your-host.example.com

STT_PROVIDER=deepgram
DEEPGRAM_API_KEY=dg_xxxxxxxxxxxxxxxx

TTS_PROVIDER=elevenlabs
ELEVENLABS_API_KEY=el_xxxxxxxxxxxxxxxx
ELEVENLABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM
ELEVENLABS_OUTPUT_FORMAT=ulaw_8000    # matches telephony audio, no transcode hop
USE_TTS_PLAYBACK=true                 # <Play> synthesized audio instead of Twilio <Say>

TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxx
TWILIO_AUTH_TOKEN=xxxxxxxxxxxxxxxx
TWILIO_PHONE_NUMBER=+15550100
TWILIO_VALIDATE_SIGNATURE=true
```

Check what the process actually resolved with `GET /config` and `GET /healthz` — both report the
effective providers and whether credentials are present, without echoing secrets.

### 2. Expose the app and point a Twilio number at it

Local development needs a tunnel:

```bash
ngrok http 8000        # then set PUBLIC_BASE_URL to the https URL it prints
```

In the Twilio Console → Phone Numbers → your number → *Voice Configuration*:

| Setting | Value |
| --- | --- |
| A call comes in | Webhook · `POST` · `https://<host>/twilio/voice` |
| Primary handler fails | Webhook · `POST` · `https://<host>/twilio/fallback` |
| Call status changes | Webhook · `POST` · `https://<host>/twilio/status` |

`PUBLIC_BASE_URL` must match the URL Twilio calls. The `<Gather action>`, `<Play>` URLs, and
signature verification are all built from it — a mismatch (usually `http` vs `https` behind a
proxy) is the number one cause of `403 invalid Twilio signature` in development.

### 3. Know which speech path you are on

**Default — `<Gather input="speech">`.** Twilio does the recognition and POSTs text to
`/twilio/collect`. Simplest thing that works: no websockets, and Deepgram is not even required.
The cost is latency — Twilio waits for end-of-speech before it calls you — and no barge-in.

**Lower latency — Twilio Media Streams + Deepgram live.** Return
`<Connect><Stream url="wss://<host>/twilio/media-stream"/></Connect>` and you get 8 kHz mu-law
frames as they are spoken. `media_stream` in `app/routers/twilio_webhooks.py` implements the full
frame protocol (`connected` / `start` / `media` / `stop`), session wiring, and the agent turn;
`DeepgramSTT.stream()` and `live_ws_url()` implement the recognizer side. What is deliberately
*not* wired up is mu-law recognition in mock mode — the mock recognizer cannot decode telephone
audio. To finish the live path, feed the decoded `media` payloads into `DeepgramSTT.stream()` and
act on transcripts where `is_final` is true. The inline comments mark the exact spot.

### 4. Send the order somewhere

`OrderingAgent._place_order` is where a confirmed order exists for the first time
(`ctx.order.status == CONFIRMED`, `order_id` assigned). That is your integration point for a POS,
a kitchen display, Square/Toast, or a webhook. `Order.model_dump(mode="json")` is already a clean
payload.

### 5. Production checklist

- [ ] `MOCK_MODE=false`, `TWILIO_VALIDATE_SIGNATURE=true`, real `PUBLIC_BASE_URL`.
- [ ] **Replace `SessionStore` with Redis.** It is in-memory and per-process today, so state is
      lost on restart and wrong behind multiple workers. The interface is five methods.
- [ ] **Move `AudioClipCache` to object storage** (S3/GCS with a short TTL) for the same reason —
      Twilio fetches `<Play>` URLs, possibly from a worker that did not synthesize them.
- [ ] Secrets from your platform's secret manager, not a committed `.env`.
- [ ] Keep the "this is an automated assistant" disclosure in the greeting; several jurisdictions
      require disclosing AI callers, and it measurably reduces caller confusion.
- [ ] Decide your call-recording and transcript retention policy before real traffic; call audio
      is sensitive personal data in most jurisdictions. `_mask()` keeps full phone numbers out of
      logs — keep it that way.
- [ ] Load-test the upsell and confirmation paths; they touch the most state.
- [ ] Set a per-call cost ceiling. STT, TTS, and telephony all bill per minute.

---

## Metrics

`app/metrics.py` is a **working placeholder**: real numbers, collected in-process, exposed at
`GET /metrics`. It exists so the metrics that matter are already named and measured; exporting
them is then a small change rather than a design exercise.

```jsonc
{
  "counters": {
    "calls_started": 12, "turns_total": 78, "orders_confirmed": 9,
    "turns_not_understood": 4, "handoffs": 1,
    "event.upsell_offered": 10, "event.upsell_accepted": 4, "event.item_added": 21
  },
  "latency": {
    "stt_latency":   { "count": 66, "avg_ms": 0.1, "p50_ms": 0.1, "p95_ms": 0.2, "max_ms": 0.4 },
    "agent_latency": { "...": "..." },
    "tts_latency":   { "...": "..." },
    "turn_latency":  { "...": "..." }
  },
  "derived": {
    "containment_rate": 0.75,          // calls that ended in an order, no human
    "handoff_rate": 0.083,
    "upsell_acceptance_rate": 0.4,
    "misunderstood_turn_rate": 0.051,  // proxy for ASR/NLU quality
    "avg_turns_per_call": 6.5,
    "average_order_value": 28.4,
    "gross_revenue": 255.6
  }
}
```

The ones to watch on a real deployment:

| Metric | Why it matters | Rough target |
| --- | --- | --- |
| `containment_rate` | The business case for the agent | > 0.8 |
| `turn_latency` p95 | Callers talk over the agent past ~1.5 s | < 1200 ms |
| `misunderstood_turn_rate` | Menu aliases and speech hints are the usual fix | < 0.05 |
| `upsell_acceptance_rate` | Tune offer wording and timing | 0.15 – 0.35 |
| `handoff_rate` | Shows where the flow gives up | < 0.1 |
| `average_order_value` | Compare against human-taken orders | — |

**To export properly:** the counters and `Timing` series map 1:1 onto Prometheus
`Counter`/`Histogram`. Add `prometheus-client`, mirror `MetricsRegistry.incr`/`observe` onto real
collectors, and serve `/metrics` in the text exposition format. For distributed tracing, wrap the
three `perf_counter` blocks in `VoicePipeline` in OpenTelemetry spans (`stt`, `agent`, `tts`) with
`session_id` as an attribute — per-turn latency attribution is the most useful thing to trace in a
voice app. Note that the registry is per-process with an unbounded window today: export or reset
it before that matters.

---

## Testing

```bash
pytest                       # 220 tests, no network, no keys
pytest -q --tb=short
pytest tests/test_state_machine.py -k upsell
ruff check app tests && ruff format --check app tests
```

What is covered:

| File | Focus |
| --- | --- |
| `tests/test_state_machine.py` | Transition table, guards, per-state behaviour, recovery paths, plus a fuzz test asserting **no utterance in any state can produce an illegal transition** |
| `tests/test_order_flow.py` | Cart mechanics, `Decimal` pricing and tax, upsell (including the accept-then-customize detour), confirmation edits, closing |
| `tests/test_menu_and_nlu.py` | Menu loading and validation failures, alias/quantity/option/modifier matching, the intent classification table, money formatting |
| `tests/test_integrations.py` | Provider selection, mock STT/TTS, the pipeline, metrics, session TTL |
| `tests/test_api.py` | Chat API, TwiML rendering and escaping, Twilio signature verification (including a real 403-then-200 check with validation on), every webhook, the media-stream websocket |

Two conventions worth keeping if you extend the suite: assert on **events** rather than exact
prompt wording wherever you can, so rewording a prompt does not break a behaviour test; and use
the `say` fixture, which drives a real greeted conversation so tests exercise the same path a call
does.

---

## Extending the agent

**Swap the rule-based NLU for an LLM.** `parse()` in `app/nlu.py` is the seam. Return the same
`NLUResult` (intent + `ItemMention`s) from a tool/function-calling request and the state machine
keeps working unchanged. Keep the rules as the fallback for when the model call is slow or fails —
on a phone call, a fast approximate guess beats three seconds of silence.

**Other natural extensions**, each mostly local:

- Delivery flow: address capture becomes a state alongside customization.
- Payments: a `PAYMENT` state before `CLOSING`. Never log card data; prefer Twilio `<Pay>` over
  handling card numbers yourself.
- Order lookup / status calls: a second intent family and a read-only state.
- Multi-language: `prompts.py` per locale, plus `DEEPGRAM_LANGUAGE` and a matching voice.
- Barge-in: requires the media-stream path — `<Gather>` cannot interrupt playback.
- Prompt variation: `prompts.py` is deterministic on purpose (tests depend on it). Add variation
  behind a seed so tests stay reproducible.

---

## Project layout

```
voice-ai-ordering-agent/
├── app/
│   ├── main.py               FastAPI app factory, lifespan, /config
│   ├── config.py             Settings (env/.env); MOCK_MODE overrides providers
│   ├── deps.py               Cached singletons: menu, agent, sessions, pipeline, audio cache
│   ├── state_machine.py      ★ the conversation state machine
│   ├── nlu.py                Rule-based intent + entity extraction
│   ├── menu.py               Menu loading, alias matching, pricing
│   ├── models.py             States, intents, transition table, Order/OrderItem, AgentTurn
│   ├── prompts.py            Everything the agent says
│   ├── pipeline.py           audio → transcript → turn → audio, with timings
│   ├── session.py            In-memory session store (swap for Redis)
│   ├── metrics.py            Placeholder metrics registry
│   ├── money.py              Decimal helpers, speech-friendly money
│   ├── text.py               Normalization, alias patterns, quantity parsing
│   ├── cli.py                Text-mode demo CLI
│   ├── integrations/         base.py · mock.py · deepgram.py · elevenlabs.py · factory.py
│   ├── telephony/            twiml.py (TwiML builders) · verify.py (signature check)
│   ├── routers/              twilio_webhooks.py · chat.py · health.py · web.py
│   └── web/demo.html         Self-contained demo UI
├── data/
│   ├── menu.json             ★ synthetic demo menu
│   └── sample_dialogue.txt   Script for `--script`
├── tests/                    conftest.py + 5 test modules
├── .env.example
├── pyproject.toml
└── LICENSE
```

---

## License

MIT — see [LICENSE](LICENSE).
