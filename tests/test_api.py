"""HTTP layer: chat API, service endpoints, TwiML rendering, Twilio webhooks."""

from __future__ import annotations

from xml.etree import ElementTree

import pytest

from app.integrations.mock import encode_utterance
from app.telephony.twiml import gather, say, speech_hints, twiml_response
from app.telephony.verify import (
    canonical_request_url,
    compute_twilio_signature,
    is_valid_twilio_request,
)


def parse_twiml(body: str) -> ElementTree.Element:
    """Parse a TwiML response, which also asserts it is well-formed XML."""
    return ElementTree.fromstring(body)


# --- service endpoints ------------------------------------------------------
def test_healthz_reports_mock_mode(api_client):
    payload = api_client.get("/healthz").json()
    assert payload["status"] == "ok"
    assert payload["mode"] == "mock"
    assert payload["providers"]["stt"] == "mock"
    assert payload["providers"]["tts"] == "mock"
    assert payload["menu"]["restaurant"] == "Nova Slice Pizzeria"


def test_config_endpoint_exposes_no_secrets(api_client):
    payload = api_client.get("/config").json()
    flat = str(payload).lower()
    assert "api_key" not in flat
    assert payload["credentials_present"] == {
        "deepgram": False,
        "elevenlabs": False,
        "twilio": False,
    }


def test_menu_endpoint_lists_items(api_client):
    payload = api_client.get("/menu").json()
    ids = {item["id"] for item in payload["items"]}
    assert "pizza_margherita" in ids
    assert payload["restaurant"]["name"] == "Nova Slice Pizzeria"


def test_metrics_endpoint_has_the_expected_shape(api_client):
    payload = api_client.get("/metrics").json()
    assert set(payload) == {"counters", "latency", "derived", "note"}
    assert "containment_rate" in payload["derived"]


def test_demo_page_is_self_contained(api_client):
    body = api_client.get("/").text
    assert "<title>" in body
    # A CDN reference would break the "works offline" promise.
    assert "http://" not in body.replace("http://localhost", "")
    assert "cdn." not in body


# --- chat API ---------------------------------------------------------------
def test_chat_session_and_message_flow(api_client):
    started = api_client.post("/chat/session", json={}).json()
    session_id = started["session_id"]
    assert started["state"] == "greeting"
    assert "Nova" in started["reply"]

    turn = api_client.post(
        "/chat/message",
        json={"session_id": session_id, "text": "a large pepperoni pizza"},
    ).json()
    assert turn["state"] == "menu_navigation"
    assert turn["order"]["items"][0]["item_id"] == "pizza_pepperoni"
    assert turn["order"]["total"] > 0
    assert turn["intent"] == "add_item"


def test_chat_full_order(api_client):
    session_id = api_client.post("/chat/session", json={}).json()["session_id"]
    for text in ["a large pepperoni pizza", "that's all", "no thanks"]:
        turn = api_client.post(
            "/chat/message", json={"session_id": session_id, "text": text}
        ).json()
    assert turn["state"] == "order_confirmation"

    final = api_client.post("/chat/message", json={"session_id": session_id, "text": "yes"}).json()
    assert final["ended"] is True
    assert final["order"]["status"] == "confirmed"
    assert final["order"]["order_id"]


def test_chat_returns_audio_when_requested(api_client):
    session_id = api_client.post("/chat/session", json={}).json()["session_id"]
    turn = api_client.post(
        "/chat/message",
        json={"session_id": session_id, "text": "garlic knots", "synthesize": True},
    ).json()
    assert turn["audio_base64"]
    assert turn["audio_content_type"] == "audio/wav"


def test_chat_audio_endpoint_uses_the_stt_path(api_client):
    session_id = api_client.post("/chat/session", json={}).json()["session_id"]
    response = api_client.post(
        f"/chat/session/{session_id}/audio",
        content=encode_utterance("two cannolis"),
        headers={"content-type": "audio/wav"},
    )
    turn = response.json()
    assert turn["transcript"] == "two cannolis"
    assert turn["order"]["item_count"] == 2


def test_chat_audio_rejects_an_empty_body(api_client):
    session_id = api_client.post("/chat/session", json={}).json()["session_id"]
    response = api_client.post(f"/chat/session/{session_id}/audio", content=b"")
    assert response.status_code == 400


def test_unknown_session_is_404(api_client):
    response = api_client.post("/chat/message", json={"session_id": "nope", "text": "hi"})
    assert response.status_code == 404


def test_session_can_be_inspected_and_deleted(api_client):
    session_id = api_client.post("/chat/session", json={}).json()["session_id"]
    api_client.post("/chat/message", json={"session_id": session_id, "text": "garlic knots"})

    snapshot = api_client.get(f"/chat/session/{session_id}").json()
    assert snapshot["state"] == "menu_navigation"
    assert len(snapshot["transcript"]) == 3

    assert api_client.delete(f"/chat/session/{session_id}").status_code == 200
    assert api_client.get(f"/chat/session/{session_id}").status_code == 404


def test_simulate_replays_a_whole_call(api_client):
    payload = api_client.post(
        "/chat/simulate",
        json=["a large pepperoni pizza", "that's all", "no thanks", "yes"],
    ).json()
    assert payload["ended"] is True
    assert payload["order"]["status"] == "confirmed"
    assert [turn["caller"] for turn in payload["turns"]][0] is None  # the greeting


# --- TwiML rendering --------------------------------------------------------
def test_twiml_escapes_caller_data():
    body = twiml_response(say('Fish & chips <script>alert("x")</script>'))
    parsed = parse_twiml(body)
    assert parsed.find("Say").text == 'Fish & chips <script>alert("x")</script>'
    assert "<script>" not in body


def test_gather_attributes():
    body = twiml_response(gather(say("What would you like?"), action="/twilio/collect"))
    element = parse_twiml(body).find("Gather")
    assert element.attrib["input"] == "speech"
    assert element.attrib["action"] == "/twilio/collect"
    assert element.attrib["speechTimeout"] == "auto"
    assert element.attrib["actionOnEmptyResult"] == "true"
    assert element.find("Say") is not None


def test_speech_hints_come_from_the_menu(menu):
    hints = speech_hints(menu)
    assert "Pepperoni" in hints
    assert "large" in hints
    assert len(hints.split(", ")) <= 100


# --- Twilio signature verification -----------------------------------------
def test_signature_round_trip():
    token = "test_auth_token"
    url = "https://example.com/twilio/voice"
    params = {"CallSid": "CA123", "From": "+15550101", "SpeechResult": "a large pizza"}
    signature = compute_twilio_signature(token, url, params)
    assert is_valid_twilio_request(token, url, params, signature)


def test_signature_rejects_tampering():
    token = "test_auth_token"
    url = "https://example.com/twilio/collect"
    params = {"CallSid": "CA123", "SpeechResult": "a large pizza"}
    signature = compute_twilio_signature(token, url, params)
    tampered = {**params, "SpeechResult": "fifty large pizzas"}
    assert not is_valid_twilio_request(token, url, tampered, signature)
    assert not is_valid_twilio_request("other_token", url, params, signature)
    assert not is_valid_twilio_request(token, url, params, None)
    assert not is_valid_twilio_request(None, url, params, signature)


def test_signature_is_order_independent():
    token = "tok"
    url = "https://example.com/twilio/voice"
    forward = {"A": "1", "B": "2"}
    reverse = {"B": "2", "A": "1"}
    assert compute_twilio_signature(token, url, forward) == compute_twilio_signature(
        token, url, reverse
    )


def test_canonical_url_prefers_the_public_base_url():
    assert (
        canonical_request_url("https://tunnel.example.com/", "/twilio/voice")
        == "https://tunnel.example.com/twilio/voice"
    )
    assert (
        canonical_request_url("https://x.test", "/twilio/collect", "a=1")
        == "https://x.test/twilio/collect?a=1"
    )
    assert canonical_request_url(None, "/twilio/voice") == "/twilio/voice"


# --- Twilio webhooks --------------------------------------------------------
def test_voice_webhook_returns_a_gather_with_the_greeting(api_client):
    response = api_client.post("/twilio/voice", data={"CallSid": "CA_test_1", "From": "+15550199"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/xml")
    gather_element = parse_twiml(response.text).find("Gather")
    assert gather_element is not None
    assert "Nova Slice Pizzeria" in gather_element.find("Say").text
    assert gather_element.attrib["action"].endswith("/twilio/collect")


def test_collect_webhook_advances_the_conversation(api_client):
    api_client.post("/twilio/voice", data={"CallSid": "CA_test_2", "From": "+15550199"})
    response = api_client.post(
        "/twilio/collect",
        data={
            "CallSid": "CA_test_2",
            "SpeechResult": "a large pepperoni pizza",
            "Confidence": "0.94",
        },
    )
    text = parse_twiml(response.text).find("Gather").find("Say").text
    assert "Pepperoni" in text

    snapshot = api_client.get("/chat/session/CA_test_2").json()
    assert snapshot["order"]["items"][0]["item_id"] == "pizza_pepperoni"


def test_a_whole_call_over_the_webhooks(api_client):
    call_sid = "CA_test_full"
    api_client.post("/twilio/voice", data={"CallSid": call_sid, "From": "+15550100"})
    for speech in ["a large pepperoni pizza", "that's all", "no thanks", "yes that's right"]:
        response = api_client.post(
            "/twilio/collect", data={"CallSid": call_sid, "SpeechResult": speech}
        )
    root = parse_twiml(response.text)
    assert root.find("Hangup") is not None
    assert root.find("Gather") is None
    assert "order number" in root.find("Say").text

    snapshot = api_client.get(f"/chat/session/{call_sid}").json()
    assert snapshot["order"]["status"] == "confirmed"


def test_empty_speech_result_reprompts_instead_of_hanging_up(api_client):
    api_client.post("/twilio/voice", data={"CallSid": "CA_silence", "From": "+15550100"})
    response = api_client.post(
        "/twilio/collect", data={"CallSid": "CA_silence", "SpeechResult": ""}
    )
    root = parse_twiml(response.text)
    assert root.find("Gather") is not None
    assert root.find("Hangup") is None


def test_digits_are_accepted_as_a_fallback(api_client):
    api_client.post("/twilio/voice", data={"CallSid": "CA_dtmf", "From": "+15550100"})
    response = api_client.post("/twilio/collect", data={"CallSid": "CA_dtmf", "Digits": "1"})
    assert response.status_code == 200


def test_collect_without_a_known_session_restarts_gracefully(api_client):
    response = api_client.post(
        "/twilio/collect", data={"CallSid": "CA_unknown", "SpeechResult": "hello"}
    )
    assert response.status_code == 200
    assert "Nova Slice Pizzeria" in response.text


def test_repeated_call_sid_starts_a_fresh_order(api_client):
    api_client.post("/twilio/voice", data={"CallSid": "CA_reuse", "From": "+15550100"})
    api_client.post("/twilio/collect", data={"CallSid": "CA_reuse", "SpeechResult": "garlic knots"})
    api_client.post("/twilio/voice", data={"CallSid": "CA_reuse", "From": "+15550100"})
    snapshot = api_client.get("/chat/session/CA_reuse").json()
    assert snapshot["order"]["items"] == []


def test_status_callback_cleans_up_the_session(api_client):
    api_client.post("/twilio/voice", data={"CallSid": "CA_status", "From": "+15550100"})
    response = api_client.post(
        "/twilio/status",
        data={"CallSid": "CA_status", "CallStatus": "completed", "CallDuration": "42"},
    )
    assert response.json() == {"ok": True, "call_sid": "CA_status", "status": "completed"}
    assert api_client.get("/chat/session/CA_status").status_code == 404


def test_in_progress_status_keeps_the_session(api_client):
    api_client.post("/twilio/voice", data={"CallSid": "CA_ring", "From": "+15550100"})
    api_client.post("/twilio/status", data={"CallSid": "CA_ring", "CallStatus": "in-progress"})
    assert api_client.get("/chat/session/CA_ring").status_code == 200


def test_fallback_webhook_apologizes_and_hangs_up(api_client):
    root = parse_twiml(api_client.post("/twilio/fallback", data={}).text)
    assert root.find("Hangup") is not None
    assert "trouble" in root.find("Say").text


def test_phone_numbers_are_masked_in_session_metadata(api_client):
    api_client.post("/twilio/voice", data={"CallSid": "CA_mask", "From": "+15551234567"})
    snapshot = api_client.get("/chat/session/CA_mask").json()
    # The snapshot must not leak the caller's number anywhere.
    assert "5551234567" not in str(snapshot)


def test_expired_audio_clip_is_404(api_client):
    assert api_client.get("/twilio/audio/does-not-exist").status_code == 404


def test_media_stream_websocket_runs_a_turn(api_client):
    with api_client.websocket_connect("/twilio/media-stream") as websocket:
        websocket.send_json({"event": "connected", "protocol": "Call"})
        websocket.send_json(
            {
                "event": "start",
                "streamSid": "MZ_test",
                "start": {"callSid": "CA_stream", "mediaFormat": {"encoding": "audio/x-mulaw"}},
            }
        )
        assert websocket.receive_json()["event"] == "mark"
        greeting = websocket.receive_json()
        assert greeting["event"] == "media"
        assert greeting["media"]["payload"]

        websocket.send_json({"event": "text", "text": "a large pepperoni pizza"})
        reply = websocket.receive_json()
        assert reply["event"] == "media"
        websocket.send_json({"event": "stop"})

    snapshot = api_client.get("/chat/session/CA_stream").json()
    assert snapshot["order"]["items"][0]["item_id"] == "pizza_pepperoni"


# --- signature enforcement in the app --------------------------------------
def test_webhooks_reject_unsigned_requests_when_validation_is_on(monkeypatch):
    """The same webhook must 403 without a valid signature once live."""
    from fastapi.testclient import TestClient

    from app.config import get_settings, reset_settings_cache
    from app.deps import reset_runtime
    from app.main import create_app

    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test_auth_token")
    monkeypatch.setenv("TWILIO_VALIDATE_SIGNATURE", "true")
    monkeypatch.setenv("PUBLIC_BASE_URL", "http://testserver")
    monkeypatch.setenv("STT_PROVIDER", "mock")
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    reset_settings_cache()
    reset_runtime()
    try:
        settings = get_settings()
        assert settings.validate_twilio_signature is True
        with TestClient(create_app()) as client:
            params = {"CallSid": "CA_signed", "From": "+15550100"}
            unsigned = client.post("/twilio/voice", data=params)
            assert unsigned.status_code == 403

            signature = compute_twilio_signature(
                "test_auth_token", "http://testserver/twilio/voice", params
            )
            signed = client.post(
                "/twilio/voice", data=params, headers={"X-Twilio-Signature": signature}
            )
            assert signed.status_code == 200
    finally:
        reset_runtime()
        reset_settings_cache()


@pytest.mark.parametrize("path", ["/twilio/voice", "/twilio/collect", "/twilio/status"])
def test_webhook_paths_exist(api_client, path):
    assert api_client.post(path, data={"CallSid": "CA_probe"}).status_code == 200
