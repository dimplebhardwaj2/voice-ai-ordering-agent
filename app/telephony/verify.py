"""Twilio request authentication.

Webhook URLs are public, so anything that can reach yours can fake a call and
place orders. Twilio signs every request with your auth token; verifying that
signature is the whole defense.

Algorithm (from Twilio's docs, reimplemented here to avoid the SDK dependency):

1. Take the full request URL, including query string.
2. Append each POST parameter as ``name + value``, sorted by name.
3. HMAC-SHA1 that string with your auth token, base64-encode the digest.
4. Compare — in constant time — against the ``X-Twilio-Signature`` header.
"""

from __future__ import annotations

import base64
import hmac
from collections.abc import Mapping
from hashlib import sha1


def compute_twilio_signature(auth_token: str, url: str, params: Mapping[str, str]) -> str:
    """Return the expected ``X-Twilio-Signature`` value for a request."""
    payload = url
    for name in sorted(params):
        payload += f"{name}{params[name]}"
    digest = hmac.new(auth_token.encode("utf-8"), payload.encode("utf-8"), sha1).digest()
    return base64.b64encode(digest).decode("utf-8")


def is_valid_twilio_request(
    auth_token: str | None,
    url: str,
    params: Mapping[str, str],
    signature: str | None,
) -> bool:
    """Constant-time check of a webhook's signature."""
    if not auth_token or not signature:
        return False
    expected = compute_twilio_signature(auth_token, url, params)
    return hmac.compare_digest(expected, signature)


def canonical_request_url(public_base_url: str | None, path: str, query: str = "") -> str:
    """Rebuild the URL Twilio signed.

    Behind a tunnel or load balancer the app usually sees ``http://`` on an
    internal host while Twilio signed the public ``https://`` URL. Rebuilding
    from ``PUBLIC_BASE_URL`` avoids that mismatch — the most common cause of
    "signature invalid" in development.
    """
    base = (public_base_url or "").rstrip("/")
    url = f"{base}{path}" if base else path
    return f"{url}?{query}" if query else url
