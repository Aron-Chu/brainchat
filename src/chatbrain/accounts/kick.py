"""Sign in with Kick: authorization code with PKCE, redirected back to the page on this PC.

Kick requires the client secret at the token step (and on refresh), and a secret can't ship inside
BrainChat. So the code goes to one of two places, never both:

- a broker (``CHATBRAIN_KICK_BROKER_URL``): a confidential client that adds the secret and passes
  Kick's reply back. StreamPulse's backend is meant to be that broker; ``POST <broker>/kick/token``
  takes the same form Kick's token endpoint takes, minus ``client_secret``. Not built yet.
- the owner's own secret in Windows Credential Manager (``chatbrain account kick-secret set``), for
  the owner's PC only. Never for a copy of BrainChat that others install.

Kick's public API lists no followed channels, so a Kick sign-in asks only ``channel:read`` and
BrainChat keeps only the viewer's own channel slug (shown as "Mine"). BrainChat imports no Kick
chat yet, so that channel has no streams until it does.

The page keeps each started sign-in's ``state`` and PKCE verifier in memory for 10 minutes, and a
callback whose ``state`` doesn't match a started sign-in is refused before any request to Kick.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from urllib.parse import urlencode, urlsplit

import httpx

from . import ProviderError, Tokens, http_client, json_body

AUTHORIZE_URL = "https://id.kick.com/oauth/authorize"
TOKEN_URL = "https://id.kick.com/oauth/token"
REVOKE_URL = "https://id.kick.com/oauth/revoke"
API_BASE = "https://api.kick.com/public/v1"
SCOPES = ("channel:read",)
REDIRECT_URI = "http://localhost:14612/auth/kick/callback"  # registered as-is in the Kick app's settings
CLIENT_ID_ENV = "CHATBRAIN_KICK_CLIENT_ID"
BROKER_ENV = "CHATBRAIN_KICK_BROKER_URL"
SECRET_TARGET = "chatbrain/kick-client-secret"
PENDING_FOR = timedelta(minutes=10)
SLUG = re.compile(r"[a-z0-9][a-z0-9_-]{0,49}")
CLIENT_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def pkce() -> tuple[str, str]:
    """A PKCE verifier (86 characters) and its S256 challenge."""
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    return verifier, challenge


def broker_ok(url: str) -> bool:
    """A broker URL must be HTTPS, or plain HTTP on this PC (for a local stand-in)."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.username or parts.password or parts.query or parts.fragment:
        return False
    if parts.scheme == "https" and parts.hostname:
        return True
    return parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")


@dataclass(frozen=True)
class Pending:
    """One started sign-in: its ``state`` and PKCE verifier, in memory only."""

    state: str = field(repr=False)
    verifier: str = field(repr=False)
    made_at: datetime


class Kick:
    name = "kick"

    def __init__(
        self,
        client_id: str,
        *,
        secret: str | None = None,
        broker: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        client_id = client_id.strip()
        if not CLIENT_ID.fullmatch(client_id):
            raise ValueError(f"{CLIENT_ID_ENV} must be 1-128 letters, digits, - or _")
        if (secret is None) == (broker is None):
            raise ValueError("Kick sign-in needs exactly one of a broker URL or the owner's client secret")
        if broker is not None and not broker_ok(broker):
            raise ValueError(f"{BROKER_ENV} must be an https:// URL (or http:// on 127.0.0.1)")
        self.client_id = client_id
        self._secret = secret
        self._broker = broker.rstrip("/") if broker is not None else None
        self._http = http_client(transport)

    @property
    def via(self) -> str:
        return "broker" if self._broker is not None else "owner_secret"

    def close(self) -> None:
        self._http.close()

    def begin(self, now: datetime) -> tuple[str, Pending]:
        """The authorize URL to open, and the sign-in to keep until Kick redirects back."""
        state = secrets.token_urlsafe(32)
        verifier, challenge = pkce()
        query = urlencode(
            {
                "response_type": "code",
                "client_id": self.client_id,
                "redirect_uri": REDIRECT_URI,
                "scope": " ".join(SCOPES),
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
        return f"{AUTHORIZE_URL}?{query}", Pending(state, verifier, now)

    def finish(self, pending: Pending, state: str, code: str, now: datetime) -> Tokens:
        if now - pending.made_at > PENDING_FOR:
            raise ProviderError("expired", "That Kick sign-in is more than 10 minutes old. Start again.")
        if not hmac.compare_digest(state.encode(), pending.state.encode()):
            raise ProviderError("denied", "That Kick sign-in doesn't match the one started here.")
        if not code or len(code) > 2048 or not code.isprintable():
            raise ProviderError("failed", "Kick sent back no usable code.")
        form = {
            "grant_type": "authorization_code",
            "client_id": self.client_id,
            "redirect_uri": REDIRECT_URI,
            "code_verifier": pending.verifier,
            "code": code,
        }
        return self._token(form, now)

    def refresh(self, refresh_token: str, now: datetime) -> Tokens:
        form = {"grant_type": "refresh_token", "client_id": self.client_id, "refresh_token": refresh_token}
        return self._token(form, now, refreshing=True)

    def _token(self, form: dict[str, str], now: datetime, *, refreshing: bool = False) -> Tokens:
        if self._broker is not None:
            url, data = f"{self._broker}/kick/token", form
        else:
            url, data = TOKEN_URL, {**form, "client_secret": self._secret or ""}
        try:
            r = self._http.post(url, data=data)
        except httpx.HTTPError as e:
            raise ProviderError("failed", f"Kick couldn't be reached ({type(e).__name__}).") from None
        if refreshing and r.status_code in (400, 401):
            raise ProviderError("signed_out", "Kick ended the sign-in. Sign in again.")
        if r.status_code != 200:
            raise ProviderError("failed", f"Kick refused the sign-in (HTTP {r.status_code}).")
        return Tokens.from_reply(json_body(r), now)

    def own_channel(self, access_token: str) -> str | None:
        """The signed-in viewer's own Kick channel slug, or None when Kick shows none."""
        try:
            r = self._http.get(f"{API_BASE}/channels", headers={"Authorization": f"Bearer {access_token}"})
        except httpx.HTTPError as e:
            raise ProviderError("failed", f"Kick couldn't be reached ({type(e).__name__}).") from None
        if r.status_code == 401:
            raise ProviderError("signed_out", "Kick ended the sign-in. Sign in again.")
        if r.status_code != 200:
            raise ProviderError("failed", f"Kick couldn't read the channel (HTTP {r.status_code}).")
        rows = json_body(r).get("data")
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            return None
        slug = rows[0].get("slug")
        if not isinstance(slug, str):
            return None
        slug = slug.strip().lower()
        return slug if SLUG.fullmatch(slug) else None

    def revoke(self, access_token: str) -> None:
        # Kick's revoke endpoint reads the token from the query string (its documented shape); the
        # call is server to server over HTTPS and BrainChat logs no URLs.
        try:
            r = self._http.post(REVOKE_URL, params={"token": access_token, "token_hint_type": "access_token"})
        except httpx.HTTPError as e:
            raise ProviderError("failed", f"Kick couldn't be reached ({type(e).__name__}).") from None
        if r.status_code not in (200, 400):
            raise ProviderError("failed", f"Kick couldn't end the sign-in (HTTP {r.status_code}).")
