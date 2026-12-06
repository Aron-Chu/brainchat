"""Sign in with Twitch or Kick, so Home can order channels by the ones the viewer follows (6 Dec 2026).

Off by default: nothing here runs, and the page has no account routes, unless ``CHATBRAIN_ACCOUNTS=1``.

- Twitch (``twitch``): the device code grant as a public client, so BrainChat holds no client
  secret. One scope, ``user:read:follows``. BrainChat keeps only the followed channels' logins,
  in Twitch's order: never the viewer's own login, display name or user ID, and no chat.
- Kick (``kick``): authorization code with PKCE and a loopback redirect to the page. Kick requires
  a client secret at the token step, so the exchange goes through a broker (``CHATBRAIN_KICK_BROKER_URL``,
  StreamPulse's backend once it has the route) or an owner-held secret in Windows Credential
  Manager. Kick lists no followed channels, so a Kick sign-in tells BrainChat only the viewer's own
  channel (``channel:read``).

Tokens sit in Windows Credential Manager (``TokenStore``), never in a file, the store, a URL, a log
line or a reply. The store keeps the channel list (``account_channels``); signing out deletes both.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol

import httpx

from .. import keystore

FLAG = "CHATBRAIN_ACCOUNTS"
PROVIDERS = ("twitch", "kick")  # sign-ins that give channels
TOKEN_NAMES = (*PROVIDERS, "streampulse")  # entries in Credential Manager
TOKEN_MAX = 2048  # characters; Credential Manager holds 2560 bytes per entry
TIMEOUT_S = 10.0


def enabled() -> bool:
    """True only when ``CHATBRAIN_ACCOUNTS`` is exactly ``1``."""
    return os.environ.get(FLAG, "").strip() == "1"


class ProviderError(Exception):
    """A sign-in step a provider refused. ``kind`` is one of: denied, expired, signed_out, failed.

    The message is fixed text plus an HTTP status: never a token, a code or a provider's reply body."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


class AccountError(Exception):
    """A request the account routes refuse, with the HTTP status to answer."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _token_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > TOKEN_MAX or not value.isprintable() or any(ch.isspace() for ch in value):
        return None
    return value


@dataclass(frozen=True)
class Tokens:
    """One provider's tokens. ``repr`` never shows them."""

    access_token: str = field(repr=False)
    refresh_token: str | None = field(default=None, repr=False)
    expires_at: datetime | None = None
    scopes: tuple[str, ...] = ()

    @classmethod
    def from_reply(cls, body: Any, now: datetime) -> Tokens:
        """Tokens from a token endpoint's JSON (``access_token``, ``refresh_token``, ``expires_in``, ``scope``)."""
        if not isinstance(body, dict):
            raise ProviderError("failed", "The sign-in reply wasn't JSON.")
        access = _token_text(body.get("access_token"))
        if access is None:
            raise ProviderError("failed", "The sign-in reply had no usable token.")
        refresh = _token_text(body.get("refresh_token"))
        expires_in = body.get("expires_in")
        expires_at = (
            now + timedelta(seconds=int(expires_in))
            if isinstance(expires_in, (int, float)) and not isinstance(expires_in, bool) and expires_in > 0
            else None
        )
        raw_scope = body.get("scope")
        if isinstance(raw_scope, str):
            scopes = tuple(s for s in raw_scope.split() if s)
        elif isinstance(raw_scope, list):
            scopes = tuple(s for s in raw_scope if isinstance(s, str) and s)
        else:
            scopes = ()
        return cls(access, refresh, expires_at, scopes)

    def expired(self, now: datetime, margin: timedelta = timedelta(minutes=2)) -> bool:
        return self.expires_at is not None and now + margin >= self.expires_at

    def to_json(self) -> str:
        return json.dumps(
            {
                "access_token": self.access_token,
                "refresh_token": self.refresh_token,
                "expires_at": self.expires_at.isoformat() if self.expires_at is not None else None,
                "scopes": list(self.scopes),
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, text: str | None) -> Tokens | None:
        if not text:
            return None
        try:
            body = json.loads(text)
            access = _token_text(body.get("access_token"))
            if access is None:
                return None
            raw_at = body.get("expires_at")
            expires_at = datetime.fromisoformat(raw_at) if isinstance(raw_at, str) else None
            scopes = tuple(s for s in body.get("scopes") or () if isinstance(s, str))
            return cls(access, _token_text(body.get("refresh_token")), expires_at, scopes)
        except (ValueError, TypeError, AttributeError):
            return None


class TokenStore(Protocol):
    def get(self, provider: str) -> Tokens | None: ...
    def put(self, provider: str, tokens: Tokens) -> None: ...
    def drop(self, provider: str) -> bool: ...


class CredentialTokens:
    """Tokens in Windows Credential Manager, one entry each (``chatbrain/<twitch|kick|streampulse>-signin``)."""

    @staticmethod
    def target(provider: str) -> str:
        if provider not in TOKEN_NAMES:
            raise ValueError(f"unknown provider {provider!r}")
        return f"chatbrain/{provider}-signin"

    def get(self, provider: str) -> Tokens | None:
        return Tokens.from_json(keystore.read_secret(self.target(provider), encoding="utf-8"))

    def put(self, provider: str, tokens: Tokens) -> None:
        keystore.write_secret(
            self.target(provider), tokens.to_json(), f"BrainChat: {provider} sign-in", encoding="utf-8"
        )

    def drop(self, provider: str) -> bool:
        try:
            return keystore.delete_secret(self.target(provider))
        except OSError:
            return False


class MemoryTokens:
    """Tokens in memory only: for tests and runs that must not touch Credential Manager."""

    def __init__(self) -> None:
        self._tokens: dict[str, Tokens] = {}

    def get(self, provider: str) -> Tokens | None:
        return self._tokens.get(provider)

    def put(self, provider: str, tokens: Tokens) -> None:
        self._tokens[provider] = tokens

    def drop(self, provider: str) -> bool:
        return self._tokens.pop(provider, None) is not None


def http_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """A client for the providers' HTTPS endpoints: no redirects followed, short timeouts."""
    return httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(TIMEOUT_S),
        follow_redirects=False,
        trust_env=transport is None,
        headers={"Accept": "application/json", "User-Agent": "BrainChat-signin/1"},
    )


def json_body(r: httpx.Response) -> dict[str, Any]:
    try:
        body = r.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}
