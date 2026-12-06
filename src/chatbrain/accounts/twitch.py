"""Sign in with Twitch: the device code grant as a public client, scope ``user:read:follows`` only.

The viewer opens Twitch's activate page, types the short code BrainChat shows, and BrainChat polls
for the token. A public client holds no client secret, so nothing secret ships with BrainChat; the
client ID (``CHATBRAIN_TWITCH_CLIENT_ID``) is BrainChat's own Twitch app, registered by the owner
as a Public client. It is not ``TWITCH_CLIENT_ID``, which ``export-vod`` uses for Twitch's GQL.

What crosses:

- to Twitch: the client ID, the scope, the device code, the token (in headers and form bodies,
  never in a URL) and, for Get Followed Channels, the viewer's user ID from Twitch's own
  ``validate`` reply, held in memory for that call only;
- back: the followed channels' logins (``broadcaster_login``), in Twitch's order (newest follow
  first). BrainChat drops the IDs, display names and follow dates.

Twitch asks apps to validate a token at start and hourly (``validate``); a public client's refresh
token is single-use and lasts up to 30 days, so each refresh stores the new pair.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

import httpx

from . import ProviderError, Tokens, http_client, json_body

ID_BASE = "https://id.twitch.tv/oauth2"
API_BASE = "https://api.twitch.tv/helix"
SCOPES = ("user:read:follows",)
CLIENT_ID_ENV = "CHATBRAIN_TWITCH_CLIENT_ID"
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
FOLLOWS_MAX = 2000  # channels kept; 20 pages of 100
PAGE_SIZE = 100
LOGIN = re.compile(r"[a-z0-9_]{1,25}")
CLIENT_ID = re.compile(r"[A-Za-z0-9]{1,64}")
USER_CODE = re.compile(r"[A-Za-z0-9-]{1,32}")


@dataclass(frozen=True)
class DeviceStart:
    """What the viewer needs to finish signing in, and the device code BrainChat polls with."""

    device_code: str = field(repr=False)
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int


@dataclass(frozen=True)
class Validated:
    """Twitch's ``validate`` reply, kept in memory only."""

    user_id: str = field(repr=False)
    scopes: tuple[str, ...]
    expires_in: int


class Twitch:
    name = "twitch"

    def __init__(self, client_id: str, *, transport: httpx.BaseTransport | None = None) -> None:
        client_id = client_id.strip()
        if not CLIENT_ID.fullmatch(client_id):
            raise ValueError(f"{CLIENT_ID_ENV} must be 1-64 letters and digits")
        self.client_id = client_id
        self._http = http_client(transport)

    def close(self) -> None:
        self._http.close()

    def _post(self, url: str, form: dict[str, str]) -> httpx.Response:
        try:
            return self._http.post(url, data=form)
        except httpx.HTTPError as e:
            raise ProviderError("failed", f"Twitch couldn't be reached ({type(e).__name__}).") from None

    def start(self) -> DeviceStart:
        r = self._post(f"{ID_BASE}/device", {"client_id": self.client_id, "scopes": " ".join(SCOPES)})
        body = json_body(r)
        if r.status_code != 200:
            raise ProviderError("failed", f"Twitch refused to start the sign-in (HTTP {r.status_code}).")
        device_code, user_code, uri = body.get("device_code"), body.get("user_code"), body.get("verification_uri")
        if not (
            isinstance(device_code, str) and device_code
            and isinstance(user_code, str) and USER_CODE.fullmatch(user_code)
            and isinstance(uri, str) and uri.startswith("https://")
        ):  # fmt: skip
            raise ProviderError("failed", "Twitch's sign-in reply was missing a field.")
        expires_in = body.get("expires_in")
        interval = body.get("interval")
        return DeviceStart(
            device_code=device_code,
            user_code=user_code,
            verification_uri=uri,
            expires_in=int(expires_in) if isinstance(expires_in, int) and expires_in > 0 else 1800,
            interval=max(1, int(interval)) if isinstance(interval, int) else 5,
        )

    def poll(self, device_code: str, now: datetime) -> Tokens | str:
        """Tokens once the viewer approved; ``"pending"`` or ``"slow_down"`` while waiting.

        Raises ``ProviderError`` with kind ``denied`` or ``expired`` when the code can no longer finish."""
        r = self._post(
            f"{ID_BASE}/token",
            {"client_id": self.client_id, "scopes": " ".join(SCOPES), "device_code": device_code, "grant_type": DEVICE_GRANT},
        )  # fmt: skip
        body = json_body(r)
        if r.status_code == 200:
            return Tokens.from_reply(body, now)
        message = str(body.get("message") or body.get("error") or "").lower()
        if "authorization_pending" in message:
            return "pending"
        if "slow_down" in message:
            return "slow_down"
        if "denied" in message:
            raise ProviderError("denied", "The sign-in was declined on Twitch.")
        if "invalid device code" in message or "expired" in message:
            raise ProviderError("expired", "The sign-in code expired. Start again.")
        raise ProviderError("failed", f"Twitch refused the sign-in (HTTP {r.status_code}).")

    def validate(self, access_token: str) -> Validated | None:
        """Twitch's check of the token; None when Twitch no longer accepts it."""
        try:
            r = self._http.get(f"{ID_BASE}/validate", headers={"Authorization": f"OAuth {access_token}"})
        except httpx.HTTPError as e:
            raise ProviderError("failed", f"Twitch couldn't be reached ({type(e).__name__}).") from None
        if r.status_code == 401:
            return None
        body = json_body(r)
        user_id = body.get("user_id")
        if r.status_code != 200 or not isinstance(user_id, str) or not user_id.isdigit():
            raise ProviderError("failed", f"Twitch couldn't check the sign-in (HTTP {r.status_code}).")
        if body.get("client_id") not in (None, self.client_id):
            return None  # a token for another app: never use it
        scopes = tuple(s for s in body.get("scopes") or () if isinstance(s, str))
        expires_in = body.get("expires_in")
        return Validated(user_id, scopes, int(expires_in) if isinstance(expires_in, int) else 0)

    def refresh(self, refresh_token: str, now: datetime) -> Tokens:
        """A new token pair; the refresh token is single-use for a public client."""
        r = self._post(
            f"{ID_BASE}/token",
            {"client_id": self.client_id, "grant_type": "refresh_token", "refresh_token": refresh_token},
        )
        if r.status_code in (400, 401):
            raise ProviderError("signed_out", "Twitch ended the sign-in. Sign in again.")
        if r.status_code != 200:
            raise ProviderError("failed", f"Twitch couldn't renew the sign-in (HTTP {r.status_code}).")
        return Tokens.from_reply(json_body(r), now)

    def revoke(self, access_token: str) -> None:
        """Ask Twitch to end the token. A token Twitch already dropped counts as ended."""
        r = self._post(f"{ID_BASE}/revoke", {"client_id": self.client_id, "token": access_token})
        if r.status_code not in (200, 400):
            raise ProviderError("failed", f"Twitch couldn't end the sign-in (HTTP {r.status_code}).")

    def followed(self, access_token: str, user_id: str) -> list[str]:
        """The logins of the channels the viewer follows, newest follow first, at most ``FOLLOWS_MAX``."""
        headers = {"Authorization": f"Bearer {access_token}", "Client-Id": self.client_id}
        logins: list[str] = []
        seen: set[str] = set()
        after: str | None = None
        while len(logins) < FOLLOWS_MAX:
            params = {"user_id": user_id, "first": str(PAGE_SIZE)}
            if after:
                params["after"] = after
            try:
                r = self._http.get(f"{API_BASE}/channels/followed", params=params, headers=headers)
            except httpx.HTTPError as e:
                raise ProviderError("failed", f"Twitch couldn't be reached ({type(e).__name__}).") from None
            if r.status_code == 401:
                raise ProviderError("signed_out", "Twitch ended the sign-in. Sign in again.")
            if r.status_code != 200:
                raise ProviderError("failed", f"Twitch couldn't list followed channels (HTTP {r.status_code}).")
            body = json_body(r)
            rows = body.get("data")
            if not isinstance(rows, list):
                raise ProviderError("failed", "Twitch's followed-channels reply had no list.")
            for row in rows:
                login = row.get("broadcaster_login") if isinstance(row, dict) else None
                if isinstance(login, str):
                    login = login.strip().lower()
                    if LOGIN.fullmatch(login) and login not in seen:
                        seen.add(login)
                        logins.append(login)
            cursor = (body.get("pagination") or {}).get("cursor") if isinstance(body.get("pagination"), dict) else None
            if not rows or not isinstance(cursor, str) or not cursor:
                break
            after = cursor
        return logins[:FOLLOWS_MAX]
