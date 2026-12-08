"""Link BrainChat to a StreamPulse account with StreamPulse's existing device link.

The same flow StreamPulse's extension uses: BrainChat asks StreamPulse's account API for a link
code, the viewer approves it on StreamPulse's site while signed in there, and BrainChat polls for a
device token pair. ``CHATBRAIN_STREAMPULSE_API`` is the account API's origin and
``CHATBRAIN_STREAMPULSE_SITE`` the site's (where ``/account/link-device`` lives); both unset means
off.

What crosses: to StreamPulse, the device label ``BrainChat on this PC``, the polling secret, and
later the refresh or device token. Back: the device token pair and its expiry times. BrainChat
drops the account and device IDs in the reply. At page start and hourly, ``check`` sends the
device token alone, so a link ended on StreamPulse's site shows as Not linked within the hour
instead of when the 30-day device token runs out. No chat, no Twitch token and no followed channel
ever goes to StreamPulse: the Twitch sign-in stays on this PC.

StreamPulse refuses the code from an account that signs in with Twitch only
(``twitch_sign_in_required``), on purpose. Such an account links through Twitch's own page
instead, as StreamPulse's extension does (``twitch_start`` and ``twitch_finish``): StreamPulse
starts a sign-in flow for its ``brainchat`` surface, Twitch returns an ID token to the page on this
PC (``TWITCH_RETURN``) in the address fragment, and BrainChat hands it to StreamPulse with the flow
secret for the same device token pair. The ID token and the flow secret go to StreamPulse only and
are never kept, logged or answered. StreamPulse's accounts are off in production for now.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx

from . import ProviderError, Tokens, _token_text, http_client, json_body

API_ENV = "CHATBRAIN_STREAMPULSE_API"
SITE_ENV = "CHATBRAIN_STREAMPULSE_SITE"
LABEL = "BrainChat on this PC"
# The cheapest StreamPulse read that takes the device token: an empty body reads the account's
# synced-history settings and changes nothing. It exists only where StreamPulse switches history
# sync on (PULSE_ACCOUNT_HISTORY_SYNC_ENABLED), and answers 404 elsewhere.
CHECK_PATH = "/v1/account/history/settings"

# Link with Twitch: StreamPulse's extension routes, on its ``brainchat`` surface.
TWITCH_START_PATH = "/v1/account/auth/twitch/start-device"
TWITCH_FINISH_PATH = "/v1/account/auth/twitch/device"
TWITCH_SURFACE = "brainchat"
TWITCH_AUTHORIZE = "https://id.twitch.tv/oauth2/authorize"
TWITCH_RETURN = "http://127.0.0.1:14612/auth/streampulse/twitch"  # StreamPulse's fixed redirect for the surface
TWITCH_FLOW_FOR = timedelta(minutes=3)  # StreamPulse's extension flows last 3 minutes; used when the reply says nothing
TWITCH_FLOW_MAX = timedelta(minutes=10)
ID_TOKEN = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")  # a JWT, as Twitch sends it
ID_TOKEN_MAX = 4096
FLOW_ID = re.compile(r"[A-Za-z0-9_-]{8,128}")
TWITCH_REFUSED = {
    "surface_unavailable": ("failed", "StreamPulse isn't set up to take a Twitch sign-in from BrainChat yet."),
    "flow_invalid_or_expired": ("expired", "That Twitch sign-in ran out of time. Start again."),
    "token_invalid": ("failed", "StreamPulse couldn't confirm the Twitch sign-in. Start again."),
    "pilot_only": ("failed", "StreamPulse lets only invited Twitch accounts sign in for now."),
    "link_required": ("failed", "This Twitch account isn't on a StreamPulse account yet: add Twitch to it on StreamPulse's site first."),
    "account_deleted": ("failed", "That StreamPulse account was deleted."),
    "signup_unavailable": ("failed", "StreamPulse isn't taking new accounts right now. Try again later."),
}  # fmt: skip
TWITCH_OUTAGE = "StreamPulse isn't answering right now. Try again in a few minutes."


def origin_ok(url: str) -> bool:
    """An origin: https://host[:port], or http on this PC for a local stand-in. No path, query or user."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.username or parts.password or parts.query or parts.fragment or parts.path not in ("", "/"):
        return False
    if parts.scheme == "https" and parts.hostname:
        return True
    return parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")


@dataclass(frozen=True)
class LinkStart:
    polling_secret: str = field(repr=False)
    code: str
    approve_url: str
    interval: int


@dataclass(frozen=True)
class TwitchFlow:
    """One started Link with Twitch, in memory only. ``flow_id`` comes back from Twitch as ``state``;
    ``flow_secret`` never leaves this PC except to StreamPulse's finish route."""

    flow_id: str = field(repr=False)
    flow_secret: str = field(repr=False)
    authorize_url: str = field(repr=False)
    expires_at: datetime


def _when(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


class StreamPulse:
    name = "streampulse"

    def __init__(self, api: str, site: str, *, transport: httpx.BaseTransport | None = None) -> None:
        if not origin_ok(api) or not origin_ok(site):
            raise ValueError(f"{API_ENV} and {SITE_ENV} must be https:// origins (or http:// on 127.0.0.1)")
        self.api = api.rstrip("/")
        self.site = site.rstrip("/")
        self._http = http_client(transport)

    def close(self) -> None:
        self._http.close()

    def _post(self, path: str, body: dict[str, str], *, bearer: str | None = None) -> httpx.Response:
        headers = {"Authorization": f"Bearer {bearer}"} if bearer else None
        try:
            return self._http.post(f"{self.api}{path}", json=body, headers=headers)
        except httpx.HTTPError as e:
            raise ProviderError("failed", f"StreamPulse couldn't be reached ({type(e).__name__}).") from None

    @staticmethod
    def _refused(r: httpx.Response, doing: str) -> ProviderError:
        code = json_body(r).get("error")
        if code == "twitch_sign_in_required":
            return ProviderError(
                "failed",
                "StreamPulse doesn't let an account that signs in with Twitch only link another app yet.",
            )
        if code == "device_linking_unavailable" or r.status_code == 404:
            return ProviderError("failed", "StreamPulse accounts aren't switched on there.")
        return ProviderError("failed", f"StreamPulse couldn't {doing} (HTTP {r.status_code}).")

    def start(self) -> LinkStart:
        r = self._post("/v1/account/device-links", {"label": LABEL})
        if r.status_code != 201:
            raise self._refused(r, "start the link")
        body = json_body(r)
        secret, code = _token_text(body.get("pollingSecret")), body.get("code")
        if secret is None or not isinstance(code, str) or not code.replace("-", "").isalnum() or len(code) > 16:
            raise ProviderError("failed", "StreamPulse's link reply was missing a field.")
        # The portal fragment uses the compact code. Keep the displayed code as issued.
        portal_code = code.replace("-", "").upper()
        interval = body.get("intervalSeconds")
        return LinkStart(
            polling_secret=secret,
            code=code,
            approve_url=f"{self.site}/account/link-device#code={portal_code}",
            interval=max(1, int(interval)) if isinstance(interval, int) else 5,
        )

    def _tokens(self, body: dict) -> Tokens:
        access, refresh = _token_text(body.get("token")), _token_text(body.get("refreshToken"))
        if access is None or refresh is None:
            raise ProviderError("failed", "StreamPulse's link reply had no usable token.")
        return Tokens(access, refresh, _when(body.get("expiresAt")), ())

    def poll(self, polling_secret: str) -> Tokens | str:
        r = self._post("/v1/account/device-links/poll", {"pollingSecret": polling_secret})
        if r.status_code == 429:
            return "slow_down"
        if r.status_code == 401:
            raise ProviderError("expired", "The link code expired. Start again.")
        if r.status_code != 200:
            raise self._refused(r, "finish the link")
        body = json_body(r)
        state = body.get("state")
        if state == "approved":
            return self._tokens(body)
        if state == "pending":
            return "pending"
        if state == "denied":
            raise ProviderError("denied", "The link was declined on StreamPulse.")
        raise ProviderError("expired", "The link code expired. Start again.")

    @staticmethod
    def _twitch_refused(r: httpx.Response) -> ProviderError:
        code = json_body(r).get("error")
        if isinstance(code, str) and code in TWITCH_REFUSED:
            return ProviderError(*TWITCH_REFUSED[code])
        if r.status_code == 404:
            return ProviderError("failed", "StreamPulse doesn't have Twitch sign-in switched on there.")
        if r.status_code == 429:
            return ProviderError("failed", "StreamPulse asked BrainChat to slow down. Try again in a minute.")
        if r.status_code >= 500:
            return ProviderError("failed", TWITCH_OUTAGE)
        return ProviderError("failed", f"StreamPulse refused the Twitch sign-in (HTTP {r.status_code}).")

    def twitch_start(self, now: datetime) -> TwitchFlow:
        """Ask StreamPulse for a Twitch sign-in on BrainChat's surface: Twitch's page to open, and the
        flow to keep until Twitch returns to ``TWITCH_RETURN``. Only Twitch's own HTTPS page, sending
        the viewer back to this PC with this flow's ``state``, is taken."""
        r = self._post(TWITCH_START_PATH, {"surface": TWITCH_SURFACE, "purpose": "signin", "mode": "interactive"})
        if r.status_code == 400 and json_body(r).get("error") == "invalid_request":
            # A StreamPulse from before the brainchat surface refuses the surface itself.
            raise ProviderError(*TWITCH_REFUSED["surface_unavailable"])
        if r.status_code != 201:
            raise self._twitch_refused(r)
        body = json_body(r)
        flow_id, secret, url = body.get("flowId"), _token_text(body.get("flowSecret")), body.get("authorizeUrl")
        if not isinstance(flow_id, str) or not FLOW_ID.fullmatch(flow_id) or secret is None or not isinstance(url, str):
            raise ProviderError("failed", "StreamPulse's Twitch sign-in reply was missing a field.")
        parts = urlsplit(url)
        query = parse_qs(parts.query)
        if (
            f"{parts.scheme}://{parts.netloc}{parts.path}" != TWITCH_AUTHORIZE
            or query.get("state") != [flow_id]
            or query.get("redirect_uri") != [TWITCH_RETURN]
            or query.get("response_type") != ["id_token"]
        ):
            raise ProviderError("failed", "StreamPulse's Twitch sign-in doesn't come back to BrainChat on this PC.")
        expires = _when(body.get("expiresAt"))
        if expires is None or expires.tzinfo is None:
            expires = now + TWITCH_FLOW_FOR
        return TwitchFlow(flow_id, secret, url, min(expires, now + TWITCH_FLOW_MAX))

    def twitch_finish(self, flow: TwitchFlow, id_token: str) -> Tokens:
        """Hand Twitch's ID token to StreamPulse with the flow secret, for a device token pair. The
        flow is spent there whatever the answer. The reply's account, device and Twitch profile are
        dropped."""
        r = self._post(TWITCH_FINISH_PATH, {"flowId": flow.flow_id, "flowSecret": flow.flow_secret, "idToken": id_token})
        if r.status_code != 200:
            raise self._twitch_refused(r)
        body = json_body(r)
        if body.get("state", "approved") != "approved":
            raise ProviderError("failed", "StreamPulse didn't approve the link.")
        return self._tokens(body)

    def refresh(self, refresh_token: str) -> Tokens:
        r = self._post("/v1/account/devices/refresh", {"refreshToken": refresh_token})
        if r.status_code == 401:
            raise ProviderError("signed_out", "StreamPulse ended the link. Link again.")
        if r.status_code != 200:
            raise self._refused(r, "renew the link")
        body = json_body(r)
        if body.get("state") != "approved":
            raise ProviderError("signed_out", "StreamPulse ended the link. Link again.")
        return self._tokens(body)

    def check(self, token: str) -> None:
        """Ask whether StreamPulse still takes this device token, changing nothing there.

        A 401 means StreamPulse ended the link: revoked on its site, or its whole refresh family
        revoked. A 404 means it can't say here (that route is off), so the link is left alone. Any
        other answer, or none, is an outage and says nothing about the link. The reply is not read."""
        r = self._post(CHECK_PATH, {}, bearer=token)
        if r.status_code == 401:
            raise ProviderError("signed_out", "StreamPulse ended the link. Link again.")
        if r.status_code not in (200, 404):
            raise ProviderError("failed", f"StreamPulse couldn't check the link (HTTP {r.status_code}).")

    def disconnect(self, token: str) -> None:
        r = self._post("/v1/account/devices/disconnect", {"token": token})
        if r.status_code not in (204, 401):
            raise self._refused(r, "end the link")
