"""Made-up Twitch, Kick and StreamPulse endpoints for the sign-in tests (``httpx.MockTransport``).

Nothing here reaches the network or Credential Manager: client IDs, tokens, codes and the viewer's
user ID are invented, channels are ``fakechan01``..., and tokens live in ``MemoryTokens``.
"""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlencode

import httpx

from chatbrain.accounts import MemoryTokens
from chatbrain.accounts import kick as kick_mod
from chatbrain.accounts import streampulse as sp_mod
from chatbrain.accounts import twitch as twitch_mod
from chatbrain.accounts.service import Accounts

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
TWITCH_ID = "fakeclient01"
KICK_ID = "fake-kick-client"
BROKER = "https://broker.fake.test"
SP_API = "https://api.fake.test"
SP_SITE = "https://site.fake.test"
VIEWER_ID = "900000001"  # the made-up viewer's Twitch user ID: must never be stored or answered
SECRETS = (
    "made-up-access-1", "made-up-refresh-1", "made-up-access-2", "made-up-refresh-2",
    "made-up-device", "made-up-kick-access", "made-up-kick-refresh", "made-up-kick-code",
    "made-up-owner-secret", "made-up-polling", "made-up-sp-token", "made-up-sp-refresh",
    "made-up-sp-token-2", "made-up-sp-refresh-2", VIEWER_ID,
    "made-up-flow-secret", "made-up-id-token", "made-up-sp-tw-token", "made-up-sp-tw-refresh", "fakechan98",
)  # fmt: skip
# Link with Twitch: Twitch's ID token (a JWT's shape), StreamPulse's flow secret, and the Twitch name
# StreamPulse echoes back for display. None of them may be kept, logged or answered.
ID_TOKEN = "made-up-header.made-up-id-token.made-up-signature"
FLOW_SECRET = "made-up-flow-secret"
TWITCH_NAME = "fakechan98"


def form(request: httpx.Request) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(request.content.decode()).items()}


class Clock:
    def __init__(self, at: datetime = NOW) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at

    def tick(self, **kw: float) -> None:
        self.at += timedelta(**kw)


class Fake:
    """The three providers' endpoints. Each test changes the answers it needs, and ``seen`` keeps
    every request in order."""

    def __init__(self) -> None:
        self.seen: list[httpx.Request] = []
        self.device_answers = ["authorization_pending", "slow_down", "ok"]
        self.live_tokens = {"made-up-access-1"}
        self.validate_client = TWITCH_ID
        self.refresh_answer: int | dict = 200
        self.on_refresh = lambda: None  # another process acting just before Twitch answers
        self.follow_pages = [
            (["fakechan01", "fakechan02", "fakechan03"], "made-up-cursor"),
            (["fakechan03", "FakeChan04", "not a login!"], None),
        ]
        self.kick_slug: str | None = "fakechan05"
        self.sp_polls = ["pending", "approved"]
        self.sp_start_status = 201
        self.sp_error: str | None = None
        self.sp_live = {"made-up-sp-token"}  # device tokens StreamPulse still takes
        self.sp_check: int | str | None = None  # an outage on the check: a status, or "down"
        self.on_sp_check = lambda: None  # another process acting just before StreamPulse answers
        self.tw_start: int | str | None = None  # a refusal at start: an error code, a status, or "down"
        self.tw_finish: int | str | None = None  # the same, at finish
        self.tw_redirect = sp_mod.TWITCH_RETURN  # where StreamPulse's brainchat surface sends Twitch back
        self.tw_flows: list[str] = []  # flows StreamPulse started, in order
        self.tw_spent: set[str] = set()

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        url = request.url
        where = f"{url.scheme}://{url.host}{url.path}"
        route = {
            ("POST", f"{twitch_mod.ID_BASE}/device"): self._device,
            ("POST", f"{twitch_mod.ID_BASE}/token"): self._twitch_token,
            ("GET", f"{twitch_mod.ID_BASE}/validate"): self._validate,
            ("POST", f"{twitch_mod.ID_BASE}/revoke"): lambda r: httpx.Response(200),
            ("GET", f"{twitch_mod.API_BASE}/channels/followed"): self._followed,
            ("POST", f"{BROKER}/kick/token"): self._kick_token,
            ("POST", kick_mod.TOKEN_URL): self._kick_token,
            ("POST", kick_mod.REVOKE_URL): lambda r: httpx.Response(200),
            ("GET", f"{kick_mod.API_BASE}/channels"): self._kick_channels,
            ("POST", f"{SP_API}/v1/account/device-links"): self._sp_start,
            ("POST", f"{SP_API}/v1/account/device-links/poll"): self._sp_poll,
            ("POST", f"{SP_API}/v1/account/devices/refresh"): self._sp_refresh,
            ("POST", f"{SP_API}/v1/account/devices/disconnect"): lambda r: httpx.Response(204),
            ("POST", f"{SP_API}{sp_mod.CHECK_PATH}"): self._sp_check,
            ("POST", f"{SP_API}{sp_mod.TWITCH_START_PATH}"): self._tw_start,
            ("POST", f"{SP_API}{sp_mod.TWITCH_FINISH_PATH}"): self._tw_finish,
        }.get((request.method, where))
        if route is None:
            return httpx.Response(404, json={"error": "no such made-up route"})
        return route(request)

    def requests_to(self, url: str) -> list[httpx.Request]:
        return [r for r in self.seen if str(r.url).startswith(url)]

    # --- Twitch ---

    def _device(self, request: httpx.Request) -> httpx.Response:
        f = form(request)
        assert f == {"client_id": TWITCH_ID, "scopes": "user:read:follows"}
        return httpx.Response(200, json={
            "device_code": "made-up-device", "user_code": "FAKECODE",
            "verification_uri": "https://www.twitch.tv/activate?public=true&device-code=FAKECODE",
            "expires_in": 1800, "interval": 5,
        })  # fmt: skip

    def _twitch_token(self, request: httpx.Request) -> httpx.Response:
        f = form(request)
        assert "client_secret" not in f  # a public client never sends one
        if f["grant_type"] == "refresh_token":
            self.on_refresh()
            if self.refresh_answer != 200:
                return httpx.Response(int(self.refresh_answer), json={"message": "Invalid refresh token"})
            self.live_tokens = {"made-up-access-2"}
            return httpx.Response(200, json={
                "access_token": "made-up-access-2", "refresh_token": "made-up-refresh-2",
                "expires_in": 14000, "scope": ["user:read:follows"], "token_type": "bearer",
            })  # fmt: skip
        assert f["grant_type"] == twitch_mod.DEVICE_GRANT and f["device_code"] == "made-up-device"
        answer = self.device_answers.pop(0)
        if answer != "ok":
            return httpx.Response(400, json={"status": 400, "message": answer})
        return httpx.Response(200, json={
            "access_token": "made-up-access-1", "refresh_token": "made-up-refresh-1",
            "expires_in": 14000, "scope": ["user:read:follows"], "token_type": "bearer",
        })  # fmt: skip

    def _validate(self, request: httpx.Request) -> httpx.Response:
        token = request.headers["authorization"].removeprefix("OAuth ")
        if token not in self.live_tokens:
            return httpx.Response(401, json={"status": 401, "message": "invalid access token"})
        return httpx.Response(200, json={
            "client_id": self.validate_client, "login": "fakechan99", "user_id": VIEWER_ID,
            "scopes": ["user:read:follows"], "expires_in": 5000,
        })  # fmt: skip

    def _followed(self, request: httpx.Request) -> httpx.Response:
        token = request.headers["authorization"].removeprefix("Bearer ")
        if token not in self.live_tokens:
            return httpx.Response(401)
        assert request.headers["client-id"] == TWITCH_ID
        assert request.url.params["user_id"] == VIEWER_ID and request.url.params["first"] == "100"
        page = 1 if request.url.params.get("after") == "made-up-cursor" else 0
        logins, cursor = self.follow_pages[page]
        return httpx.Response(200, json={
            "total": 5,
            "data": [{"broadcaster_id": "1", "broadcaster_login": x, "broadcaster_name": x,
                      "followed_at": "2026-01-01T00:00:00Z"} for x in logins],
            "pagination": {"cursor": cursor} if cursor else {},
        })  # fmt: skip

    # --- Kick ---

    def _kick_token(self, request: httpx.Request) -> httpx.Response:
        f = form(request)
        if f["grant_type"] == "refresh_token":
            return httpx.Response(200, json={
                "access_token": "made-up-kick-access", "refresh_token": "made-up-kick-refresh",
                "expires_in": 3600, "scope": "channel:read",
            })  # fmt: skip
        assert f["code"] == "made-up-kick-code" and f["redirect_uri"] == kick_mod.REDIRECT_URI
        assert f["client_id"] == KICK_ID and len(f["code_verifier"]) >= 43
        return httpx.Response(200, json={
            "access_token": "made-up-kick-access", "refresh_token": "made-up-kick-refresh",
            "expires_in": 3600, "scope": "channel:read", "token_type": "Bearer",
        })  # fmt: skip

    def _kick_channels(self, request: httpx.Request) -> httpx.Response:
        if request.headers["authorization"] != "Bearer made-up-kick-access":
            return httpx.Response(401)
        rows = [{"slug": self.kick_slug, "broadcaster_user_id": 1}] if self.kick_slug else []
        return httpx.Response(200, json={"data": rows, "message": "OK"})

    # --- StreamPulse ---

    def _sp_start(self, request: httpx.Request) -> httpx.Response:
        assert request.read() and b"BrainChat on this PC" in request.content
        if self.sp_start_status != 201:
            return httpx.Response(self.sp_start_status, json={"error": self.sp_error or "nope"})
        return httpx.Response(201, json={
            "pollingSecret": "made-up-polling", "code": "ABCDE-F0123",
            "expiresAt": "2026-12-06T12:15:00Z", "intervalSeconds": 5,
        })  # fmt: skip

    def _sp_poll(self, request: httpx.Request) -> httpx.Response:
        if self.sp_error:
            return httpx.Response(403, json={"error": self.sp_error})
        state = self.sp_polls.pop(0)
        if state != "approved":
            return httpx.Response(200, json={"state": state})
        return httpx.Response(200, json={
            "state": "approved", "token": "made-up-sp-token", "refreshToken": "made-up-sp-refresh",
            "expiresAt": "2026-12-06T13:00:00Z", "refreshExpiresAt": "2027-01-05T12:00:00Z",
            "deviceId": "made-up-device-id", "accountId": "made-up-account-id",
        })  # fmt: skip

    def _sp_refresh(self, request: httpx.Request) -> httpx.Response:
        self.sp_live = {"made-up-sp-token-2"}  # a refresh replaces the device token, as StreamPulse does
        return httpx.Response(200, json={
            "state": "approved", "token": "made-up-sp-token-2", "refreshToken": "made-up-sp-refresh-2",
            "expiresAt": "2027-01-05T12:00:00Z", "refreshExpiresAt": "2027-01-05T12:00:00Z",
        })  # fmt: skip

    def _sp_check(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["content-type"] == "application/json" and json.loads(request.content) == {}
        assert "cookie" not in request.headers
        self.on_sp_check()
        if self.sp_check == "down":
            raise httpx.ConnectError("made-up outage", request=request)
        if self.sp_check is not None:
            return httpx.Response(int(self.sp_check), json={"error": "request_unavailable"})
        if request.headers.get("authorization", "").removeprefix("Bearer ") not in self.sp_live:
            return httpx.Response(401, json={"error": "unauthorized"})
        return httpx.Response(200, json={"syncEnabled": False, "retentionDays": 30})


    # --- StreamPulse: Link with Twitch (its extension routes, on the brainchat surface) ---

    @staticmethod
    def _refusal(answer: int | str, request: httpx.Request) -> httpx.Response:
        if answer == "down":
            raise httpx.ConnectError("made-up outage", request=request)
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": "request_unavailable"} if answer >= 500 else {})
        status = {"flow_invalid_or_expired": 401, "token_invalid": 401, "pilot_only": 403, "link_required": 403}
        return httpx.Response(status.get(answer, 400), json={"error": answer})

    def _tw_start(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["content-type"] == "application/json"
        assert "authorization" not in request.headers and "cookie" not in request.headers
        assert "origin" not in request.headers  # a worker route: StreamPulse wants no Origin here
        # StreamPulse refuses unknown fields: exactly these, with its own purpose and mode values.
        assert json.loads(request.content) == {"surface": "brainchat", "purpose": "signin", "mode": "interactive"}
        if self.tw_start is not None:
            return self._refusal(self.tw_start, request)
        flow_id = f"{len(self.tw_flows) + 1:032x}"
        self.tw_flows.append(flow_id)
        query = urlencode({
            "client_id": "fakeclient02", "redirect_uri": self.tw_redirect, "response_type": "id_token",
            "scope": "openid", "nonce": "made-up-nonce", "state": flow_id,
            "claims": '{"id_token":{"preferred_username":null,"picture":null}}', "force_verify": "false",
        })  # fmt: skip
        return httpx.Response(201, json={
            "flowId": flow_id, "flowSecret": FLOW_SECRET, "authorizeUrl": f"{sp_mod.TWITCH_AUTHORIZE}?{query}",
            "expiresAt": "2026-12-06T12:03:00Z",
        })  # fmt: skip

    def _tw_finish(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert set(body) == {"flowId", "flowSecret", "idToken"} and "authorization" not in request.headers
        assert "origin" not in request.headers
        if self.tw_finish is not None:
            return self._refusal(self.tw_finish, request)
        if body["flowId"] not in self.tw_flows or body["flowId"] in self.tw_spent or body["flowSecret"] != FLOW_SECRET:
            return httpx.Response(401, json={"error": "flow_invalid_or_expired"})
        self.tw_spent.add(body["flowId"])  # spent whatever the token, as StreamPulse does
        if body["idToken"] != ID_TOKEN:
            return httpx.Response(401, json={"error": "token_invalid"})
        self.sp_live = {"made-up-sp-tw-token"}
        return httpx.Response(200, json={
            "state": "approved", "deviceId": "made-up-device-id", "accountId": "made-up-account-id",
            "token": "made-up-sp-tw-token", "refreshToken": "made-up-sp-tw-refresh",
            "expiresAt": "2027-01-05T12:00:00Z", "refreshExpiresAt": "2027-03-06T12:00:00Z",
            "created": False, "profile": {"displayName": TWITCH_NAME, "picture": "https://fake.test/p.png"},
        })  # fmt: skip


def accounts(store, fake: Fake, clock: Clock | None = None, *, kick: str | None = "broker", sp: bool = True) -> Accounts:
    """``Accounts`` over the made-up endpoints, tokens in memory. ``kick``: "broker", "secret" or None."""
    t = fake.transport()
    k = None
    if kick == "broker":
        k = kick_mod.Kick(KICK_ID, broker=BROKER, transport=t)
    elif kick == "secret":
        k = kick_mod.Kick(KICK_ID, secret="made-up-owner-secret", transport=t)
    return Accounts(
        store,
        clock or Clock(),
        tokens=MemoryTokens(),
        twitch=twitch_mod.Twitch(TWITCH_ID, transport=t),
        kick=k,
        streampulse=sp_mod.StreamPulse(SP_API, SP_SITE, transport=t) if sp else None,
    )


def challenge_of(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
