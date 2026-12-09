"""StreamPulse's live channels by viewers, for ``chatbrain watch add --from-streampulse``.

One GET of StreamPulse's public hub (``/v1/public/hub``): no account, no token, no body. BrainChat
keeps only each live channel's login and viewer count from the reply. Chat never comes from
StreamPulse: ``watch run`` fetches each ended stream's chat from Twitch's VOD replay, as for any
channel added by name. ``CHATBRAIN_STREAMPULSE_API`` points it at another StreamPulse API origin
(a local stand-in, say); unset, it reads StreamPulse's own.
"""

from __future__ import annotations

import json
import os
import re

import httpx

from .accounts.streampulse import API_ENV, origin_ok

PUBLIC_API = "https://api.streampulse.stream"
HUB_PATH = "/v1/public/hub"
MAX_BYTES = 8_000_000  # the hub answers about 0.8 MB; anything far bigger is not it
TIMEOUT_S = 30.0
_LOGIN = re.compile(r"[a-z0-9_]{1,25}")


class StreamPulseUnavailable(Exception):
    """StreamPulse's channel list couldn't be read. The message names no channel."""


def api_origin() -> str:
    api = os.environ.get(API_ENV, "").strip() or PUBLIC_API
    if not origin_ok(api):
        raise StreamPulseUnavailable(f"{API_ENV} must be an https:// origin (or http:// on 127.0.0.1)")
    return api.rstrip("/")


def top_channels(n: int, *, transport: httpx.BaseTransport | None = None) -> tuple[list[str], int]:
    """The ``n`` live channels with the most viewers on StreamPulse now (ties by name), and how
    many live channels it listed."""
    if n < 1:
        raise ValueError("n must be 1 or more")
    url = f"{api_origin()}{HUB_PATH}"
    try:
        with httpx.Client(
            transport=transport, timeout=httpx.Timeout(TIMEOUT_S), follow_redirects=False,
            trust_env=transport is None, headers={"Accept": "application/json", "User-Agent": "chatbrain"},
        ) as client, client.stream("GET", url) as r:  # fmt: skip
            if r.status_code != 200:
                raise StreamPulseUnavailable(f"StreamPulse answered HTTP {r.status_code}")
            body = bytearray()
            for chunk in r.iter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    raise StreamPulseUnavailable("StreamPulse's reply was far larger than its channel list")
    except httpx.HTTPError as exc:
        raise StreamPulseUnavailable(f"StreamPulse couldn't be reached ({type(exc).__name__})") from None
    try:
        doc = json.loads(bytes(body))
    except (ValueError, RecursionError):
        raise StreamPulseUnavailable("StreamPulse's reply was not JSON") from None
    live = doc.get("liveChannels") if isinstance(doc, dict) else None
    if not isinstance(live, list):
        raise StreamPulseUnavailable("StreamPulse's reply had no live channel list")
    viewers: dict[str, int] = {}
    for item in live:
        if not isinstance(item, dict):
            continue
        login, v = item.get("login"), item.get("viewers")
        if not isinstance(login, str) or not isinstance(v, int) or isinstance(v, bool) or v < 0:
            continue
        login = login.strip().lower()
        if _LOGIN.fullmatch(login):
            viewers[login] = max(v, viewers.get(login, 0))
    if not viewers:
        raise StreamPulseUnavailable("StreamPulse listed no live channel")
    ranked = sorted(viewers, key=lambda c: (-viewers[c], c))
    return ranked[:n], len(viewers)
