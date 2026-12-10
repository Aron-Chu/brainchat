"""Channel pictures for Studio: each channel's public Twitch profile picture, by URL.

Studio draws a channel's picture where it would otherwise draw its initials. The page asks
Twitch's public GQL for the picture URLs of the channels it has (``users(logins:)``, the client ID
``vod_export`` uses, 100 logins a request) once when it starts and then hourly for channels it
hasn't asked about, and keeps the answers in memory only. Nothing else is sent: channel logins go
out, picture URLs come back. Made-up channels (``fakechan01``…) are never asked about, and a page
over made-up labels asks about none.

A URL is kept only when it is ``https://static-cdn.jtvnw.net/…``, the host Studio's
Content-Security-Policy allows for pictures (``studio.IMAGE_HOSTS``). A failed request leaves those
channels to the next hour.
"""

from __future__ import annotations

import re
import sys
import threading
from typing import Callable, Iterable
from urllib.parse import urlsplit

import httpx

from ..vod_export import DEFAULT_CLIENT_ID, GQL_URL

PICTURE_HOST = "static-cdn.jtvnw.net"
BATCH = 100  # logins per GQL request
TIMEOUT_S = 10.0
_QUERY = "query($logins: [String!]) { users(logins: $logins) { login profileImageURL(width: 70) } }"
_LOGIN = re.compile(r"[a-z0-9_]{1,25}")
_MADE_UP = re.compile(r"fakechan\d+")

Fetch = Callable[[list[str]], dict[str, str]]


def picture_url(raw: object) -> str | None:
    """``raw`` when it is an https URL on Twitch's picture host with no user, port or fragment."""
    if not isinstance(raw, str) or len(raw) > 512:
        return None
    try:
        p = urlsplit(raw)
        port = p.port
    except ValueError:
        return None
    if p.scheme != "https" or (p.hostname or "").lower() != PICTURE_HOST or p.username or p.password:
        return None
    if port is not None or p.fragment or not p.path.startswith("/"):
        return None
    return raw


def askable(channel: str) -> bool:
    """A real-looking Twitch login: lower-case letters, digits and ``_``, and not a made-up channel."""
    return bool(_LOGIN.fullmatch(channel)) and not _MADE_UP.fullmatch(channel)


def fetch_twitch(logins: list[str], client: httpx.Client | None = None) -> dict[str, str]:
    """Picture URLs by login from Twitch's public GQL; a login Twitch doesn't know is left out.

    Raises ``httpx.HTTPError`` (or ``ValueError`` on a reply that isn't JSON) for the caller to
    catch."""
    own = client is None
    c = client or httpx.Client(timeout=TIMEOUT_S, follow_redirects=False)
    out: dict[str, str] = {}
    try:
        for i in range(0, len(logins), BATCH):
            part = logins[i : i + BATCH]
            r = c.post(
                GQL_URL,
                json={"query": _QUERY, "variables": {"logins": part}},
                headers={"Client-Id": DEFAULT_CLIENT_ID},
            )
            r.raise_for_status()
            users = ((r.json() or {}).get("data") or {}).get("users") or []
            for u in users:
                if not isinstance(u, dict):
                    continue
                login, url = u.get("login"), picture_url(u.get("profileImageURL"))
                if isinstance(login, str) and login in part and url is not None:
                    out[login] = url
    finally:
        if own:
            c.close()
    return out


class Pictures:
    """The channel picture URLs the page knows, filled by ``refresh`` (``fetch`` None: never)."""

    def __init__(self, fetch: Fetch | None = None) -> None:
        self.fetch = fetch
        self._urls: dict[str, str] = {}
        self._asked: set[str] = set()
        self._lock = threading.Lock()

    def get(self, channel: str) -> str | None:
        with self._lock:
            return self._urls.get(channel)

    def known(self) -> int:
        """How many pictures are known; it only grows, so a cached reply can tell it is stale."""
        with self._lock:
            return len(self._urls)

    def refresh(self, channels: Iterable[str]) -> int:
        """Ask about the channels not asked about yet; return how many pictures were added."""
        if self.fetch is None:
            return 0
        with self._lock:
            todo = sorted({c for c in channels if askable(c)} - self._asked)
        if not todo:
            return 0
        try:
            got = self.fetch(todo)
        except Exception as e:  # keep serving with initials; the next hour asks again
            print(f"page: channel pictures failed ({type(e).__name__})", file=sys.stderr)
            return 0
        with self._lock:
            self._asked.update(todo)
            added = {c: u for c, u in got.items() if c in todo and picture_url(u) is not None}
            self._urls.update(added)
        return len(added)
