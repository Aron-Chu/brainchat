"""Privacy-hardened Twitch VOD exporter: turns a public Twitch VOD (or local VOD chat JSON)
into a strict ``chatbrain-export/5`` file (``/2`` without the clip lookup) ready for ``chatbrain import``.

Security & privacy invariants (matching ``docs/export-format.md`` and ``AGENTS.md``):
- Only ``https://gql.twitch.tv`` is permitted for live VOD fetches, with ``trust_env=False``
  and ``follow_redirects=False``.
- Commenter IDs, logins, display names and Twitch comment IDs exist in memory only while an
  export is built and are NEVER written to disk, logs, or exceptions.
- A comment goes to at most one window (Moments first, then ordinary windows, each in anchor
  order), so overlapping windows never share a message and nothing downstream has to dedupe.
- Every window assigns fresh per-window speakers ``s1, s2, ...`` and message IDs ``m1, m2, ...``
  (zero-padded to the window's count, so text order is time order) in chronological order.
- Every line goes through scrub v2 (``scrub.py``): any ``@name`` in any script becomes ``@s<N>``
  (if that person posted in this window) or ``@user``; a bare login or display name of anyone in
  the export becomes ``s<N>`` or ``someone``; ``!so name`` and ``twitch.tv/...`` links go;
  emails, phone numbers and IP addresses become ``[email]``, ``[phone]``, ``[ip]``. Only the
  counts are reported.
- Every output passes ``export_format.dump_export`` (which runs ``parse_export`` on its
  own bytes), guaranteeing zero identity keys and 100% contract compliance.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import statistics
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from . import scrub
from .export_format import (
    ACTIVITY_BIN_S,
    EXPORT_FORMAT_V2,
    EXPORT_FORMAT_V4,
    EXPORT_FORMAT_V5,
    MAX_ACTIVITY_BINS,
    MAX_CHATTERS,
    MAX_CLIP_VIEWS,
    MAX_CLIPS,
    MAX_GAMES,
    MAX_TEXT_LIFETIME,
    MAX_TITLE_CHARS,
    MIN_MESSAGE_AGE,
    WINDOW_BEFORE,
    WINDOW_LENGTH,
    WINDOW_MS,
    Clip,
    Emote,
    Export,
    ExportRejected,
    GameSegment,
    Message,
    StreamActivity,
    Window,
    dump_export,
    parse_dt,
)

GQL_URL = "https://gql.twitch.tv/gql"
ALLOWED_GQL_HOSTS = frozenset({"gql.twitch.tv"})
_TRANSIENT_HTTP = frozenset({429, 500, 502, 503, 504})
SEVENTV_URL = "https://7tv.io/v3"
BTTV_URL = "https://api.betterttv.net/3/cached"
FFZ_URL = "https://api.frankerfacez.com/v1"
ALLOWED_EMOTE_HOSTS = frozenset({"7tv.io", "api.betterttv.net", "api.frankerfacez.com"})
DEFAULT_CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"
COMMENTS_SHA256 = "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a"

_VOD_ID_RE = re.compile(r"^[0-9]{4,20}$")
_OWNER_ID_RE = re.compile(r"^[0-9]{1,20}$")
_7TV_SET_ID_RE = re.compile(r"[A-Za-z0-9]{1,64}")
_VOD_URL_PATH_RE = re.compile(r"^/videos/([0-9]{4,20})(?:/.*)?$")
_TWITCH_HOSTS = frozenset({"twitch.tv", "www.twitch.tv", "m.twitch.tv"})
_CHANNEL_RE = re.compile(r"[a-z0-9_]{1,25}")
_LANGUAGE_RE = re.compile(r"[A-Za-z]{2,8}(-[A-Za-z0-9]{1,8})*")
_ID_SAFE_RE = re.compile(r"[^A-Za-z0-9._:-]+")

_META_QUERY = (
    "query($id: ID!) { video(id: $id) { id title createdAt lengthSeconds language game { name } owner { id login } } }"
)
# Viewer clips of one VOD: title, start offset and views only. Never the clip ID, slug or curator.
_CLIPS_QUERY = (
    "query($id: ID!, $after: Cursor) { video(id: $id) { clips(first: 100, after: $after) {"
    " edges { cursor node { title videoOffsetSeconds viewCount } } pageInfo { hasNextPage } } } }"
)
# The games played on one VOD: Twitch's GAME_CHANGE chapters (game, start, length) and the VOD's own
# game for one that never changed. Broadcaster metadata only.
_GAMES_QUERY = (
    "query($id: ID!) { video(id: $id) { lengthSeconds game { name displayName }"
    " moments(momentRequestType: VIDEO_CHAPTER_MARKERS, types: [GAME_CHANGE]) { edges { node {"
    " type positionMilliseconds durationMilliseconds description"
    " details { ... on GameChangeMomentDetails { game { name displayName } } } } } } } }"
)
# A channel's newest past broadcasts: IDs, start times and lengths only (``scale-run``, ``watch``).
_RECENT_QUERY = (
    "query($login: String!, $first: Int!) { user(login: $login) {"
    " videos(first: $first, type: ARCHIVE, sort: TIME) { edges { node { id createdAt lengthSeconds } } } } }"
)
RECENT_MAX = 50
MAX_COMMENTS = 1_000_000  # chat lines read per VOD: every line (the largest seen is about 250,000); 200,000 before 9 Dec 2026
_TRAILING_MENTION_RE = re.compile(r"@[A-Za-z0-9_]*$")
_COMMENTS_QUERY_OFFSET = (
    "query($videoID: ID!, $contentOffsetSeconds: Int) {"
    " video(id: $videoID) { comments(contentOffsetSeconds: $contentOffsetSeconds) {"
    " edges { cursor node { id contentOffsetSeconds commenter { id login displayName }"
    " message { fragments { text emote { emoteID } } } } }"
    " pageInfo { hasNextPage } } } }"
)
_COMMENTS_QUERY_CURSOR = (
    "query($videoID: ID!, $cursor: Cursor) {"
    " video(id: $videoID) { comments(after: $cursor) {"
    " edges { cursor node { id contentOffsetSeconds commenter { id login displayName }"
    " message { fragments { text emote { emoteID } } } } }"
    " pageInfo { hasNextPage } } } }"
)


class VodExportError(RuntimeError):
    """A Twitch VOD could not be fetched, parsed, or exported into BrainChat's contract."""


class VodGone(VodExportError):
    """Twitch answered that the VOD doesn't exist or isn't public (deleted, or made private)."""


class ChannelUnknown(VodExportError):
    """Twitch answered that no channel has this name."""


@dataclass(frozen=True)
class ChannelVod:
    """One past broadcast in a channel's list: no title, no chat."""

    vod_id: str
    started_at: datetime | None  # None when Twitch gave no usable createdAt
    length_s: int

    @property
    def ended_at(self) -> datetime | None:
        return None if self.started_at is None else self.started_at + timedelta(seconds=self.length_s)


@dataclass(frozen=True)
class VodMeta:
    vod_id: str
    channel: str
    title: str | None
    started_at: datetime
    duration_s: int
    language: str = "en"
    owner_id: str | None = None
    game: str | None = None


@dataclass(frozen=True)
class RawComment:
    """In-memory VOD chat message prior to per-window anonymization. Never serialized."""

    comment_id: str
    offset_ms: int
    commenter_key: str
    commenter_login: str | None
    text: str
    emotes: tuple[Emote, ...] = ()
    commenter_display: str | None = None


@dataclass(frozen=True)
class VodExportResult:
    vod_id: str
    channel: str
    duration_s: int
    comments_read: int
    moments: int
    ordinary: int
    bins: int
    payload: bytes
    third_party_emotes: int = 0
    truncated: bool = False
    clips: int = 0
    scrubbed: scrub.Counts = dataclasses.field(default_factory=scrub.Counts)  # counts only
    games: int | None = None  # games-played parts exported; None when they weren't looked up


# --- Input parsing & GQL client -----------------------------------------------------------------


def parse_vod_id(spec: str) -> str:
    """Parse a Twitch VOD ID from plain digits or a ``https://www.twitch.tv/videos/<id>`` URL."""
    raw = (spec or "").strip()
    if _VOD_ID_RE.fullmatch(raw):
        return raw
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    if parts.scheme in ("http", "https") and host in _TWITCH_HOSTS:
        m = _VOD_URL_PATH_RE.fullmatch(parts.path)
        if m:
            return m.group(1)
    raise VodExportError("VOD must be a numeric Twitch VOD ID or https://www.twitch.tv/videos/<id> URL")


def _require_gql_url(url: str) -> str:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if (
        parts.scheme != "https"
        or host not in ALLOWED_GQL_HOSTS
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise VodExportError("Twitch GQL URL must be https://gql.twitch.tv/gql")
    return url


def make_gql_client(
    *,
    client_id: str | None = None,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 20.0,
) -> httpx.Client:
    """Build a hardened sync httpx.Client for Twitch GQL."""
    _require_gql_url(GQL_URL)
    cid = (client_id or os.environ.get("TWITCH_CLIENT_ID") or DEFAULT_CLIENT_ID).strip()
    return httpx.Client(
        base_url="https://gql.twitch.tv",
        headers={
            "Client-ID": cid,
            "Content-Type": "application/json",
            "User-Agent": "BrainChat/1.0",
        },
        transport=transport,
        timeout=httpx.Timeout(timeout_s),
        trust_env=False,
        follow_redirects=False,
    )


def _clean_channel(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    if not _CHANNEL_RE.fullmatch(val):
        raise VodExportError("VOD owner channel is missing or not a valid Twitch channel name")
    return val


def _clean_title(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = "".join(
        " " if (unicodedata.category(ch) == "Cc" or ch in "\u2028\u2029") else ch
        for ch in raw
    )
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return None
    return cleaned[:MAX_TITLE_CHARS].strip() or None


def _clean_language(raw: Any, fallback: str = "en") -> str:
    val = str(raw or "").strip()
    if val and _LANGUAGE_RE.fullmatch(val):
        return val
    return fallback


def _safe_id(raw: Any, prefix: str) -> str:
    cleaned = _ID_SAFE_RE.sub("-", str(raw or "").strip()).strip("-")
    if not cleaned:
        return f"{prefix}-0"
    if not cleaned[0].isalnum():
        cleaned = f"{prefix}-{cleaned}"
    return cleaned[:128]


def _display_name(raw: Any) -> str | None:
    """A commenter's display name, kept in memory only so scrub v2 can find it in chat."""
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _extract_fragments(msg_obj: dict[str, Any]) -> tuple[str, tuple[Emote, ...]]:
    frags = msg_obj.get("fragments")
    if isinstance(frags, list) and frags:
        parts: list[str] = []
        emotes: list[Emote] = []
        for frag in frags:
            if not isinstance(frag, dict):
                continue
            ft = frag.get("text")
            if isinstance(ft, str):
                parts.append(ft)
                em = frag.get("emote") or frag.get("emoticon")
                if isinstance(em, dict):
                    eid = em.get("emoteID") or em.get("emoticon_id") or em.get("id")
                    name = ft.strip()
                    if eid and name and not any(ch.isspace() for ch in name) and len(name) <= 100:
                        emotes.append(Emote(id=_safe_id(f"tw-{eid}", "tw"), name=name))
        text = "".join(parts)
        if text or emotes:
            return text, tuple(emotes)
    body = msg_obj.get("body")
    return (body if isinstance(body, str) else ""), ()


# --- Twitch GQL fetchers ------------------------------------------------------------------------


def _retry_delay_s(resp: httpx.Response | None, attempt: int, base_s: float) -> float:
    if resp is not None:
        ra = resp.headers.get("retry-after")
        if ra is not None:
            try:
                return min(5.0, max(0.0, float(ra.strip())))
            except ValueError:
                pass
    return min(5.0, max(0.0, base_s * (2**attempt)))


def _post_gql(
    client: httpx.Client,
    payload: dict[str, Any],
    *,
    label: str,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """POST to Twitch GQL with bounded retry/backoff on transient HTTP 429/5xx and transport errors."""
    last_exc: httpx.HTTPError | None = None
    last_resp: httpx.Response | None = None
    for attempt in range(max_retries + 1):
        try:
            r = client.post(GQL_URL, json=payload)
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = _retry_delay_s(None, attempt, retry_base_s)
                if delay > 0:
                    sleep(delay)
                continue
            raise VodExportError(f"Twitch GQL {label} request failed ({type(exc).__name__})") from None
        if r.status_code == 200:
            return r
        last_resp = r
        if r.status_code in _TRANSIENT_HTTP and attempt < max_retries:
            delay = _retry_delay_s(r, attempt, retry_base_s)
            if delay > 0:
                sleep(delay)
            continue
        if r.status_code in (401, 403):
            raise VodExportError(
                f"Twitch refused the {label} request (HTTP {r.status_code}); the VOD may be subscriber-only or restricted"
            )
        if r.status_code == 429:
            raise VodExportError(
                f"Twitch rate-limited the {label} request (HTTP 429); try again in a few minutes"
            )
        raise VodExportError(f"Twitch GQL {label} answered HTTP {r.status_code}")
    if last_resp is not None:
        if last_resp.status_code == 429:
            raise VodExportError(
                f"Twitch rate-limited the {label} request (HTTP 429); try again in a few minutes"
            )
        raise VodExportError(f"Twitch GQL {label} answered HTTP {last_resp.status_code}")
    raise VodExportError(f"Twitch GQL {label} request failed ({type(last_exc).__name__ if last_exc else 'error'})")


def fetch_vod_metadata(
    client: httpx.Client,
    vod_id: str,
    *,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> VodMeta:
    """Fetch public Twitch VOD metadata via GQL."""
    r = _post_gql(
        client,
        {"query": _META_QUERY, "variables": {"id": vod_id}},
        label="metadata",
        max_retries=max_retries,
        retry_base_s=retry_base_s,
        sleep=sleep,
    )
    try:
        doc = r.json()
    except ValueError:
        raise VodExportError("Twitch GQL metadata returned invalid JSON") from None
    if not isinstance(doc, dict):
        raise VodExportError("Twitch GQL metadata returned an unexpected response shape")
    if doc.get("errors"):
        raise VodExportError("Twitch GQL metadata returned an error")
    data = doc.get("data")
    if not isinstance(data, dict) or "video" not in data:
        raise VodExportError("Twitch GQL metadata returned an unexpected response shape")
    video = data.get("video")
    if not isinstance(video, dict):
        raise VodGone(f"Twitch VOD {vod_id} was not found or is not public")
    owner = video.get("owner") if isinstance(video.get("owner"), dict) else {}
    channel = _clean_channel(owner.get("login"))
    owner_id_raw = owner.get("id")
    owner_id = str(owner_id_raw).strip() if owner_id_raw is not None and str(owner_id_raw).strip() else None
    created_at = video.get("createdAt")
    if not isinstance(created_at, str):
        raise VodExportError(f"Twitch VOD {vod_id} has no createdAt timestamp")
    started_at = parse_dt(created_at, "video.createdAt")
    length_s = video.get("lengthSeconds")
    if type(length_s) is not int or length_s < 120:
        raise VodExportError(f"Twitch VOD {vod_id} is shorter than 120 seconds")
    game_obj = video.get("game")
    game_name = _clean_title(game_obj.get("name")) if isinstance(game_obj, dict) else _clean_title(game_obj)
    return VodMeta(
        vod_id=vod_id,
        channel=channel,
        title=_clean_title(video.get("title")),
        started_at=started_at,
        duration_s=length_s,
        language=_clean_language(video.get("language")),
        owner_id=owner_id,
        game=game_name,
    )


def fetch_channel_vods(
    client: httpx.Client,
    channel: str,
    n: int,
    *,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> list[ChannelVod]:
    """``channel``'s ``n`` newest past broadcasts (newest first), 2 minutes or longer.

    IDs, start times and lengths only: no title, no chat. Raises ``VodExportError`` for a bad
    name or a channel Twitch doesn't know.
    """
    login = str(channel or "").strip().lower()
    if not _CHANNEL_RE.fullmatch(login):
        raise VodExportError("channel must be a Twitch channel name (letters, digits, _)")
    if type(n) is not int or not 1 <= n <= RECENT_MAX:
        raise VodExportError(f"the number of recent VODs must be 1 to {RECENT_MAX}")
    r = _post_gql(
        client,
        {"query": _RECENT_QUERY, "variables": {"login": login, "first": n}},
        label="recent VODs",
        max_retries=max_retries,
        retry_base_s=retry_base_s,
        sleep=sleep,
    )
    try:
        doc = r.json()
    except ValueError:
        raise VodExportError("Twitch GQL recent VODs returned invalid JSON") from None
    if not isinstance(doc, dict) or doc.get("errors"):
        raise VodExportError("Twitch GQL recent VODs returned an error")
    data = doc.get("data")
    user = data.get("user") if isinstance(data, dict) else None
    if user is None:
        raise ChannelUnknown(f"Twitch has no channel {login}")
    videos = user.get("videos") if isinstance(user, dict) else None
    edges = videos.get("edges") if isinstance(videos, dict) else None
    if not isinstance(edges, list):
        raise VodExportError("Twitch GQL recent VODs returned an unexpected response shape")
    out: list[ChannelVod] = []
    for edge in edges:
        node = edge.get("node") if isinstance(edge, dict) else None
        if not isinstance(node, dict):
            continue
        vid = str(node.get("id") or "")
        length = node.get("lengthSeconds")
        if not (_VOD_ID_RE.match(vid) and type(length) is int and length >= 120) or any(v.vod_id == vid for v in out):
            continue
        started: datetime | None = None
        if isinstance(node.get("createdAt"), str):
            try:
                started = parse_dt(node["createdAt"], "video.createdAt")
            except ExportRejected:
                started = None
        out.append(ChannelVod(vid, started, length))
    return out[:n]


def fetch_recent_vods(client: httpx.Client, channel: str, n: int, **kw: Any) -> list[str]:
    """The IDs of ``channel``'s ``n`` newest past broadcasts (newest first), 2 minutes or longer."""
    return [v.vod_id for v in fetch_channel_vods(client, channel, n, **kw)]


def channel_vods(channel: str, n: int, *, transport: httpx.BaseTransport | None = None) -> list[ChannelVod]:
    """``fetch_channel_vods`` with its own short-lived Twitch GQL client."""
    with make_gql_client(transport=transport) as client:
        return fetch_channel_vods(client, channel, n)


def recent_vods(channel: str, n: int, *, transport: httpx.BaseTransport | None = None) -> list[str]:
    """``fetch_recent_vods`` with its own short-lived Twitch GQL client."""
    with make_gql_client(transport=transport) as client:
        return fetch_recent_vods(client, channel, n)


def _classify_gql_error(errors: Any) -> str:
    """Map Twitch GQL error messages to a fixed allowlisted tag (never echoing raw text)."""
    if not isinstance(errors, list):
        return "gql_error"
    msgs = " ".join(str(e.get("message", "")).lower() for e in errors if isinstance(e, dict))
    if "persistedquerynotfound" in msgs:
        return "PersistedQueryNotFound"
    if "integrity" in msgs:
        return "integrity"
    if "timeout" in msgs:
        return "service_timeout"
    if "service error" in msgs or "service unavailable" in msgs or "internal" in msgs:
        return "service_error"
    if "invalid" in msgs or "cannot query" in msgs or "syntax" in msgs:
        return "bad_request"
    return "gql_error"


def _is_integrity_error(errors: Any) -> bool:
    return _classify_gql_error(errors) == "integrity"


def _fetch_vod_comments(
    client: httpx.Client,
    vod_id: str,
    *,
    max_seconds: int | None = None,
    duration_s: int | None = None,
    max_comments: int = 200_000,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
    start_s: int = 0,
    end_s: int | None = None,
    on_page: Callable[[Sequence[RawComment]], None] | None = None,
) -> tuple[list[RawComment], bool]:
    """Paginate public Twitch VOD chat via ``VideoCommentsByOffsetOrCursor``, returning ``(comments, truncated)``.

    ``on_page`` gets each page's new lines as they arrive (``chatbrain mention`` shows progress
    with it, and stops a read early by raising from it).

    ``start_s`` and ``end_s`` fetch one part of the VOD: from that offset, up to but not
    including ``end_s``. The first page may hold a few lines from before ``start_s``.

    Twitch can answer "no more" (an empty page, or no next page) with hours of the VOD left,
    so that answer is checked by asking by offset from just after the last line; only an
    offset page with nothing new ends the fetch. A part that ends that way before ``end_s``
    raises ``VodExportError``, so the parts give way to one fetch from the start.

    Twitch also pushes back on a burst of requests (8 Dec: six parts at once) with empty pages,
    not an error, for about 10 seconds. So an empty page asked by offset more than
    ``EMPTY_NEAR_END_S`` before the end is asked again after each of ``EMPTY_WAIT_S`` before it
    counts as the end; without that, a whole VOD read as having no chat.
    """
    use_cursor = False
    cursor_disabled = False
    use_inline_query = False
    gql_retries = 0
    empty_offset_steps = 0
    empty_waits = 0  # waits on empty pages before the end, in a row
    cursor: str | None = None
    offset_s = start_s
    last_offset_s = start_s
    bounds = [x for x in (max_seconds, duration_s) if x is not None]
    limit_s: int | None = min(bounds) if bounds else None
    seen_ids: set[str] = set()
    seen_cursors: set[str] = set()
    comments: list[RawComment] = []
    truncated = False

    while len(comments) < max_comments:
        if not use_cursor and limit_s is not None and offset_s > limit_s:
            break
        if not use_cursor and end_s is not None and offset_s >= end_s:
            break
        variables: dict[str, Any] = {"videoID": vod_id}
        if use_cursor and cursor:
            variables["cursor"] = cursor
        else:
            variables["contentOffsetSeconds"] = offset_s
        if use_inline_query:
            req_body: dict[str, Any] = {
                "query": _COMMENTS_QUERY_CURSOR if (use_cursor and cursor) else _COMMENTS_QUERY_OFFSET,
                "variables": variables,
            }
        else:
            req_body = {
                "operationName": "VideoCommentsByOffsetOrCursor",
                "variables": variables,
                "extensions": {"persistedQuery": {"version": 1, "sha256Hash": COMMENTS_SHA256}},
            }
        r = _post_gql(
            client,
            req_body,
            label="comments",
            max_retries=max_retries,
            retry_base_s=retry_base_s,
            sleep=sleep,
        )
        try:
            doc = r.json()
        except ValueError:
            raise VodExportError("Twitch GQL comments returned invalid JSON") from None
        if not isinstance(doc, dict):
            raise VodExportError("Twitch GQL comments returned an unexpected response shape")
        errors = doc.get("errors")
        if errors:
            code = _classify_gql_error(errors)
            if code == "integrity":
                if use_cursor:
                    cursor_disabled = True
                    use_cursor = False
                    cursor = None
                    offset_s = max(offset_s + 1, last_offset_s + 1)
                    continue
                raise VodExportError(
                    "Twitch GQL refused VOD comments with an integrity error"
                    " (use --from-json with a local TwitchDownloaderCLI chat JSON)"
                )
            if code == "PersistedQueryNotFound" and not use_inline_query:
                use_inline_query = True
                continue
            if code in ("service_timeout", "service_error") and gql_retries < max_retries:
                delay = _retry_delay_s(None, gql_retries, retry_base_s)
                gql_retries += 1
                if delay > 0:
                    sleep(delay)
                continue
            raise VodExportError(f"Twitch GQL returned an error while fetching VOD comments ({code})")
        gql_retries = 0

        data = doc.get("data")
        video = data.get("video") if isinstance(data, dict) else None
        cobj = video.get("comments") if isinstance(video, dict) else None
        edges = cobj.get("edges") if isinstance(cobj, dict) else None
        if not isinstance(edges, list):
            raise VodExportError("Twitch GQL comments returned an unexpected response shape")
        if not edges:
            if use_cursor:  # check "no more" by offset from just after the last line
                use_cursor, cursor = False, None
                offset_s = max(offset_s + 1, last_offset_s + 1)
                continue
            stop_s = end_s if end_s is not None else limit_s
            if stop_s is not None and offset_s < stop_s - EMPTY_NEAR_END_S and empty_waits < len(EMPTY_WAIT_S):
                sleep(EMPTY_WAIT_S[empty_waits])  # Twitch's push-back on a burst: empty pages for a few seconds
                empty_waits += 1
                continue
            if end_s is not None:
                raise VodExportError("Twitch GQL comments stopped before the end of a part")
            break

        empty_waits = 0
        page_cursor: str | None = None
        stop_by_time = False
        hit_cap = False
        saw_valid_node = False
        added_on_page = 0
        page_max_offset_s = -1
        for idx, edge in enumerate(edges):
            if not isinstance(edge, dict):
                continue
            if isinstance(edge.get("cursor"), str) and edge["cursor"]:
                page_cursor = edge["cursor"]
            node = edge.get("node")
            if not isinstance(node, dict):
                continue
            cid = str(node.get("id") or "").strip()
            off = node.get("contentOffsetSeconds")
            if not cid or type(off) not in (int, float) or off < 0:
                continue
            saw_valid_node = True
            page_max_offset_s = max(page_max_offset_s, int(off))
            last_offset_s = max(last_offset_s, int(off))
            if (max_seconds is not None and off > max_seconds) or (end_s is not None and off >= end_s):
                stop_by_time = True
                break
            if cid in seen_ids:
                continue
            off_ms = int(round(float(off) * 1000.0))
            commenter = node.get("commenter") if isinstance(node.get("commenter"), dict) else {}
            clogin_raw = commenter.get("login")
            clogin = str(clogin_raw).strip().lower() if isinstance(clogin_raw, str) and clogin_raw.strip() else None
            ckey = str(commenter.get("id") or clogin or f"anon-{cid}")
            msg_obj = node.get("message") if isinstance(node.get("message"), dict) else {}
            text, emotes = _extract_fragments(msg_obj)
            seen_ids.add(cid)
            comments.append(
                RawComment(cid, off_ms, ckey, clogin, text, emotes, _display_name(commenter.get("displayName")))
            )
            added_on_page += 1
            if len(comments) >= max_comments:
                has_next_page = bool(((cobj or {}).get("pageInfo") or {}).get("hasNextPage"))
                if idx + 1 < len(edges) or has_next_page:
                    hit_cap = True
                break

        if not saw_valid_node:
            raise VodExportError("Twitch GQL comments returned an unexpected response shape (unreadable comment nodes)")
        if on_page is not None and added_on_page:
            on_page(comments[-added_on_page:])
        if stop_by_time:
            break
        if len(comments) >= max_comments:
            truncated = hit_cap
            break
        if added_on_page > 0:
            empty_offset_steps = 0
        has_next = bool(((cobj or {}).get("pageInfo") or {}).get("hasNextPage"))
        if not has_next:
            if use_cursor or added_on_page > 0:  # check "no more" by offset from just after the last line
                use_cursor, cursor = False, None
                offset_s = max(offset_s + 1, last_offset_s + 1)
                continue
            if end_s is not None:
                raise VodExportError("Twitch GQL comments stopped before the end of a part")
            break
        if not cursor_disabled and page_cursor:
            if page_cursor not in seen_cursors:
                seen_cursors.add(page_cursor)
                use_cursor = True
                cursor = page_cursor
            elif added_on_page == 0:
                raise VodExportError("Twitch GQL comments stopped halfway (pagination made no progress)")
            else:
                cursor_disabled = True
                use_cursor = False
                cursor = None
                offset_s = max(offset_s + 1, page_max_offset_s + 1)
        else:
            use_cursor = False
            cursor = None
            if added_on_page > 0:
                offset_s = max(offset_s + 1, page_max_offset_s + 1)
            else:
                jump = (5, 15, 30, 60)[min(empty_offset_steps, 3)]
                empty_offset_steps += 1
                offset_s = max(offset_s, page_max_offset_s) + jump
                if limit_s is not None and offset_s > limit_s:
                    break
                if empty_offset_steps > 12:
                    raise VodExportError("Twitch GQL comments stopped halfway (pagination made no progress)")

    return comments, truncated


def fetch_vod_comments(
    client: httpx.Client,
    vod_id: str,
    *,
    max_seconds: int | None = None,
    max_comments: int = MAX_COMMENTS,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> list[RawComment]:
    """Paginate public Twitch VOD chat via ``VideoCommentsByOffsetOrCursor``."""
    comments, _ = _fetch_vod_comments(
        client,
        vod_id,
        max_seconds=max_seconds,
        max_comments=max_comments,
        max_retries=max_retries,
        retry_base_s=retry_base_s,
        sleep=sleep,
    )
    return comments


EMPTY_WAIT_S = (3, 6, 12)  # seconds waited before asking an empty page again (Twitch's push-back lasts ~10 s)
EMPTY_NEAR_END_S = 120  # an empty page this close to the end (or a part's end) is the end
FETCH_PARTS = 6  # a long VOD's chat is fetched in up to this many parts at once
PART_MIN_S = 1800  # one part per 30 minutes of VOD


def _fetch_comments_in_parts(
    client: httpx.Client,
    new_client: Callable[[], httpx.Client],
    vod_id: str,
    *,
    max_seconds: int | None = None,
    duration_s: int | None = None,
    max_comments: int = MAX_COMMENTS,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
    parts: int = FETCH_PARTS,
) -> tuple[list[RawComment], bool]:
    """``_fetch_vod_comments``, with a long VOD split into parts fetched at the same time.

    Each part has its own client and stops where the next one starts; lines are merged in
    time order with repeats dropped, so the result is what one fetch from the start returns.
    A part that fails (Twitch can push back on requests at once) is fetched again on its own
    after the others; only if it fails again is the whole VOD fetched in one go with ``client``.
    """
    kw: dict[str, Any] = dict(
        max_seconds=max_seconds, duration_s=duration_s, max_comments=max_comments,
        max_retries=max_retries, retry_base_s=retry_base_s, sleep=sleep,
    )  # fmt: skip
    bounds = [x for x in (max_seconds, duration_s) if x is not None]
    limit_s = min(bounds) if bounds else None
    n = 1 if limit_s is None else min(parts, max(1, limit_s // PART_MIN_S))
    if n <= 1:
        return _fetch_vod_comments(client, vod_id, **kw)
    assert limit_s is not None
    edges = [limit_s * i // n for i in range(n)] + [None]

    def part(i: int) -> tuple[list[RawComment], bool]:
        with new_client() as c:
            return _fetch_vod_comments(c, vod_id, start_s=edges[i] or 0, end_s=edges[i + 1], **kw)

    def part_or_none(i: int) -> tuple[list[RawComment], bool] | None:
        try:
            return part(i)
        except VodExportError:
            return None

    with ThreadPoolExecutor(max_workers=n) as pool:
        tried = list(pool.map(part_or_none, range(n)))
    try:  # a part that failed is fetched again on its own, once the others are done
        got = [r if r is not None else part(i) for i, r in enumerate(tried)]
    except VodExportError:
        return _fetch_vod_comments(client, vod_id, **kw)
    seen: set[str] = set()
    merged: list[RawComment] = []
    for rows, _ in got:
        for row in rows:
            if row.comment_id not in seen:
                seen.add(row.comment_id)
                merged.append(row)
    merged.sort(key=lambda row: row.offset_ms)  # stable: Twitch's order within a second stays
    truncated = any(t for _, t in got) or len(merged) > max_comments
    return merged[:max_comments], truncated


# --- Offline JSON loader (TwitchDownloaderCLI / GQL dump) ---------------------------------------


def load_vod_json(path: Path) -> tuple[VodMeta, list[RawComment]]:
    """Load a local TwitchDownloaderCLI or GQL-shaped VOD JSON file into ``(VodMeta, comments)``."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise VodExportError(f"could not read VOD JSON ({type(exc).__name__})") from None
    if not isinstance(doc, dict):
        raise VodExportError("VOD JSON root must be an object")

    video = doc.get("video") if isinstance(doc.get("video"), dict) else {}
    streamer = doc.get("streamer") if isinstance(doc.get("streamer"), dict) else {}
    owner = video.get("owner") if isinstance(video.get("owner"), dict) else {}

    vod_id_raw = str(video.get("id") or doc.get("vod_id") or "").strip()
    if not _VOD_ID_RE.fullmatch(vod_id_raw):
        raise VodExportError("VOD JSON is missing a numeric video.id")
    channel = _clean_channel(streamer.get("login") or streamer.get("name") or owner.get("login") or doc.get("channel"))
    created_raw = video.get("created_at") or video.get("createdAt") or doc.get("started_at")
    if not isinstance(created_raw, str):
        raise VodExportError("VOD JSON is missing video.created_at")
    started_at = parse_dt(created_raw, "video.created_at")
    length_raw = video.get("length") or video.get("lengthSeconds") or doc.get("duration_s")
    if type(length_raw) not in (int, float) or int(length_raw) < 120:
        raise VodExportError("VOD JSON video.length must be at least 120 seconds")
    owner_id_raw = streamer.get("id") or streamer.get("_id") or owner.get("id")
    owner_id = str(owner_id_raw).strip() if owner_id_raw is not None and str(owner_id_raw).strip() else None
    raw_game = video.get("game") if "game" in video else doc.get("game")
    game_name = _clean_title(raw_game.get("name")) if isinstance(raw_game, dict) else _clean_title(raw_game)
    meta = VodMeta(
        vod_id=vod_id_raw,
        channel=channel,
        title=_clean_title(video.get("title") or doc.get("title")),
        started_at=started_at,
        duration_s=int(length_raw),
        language=_clean_language(video.get("language") or doc.get("language")),
        owner_id=owner_id,
        game=game_name,
    )

    raw_comments = doc.get("comments")
    if not isinstance(raw_comments, list):
        raise VodExportError("VOD JSON is missing comments list")

    seen: set[str] = set()
    comments: list[RawComment] = []
    for idx, row in enumerate(raw_comments):
        if not isinstance(row, dict):
            continue
        cid = str(row.get("_id") or row.get("id") or f"c{idx + 1}").strip()
        if not cid or cid in seen:
            continue
        off = row.get("content_offset_seconds")
        if off is None:
            off = row.get("contentOffsetSeconds")
        if type(off) not in (int, float) or off < 0:
            continue
        commenter = row.get("commenter") if isinstance(row.get("commenter"), dict) else {}
        clogin_raw = commenter.get("name") or commenter.get("login")
        clogin = str(clogin_raw).strip().lower() if isinstance(clogin_raw, str) and clogin_raw.strip() else None
        ckey = str(commenter.get("_id") or commenter.get("id") or clogin or f"anon-{cid}")
        msg_obj = row.get("message") if isinstance(row.get("message"), dict) else {}
        text, emotes = _extract_fragments(msg_obj)
        seen.add(cid)
        display = _display_name(commenter.get("display_name") or commenter.get("displayName"))
        comments.append(RawComment(cid, int(round(float(off) * 1000.0)), ckey, clogin, text, emotes, display))
    return meta, comments


# --- Viewer clip titles (format /3) -------------------------------------------------------------


def _clean_clip_title(raw: Any) -> str | None:
    """One line of at most ``MAX_TITLE_CHARS``, every ``@name`` (any script) as ``@user``, cut
    between words."""
    if not isinstance(raw, str):
        return None
    text = _users_only(raw)
    text = "".join(" " if (unicodedata.category(ch) == "Cc" or ch in "  ") else ch for ch in text)
    text = " ".join(text.split())
    if len(text) > MAX_TITLE_CHARS:
        cut = text[: MAX_TITLE_CHARS + 1]
        text = cut.rsplit(" ", 1)[0] if " " in cut else _TRAILING_MENTION_RE.sub("", cut[:MAX_TITLE_CHARS])
    return text.strip() or None


def _users_only(text: str) -> str:
    """Every ``@name`` in ``text``, in any script, as ``@user``."""
    out: list[str] = []
    pos = 0
    for at, end in scrub.handles(text):
        out.append(text[pos:at])
        out.append("@user")
        pos = end
    out.append(text[pos:])
    return "".join(out)


def fetch_vod_clips(
    client: httpx.Client,
    vod_id: str,
    *,
    duration_s: int,
    max_pages: int = 5,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[Clip, ...]:
    """Best-effort: the VOD's viewer clips inside ``[0, duration_s)``, most viewed first.

    Any refusal, error or odd page stops the walk and keeps what was read, so clips never fail
    an export. At most ``MAX_CLIPS``.
    """
    found: list[Clip] = []
    after: str | None = None
    for _ in range(max_pages):
        payload = {"query": _CLIPS_QUERY, "variables": {"id": vod_id, "after": after}}
        try:
            r = _post_gql(client, payload, label="clips", max_retries=max_retries, retry_base_s=retry_base_s, sleep=sleep)
            doc = r.json()
        except (VodExportError, ValueError):
            break
        video = (doc.get("data") or {}).get("video") if isinstance(doc, dict) and not doc.get("errors") else None
        clips = video.get("clips") if isinstance(video, dict) else None
        edges = clips.get("edges") if isinstance(clips, dict) else None
        if not isinstance(edges, list):
            break
        for edge in edges:
            node = edge.get("node") if isinstance(edge, dict) else None
            if not isinstance(node, dict):
                continue
            offset, views = node.get("videoOffsetSeconds"), node.get("viewCount")
            title = _clean_clip_title(node.get("title"))
            if type(offset) is not int or not 0 <= offset < duration_s or title is None:
                continue
            views = min(views, MAX_CLIP_VIEWS) if type(views) is int and views >= 0 else 0
            found.append(Clip(offset_s=offset, title=title, views=views))
        page_info = clips.get("pageInfo") if isinstance(clips, dict) else None
        last = edges[-1] if edges else None
        after = last.get("cursor") if isinstance(last, dict) else None
        if not (isinstance(page_info, dict) and page_info.get("hasNextPage") is True and isinstance(after, str) and after):
            break
    found.sort(key=lambda c: (-c.views, c.offset_s))
    return tuple(found[:MAX_CLIPS])


# --- Games played (format /5) ------------------------------------------------------------------


def _game_name(raw: Any) -> str | None:
    """A game's shown name (``displayName``, else ``name``), cleaned like a title."""
    if not isinstance(raw, dict):
        return None
    return _clean_title(raw.get("displayName")) or _clean_title(raw.get("name"))


def game_parts(raw: Sequence[tuple[int, int, str]], duration_s: int) -> tuple[GameSegment, ...]:
    """``(position_ms, length_ms, name)`` chapters as parts inside ``[0, duration_s)``: whole seconds,
    in time order, each cut where the next starts, one part per run of the same game, at most
    ``MAX_GAMES``. A part left with no length goes."""
    out: list[GameSegment] = []
    rows = sorted((p, n, name) for p, n, name in raw if p >= 0 and n > 0)
    for i, (pos_ms, len_ms, name) in enumerate(rows):
        start = pos_ms // 1000
        end = min(duration_s, -(-(pos_ms + len_ms) // 1000))  # round the end up to the second
        if i + 1 < len(rows):
            end = min(end, rows[i + 1][0] // 1000)
        if out:
            start = max(start, out[-1].end_s)
        if end <= start:
            continue
        if out and out[-1].name == name and out[-1].end_s == start:
            out[-1] = GameSegment(out[-1].offset_s, end - out[-1].offset_s, name)
        else:
            out.append(GameSegment(start, end - start, name))
    return tuple(out[:MAX_GAMES])


def fetch_vod_games(
    client: httpx.Client,
    vod_id: str,
    *,
    duration_s: int | None = None,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[GameSegment, ...] | None:
    """Best-effort: the games played on the VOD, inside ``[0, duration_s)`` (default: the VOD's length).

    One GQL request. A VOD whose game never changed has no chapters: it is one part, the whole VOD,
    on the VOD's game. Returns None when Twitch refused, errored or answered oddly (nobody knows),
    so the games never fail an export; ``()`` when the VOD has no game at all.
    """
    payload = {"query": _GAMES_QUERY, "variables": {"id": vod_id}}
    try:
        r = _post_gql(client, payload, label="games", max_retries=max_retries, retry_base_s=retry_base_s, sleep=sleep)
        doc = r.json()
    except (VodExportError, ValueError):
        return None
    video = (doc.get("data") or {}).get("video") if isinstance(doc, dict) and not doc.get("errors") else None
    if not isinstance(video, dict):
        return None
    length = video.get("lengthSeconds")
    span = duration_s if duration_s is not None else length
    if type(span) is not int or span < 1:
        return None
    moments = video.get("moments")
    edges = moments.get("edges") if isinstance(moments, dict) else None
    if not isinstance(edges, list):
        return None
    raw: list[tuple[int, int, str]] = []
    for edge in edges:
        node = edge.get("node") if isinstance(edge, dict) else None
        if not isinstance(node, dict) or node.get("type") != "GAME_CHANGE":
            continue
        pos, dur = node.get("positionMilliseconds"), node.get("durationMilliseconds")
        details = node.get("details") if isinstance(node.get("details"), dict) else {}
        name = _game_name(details.get("game")) or _clean_title(node.get("description"))
        if type(pos) is int and type(dur) is int and name:
            raw.append((pos, dur, name))
    if raw:
        return game_parts(raw, span)
    game = _game_name(video.get("game"))
    return (GameSegment(0, span, game),) if game else ()


# --- Third-party emote fetchers & tagging (7TV / BTTV / FFZ) ------------------------------------


def _clean_emote_name(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    name = raw.strip()
    if not name or len(name) > 100 or any(ch.isspace() for ch in name):
        return None
    return name


def _get_emote_json(client: httpx.Client, url: str) -> Any:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if (
        parts.scheme != "https"
        or host not in ALLOWED_EMOTE_HOSTS
        or parts.username is not None
        or parts.password is not None
        or parts.fragment
    ):
        return None
    try:
        r = client.get(url)
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    try:
        return r.json()
    except ValueError:
        return None


def _add_ffz_sets(doc: Any, out: dict[str, Emote]) -> None:
    if not isinstance(doc, dict):
        return
    sets = doc.get("sets")
    if not isinstance(sets, dict):
        return
    for s in sets.values():
        if not isinstance(s, dict):
            continue
        emoticons = s.get("emoticons")
        if not isinstance(emoticons, list):
            continue
        for item in emoticons:
            if not isinstance(item, dict):
                continue
            eid = item.get("id")
            name = _clean_emote_name(item.get("name"))
            if eid is not None and str(eid).strip() and name:
                out[name] = Emote(id=_safe_id(f"ffz-{eid}", "ffz"), name=name)


def _add_bttv_list(items: Any, out: dict[str, Emote]) -> None:
    if not isinstance(items, list):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        eid = item.get("id")
        name = _clean_emote_name(item.get("code"))
        if eid is not None and str(eid).strip() and name:
            out[name] = Emote(id=_safe_id(f"bttv-{eid}", "bttv"), name=name)


def _add_7tv_list(items: Any, out: dict[str, Emote]) -> None:
    if not isinstance(items, list):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        eid = item.get("id")
        name = _clean_emote_name(item.get("name"))
        if eid is not None and str(eid).strip() and name:
            out[name] = Emote(id=_safe_id(f"7tv-{eid}", "7tv"), name=name)


def fetch_third_party_emotes(
    owner_id: str | None,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Emote]:
    """Best-effort fetch of global + channel 7TV, BTTV, and FFZ emotes.

    Precedence (later overwrites earlier):
    FFZ global < BTTV global < 7TV global < FFZ channel < BTTV channel < 7TV channel.
    """
    out: dict[str, Emote] = {}
    oid = owner_id.strip() if isinstance(owner_id, str) and _OWNER_ID_RE.fullmatch(owner_id.strip()) else None
    with httpx.Client(
        headers={"User-Agent": "BrainChat/1.0"},
        transport=transport,
        timeout=httpx.Timeout(timeout_s),
        trust_env=False,
        follow_redirects=False,
    ) as client:
        # Global sets
        _add_ffz_sets(_get_emote_json(client, f"{FFZ_URL}/set/global"), out)
        _add_bttv_list(_get_emote_json(client, f"{BTTV_URL}/emotes/global"), out)
        stv_global = _get_emote_json(client, f"{SEVENTV_URL}/emote-sets/global")
        if isinstance(stv_global, dict):
            _add_7tv_list(stv_global.get("emotes"), out)

        # Channel sets (if broadcaster Twitch ID is known)
        if oid:
            _add_ffz_sets(_get_emote_json(client, f"{FFZ_URL}/room/id/{oid}"), out)
            bttv_chan = _get_emote_json(client, f"{BTTV_URL}/users/twitch/{oid}")
            if isinstance(bttv_chan, dict):
                _add_bttv_list(bttv_chan.get("channelEmotes"), out)
                _add_bttv_list(bttv_chan.get("sharedEmotes"), out)
            stv_chan = _get_emote_json(client, f"{SEVENTV_URL}/users/twitch/{oid}")
            if isinstance(stv_chan, dict):
                _add_7tv_list(_7tv_channel_emotes(client, stv_chan), out)
    return out


def _7tv_channel_emotes(client: httpx.Client, stv_chan: dict[str, Any]) -> Any:
    """The channel set's emotes: embedded when 7TV sends them, else fetched by ``emote_set_id``."""
    emote_set = stv_chan.get("emote_set")
    if isinstance(emote_set, dict) and isinstance(emote_set.get("emotes"), list):
        return emote_set["emotes"]
    set_id = stv_chan.get("emote_set_id")
    if set_id is None and isinstance(emote_set, dict):
        set_id = emote_set.get("id")
    if not isinstance(set_id, str) or not _7TV_SET_ID_RE.fullmatch(set_id):
        return None
    fetched = _get_emote_json(client, f"{SEVENTV_URL}/emote-sets/{set_id}")
    return fetched.get("emotes") if isinstance(fetched, dict) else None


def apply_third_party_emotes(
    comments: Sequence[RawComment],
    emote_map: dict[str, Emote],
) -> list[RawComment]:
    """Tag whitespace-separated third-party emote tokens in text order without duplicating native Twitch emotes."""
    if not emote_map:
        return list(comments)
    out: list[RawComment] = []
    for c in comments:
        tokens = c.text.split()
        if not tokens or not any(tok in emote_map for tok in tokens):
            out.append(c)
            continue
        native_by_name: dict[str, deque[Emote]] = {}
        for em in c.emotes:
            native_by_name.setdefault(em.name, deque()).append(em)
        merged: list[Emote] = []
        for tok in tokens:
            q = native_by_name.get(tok)
            if q:
                merged.append(q.popleft())
            elif tok in emote_map:
                merged.append(emote_map[tok])
        for q in native_by_name.values():
            while q:
                merged.append(q.popleft())
        out.append(dataclasses.replace(c, emotes=tuple(merged)))
    return out


# --- Activity curve, Moment detection & Ordinary selection --------------------------------------


def build_activity(meta: VodMeta, comments: Sequence[RawComment], *, duration_s: int) -> StreamActivity:
    """Count distinct posters per 10-second bin across ``[0, duration_s)``, and their emotes.

    Per bin: ``chatters``, the distinct posters; ``emote_people``, those of them with at least one
    emote in that bin (each poster once, however many emote lines); ``top_emotes``, the emote ID
    the most of them used, ties to the lowest ID, so the same chat always counts the same. Emotes
    are whatever ``c.emotes`` holds, so third-party ones count once ``apply_third_party_emotes``
    tagged them. The poster sets live only in memory, here; only counts and public emote IDs leave.
    """
    capped_s = min(duration_s, MAX_ACTIVITY_BINS * ACTIVITY_BIN_S)
    n_bins = max(1, math.ceil(capped_s / ACTIVITY_BIN_S))
    bins: list[set[str]] = [set() for _ in range(n_bins)]
    emote_bins: list[set[str]] = [set() for _ in range(n_bins)]
    used_by: list[dict[str, set[str]]] = [{} for _ in range(n_bins)]  # emote ID -> its posters
    names: dict[str, str] = {}  # emote ID -> its name, for the top emotes
    for c in comments:
        b = c.offset_ms // (ACTIVITY_BIN_S * 1000)
        if 0 <= b < n_bins:
            bins[b].add(c.commenter_key)
            if c.emotes:
                emote_bins[b].add(c.commenter_key)
                for e in c.emotes:
                    used_by[b].setdefault(e.id, set()).add(c.commenter_key)
                    names.setdefault(e.id, e.name)
    counts = tuple(min(len(s), MAX_CHATTERS) for s in bins)
    # A subset of the bin's posters, capped the same way, so never more than ``counts``.
    emote_people = tuple(min(len(s), MAX_CHATTERS) for s in emote_bins)
    tops = tuple(min(u, key=lambda k: (-len(u[k]), k)) if u else None for u in used_by)
    title = meta.title
    if meta.game:
        if not title:
            title = _clean_title(f"[{meta.game}]")
        elif meta.game.lower() not in title.lower():
            title = _clean_title(f"[{meta.game}] {title}")
    return StreamActivity(
        stream_id=f"twvod-{meta.vod_id}",
        channel=meta.channel,
        started_at=meta.started_at,
        ended_at=meta.started_at + timedelta(seconds=capped_s),
        title=title,
        bin_s=ACTIVITY_BIN_S,
        chatters=counts,
        emote_people=emote_people,
        top_emotes=tops,
        emote_names=tuple(Emote(id=k, name=names[k]) for k in sorted({t for t in tops if t is not None})),
    )


def detect_moments(
    chatters: Sequence[int | None],
    *,
    duration_s: int,
    max_moments: int = 20,
    min_posters: int = 5,
    min_gap_s: int = 180,
) -> list[int]:
    """Detect Moment anchor offsets (seconds from stream start) from 10 s distinct-poster bins."""
    if max_moments <= 0 or duration_s < 120 or not chatters:
        return []
    n = len(chatters)
    vals = [int(v or 0) for v in chatters]
    bursts: list[tuple[int, int]] = []  # (anchor_s, 30s_burst_sum)
    for i in range(n):
        anchor_s = i * ACTIVITY_BIN_S + (ACTIVITY_BIN_S // 2)
        if anchor_s < 30 or anchor_s > duration_s - 90:
            continue
        lo = max(0, i - 1)
        hi = min(n, i + 2)
        burst = sum(vals[lo:hi])
        bursts.append((anchor_s, burst))
    if not bursts:
        return []

    non_zero = [b for _, b in bursts if b > 0]
    if not non_zero:
        return []
    baseline = max(float(max(3, min_posters)), float(statistics.median(non_zero)))
    threshold = max(float(min_posters), 1.8 * baseline)

    # Local maxima (or plateaus)
    local_peaks: list[tuple[int, int]] = []
    for idx, (anchor_s, burst) in enumerate(bursts):
        left = bursts[idx - 1][1] if idx > 0 else -1
        right = bursts[idx + 1][1] if idx + 1 < len(bursts) else -1
        if burst >= left and burst >= right and burst >= min_posters:
            local_peaks.append((anchor_s, burst))

    primary = [p for p in local_peaks if p[1] >= threshold]
    pool = primary if len(primary) >= 3 else local_peaks
    pool.sort(key=lambda item: (-item[1], item[0]))

    picked: list[int] = []
    for anchor_s, _ in pool:
        if len(picked) >= max_moments:
            break
        if all(abs(anchor_s - other) >= min_gap_s for other in picked):
            picked.append(anchor_s)
    return sorted(picked)


def pick_ordinary(
    chatters: Sequence[int | None],
    moment_anchors_s: Sequence[int],
    *,
    duration_s: int,
    count: int = 5,
    min_dist_s: int = 300,
) -> list[int]:
    """Pick up to ``count`` calm ordinary anchors at least ``min_dist_s`` from every Moment."""
    if count <= 0 or duration_s < 120 or not chatters:
        return []
    eligible: list[int] = []
    for i, v in enumerate(chatters):
        anchor_s = i * ACTIVITY_BIN_S + (ACTIVITY_BIN_S // 2)
        if anchor_s < 30 or anchor_s > duration_s - 90:
            continue
        if (v or 0) <= 0:
            continue
        if all(abs(anchor_s - m) >= min_dist_s for m in moment_anchors_s):
            eligible.append(anchor_s)
    if not eligible:
        return []
    if len(eligible) <= count:
        spaced: list[int] = []
        for a in eligible:
            if all(abs(a - prev) >= 180 for prev in spaced):
                spaced.append(a)
        return spaced

    step = len(eligible) / count
    picked: list[int] = []
    for k in range(count):
        cand = eligible[min(len(eligible) - 1, int(k * step))]
        if all(abs(cand - prev) >= 180 for prev in picked):
            picked.append(cand)
    return sorted(picked)


def tile_ordinary(
    comments: Sequence[RawComment],
    moment_anchors_s: Sequence[int],
    *,
    duration_s: int,
) -> list[int]:
    """Tile every uncovered interval of ``[0, duration_s)`` that has chat with 2-minute ordinary windows.

    Each gap between Moment windows is tiled from its start. What is left at its end, shorter
    than 2 minutes, gets one more window ending where the gap ends (from 0 when the gap ends
    before 120 s): it overlaps the window before it, whose lines are already claimed, so it
    holds only the leftover's lines (9 Dec 2026; before, those lines were dropped).
    """
    if duration_s < 120 or not comments:
        return []
    occupied = sorted((max(0, m - 30), min(duration_s, m + 90)) for m in moment_anchors_s)
    gaps: list[tuple[int, int]] = []
    cur = 0
    for start_s, end_s in occupied:
        if start_s > cur:
            gaps.append((cur, start_s))
        cur = max(cur, end_s)
    if cur < duration_s:
        gaps.append((cur, duration_s))

    offsets_s = [c.offset_ms // 1000 for c in comments]
    has_msg_in_min = set(offsets_s)
    anchors: list[int] = []
    for g_start, g_end in gaps:
        pos = g_start
        while pos + 120 <= g_end:
            if any(sec in has_msg_in_min for sec in range(pos, pos + 120)):
                anchors.append(pos + 30)
            pos += 120
        if pos < g_end and any(sec in has_msg_in_min for sec in range(pos, g_end)):
            anchor = max(0, g_end - 120) + 30
            if anchor not in anchors:
                anchors.append(anchor)
    return anchors


# --- Strict anonymization & export builder ------------------------------------------------------


def _anonymize_window(
    meta: VodMeta,
    comments: Sequence[RawComment],
    *,
    kind: str,
    anchor_s: int,
    exported_at: datetime,
    text_expires_at: datetime,
    claimed: set[int],
    names: scrub.Names,
    counts: scrub.Counts,
) -> Window:
    """One window around ``anchor_s`` from the comments no earlier window took.

    Adds the comments it takes to ``claimed``. Speakers ``s<N>`` and message IDs ``m<N>`` are
    numbered from what this window holds, so neither links to any other window.
    """
    anchor_at = meta.started_at + timedelta(seconds=anchor_s)
    start_at = anchor_at - WINDOW_BEFORE
    end_at = start_at + WINDOW_LENGTH
    start_ms = (anchor_s - 30) * 1000
    newest_allowed = exported_at - MIN_MESSAGE_AGE

    in_win: list[tuple[int, int, RawComment]] = []
    for idx, c in enumerate(comments):
        rel_ms = c.offset_ms - start_ms
        if 0 <= rel_ms < WINDOW_MS and idx not in claimed:
            if start_at + timedelta(milliseconds=rel_ms) <= newest_allowed:
                in_win.append((rel_ms, idx, c))
    in_win.sort(key=lambda t: (t[0], t[2].comment_id))
    claimed.update(idx for _, idx, _ in in_win)

    speaker_map: dict[str, str] = {}
    speakers: dict[str, str] = {}  # each name key of someone who posted here -> their s<N>
    for _, _, c in in_win:
        if c.commenter_key not in speaker_map:
            speaker_map[c.commenter_key] = f"s{len(speaker_map) + 1}"
        for key in scrub.speaker_keys((c.commenter_login, c.commenter_display)):
            speakers.setdefault(key, speaker_map[c.commenter_key])

    width = len(str(len(in_win)))
    messages = tuple(
        Message(
            message_id=f"m{n:0{width}d}",
            rel_ms=rel_ms,
            speaker=speaker_map[c.commenter_key],
            text=scrub.scrub(c.text, names, speakers, counts),
            emotes=c.emotes,
        )
        for n, (rel_ms, _, c) in enumerate(in_win, start=1)
    )

    tag = "m" if kind == "moment" else "o"
    return Window(
        window_id=f"tw{meta.vod_id}-{tag}-{anchor_s:05d}",
        channel=meta.channel,
        stream_id=f"twvod-{meta.vod_id}",
        anchor_kind="moment" if kind == "moment" else "ordinary",
        anchor_at=anchor_at,
        start_at=start_at,
        end_at=end_at,
        language=meta.language,
        text_expires_at=text_expires_at,
        messages=messages,
    )


def _export_names(comments: Sequence[RawComment]) -> scrub.Names:
    """Every login and display name in the VOD's chat, minus emote names (``KEKW`` the emote
    stays even when a chatter is called kekw)."""
    return scrub.Names.build(
        (n for c in comments for n in (c.commenter_login, c.commenter_display)),
        skip={e.name for c in comments for e in c.emotes},
    )


def _validate_vod_window(
    meta: VodMeta,
    *,
    now: datetime,
    max_seconds: int | None = None,
) -> tuple[datetime, int, datetime]:
    """Validate VOD duration and age window; returns ``(exported_at, duration_s, ended_at)``."""
    if now.utcoffset() is None:
        raise VodExportError("now must be timezone-aware")
    exported_at = now.astimezone(timezone.utc)
    duration_s = min(meta.duration_s, max_seconds) if max_seconds else meta.duration_s
    duration_s = min(duration_s, MAX_ACTIVITY_BINS * ACTIVITY_BIN_S)
    if duration_s < 120:
        raise VodExportError("VOD duration must be at least 120 seconds")
    ended_at = meta.started_at + timedelta(seconds=duration_s)
    if ended_at > exported_at - MIN_MESSAGE_AGE:
        raise VodExportError("VOD ended less than 1 hour ago; wait until moderation has landed")
    if ended_at + MAX_TEXT_LIFETIME <= exported_at:
        days = MAX_TEXT_LIFETIME.days
        raise VodExportError(f"VOD ended more than {days} days ago; BrainChat expires chat text after {days} days")
    return exported_at, duration_s, ended_at


def build_vod_export(
    meta: VodMeta,
    comments: Sequence[RawComment],
    *,
    now: datetime,
    max_moments: int = 20,
    ordinary: int = 5,
    max_seconds: int | None = None,
    min_posters: int = 5,
    language: str | None = None,
    third_party_emotes: int = 0,
    truncated: bool = False,
    full_chat: bool = True,
    clips: Sequence[Clip] | None = None,
    games: Sequence[GameSegment] | None = None,
) -> VodExportResult:
    """Build and strictly validate a ``chatbrain-export/5`` payload from VOD metadata & comments.

    With ``clips`` (even empty: they were looked up) the payload is ``chatbrain-export/4``: it
    carries them and the emote counts on the stream; with ``games`` too (even empty) it is ``/5``
    and carries the games played, cut to the exported span. ``clips`` None means nobody looked, so
    it stays ``/2``, with none of them: a ``/4`` with no clips would wipe the stream's stored ones
    on import.
    """
    if language is not None:
        meta = VodMeta(
            vod_id=meta.vod_id,
            channel=meta.channel,
            title=meta.title,
            started_at=meta.started_at,
            duration_s=meta.duration_s,
            language=_clean_language(language, meta.language),
            owner_id=meta.owner_id,
            game=meta.game,
        )
    exported_at, duration_s, ended_at = _validate_vod_window(meta, now=now, max_seconds=max_seconds)

    text_expires_at = min(ended_at + MAX_TEXT_LIFETIME, exported_at + MAX_TEXT_LIFETIME)
    activity = build_activity(meta, comments, duration_s=duration_s)
    moments = detect_moments(
        activity.chatters,
        duration_s=duration_s,
        max_moments=max_moments,
        min_posters=min_posters,
    )
    if full_chat:
        ordinary_anchors = tile_ordinary(comments, moments, duration_s=duration_s)
    else:
        ordinary_anchors = pick_ordinary(
            activity.chatters,
            moments,
            duration_s=duration_s,
            count=ordinary,
        )

    names = _export_names(comments)
    counts = scrub.Counts()
    claimed: set[int] = set()  # a comment goes to the first window that covers it: Moments first
    windows = [
        _anonymize_window(
            meta,
            comments,
            kind=kind,
            anchor_s=anchor_s,
            exported_at=exported_at,
            text_expires_at=text_expires_at,
            claimed=claimed,
            names=names,
            counts=counts,
        )
        for kind, anchors in (("moment", moments), ("ordinary", ordinary_anchors))
        for anchor_s in anchors
    ]

    kept_clips: tuple[Clip, ...] = ()
    if clips is not None:
        span_s = (activity.ended_at - activity.started_at).total_seconds()  # capped at 48 h, like the counts
        kept_clips = tuple(
            dataclasses.replace(c, title=title)
            for c in clips
            if 0 <= c.offset_s < span_s
            and (title := _clean_clip_title(scrub.scrub(c.title, names, {}, counts))) is not None
        )[:MAX_CLIPS]
        activity = dataclasses.replace(activity, clips=kept_clips)
        if games is not None:
            span_s = int((activity.ended_at - activity.started_at).total_seconds())
            parts = [(g.offset_s * 1000, g.length_s * 1000, g.name) for g in games]
            activity = dataclasses.replace(activity, games=game_parts(parts, span_s))
    else:
        activity = dataclasses.replace(activity, emote_people=None, top_emotes=None, emote_names=())
    fmt = EXPORT_FORMAT_V2 if clips is None else EXPORT_FORMAT_V4 if activity.games is None else EXPORT_FORMAT_V5
    exp = Export(
        format=fmt,
        exported_at=exported_at,
        source="vod",
        windows=tuple(windows),
        streams=(activity,),
    )
    payload = dump_export(exp)
    return VodExportResult(
        vod_id=meta.vod_id,
        channel=meta.channel,
        duration_s=duration_s,
        comments_read=len(comments),
        moments=len(moments),
        ordinary=len(ordinary_anchors),
        bins=len(activity.chatters),
        payload=payload,
        third_party_emotes=third_party_emotes,
        truncated=truncated,
        clips=len(kept_clips),
        scrubbed=counts,
        games=None if activity.games is None else len(activity.games),
    )


def export_vod(
    vod_spec: str | None = None,
    *,
    from_json: Path | None = None,
    now: datetime,
    max_moments: int = 20,
    ordinary: int = 5,
    max_seconds: int | None = None,
    max_comments: int = MAX_COMMENTS,
    min_posters: int = 5,
    language: str | None = None,
    transport: httpx.BaseTransport | None = None,
    third_party_emotes: bool | None = None,
    emote_transport: httpx.BaseTransport | None = None,
    max_retries: int = 3,
    retry_base_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
    full_chat: bool = True,
    viewer_clips: bool = True,
) -> VodExportResult:
    """Fetch a Twitch VOD (or load a local JSON dump) and return a validated export.

    A live fetch also reads the VOD's viewer clip titles and the games played (unless
    ``viewer_clips`` is False) and writes ``chatbrain-export/5``, with the emote counts (``/4`` when
    the games lookup failed); a local JSON dump writes ``/2``.
    """
    truncated = False
    clips: tuple[Clip, ...] | None = None
    games: tuple[GameSegment, ...] | None = None
    if from_json is not None:
        meta, comments = load_vod_json(from_json)
    elif vod_spec:
        vod_id = parse_vod_id(vod_spec)
        with make_gql_client(transport=transport) as client:
            meta = fetch_vod_metadata(
                client, vod_id, max_retries=max_retries, retry_base_s=retry_base_s, sleep=sleep
            )
            # Fail fast on VOD age/duration before fetching comments or third-party emotes.
            _, duration_s, _ = _validate_vod_window(meta, now=now, max_seconds=max_seconds)
            comments, truncated = _fetch_comments_in_parts(
                client,
                lambda: make_gql_client(transport=transport),
                vod_id,
                max_seconds=max_seconds,
                duration_s=duration_s,
                max_comments=max_comments,
                max_retries=max_retries,
                retry_base_s=retry_base_s,
                sleep=sleep,
            )
            if viewer_clips:
                clips = fetch_vod_clips(
                    client, vod_id, duration_s=duration_s, max_retries=max_retries, retry_base_s=retry_base_s, sleep=sleep
                )
                games = fetch_vod_games(
                    client, vod_id, duration_s=duration_s, max_retries=max_retries, retry_base_s=retry_base_s, sleep=sleep
                )
    else:
        raise VodExportError("Provide a Twitch VOD ID/URL or --from-json PATH")

    use_tp = (from_json is None) if third_party_emotes is None else third_party_emotes
    tp_count = 0
    if use_tp:
        emote_map = fetch_third_party_emotes(meta.owner_id, transport=emote_transport)
        comments = apply_third_party_emotes(comments, emote_map)
        tp_count = len(emote_map)

    return build_vod_export(
        meta,
        comments,
        now=now,
        max_moments=max_moments,
        ordinary=ordinary,
        max_seconds=max_seconds,
        min_posters=min_posters,
        language=language,
        third_party_emotes=tp_count,
        truncated=truncated,
        full_chat=full_chat,
        clips=clips,
        games=games,
    )
