"""``chatbrain mention``: the first time a phrase shows up in a channel's chat, across every past
broadcast Twitch still has.

It reads chat straight from Twitch, oldest broadcast first, and stops at the first broadcast whose
chat holds the phrase. It opens no data folder and stores nothing. It prints counts, dates and a
link to that second of the VOD, never a chat line or a name.

A phrase matches whole words, any case, with punctuation, ``@`` and ``_`` read as spaces, and also
written as one word: ``lang scott`` matches "Lang Scott", "@LangScott", "lang_scott" and
"LANG SCOTT's", not "slang scotty".
"""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import httpx

from . import vod_export as ve
from .export_format import ExportRejected, parse_dt

_LIST_QUERY = (
    "query($login: String!, $after: Cursor) { user(login: $login) {"
    " videos(first: 100, after: $after, type: ARCHIVE, sort: TIME) {"
    " edges { cursor node { id createdAt lengthSeconds } } pageInfo { hasNextPage } } } }"
)
MAX_LIST_PAGES = 20  # 2,000 past broadcasts: far more than Twitch keeps for one channel
MAX_LINES = 5_000_000  # one part's chat lines, at most
PROGRESS_EVERY_S = 15.0  # a progress line at most this often while a broadcast is read
_NOT_WORD = re.compile(r"[\W_]+")


def words(text: str) -> list[str]:
    """``text`` as lower-case words: letters and digits only."""
    return _NOT_WORD.sub(" ", unicodedata.normalize("NFKC", text).casefold()).split()


def phrase_pattern(phrase: str) -> re.Pattern[str]:
    """A pattern for the phrase's words, run on ``" ".join(words(line))``."""
    ws = words(phrase)
    if not ws:
        raise ValueError("the phrase needs at least one letter or digit")
    alts = [" ".join(map(re.escape, ws))]
    if len(ws) > 1:
        alts.append(re.escape("".join(ws)))
    return re.compile(rf"(?:^| )(?:{'|'.join(alts)})s?(?= |$)")


@dataclass(frozen=True)
class Found:
    vod_id: str
    started_at: datetime | None
    offset_s: int  # the first matching line, seconds into the broadcast

    @property
    def at(self) -> datetime | None:
        return None if self.started_at is None else self.started_at + timedelta(seconds=self.offset_s)

    @property
    def link(self) -> str:
        h, rest = divmod(max(0, self.offset_s), 3600)
        m, s = divmod(rest, 60)
        return f"https://www.twitch.tv/videos/{self.vod_id}?t={h}h{m:02d}m{s:02d}s"


@dataclass
class Search:
    channel: str
    listed: list[ve.ChannelVod] = field(default_factory=list)  # oldest first
    read: int = 0
    lines: int = 0
    failed: list[ve.ChannelVod] = field(default_factory=list)  # chat Twitch would not give
    cut: list[ve.ChannelVod] = field(default_factory=list)  # chat read only in part
    found: Found | None = None


def list_vods(
    client: httpx.Client, channel: str, *, sleep: Callable[[float], None] = time.sleep
) -> list[ve.ChannelVod]:
    """Every past broadcast Twitch lists for ``channel``, 2 minutes or longer, oldest first."""
    login = str(channel or "").strip().lower()
    if not re.fullmatch(r"[a-z0-9_]{1,25}", login):
        raise ve.VodExportError("channel must be a Twitch channel name (letters, digits, _)")
    out: dict[str, ve.ChannelVod] = {}
    after: str | None = None
    for _ in range(MAX_LIST_PAGES):
        r = ve._post_gql(
            client,
            {"query": _LIST_QUERY, "variables": {"login": login, "after": after}},
            label="past broadcasts",
            sleep=sleep,
        )
        try:
            doc = r.json()
        except ValueError:
            raise ve.VodExportError("Twitch GQL past broadcasts returned invalid JSON") from None
        if not isinstance(doc, dict) or doc.get("errors"):
            raise ve.VodExportError("Twitch GQL past broadcasts returned an error")
        data = doc.get("data")
        user = data.get("user") if isinstance(data, dict) else None
        if user is None:
            raise ve.ChannelUnknown(f"Twitch has no channel {login}")
        videos = user.get("videos") if isinstance(user, dict) else None
        edges = videos.get("edges") if isinstance(videos, dict) else None
        if not isinstance(edges, list):
            raise ve.VodExportError("Twitch GQL past broadcasts returned an unexpected response shape")
        for edge in edges:
            node = edge.get("node") if isinstance(edge, dict) else None
            if not isinstance(node, dict):
                continue
            vid, length = str(node.get("id") or ""), node.get("lengthSeconds")
            if not (re.fullmatch(r"[0-9]{4,20}", vid) and type(length) is int and length >= 120):
                continue
            started: datetime | None = None
            if isinstance(node.get("createdAt"), str):
                try:
                    started = parse_dt(node["createdAt"], "video.createdAt")
                except ExportRejected:
                    started = None
            out.setdefault(vid, ve.ChannelVod(vid, started, length))
        page = videos.get("pageInfo") if isinstance(videos, dict) else None
        last = edges[-1] if edges and isinstance(edges[-1], dict) else {}
        after = last.get("cursor") if isinstance(last.get("cursor"), str) else None
        if not (isinstance(page, dict) and page.get("hasNextPage") and after):
            break
    return sorted(out.values(), key=lambda v: int(v.vod_id))  # Twitch's VOD IDs grow over time


def first_mention(
    channel: str,
    phrase: str,
    *,
    transport: httpx.BaseTransport | None = None,
    progress: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Search:
    """Read ``channel``'s past broadcasts oldest first until one's chat holds ``phrase``."""
    pattern = phrase_pattern(phrase)
    search = Search(channel=channel.strip().lower())
    with ve.make_gql_client(transport=transport) as client:
        search.listed = list_vods(client, search.channel, sleep=sleep)
    n = len(search.listed)
    progress(f"mention: Twitch has {n} past broadcast(s) of {search.channel}; reading oldest first")
    for i, vod in enumerate(search.listed, 1):
        label = f"{i}/{n} {_day(vod.started_at)}"
        lines, hit_ms, full = _read(
            vod, pattern, lambda: ve.make_gql_client(transport=transport), label, progress, sleep, clock
        )
        search.lines += lines
        if lines or full:
            search.read += 1
        if not full:
            (search.cut if lines else search.failed).append(vod)
        if hit_ms is not None:
            progress(f"mention: {label} match found, {lines:,} lines read")
            search.found = Found(vod.vod_id, vod.started_at, hit_ms // 1000)
            break
        progress(f"mention: {label} read, {lines:,} lines, no match" + ("" if full else " (not read in full)"))
    return search


class _Stop(Exception):
    """Raised from a page hook: the rest of this part isn't needed."""


@dataclass
class _Part:
    index: int
    start_s: int
    end_s: int | None
    reached_s: int
    hit_ms: int | None = None
    done: bool = False


def _read(
    vod: ve.ChannelVod,
    pattern: re.Pattern[str],
    new_client: Callable[[], httpx.Client],
    label: str,
    progress: Callable[[str], None],
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> tuple[int, int | None, bool]:
    """One broadcast's chat, read in up to ``FETCH_PARTS`` parts at once:
    ``(lines read, first match in ms, settled)``.

    A part stops at its own first match, and so does every part after a part with a match, so a
    match early in a long broadcast is found without reading the rest. ``settled`` is false when a
    part that could hold an earlier match (or, with no match, any part) could not be read.

    Smaller parts were tried on 9 Dec (10 minutes each, oldest first): Twitch pushed back harder,
    one part failed twice and the run was slower, so the parts stay the size the importer uses.
    """
    count = min(ve.FETCH_PARTS, max(1, vod.length_s // ve.PART_MIN_S))
    edges: list[int | None] = [vod.length_s * k // count for k in range(count)] + [None]
    parts = [_Part(k, edges[k] or 0, edges[k + 1], edges[k] or 0) for k in range(count)]
    lock = threading.Lock()
    seen: set[str] = set()
    last_note = [clock()]

    def needed(p: _Part) -> bool:
        return p.hit_ms is None and all(q.hit_ms is None for q in parts[: p.index])

    def hook(p: _Part) -> Callable[[Sequence[ve.RawComment]], None]:
        def on_page(rows: Sequence[ve.RawComment]) -> None:
            with lock:
                for r in rows:
                    seen.add(r.comment_id)
                    if p.hit_ms is None and pattern.search(" ".join(words(r.text))):
                        p.hit_ms = r.offset_ms
                p.reached_s = max(p.reached_s, rows[-1].offset_ms // 1000)
                if clock() - last_note[0] >= PROGRESS_EVERY_S:
                    last_note[0] = clock()
                    read_to = min((q.reached_s for q in parts if not q.done and needed(q)), default=vod.length_s)
                    progress(f"mention: {label} reading, {len(seen):,} lines so far,"
                             f" all chat read up to {_hms(read_to)} of {_hms(vod.length_s)}")
                if not needed(p):
                    raise _Stop

        return on_page

    def run(p: _Part) -> None:
        if not needed(p):
            return
        try:
            with new_client() as c:
                ve._fetch_vod_comments(
                    c, vod.vod_id, duration_s=vod.length_s, max_comments=MAX_LINES,
                    start_s=p.start_s, end_s=p.end_s, sleep=sleep, on_page=hook(p),
                )  # fmt: skip
        except _Stop:
            pass
        except ve.VodExportError:
            return
        p.done = True

    with ThreadPoolExecutor(max_workers=count) as pool:
        list(pool.map(run, parts))
    for p in parts:  # a part Twitch pushed back on is read again on its own
        if not p.done:
            run(p)
    hits = [p for p in parts if p.hit_ms is not None]
    if not hits:
        return len(seen), None, all(p.done for p in parts)
    first = hits[0]
    return len(seen), min(p.hit_ms for p in hits if p.hit_ms is not None), all(
        p.done for p in parts[: first.index]
    )


def report(search: Search, phrase: str) -> list[str]:
    """What the search found, as printable lines: dates, counts and a link only."""
    shown = " ".join(words(phrase))
    if not search.listed:
        return [f"mention: Twitch has no past broadcasts of {search.channel}, so there is nothing to search"]
    first, last = search.listed[0], search.listed[-1]
    out = [
        f"mention: read {search.read} of {len(search.listed)} past broadcast(s)"
        f" ({_day(first.started_at)} to {_day(last.started_at)}), {search.lines:,} chat lines"
    ]
    f = search.found
    if f is None:
        out.append(f'mention: "{shown}" is not in the chat of any broadcast read')
    else:
        when = f.at.strftime("%Y-%m-%d %H:%M UTC") if f.at else "an unknown time"
        out.append(f'mention: first "{shown}" in chat: {when}, {_hms(f.offset_s)} into the broadcast')
        out.append(f"mention: watch it at {f.link}")
        if f.vod_id == first.vod_id:
            out.append("mention: that is the oldest broadcast Twitch still has, so it may go back further")
    older = [v for v in search.failed + search.cut if f is None or int(v.vod_id) <= int(f.vod_id)]
    if older:
        days = ", ".join(sorted({_day(v.started_at) for v in older}))
        out.append(f"mention: {len(older)} broadcast(s) that could hold an earlier match were not read in full ({days});"
                   " run it again later to check them")
    out.append("mention: Twitch deletes old past broadcasts, so anything before "
               f"{_day(first.started_at)} can't be searched here")
    return out


def _day(t: datetime | None) -> str:
    return t.strftime("%Y-%m-%d") if t else "unknown date"


def _hms(s: int) -> str:
    h, rest = divmod(max(0, s), 3600)
    m, sec = divmod(rest, 60)
    return f"{h}:{m:02d}:{sec:02d}"
