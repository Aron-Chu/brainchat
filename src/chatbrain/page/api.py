"""The page's JSON routes for the Studio front end: one read of the streams, and one ask.

Studio (the design lab's React page) can draw its timeline and answer from this engine instead of
its fixtures. Both routes sit on the same server as the page (``127.0.0.1:14612``, the same Host
check and the same guard against posts from another site). The world routes return counts and
labels, and while a Moment's text is kept a few of its chat lines (speakers as ``s1``…, below); the
ask route also returns the written answer, which can quote chat (speakers as ``s1``…):

- ``GET /api/v1/world``: every stream with its people-chatting counts per 10 s (``null`` where a
  bin was not recorded; no list at all when the counts are missing or expired), its emote counts
  per 10 s when it has them (format /4: ``emote_bins``, how many of those people used an emote,
  and ``top_emotes``, the emote ID the most of them used; both ``null`` where ``bins`` is, both
  ``null`` as a whole for a stream without emote counts) and its Moments (window ID, number,
  offsets from the stream's start, peak, the shown labels and message count);
- ``GET /api/v1/world/index``: what Studio's first screen needs, the same reply without each
  stream's counts and Moments (``people`` and ``moments`` left out, ``moment_count`` in their place),
  plus ``accounts``, whether the sign-in routes are on, so Studio asks for them only then;
- ``GET /api/v1/world/streams?ids=<id>,<id>…``: those streams whole, as ``/api/v1/world`` has them,
  with the ``emotes`` they name (every stream when ``ids`` is left out). Studio reads the stream it
  opens on, and others only when it shows them. With ``lines=0`` the Moments come without their
  chat lines (``"lines": false`` in the reply): Home and the Moments drawer read many streams and
  show few lines, and the lines are what a stream costs;
- ``GET /api/v1/world/previews?ids=<window_id>,…``: those Moments' chat lines as the World carries
  them (``text`` and ``lines``), at most ``MOMENT_IDS_MAX`` a read, for the few cards Home shows;
- ``POST /api/v1/ask``: a JSON body ``{"q", "thread_id"?, "window_id"?, "stream_id"?}`` runs and
  stores one ask exactly as ``POST /ask`` does (``ask.submit``) and returns the answer's line,
  result window IDs, counts and steps. Times in the line are times into the window's stream
  (``41:20``, ``1:02:30``), as Studio's timeline writes them; the page itself keeps clock times.
  An optional ``progress_key`` (8 to 64 letters, digits, ``-`` or ``_``, made up by Studio) names the ask
  for ``GET /api/v1/ask/progress?key=…``, which returns an agent run's step labels while it runs, so
  Studio can show them live as the page does. Studio's Stop aborts the request: an ask whose request
  goes away before its answer is stopped as the page's Stop does, model call and all.
  A text answer (first mention, count, search) carries
  ``hits``: every time it found, each with its stream, offset and link (``HIT_KEYS``), and what it
  searched (``reach``: which channels, how far back), so Studio reads times, links and what it
  says it checked from there and never from the sentence. With a model asking in agent mode the
  reply carries ``run`` (``_run``): whether the model answered or the keyword answer stands, why,
  which provider and model, how long, which tools and how much chat it read, in counts and codes.

Studio is served by this same server (``/studio``), so it shows chat as the page does, under the
same text expiry (C19): while a Moment's text shows, the world carries up to ``PREVIEW_LINES`` of
its chat lines nearest its anchor. ``GET /api/v1/moments/<window_id>/lines`` returns the first
``LINES_MAX`` lines by time, breaking ties by message ID, and the full count in ``total``.
A line carries the stream offset, per-window speaker (``s1``…), text and emote IDs.
Once the text expires both routes send no lines.
No message ID, login, display name or any value stable across windows is sent.

Emotes: each Moment carries its most-used emote IDs with counts (from its counts, kept after text
expires), each stream with emote counts its top emote per 10 s, and the world and the lines route
each carry ``emotes``, every emote ID they name with
its name and its picture on the provider's public CDN (``emote_url``; None for made-up and unknown
IDs). Each stream carries its channel's Twitch picture URL as ``avatar`` once the page has it
(``pictures``), else None. Studio's Content-Security-Policy allows pictures from those hosts only
(``studio.IMAGE_HOSTS``).

``stream_id`` on an ask names the stream Studio has on screen: when the question names no channel,
the ask is kept to that stream's channel (``ask.submit``'s ``channel``). ``streams`` in the reply
says which streams the result windows came from, so Studio can say when an answer covers another
stream than the one shown.

The World routes are built from kept parts (``WorldCache``) and sent gzipped to a client that
accepts it: the index from each stream's head, each stream when it is first asked for, each
Moment's chat lines when they are first asked for. So opening Studio costs the index and the one
stream shown, whatever the store holds; the whole World of the owner's real size is 6.2 MB of JSON,
its index 46 kB.
"""

from __future__ import annotations

import asyncio
import dataclasses
import gzip
import hashlib
import json
import math
import re
import threading
from datetime import datetime, timedelta
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from .. import providers
from ..export_format import StreamActivity, iso, parse_dt
from . import app as app_mod
from . import shown as shown_mod

API_VERSION = 1
BODY_MAX = 4096  # bytes: a question is at most 300 characters
ASK_KEYS = ("q", "thread_id", "window_id", "stream_id", "tagged_emotes", "progress_key", "from_s", "to_s")
_ASK_TEXT_KEYS = ("q", "thread_id", "window_id", "stream_id", "progress_key")
_PROGRESS_KEY = re.compile(r"[A-Za-z0-9_-]{8,64}")
PROGRESS_KEYS_MAX = 64  # the newest progress keys kept; an older key reads as not running
_EMOTE_PROVIDER_RANK = {"7TV": 0, "BTTV": 1, "FFZ": 2, "Twitch": 3, "Emote": 4}
PREVIEW_LINES = 6  # chat lines per Moment in the world: the ones nearest its anchor
LINES_MAX = 2000  # chat lines the lines route returns at most, from the window's start
MOMENT_EMOTES = 8  # a Moment's most-used emotes in the world
# Each provider's public CDN, by the emote ID's prefix (``vod_export``): the 2x picture.
_EMOTE_CDN = (
    ("tw-", "https://static-cdn.jtvnw.net/emoticons/v2/{}/default/dark/2.0"),
    ("7tv-", "https://cdn.7tv.app/emote/{}/2x.webp"),
    ("bttv-", "https://cdn.betterttv.net/emote/{}/2x.webp"),
    ("ffz-", "https://cdn.frankerfacez.com/emote/{}/2"),
)
_CDN_ID = re.compile(r"[A-Za-z0-9_]{1,80}")


def emote_provider(emote_id: str) -> str:
    """Map an emote_id prefix to its provider label."""
    # Synthetic examples keep the provider hint inside the fake- namespace.
    # Only the label uses this hint. emote_url never resolves synthetic IDs.
    eid = (emote_id or "").lower().removeprefix("fake-")
    if eid.startswith("7tv-"):
        return "7TV"
    if eid.startswith("bttv-"):
        return "BTTV"
    if eid.startswith("ffz-"):
        return "FFZ"
    if eid.startswith("tw-"):
        return "Twitch"
    return "Emote"


def emote_url(emote_id: str) -> str | None:
    """The emote's picture on its provider's public CDN, or None: made-up (``fake-…``) and
    unknown IDs, and any ID whose rest isn't plain letters, digits and ``_``."""
    eid = emote_id or ""
    for prefix, pattern in _EMOTE_CDN:
        if eid.lower().startswith(prefix):
            rest = eid[len(prefix) :]
            return pattern.format(rest) if _CDN_ID.fullmatch(rest) else None
    return None


def stream_emotes(
    page: app_mod.Page,
    *,
    stream_id: str | None = None,
    query: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """All stored emotes (7TV, BTTV, FFZ, Twitch, custom) with usage counts, for autocomplete & tagging."""
    cap = max(1, min(500, int(limit)))
    channel: str | None = None
    if stream_id is not None:
        found = next((s for s in page.streams(page.now()) if s.stream_id == stream_id), None)
        if found is None:
            return []
        channel = found.channel

    by_name: dict[str, dict[str, Any]] = {}
    with page.store.lock:
        if channel is not None:
            name_rows = page.store.conn.execute(
                "SELECT name, emote_id FROM emote_names WHERE channel = ?", (channel,)
            ).fetchall()
        else:
            name_rows = page.store.conn.execute("SELECT name, emote_id FROM emote_names").fetchall()

        for name, emote_id in name_rows:
            prov = emote_provider(str(emote_id))
            cur = by_name.get(name)
            if cur is None:
                by_name[name] = {"name": str(name), "provider": prov, "uses": 0, "windows": 0}
            elif _EMOTE_PROVIDER_RANK.get(prov, 99) < _EMOTE_PROVIDER_RANK.get(cur["provider"], 99):
                cur["provider"] = prov

        where_sql = "WHERE w.stream_id = ?" if stream_id is not None else ""
        params: tuple[Any, ...] = (stream_id,) if stream_id is not None else ()
        count_rows = page.store.conn.execute(
            f"SELECT n.name, SUM(e.value) AS uses, COUNT(DISTINCT w.window_id) AS windows"
            f" FROM windows w"
            f" JOIN features f ON f.window_id = w.window_id"
            f" JOIN json_each(f.json, '$.emote_counts') e"
            f" JOIN emote_names n ON n.emote_id = e.key AND n.channel = w.channel"
            f" {where_sql}"
            f" GROUP BY n.name",
            params,
        ).fetchall()
        for name, uses, wins in count_rows:
            cur = by_name.get(name)
            if cur is not None:
                cur["uses"] = int(uses or 0)
                cur["windows"] = int(wins or 0)

    items = list(by_name.values())
    q_clean = (query or "").strip().lower()
    if q_clean:
        prefix = [x for x in items if x["name"].lower().startswith(q_clean)]
        substr = [x for x in items if q_clean in x["name"].lower() and not x["name"].lower().startswith(q_clean)]
        prefix.sort(key=lambda x: (-x["uses"], x["name"].lower(), x["name"]))
        substr.sort(key=lambda x: (-x["uses"], x["name"].lower(), x["name"]))
        return (prefix + substr)[:cap]
    items.sort(key=lambda x: (-x["uses"], x["name"].lower(), x["name"]))
    return items[:cap]


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def world_rev(page: app_mod.Page) -> str:
    """A short tag that changes when the stored windows, labels, predictions, suggestions or counts
    (emote counts and games played included) change."""
    with page.store.lock:
        row = page.store.conn.execute(
            "SELECT (SELECT COUNT(*) FROM windows), (SELECT COALESCE(MAX(id), 0) FROM labels),"
            " (SELECT COUNT(*) FROM predictions), (SELECT COUNT(*) FROM suggestions WHERE error IS NULL),"
            " (SELECT COUNT(*) FROM stream_activity), (SELECT COUNT(*) FROM stream_activity_expired),"
            " (SELECT COUNT(*) FROM windows WHERE text_state = 'expired'),"
            # a re-export's newer counts, and a stream that gained (or lost) its emote counts
            " (SELECT MAX(imported_at) FROM stream_activity), (SELECT COUNT(emotes_json) FROM stream_activity),"
            # games played that `fill-games` stored after the import, which leaves imported_at as it was
            " (SELECT COUNT(games_json) FROM stream_activity)"
        ).fetchone()
    return hashlib.sha256(json.dumps(list(row)).encode()).hexdigest()[:12]


_LINES_SQL = (
    "SELECT ROW_NUMBER() OVER (ORDER BY rel_ms, message_id) AS i, rel_ms, speaker, text, emotes_json"
    " FROM messages WHERE window_id = ?"
)


class _Emotes:
    """The emote IDs a reply names, with each one's name and picture (the reply's ``emotes``)."""

    def __init__(self) -> None:
        self.out: dict[str, dict[str, Any]] = {}

    def add(self, emote_id: str, name: str) -> None:
        if emote_id not in self.out and name:
            self.out[emote_id] = {"name": name, "url": emote_url(emote_id)}


def _lines(rows: list[tuple], win: app_mod.Win, base: datetime, emotes: _Emotes) -> list[dict[str, Any]]:
    """Chat lines as Studio reads them, in time order: ``id`` (the window ID and the line's place in
    it), ``at_s`` (seconds into the stream), ``speaker``, ``text`` and ``emotes`` (IDs, once each)."""
    start_s = (win.start - base).total_seconds()
    out = []
    for i, rel_ms, speaker, text, emotes_json in sorted(rows):
        ids: list[str] = []
        try:
            used = json.loads(emotes_json)
        except ValueError:
            used = []
        for e in used if isinstance(used, list) else []:
            if not isinstance(e, dict) or not isinstance(e.get("id"), str) or not isinstance(e.get("name"), str):
                continue
            if e["id"] not in ids:
                ids.append(e["id"])
            emotes.add(e["id"], e["name"])
        out.append({
            "id": f"{win.window_id}#{i}", "at_s": round(start_s + rel_ms / 1000, 3),
            "speaker": speaker, "text": text, "emotes": ids,
        })  # fmt: skip
    return out


# Each Moment's ``PREVIEW_LINES`` lines nearest its anchor, for many Moments in one read: ``i`` is
# the line's place in its window, as in ``_LINES_SQL``, and ties go to the earlier line. Every line
# of the window is ranked, so the cost follows the lines in the windows asked for; only the chosen
# lines' text is read (ranking each line with its text took 1.7 times as long).
_PREVIEW_SQL = (
    "WITH a(window_id, anchor_ms) AS (SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?)),"
    " numbered AS (SELECT m.window_id, m.id, m.rel_ms, a.anchor_ms,"
    " ROW_NUMBER() OVER (PARTITION BY m.window_id ORDER BY m.rel_ms, m.message_id) AS i"
    " FROM a JOIN messages m ON m.window_id = a.window_id),"
    " near AS (SELECT window_id, id, i, ROW_NUMBER() OVER (PARTITION BY window_id ORDER BY ABS(rel_ms - anchor_ms), i) AS k"
    " FROM numbered)"
    " SELECT n.window_id, n.i, m.rel_ms, m.speaker, m.text, m.emotes_json FROM near n JOIN messages m ON m.id = n.id"
    " WHERE n.k <= ?"
)


def _previews(page: app_mod.Page, wins: list[app_mod.Win]) -> dict[str, list[tuple]]:
    """The preview rows of the Moment windows ``wins``, by window ID (one with no lines has none)."""
    want = [[w.window_id, (w.anchor - w.start).total_seconds() * 1000] for w in wins]
    if not want:
        return {}
    with page.store.lock:
        rows = page.store.conn.execute(_PREVIEW_SQL, (json.dumps(want), PREVIEW_LINES)).fetchall()
    out: dict[str, list[tuple]] = {}
    for window_id, *row in rows:
        out.setdefault(window_id, []).append(tuple(row))
    return out


def _top_emotes(m: app_mod.Moment, names: dict[str, str], emotes: _Emotes) -> list[dict[str, Any]]:
    """The Moment's most-used emotes with a known name, from its counts: ``[{id, count}]``."""
    counts = m.win.counts.get("emote_counts")
    if not isinstance(counts, dict):
        return []
    used = [(k, v) for k, v in counts.items() if isinstance(v, int) and v > 0 and names.get(k)]
    used.sort(key=lambda kv: (-kv[1], kv[0]))
    for k, _ in used[:MOMENT_EMOTES]:
        emotes.add(k, names[k])
    return [{"id": k, "count": v} for k, v in used[:MOMENT_EMOTES]]


def _emote_bins(act: StreamActivity, names: dict[str, str], emotes: _Emotes) -> dict[str, list[Any] | None]:
    """A stream's emote counts per 10 s (format /4), next to its ``bins``: ``emote_bins`` (people
    who used an emote) and ``top_emotes`` (the emote the most of them used, ``null`` when nobody
    did); both ``null`` where a bin was not recorded, and as a whole for a stream without them.

    ``top_emotes`` holds each bin's place in ``top_emote_ids`` (the stream's top emote IDs, sorted),
    not the ID: a long stream has thousands of bins and an ID is up to 80 characters. Each top emote
    goes into ``emotes`` with its name (the export's, else the channel's) and picture."""
    if act.emote_people is None or act.top_emotes is None:
        return {"emote_bins": None, "top_emotes": None, "top_emote_ids": None}
    known = {e.id: e.name for e in act.emote_names}
    ids = sorted({t for t in act.top_emotes if t is not None})
    for emote_id in ids:
        emotes.add(emote_id, known.get(emote_id) or names.get(emote_id, ""))
    at = {emote_id: i for i, emote_id in enumerate(ids)}
    return {
        "emote_bins": list(act.emote_people),
        "top_emotes": [None if t is None else at[t] for t in act.top_emotes],
        "top_emote_ids": ids,
    }


def _text_state(m: app_mod.Moment) -> str:
    """``shown`` while the text shows and the window has chat, ``expired`` after, ``none`` without chat."""
    if not m.visible:
        return "expired"
    return "shown" if m.chat else "none"


def _moment(m: app_mod.Moment, base: datetime) -> dict[str, Any]:
    def off(t: datetime) -> float:
        return round((t - base).total_seconds(), 3)

    def first(key: str) -> str | None:
        s = m.answers.get(key)
        return s.values[0] if s is not None and s.values else None

    doing = m.answers.get("doing")
    kind = doing.kind if doing is not None else "none"
    if kind == "model" and doing is not None and doing.source == shown_mod.SUGGESTION_SOURCE:
        kind = "suggestion"  # a stored answer from the teacher or ModelGateway (``suggest``), not a local model
    return {
        "window_id": m.win.window_id,
        "n": m.n,
        "from_s": off(m.win.start),
        "to_s": off(m.win.end),
        "anchor_s": off(m.win.anchor),
        "peak": m.peak,
        "peak_why": m.peak_why or None,
        "title": m.title,
        "doing": list(doing.values) if doing is not None else [],
        "doing_not_sure": list(doing.not_sure) if doing is not None and not doing.sure else [],
        "aimed_at": first("aimed_at"),
        "feeling": first("feeling"),
        "tone": first("tone"),
        # who said it: the owner's label, a local model's prediction, a stored model answer, or nothing
        "source": {"label": "owner_label", "model": "local_model", "suggestion": "model_suggestion"}.get(kind, "none"),
        "messages": m.win.count("n_messages") if "n_messages" in m.win.counts else None,
        "posters": m.win.count("distinct_posters") if "distinct_posters" in m.win.counts else None,
    }


def offset_text(seconds: float) -> str:
    """Seconds from a stream's start as Studio writes them: ``41:20``, or ``1:02:30`` past an hour."""
    s = max(0, math.floor(seconds + 0.5))  # JavaScript's Math.round, so a .5 rounds up as in Studio
    h, m, r = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02}:{r:02}" if h else f"{m}:{r:02}"


def _stream_clock(page: app_mod.Page) -> Callable[[Any], str]:
    """Writes a window's time as its offset into its stream, from the same start ``world`` uses
    (the counts' start, else the first window's)."""
    now = page.now()
    streams: dict[str, Any] = {}
    starts: dict[str, datetime | None] = {}

    def start(stream_id: str) -> datetime | None:
        if stream_id not in starts:
            if not streams:
                streams.update((s.stream_id, s) for s in page.streams(now))
            s = streams.get(stream_id)
            act = page.counts(stream_id, now)[1] if s is not None else None
            starts[stream_id] = act.started_at if act is not None else (s.start if s is not None else None)
        return starts[stream_id]

    def clock(win: Any) -> str:
        base = start(win.stream_id)
        return offset_text((win.anchor - base).total_seconds()) if base is not None else app_mod.clock_text(win.anchor)

    return clock


def _emote_names(page: app_mod.Page, channel: str) -> dict[str, str]:
    with page.store.lock:
        rows = page.store.conn.execute("SELECT emote_id, name FROM emote_names WHERE channel = ?", (channel,)).fetchall()
    return {str(k): str(v) for k, v in rows}


def stream_base(page: app_mod.Page, stream_id: str, now: datetime) -> datetime | None:
    """Where the stream's times count from, as ``world`` sets it: its counts' start, else its first
    window's; None for an unknown stream."""
    s = next((x for x in page.streams(now) if x.stream_id == stream_id), None)
    if s is None:
        return None
    act = page.counts(stream_id, now)[1]
    return act.started_at if act is not None else s.start


def moment_lines(page: app_mod.Page, window_id: str) -> dict[str, Any] | None:
    """The lines route's reply for one Moment, or None when no Moment has ``window_id``."""
    win = page.window(window_id)
    if win is None or win.kind != "moment":
        return None
    now = page.now()
    base = stream_base(page, win.stream_id, now)
    if base is None:
        return None
    emotes = _Emotes()
    lines: list[dict[str, Any]] = []
    total = 0
    if win.visible(now):
        with page.store.lock:
            total = page.store.conn.execute("SELECT COUNT(*) FROM messages WHERE window_id = ?", (window_id,)).fetchone()[0]
            rows = page.store.conn.execute(f"{_LINES_SQL} ORDER BY rel_ms, message_id LIMIT ?", (window_id, LINES_MAX)).fetchall()
        lines = _lines(rows, win, base, emotes)
    return {
        "version": API_VERSION,
        "window_id": window_id,
        "text": ("shown" if total > 1 else "none") if win.visible(now) else "expired",
        "total": total,
        "lines": lines,
        "emotes": emotes.out,
    }


def world(page: app_mod.Page) -> dict[str, Any]:
    """Every stream, newest first, with its counts and its Moments: labels, top emotes and, while
    the text shows, a few chat lines each (``GET /api/v1/world``, built once, not kept)."""
    return WorldCache().world(page)


@dataclasses.dataclass
class _Head:
    """One stream's fields every World reply carries (``row``: its counts and Moments still empty),
    and what building the rest needs."""

    stream: app_mod.Stream
    row: dict[str, Any]
    act: StreamActivity | None
    base: datetime


@dataclasses.dataclass
class _Part:
    """One stream as the World sends it, its Moments without their chat lines (``row``); the emotes
    ``row`` names; and its Moments whose text shows and has chat, the ones lines are read for."""

    row: dict[str, Any]
    emotes: dict[str, dict[str, Any]]
    base: datetime
    shown: dict[str, app_mod.Win]


WORLD_KEEP = timedelta(minutes=10)  # a kept World part is built again at least this often

# What the World reply reads beyond ``world_rev``: the models in use, the channels' emote names and
# the Moments' emote tallies.
_WORLD_KEY_SQL = (
    "SELECT (SELECT COUNT(*) FROM manifests), (SELECT COUNT(retired_at) FROM manifests),"
    " (SELECT COUNT(file_deleted_at) FROM manifests), (SELECT COUNT(*) FROM emote_names),"
    " (SELECT COUNT(*) FROM moment_emotes)"
)
# The next time a Moment's text or a stream's counts expire after ``now``: the reply changes then.
_WORLD_TURN_SQL = (
    "SELECT MIN(t) FROM (SELECT MIN(text_expires_at) AS t FROM windows"
    " WHERE text_state = 'present' AND text_expires_at > ?1"
    " UNION ALL SELECT MIN(expires_at) FROM stream_activity WHERE expires_at > ?1)"
)
_STREAM_MOMENTS_WHERE = "w.anchor_kind = 'moment' AND w.stream_id IN (SELECT value FROM json_each(?))"


INDEX_LEAVES = ("people", "moments")  # what the index leaves out of each stream: the bulk of the World
STREAM_IDS_MAX = 1000  # stream IDs one ``/api/v1/world/streams`` read takes at most
MOMENT_IDS_MAX = 500  # Moment IDs one ``/api/v1/world/previews`` read takes at most
GZIP_MIN = 1024  # bytes: a smaller reply goes as it is
GZIP_LEVEL = 6


def _dumps(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":")).encode(
        "utf-8"
    )  # as ``JSONResponse`` writes it


def _gzip(body: bytes) -> bytes | None:
    return gzip.compress(body, GZIP_LEVEL, mtime=0) if len(body) >= GZIP_MIN else None


def _json_bytes(request: Request, body: bytes, gz: bytes | None) -> Response:
    """``body`` as JSON, gzipped (``gz``) when the client accepts it."""
    headers = {"Vary": "Accept-Encoding"}
    if gz is not None and "gzip" in request.headers.get("accept-encoding", "").lower():
        return Response(gz, media_type="application/json", headers={**headers, "Content-Encoding": "gzip"})
    return Response(body, media_type="application/json", headers=headers)


class WorldCache:
    """The World, built in parts as they are asked for and kept while nothing they read has changed.

    Opening Studio costs the index and the stream it shows, however much the store holds: the index
    is every stream's head (no Moments, no chat lines); a stream's Moments are built when a reply
    names that stream, and kept per stream; a Moment's preview lines (the costly read: it ranks
    every line of the Moment's window) are read when a reply carries lines for it, and kept per
    Moment. ``streams(..., lines=False)`` sends streams without them (Home, the Moments drawer and
    the jump box read many streams and show few lines), and ``previews`` the lines of the Moments
    named. The whole World (``/api/v1/world``) is every part, built on demand.

    Every part is dropped together, as the whole reply was, when ``world_rev`` or the models, emote
    names, emote tallies or channel pictures change, when a Moment's text or a stream's counts
    expire, when the clock goes back, and at least every ``WORLD_KEEP``; parts are built at the
    time the kept ones started from, so they agree with each other and none shows expired text."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[Any, ...] | None = None
        self._since: datetime | None = None
        self._until: datetime | None = None
        self._reset()

    def _reset(self) -> None:
        self._plan: shown_mod.Plan | None = None
        self._heads: dict[str, _Head] | None = None
        self._parts: dict[str, _Part] = {}
        self._lines: dict[str, tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]] = {}
        self._index: dict[bool, tuple[bytes, bytes | None]] = {}
        self._full: tuple[bytes, bytes | None] | None = None
        self._names: dict[str, dict[str, str]] = {}
        self._usual: dict[str, float | None] = {}

    def _key_now(self, page: app_mod.Page) -> tuple[Any, ...]:
        with page.store.lock:
            extra = tuple(page.store.conn.execute(_WORLD_KEY_SQL).fetchone())
        return (world_rev(page), extra, page.pictures.known())

    def _fresh(self, page: app_mod.Page) -> None:
        """Drop every kept part unless they still hold (call with ``_lock`` held)."""
        now = page.now()
        key = self._key_now(page)
        if key == self._key and self._since is not None and self._until is not None:
            if self._since <= now < self._until:
                return
        with page.store.lock:
            turn = page.store.conn.execute(_WORLD_TURN_SQL, (iso(now),)).fetchone()[0]
        until = now + WORLD_KEEP
        if turn:
            until = min(until, parse_dt(turn, "expires_at"))
        self._key, self._since, self._until = key, now, until
        self._reset()

    # the parts (call each with ``_lock`` held, after ``_fresh``)

    def _now(self) -> datetime:
        assert self._since is not None
        return self._since

    def _head(self, page: app_mod.Page) -> dict[str, Any]:
        if self._plan is None:
            self._plan = page.plan()
        nr = page.narrator
        return {
            "version": API_VERSION,
            "rev": self._key[0] if self._key else world_rev(page),
            "made_up": self._plan.made_up,
            "model": nr is not None,
            "model_provider": getattr(nr, "provider", "ollama") if nr is not None else "none",
            "model_provider_label": _provider_label(nr),
            "model_name": nr.model if nr is not None else None,
        }

    def _stream_heads(self, page: app_mod.Page) -> dict[str, _Head]:
        """Every stream's head, newest first: one read of the streams, and of each one's counts."""
        if self._heads is None:
            now = self._now()
            heads: dict[str, _Head] = {}
            for s in page.streams(now):
                state, act = page.counts(s.stream_id, now)
                base = act.started_at if act is not None else s.start
                end = max(s.end, act.ended_at) if act is not None else s.end
                if act is not None and s.channel not in self._usual:
                    self._usual[s.channel] = page.usual(s.channel, now)
                row = {
                    "stream_id": s.stream_id,
                    "channel": s.channel,
                    "title": act.title if act is not None else None,
                    # the games Twitch had the stream under (export /5), in order; None: never looked up
                    "games": ([{"offset_s": g.offset_s, "length_s": g.length_s, "name": g.name} for g in act.games]
                              if act is not None and act.games is not None else None),  # fmt: skip
                    "started_at": iso(base),
                    "duration_s": round((end - base).total_seconds(), 3),
                    "bin_s": act.bin_s if act is not None else 10,
                    "counts": state,
                    "people": None,
                    "usual": self._usual[s.channel] if act is not None else None,
                    "avatar": page.pictures.get(s.channel),
                    "moments": [],
                }
                heads[s.stream_id] = _Head(s, row, act, base)
            self._heads = heads
        return self._heads

    def _channel_names(self, page: app_mod.Page, channel: str) -> dict[str, str]:
        if channel not in self._names:
            self._names[channel] = _emote_names(page, channel)
        return self._names[channel]

    def _parts_for(self, page: app_mod.Page, ids: list[str]) -> list[_Part]:
        """The parts of the streams ``ids`` (known streams only, in that order), building the missing
        ones together: one read of their Moments and one of their shown labels."""
        heads = self._stream_heads(page)
        todo = [i for i in dict.fromkeys(ids) if i in heads and i not in self._parts]
        if todo:
            now = self._now()
            if self._plan is None:
                self._plan = page.plan()
            wins_by: dict[str, list[app_mod.Win]] = {}
            for w in page._wins(_STREAM_MOMENTS_WHERE, (json.dumps(todo),)):
                wins_by.setdefault(w.stream_id, []).append(w)
            ms_by: dict[str, list[app_mod.Moment]] = {}
            for m in page.moments([w for i in todo for w in wins_by.get(i, [])], now, self._plan):
                ms_by.setdefault(m.win.stream_id, []).append(m)
            for i in todo:
                h = heads[i]
                emotes = _Emotes()
                names = self._channel_names(page, h.stream.channel)
                wins, ms = wins_by.get(i, []), ms_by.get(i, [])
                app_mod._number(ms, wins, h.act)
                row = dict(h.row)
                if h.act is not None:
                    lead = round((h.act.started_at - h.base).total_seconds())  # 0: the counts set the base
                    row["people"] = {"first_s": lead, "bins": list(h.act.chatters), **_emote_bins(h.act, names, emotes)}
                moments = []
                for m in ms:
                    r = _moment(m, h.base)
                    r["emotes"] = _top_emotes(m, names, emotes)
                    r["text"] = _text_state(m)
                    moments.append(r)
                row["moments"] = moments
                shown = {m.win.window_id: m.win for m in ms if m.visible and m.chat}
                self._parts[i] = _Part(row, emotes.out, h.base, shown)
        return [self._parts[i] for i in dict.fromkeys(ids) if i in self._parts]

    def _read_lines(self, page: app_mod.Page, parts: list[_Part], only: set[str] | None = None) -> None:
        """Read and keep the preview lines of the parts' shown Moments (those in ``only``, when set)
        not kept yet, in one read."""
        todo = [
            (wid, w, p.base)
            for p in parts
            for wid, w in p.shown.items()
            if wid not in self._lines and (only is None or wid in only)
        ]
        if not todo:
            return
        rows = _previews(page, [w for _, w, _ in todo])
        for wid, w, base in todo:
            emotes = _Emotes()
            got = rows.get(wid)
            self._lines[wid] = (_lines(got, w, base, emotes) if got else [], emotes.out)

    def _with_lines(self, part: _Part) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """The part's stream with each Moment's kept lines (none for a Moment without), and the
        emotes it names."""
        emotes = dict(part.emotes)
        moments = []
        for m in part.row["moments"]:
            got, named = self._lines.get(m["window_id"], ([], {}))
            for k, v in named.items():
                emotes.setdefault(k, v)
            moments.append({**m, "lines": got})
        return {**part.row, "moments": moments}, emotes

    def _streams_reply(self, page: app_mod.Page, ids: list[str] | None, lines: bool) -> dict[str, Any]:
        heads = self._stream_heads(page)
        want = list(heads) if ids is None else [i for i in heads if i in set(ids)]  # newest first
        parts = self._parts_for(page, want)
        if lines:
            self._read_lines(page, parts)
        streams: list[dict[str, Any]] = []
        emotes: dict[str, dict[str, Any]] = {}
        for p in parts:
            row, named = self._with_lines(p) if lines else (p.row, p.emotes)
            streams.append(row)
            for k, v in named.items():
                emotes.setdefault(k, v)
        return {
            "version": API_VERSION,
            "rev": self._head(page)["rev"],
            "streams": streams,
            "emotes": emotes,
            "missing": [] if ids is None else [i for i in dict.fromkeys(ids) if i not in heads],
            "lines": lines,
        }

    # what the routes read

    def world(self, page: app_mod.Page) -> dict[str, Any]:
        """The whole World: every stream with its Moments and their lines."""
        with self._lock:
            self._fresh(page)
            got = self._streams_reply(page, None, True)
            return {**self._head(page), "streams": got["streams"], "emotes": got["emotes"]}

    def warm(self, page: app_mod.Page) -> None:
        """Build the index and the newest stream with its lines: what Studio's first screen reads."""
        with self._lock:
            self._fresh(page)
            newest = list(self._stream_heads(page))[:1]
            self._read_lines(page, self._parts_for(page, newest))

    def full(self, page: app_mod.Page) -> tuple[bytes, bytes | None]:
        """The whole World reply and its gzip."""
        with self._lock:
            self._fresh(page)
            if self._full is None:
                got = self._streams_reply(page, None, True)
                body = _dumps({**self._head(page), "streams": got["streams"], "emotes": got["emotes"]})
                self._full = (body, _gzip(body))
            return self._full

    def index(self, page: app_mod.Page, accounts: bool) -> tuple[bytes, bytes | None]:
        """Every stream without its counts and Moments, with ``moment_count``; ``accounts`` says
        whether the sign-in routes are on. The reply and its gzip."""
        with self._lock:
            self._fresh(page)
            if accounts not in self._index:
                streams = [
                    {**{k: v for k, v in h.row.items() if k not in INDEX_LEAVES}, "moment_count": h.stream.moments}
                    for h in self._stream_heads(page).values()
                ]
                body = _dumps({**self._head(page), "accounts": accounts, "streams": streams})
                self._index[accounts] = (body, _gzip(body))
            return self._index[accounts]

    def streams(self, page: app_mod.Page, ids: list[str] | None, lines: bool = True) -> tuple[bytes, bytes | None]:
        """The streams ``ids`` names (every stream for None), whole and newest first, with the
        emotes they name and, unless ``lines`` is False, each Moment's preview lines; ``missing``
        lists the IDs the World has no stream for. The reply and its gzip."""
        with self._lock:
            self._fresh(page)
            reply = self._streams_reply(page, ids, lines)
        body = _dumps(reply)
        return body, _gzip(body)

    def previews(self, page: app_mod.Page, ids: list[str]) -> tuple[bytes, bytes | None]:
        """The preview lines of the Moments ``ids`` names: ``moments``, each one's window ID, stream,
        text state and lines (none once its text expired), and the ``emotes`` they name;
        ``missing`` lists the IDs that name no Moment. The reply and its gzip."""
        with self._lock:
            self._fresh(page)
            stream_of = {w.window_id: w.stream_id for w in page.windows(list(dict.fromkeys(ids))) if w.kind == "moment"}
            parts = self._parts_for(page, list(dict.fromkeys(stream_of.values())))
            self._read_lines(page, parts, set(stream_of))
            rows: dict[str, dict[str, Any]] = {m["window_id"]: m for p in parts for m in p.row["moments"]}
            moments: list[dict[str, Any]] = []
            emotes: dict[str, dict[str, Any]] = {}
            for wid in dict.fromkeys(ids):
                m = rows.get(wid)
                if m is None:
                    continue
                got, named = self._lines.get(wid, ([], {}))
                for k, v in named.items():
                    emotes.setdefault(k, v)
                moments.append({"window_id": wid, "stream_id": stream_of[wid], "text": m["text"], "lines": got})
            reply = {
                "version": API_VERSION,
                "rev": self._head(page)["rev"],
                "moments": moments,
                "emotes": emotes,
                "missing": [i for i in dict.fromkeys(ids) if i not in rows],
            }
        body = _dumps(reply)
        return body, _gzip(body)


def _provider_label(nr: Any) -> str | None:
    """What Studio shows for the model: the hosted provider's label, "Ollama", or None for no model."""
    if nr is None:
        return None
    entry = providers.hosted(nr)
    return entry.label if entry is not None else "Ollama"


def _caption_text(parts: list[Any] | None) -> str | None:
    if not parts:
        return None
    out: list[str] = []
    for p in parts:
        if isinstance(p, tuple) and len(p) >= 1:
            out.append(f"[{p[0]}]")
        elif isinstance(p, str):
            out.append(p)
    text = "".join(out).strip()
    return text or None


def _finish_model_steps(page: app_mod.Page, ask_id: int) -> None:
    """Advance Step 1 (query read) and Step 2 (checked caption) when a narrator is attached."""
    if page.narrator is None:
        return
    from .. import ask as ask_mod
    from ..ask import model as model_mod

    for _ in range(2):
        x = ask_mod.one(page, ask_id)
        if x.pending not in model_mod.WAITING:
            break
        model_mod.advance(page, ask_id)


async def _finish_unless_gone(request: Request, page: app_mod.Page, ask_id: int) -> bool:
    """Run the ask's model steps. Studio's Stop aborts its request: when the request goes away first,
    stop the ask and discard late replies. The provider may still report usage for a call already
    sent. Return True when the client went away."""
    from ..ask import model as model_mod

    async def disconnected() -> None:
        # The body is already consumed. Listen until the client goes away.
        # is_disconnected() cancels its receive immediately, so middleware
        # that yields before delivering the event can hide a real Stop.
        while True:
            if (await request.receive())["type"] == "http.disconnect":
                return

    work = asyncio.create_task(run_in_threadpool(_finish_model_steps, page, ask_id))
    gone = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
        if work in done:
            await work
            return False
        await gone
        return True
    finally:
        gone.cancel()
        # The server can cancel the request task instead of sending http.disconnect.
        # In either case, stop the model loop before releasing its worker.
        if not work.done():
            try:
                await run_in_threadpool(model_mod.stop, page, ask_id)
            except app_mod.Refused:
                pass  # gone or expired meanwhile: nothing left to stop
        await asyncio.gather(gone, work, return_exceptions=True)


# What a hits row may carry to Studio (``ask.answer._hit_row``; a search row adds its line count).
HIT_KEYS = ("stream_id", "channel", "window_id", "at", "when", "offset_s", "offset", "link", "lines")


REACH_TIMES = ("all", "24h", "7d", "14d", "last_stream", "range")


def _reach(q: dict[str, Any], rows: list[dict[str, Any]], block: dict[str, Any] | None = None) -> dict[str, Any]:
    """What a text answer searched: the engine's own ``reach`` (``ask.answer``'s ``hits`` block),
    ``{channels, time, stream_id, from_s, to_s}``: the channels (empty: every channel); ``time``
    ``24h``, ``7d`` or ``14d`` back from now, ``last_stream`` (the channels' newest stream,
    ``stream_id``), ``range`` (``from_s`` to ``to_s`` seconds into ``stream_id``, the part someone
    picked) or ``all`` the chat BrainChat still keeps. A block stored without one (before 10 Dec
    2026) gets it from the query, as the engine read it then."""
    r = (block or {}).get("reach")
    if isinstance(r, dict) and r.get("time") in REACH_TIMES:
        num = (int, float)
        return {
            "channels": [c for c in r.get("channels") or [] if isinstance(c, str)],
            "time": r["time"],
            "stream_id": r.get("stream_id") if isinstance(r.get("stream_id"), str) else None,
            "from_s": r.get("from_s") if isinstance(r.get("from_s"), num) else None,
            "to_s": r.get("to_s") if isinstance(r.get("to_s"), num) else None,
        }
    from ..ask import sql as sql_mod  # here: ``ask`` builds on ``page.app``

    t = q.get("time")
    time = t if t in sql_mod.TIME_SPAN or t == "last_stream" else "all"
    # the one stream a last-stream search read: every row is in it
    sid = rows[0].get("stream_id") if time == "last_stream" and rows else None
    return {"channels": list(q.get("channel") or []), "time": time, "stream_id": sid, "from_s": None, "to_s": None}


def _hits(blocks: list[dict[str, Any]], q: dict[str, Any]) -> dict[str, Any] | None:
    """The answer's ``hits`` block (a first mention, a count or a search: the times chat said it),
    each row cut to ``HIT_KEYS``, with what was asked (``asked``: ``first``, ``count``, ``search``
    or ``recap``, what someone missed: one row per Moment), how many streams the matches are in
    and what the search read (``reach``); or None when it has none. Studio reads links, times and what it searched from here, never from the
    sentence."""
    block = next((b for b in blocks if b.get("kind") == "hits"), None)
    if block is None:
        return None
    rows = [{k: r[k] for k in HIT_KEYS if k in r} for r in block.get("rows") or [] if isinstance(r, dict)]
    total = block.get("total")
    streams = block.get("streams")
    asked = block.get("asked")
    primary = block.get("primary")
    return {
        "rows": rows,
        # One-based, like the citation labels. Absent on old recaps or if the
        # primary result cannot be identified. Never infer it from the text.
        **({"primary": primary} if type(primary) is int and 1 <= primary <= len(rows) else {}),
        "total": total if isinstance(total, int) else len(rows),
        "streams": streams if isinstance(streams, int) else len({r.get("stream_id") for r in rows}),
        "asked": asked if asked in ("first", "count", "search", "recap") else None,
        "reach": _reach(q, rows, block),
    }


# A run's reason code in plain words, for Studio's Run panel ({s}: the run's budget, {label}: the model's provider).
RUN_WHY = {
    "timeout": "No model answered within {s} s",
    "busy": "{label} didn't answer in time a moment ago, so it wasn't asked yet",
    "failed": "The model's reply couldn't be used",
    "unusable": "The model's reply couldn't be used",
    "ungrounded": "The model's answer named things the chat it read doesn't show, so it isn't shown",
    "unreachable": "{label} couldn't be reached",
    "rate_limited": "Too many questions in a minute; wait a moment",
    "no_key": "No {label} key is set",
    "off": "No model is running",
    "old": "No model is running",
    "missing": "No model is running",
    "not_loopback": "No model is running",
    "stopped": "Stopped before the model answered",
}
# What ``ask.agent.run_agent`` counts about a run (its outcome's ``context``) that the reply passes on.
RUN_CONTEXT_KEYS = (
    "budget_s", "model_calls", "calls_max", "corrections", "cap_nudges", "tool_ms", "previous_turns",
    "tagged_emotes", "lines_seen", "part", "windows", "windows_read", "lines_read", "clip_titles", "emotes",
    "stream_title", "games", "distinct_games", "chars",
)  # fmt: skip
RUN_TOOLS_MAX = 12
RUN_ATTEMPTS_MAX = 12
_RUN_CODE = re.compile(r"[a-z0-9_]{1,32}")
_RUN_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}")


def _run_attempts(raw: Any) -> list[dict[str, Any]]:
    """The model tries a run stored (``ask.agent.AgentOutcome.attempts``): a model name, a code and ms each."""
    out: list[dict[str, Any]] = []
    for a in raw if isinstance(raw, list) else []:
        if len(out) >= RUN_ATTEMPTS_MAX:
            break
        if not isinstance(a, dict):
            continue
        model, code, ms = a.get("model"), a.get("code"), a.get("ms")
        if isinstance(model, str) and _RUN_MODEL.fullmatch(model) and isinstance(code, str) and _RUN_CODE.fullmatch(code):
            out.append({"model": model, "code": code, "ms": ms if isinstance(ms, int) and ms >= 0 else None})
    return out


def _run(page: app_mod.Page, ask_id: int) -> dict[str, Any] | None:
    """What the model did for one ask, as Studio's Run panel shows it: ``status`` (``working``,
    ``answered``, ``refused``, ``stopped``, ``fell_back``: the model gave no usable answer, so the
    keyword answer stands, or ``skipped``: the model wasn't asked), ``reason`` (a code) and ``why``
    (it in words), the gateway's ``error`` code, ``provider``, ``model``, ``ms``, ``budget_s``,
    ``tools``, ``context`` (counts of what it read, the calls it may make and made), each model try in
    ``attempts`` (model, code, ms) and how many records it ``cited``. Codes, counts and names only,
    never chat. The prompt revision is the one stored at execution, also for Classic reads.
    Older Classic asks and questions with no model have no run."""
    from ..ask import agent as agent_mod
    from ..ask.answer import ms_of
    from ..ask.model import WAITING

    nr = page.narrator
    if nr is None:
        return None
    row = page.store.ask(ask_id, page.now())
    if row is None:
        return None
    notes = json.loads(row["query_json"]).get("notes") or {}
    m = notes.get("model") or {}
    ag = notes.get("agent") or {}
    version = notes.get("prompt_version")
    if not isinstance(version, str) or not re.fullmatch(r"[a-f0-9]{12}", version):
        version = None
    classic = "classic_model" in notes and version is not None
    if not classic and not ag and getattr(page, "ask_mode", "classic") != "agent":
        return None
    stage, read, ag_status = m.get("stage"), m.get("read"), ag.get("status")
    error = ag.get("error") if isinstance(ag.get("error"), str) else None
    if stage in WAITING:
        status, reason = "working", None
    elif classic:
        if read == "stopped":
            status, reason = "stopped", "stopped"
        elif read in ("same", "refined") or m.get("caption") == "written":
            status, reason = "answered", None
        else:
            status, reason = "fell_back", read
    elif ag_status == "ok":
        status, reason = "answered", None
    elif ag_status in ("refused", "rate_limited"):
        status, reason = "refused", ag.get("reason") or ag_status
    elif read == "stopped":
        status, reason = "stopped", "stopped"
    elif ag_status == "fallback":
        # every model benched after timing out just now: it wasn't asked this time
        status, reason = "fell_back", "busy" if error == "all_models_cooling_down" else (ag.get("reason") or "failed")
    elif stage == "done":
        status, reason = "skipped", read or "off"
    else:
        return None
    entry = providers.hosted(nr)
    label = entry.label if entry is not None else "The local model"
    budget = agent_mod.AGENT_TIMEOUT_S
    why = RUN_WHY[reason].format(s=f"{budget:.0f}", label=label) if reason in RUN_WHY else None
    ctx = ag.get("context") if isinstance(ag.get("context"), dict) else {}
    model = notes.get("classic_model") if classic else ag.get("model")
    if not isinstance(model, str) or not _RUN_MODEL.fullmatch(model):
        model = None
    times = notes.get("ms") or {}
    ms = ms_of(times.get("agent"))
    if classic:
        ms = sum(ms_of(times.get(stage)) or 0 for stage in ("read", "caption"))
        if reason == "timeout":
            why = "The model ran out of time"
    return {
        "mode": "classic" if classic else "agent",
        "prompt_version": version,
        "status": status,
        "reason": reason,
        "why": why[0].upper() + why[1:] if why else None,
        "error": error,
        "provider": entry.label if entry is not None else "Local model",
        "model": model,
        "ms": ms,
        "budget_s": None if classic else budget,
        "tools": [t for t in ag.get("tools") or [] if isinstance(t, str)][:RUN_TOOLS_MAX],
        "context": {
            k: ctx[k] for k in RUN_CONTEXT_KEYS if isinstance(ctx.get(k), (bool, int, float, str))
        },
        "attempts": _run_attempts(ag.get("attempts")),
        "cited": len(ag.get("cited") or []),
    }


def asked(page: app_mod.Page, thread_id: str, ask_id: int) -> dict[str, Any]:
    """One stored ask, re-run now, as the reply to ``POST /api/v1/ask``.

    - ``answer_model``: the model recorded on this answer when it was asked (None for a keyword
      answer), whatever model a later ask would use.
    - ``reach``: what the answer read, ``{channels, time, stream_id, from_s, to_s}`` as a ``hits``
      block's (``ask.answer``); a games answer also sends ``time`` ``"stream"`` (one stream someone
      opened or asked about by name: the previous one) and ``"range"`` for a Moment, a picked part or a
      time asked; None for answers that don't set it.
    - ``category_summary``: a games answer's games (intent ``games``), else None. Computed from the
      game parts stored with each stream (the world's ``games``), on every re-run::

        {"streams": int,   # streams read: 1 for one stream, a Moment or a part; 0 when none was found
         "known": int,     # of those, streams with at least one game stored (never looked up: unknown)
         "games": [{"name": str, "streams": int}],  # at most 5, most streams first, then by name;
                           # in a Moment, a part or a time asked, only the games on in it
         "partial": bool}  # known < streams, or more than 5 games

      For one stream every ``streams`` in ``games`` is 1. The answer's sentence names every game.
    """
    from .. import ask as ask_mod  # here: ``ask`` builds on ``page.app``

    x = ask_mod.one(page, ask_id, clock=_stream_clock(page))
    a = x.answer
    q = a.query
    streams: list[str] = []
    for w in page.windows(a.ids):
        if w.stream_id not in streams:
            streams.append(w.stream_id)
    ag_refused = "off_topic" if x.agent_refused else None
    if x.agent_refused:
        row = page.store.ask(ask_id, page.now())
        if row is not None:
            ag_note = (json.loads(row["query_json"]).get("notes") or {}).get("agent") or {}
            ag_refused = ag_note.get("reason") or "off_topic"
    return {
        "version": API_VERSION,
        "rev": world_rev(page),
        "thread_id": thread_id,
        "ask_id": ask_id,
        "intent": "agent" if (x.answer_parts and not x.agent_refused) else q.get("intent"),
        "refused": a.refused or ag_refused or (x.echo[len("[refused: "):-1] if x.refused else None),
        "reason": ag_refused or q.get("reason"),
        "line": a.line_text,
        "uses_suggestions": a.uses_suggestions,
        "basis": a.basis if not x.answer_parts else None,
        "game_hits": [{k: hit[k] for k in (*HIT_KEYS, "game") if k in hit}
                      for hit in a.game_hits] if not x.answer_parts else [],
        "caption": _caption_text(x.caption),
        "refined": bool(x.refined),
        "answer_model": x.answer_model,
        "window_id": a.window_id,
        "ids": list(a.ids),
        "streams": streams,
        "total": a.total,
        "maybe": a.maybe,
        "scope_n": a.scope_n,
        "noun": a.noun,
        "time": q.get("time"),
        "channel": list(q.get("channel") or []),
        "at": q.get("at"),
        "closest": a.closest,
        "made_up": a.made_up,
        "how": a.how,
        "pending": x.pending,
        "steps": [{"label": s.text, "state": s.state, "ms": s.ms} for s in a.steps],
        "suggestions": list(a.suggestions),
        "follow_ups": list(x.agent_follow_ups) if x.agent_follow_ups else [label for label, _toks in a.follow_ups],
        "hits": _hits(a.blocks, q),
        "run": _run(page, ask_id),
        "reach": a.reach,
        "category_summary": a.category_summary,
    }


def _ask_span(page: app_mod.Page, body: dict[str, Any], found: Any) -> tuple[tuple[float, float] | None, str | None]:
    """The part of the stream an ask is about: ``from_s`` and ``to_s``, seconds into ``stream_id``
    (the graph sends them on 10 s edges), both or neither. Returns ``(span, None)`` or ``(None, why not)``."""
    f, t = body.get("from_s"), body.get("to_s")
    if f is None and t is None:
        return None, None
    if f is None or t is None or any(
        not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) for x in (f, t)
    ):
        return None, "Not asked: send from_s and to_s together, as seconds into the stream."
    if found is None:
        return None, "Not asked: from_s and to_s need the stream_id they count from."
    now = page.now()
    act = page.counts(found.stream_id, now)[1]
    base = act.started_at if act is not None else found.start
    length = (found.end - base).total_seconds()
    # the graph's last bin may end up to 10 s past the stream's end: that much is read as the end
    if not 0 <= f < t <= length + 10 or f >= length:
        return None, "Not asked: that part isn't inside the stream."
    return (float(f), float(min(t, length))), None


def add_routes(app: FastAPI, page: app_mod.Page) -> None:
    from .. import ask as ask_mod

    cache = WorldCache()
    app.state.world_cache = cache  # the page's start builds it once, off the request path

    @app.get("/api/v1/world")
    def api_world(request: Request) -> Response:
        return _json_bytes(request, *cache.full(page))

    @app.get("/api/v1/world/index")
    def api_world_index(request: Request) -> Response:
        """Every stream without its counts and Moments, for Studio's first screen."""
        accounts = getattr(request.app.state, "accounts", None) is not None
        return _json_bytes(request, *cache.index(page, accounts))

    @app.get("/api/v1/world/streams")
    def api_world_streams(request: Request, ids: str | None = None, lines: str = "1") -> Response:
        """The streams ``ids`` names (comma-separated), whole; every stream without ``ids``.
        ``lines=0`` leaves out each Moment's preview lines (``/api/v1/world/previews`` reads them)."""
        want = None if ids is None else [i for i in (x.strip() for x in ids.split(",")) if i]
        if want is not None and len(want) > STREAM_IDS_MAX:
            return _error(400, f"Ask for at most {STREAM_IDS_MAX} streams at once.")
        if lines not in ("0", "1"):
            return _error(400, "lines is 0 or 1.")
        return _json_bytes(request, *cache.streams(page, want, lines == "1"))

    @app.get("/api/v1/world/previews")
    def api_world_previews(request: Request, ids: str = "") -> Response:
        """The preview lines of the Moments ``ids`` names (comma-separated window IDs)."""
        want = [i for i in (x.strip() for x in ids.split(",")) if i]
        if not want or len(want) > MOMENT_IDS_MAX:
            return _error(400, f"Ask for 1 to {MOMENT_IDS_MAX} Moments at once.")
        return _json_bytes(request, *cache.previews(page, want))

    @app.get("/api/v1/moments/{window_id}/lines")
    def api_moment_lines(window_id: str) -> JSONResponse:
        """The full count and first ``LINES_MAX`` lines in time order while the Moment's text shows."""
        reply = moment_lines(page, window_id)
        if reply is None:
            return _error(404, "No such Moment.")
        return JSONResponse(reply, headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/ask/progress")
    async def api_ask_progress(key: str = "") -> JSONResponse:
        """The steps so far of the agent run an ask's ``progress_key`` names; ``running`` false before and after."""
        ask_id = page.api_progress_keys.get(key) if _PROGRESS_KEY.fullmatch(key) else None
        steps = page.agent_progress.get(ask_id) if ask_id is not None else None
        rows = [
            {
                "label": str(s.get("text") or ""),
                "state": s.get("state") if s.get("state") in app_mod.STEP_STATES else "done",
                "ms": s.get("ms") if isinstance(s.get("ms"), int) else None,
            }
            for s in steps or []
        ]
        return JSONResponse(
            {"version": API_VERSION, "running": steps is not None, "steps": rows}, headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/v1/emotes")
    def api_emotes(stream_id: str | None = None, q: str | None = None, limit: int = 200) -> JSONResponse:
        if stream_id is not None:
            found = next((s for s in page.streams(page.now()) if s.stream_id == stream_id), None)
            if found is None:
                return _error(404, "No such stream.")
        return JSONResponse({
            "version": API_VERSION,
            "stream_id": stream_id,
            "emotes": stream_emotes(page, stream_id=stream_id, query=q, limit=limit),
        })

    @app.post("/api/v1/ask")
    async def api_ask(request: Request) -> JSONResponse:
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            return _error(415, "Send the ask as JSON.")
        raw = await request.body()
        if len(raw) > BODY_MAX:
            return _error(413, "Not asked: the request is too long.")
        try:
            body = json.loads(raw)
        except ValueError:
            return _error(400, "Not asked: the request isn't JSON.")
        if not isinstance(body, dict) or any(k not in ASK_KEYS for k in body):
            return _error(400, f"Not asked: send only {', '.join(ASK_KEYS)}.")
        if any(body.get(k) is not None and not isinstance(body[k], str) for k in _ASK_TEXT_KEYS):
            return _error(400, "Not asked: every field is text.")
        raw_tagged = body.get("tagged_emotes")
        tagged_emotes: list[str] | None = None
        if raw_tagged is not None:
            if (
                not isinstance(raw_tagged, list)
                or len(raw_tagged) > 10
                or any(not isinstance(x, str) or not x.strip() or len(x.strip()) > 100 for x in raw_tagged)
            ):
                return _error(400, "Not asked: tagged_emotes must be a list of up to 10 emote names.")
            tagged_emotes = [x.strip() for x in raw_tagged]
        progress_key = body.get("progress_key")
        if progress_key is not None and not _PROGRESS_KEY.fullmatch(progress_key):
            return _error(400, "Not asked: progress_key is 8 to 64 letters, digits, - or _.")
        channel = None
        stream_id = body.get("stream_id")
        found = None
        if stream_id is not None:
            found = next((s for s in page.streams(page.now()) if s.stream_id == stream_id), None)
            if found is None:
                return _error(404, "No such stream.")
            channel = found.channel
        span, problem = _ask_span(page, body, found)
        if problem is not None:
            return _error(400, problem)
        try:
            thread_id, ask_id = await run_in_threadpool(
                ask_mod.submit, page, body.get("q") or "", thread_id=body.get("thread_id"),
                window_id=body.get("window_id"), channel=channel, stream_id=stream_id, stream_time=True,
                tagged_emotes=tagged_emotes, span=span, show_moment_games=True,
            )  # fmt: skip
            if progress_key is not None:
                keys = page.api_progress_keys
                keys[progress_key] = ask_id
                while len(keys) > PROGRESS_KEYS_MAX:
                    keys.pop(next(iter(keys)))
            if await _finish_unless_gone(request, page, ask_id):
                return Response(status_code=204)  # nobody is reading: the ask is stored as stopped
            return JSONResponse(await run_in_threadpool(asked, page, thread_id, ask_id))
        except app_mod.Refused as e:
            return _error(e.status, e.message)
