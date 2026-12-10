"""The page's JSON routes for the Studio front end: one read of the streams, and one ask.

Studio (the design lab's React page) can draw its timeline and answer from this engine instead of
its fixtures. Both routes sit on the same server as the page (``127.0.0.1:14612``, the same Host
check and the same guard against posts from another site). The world route returns numbers and
labels only; the ask route also returns the written answer, which can quote chat (speakers as ``s1``…):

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
  opens on, and others only when it shows them;
- ``POST /api/v1/ask``: a JSON body ``{"q", "thread_id"?, "window_id"?, "stream_id"?}`` runs and
  stores one ask exactly as ``POST /ask`` does (``ask.submit``) and returns the answer's line,
  result window IDs, counts and steps. Times in the line are times into the window's stream
  (``41:20``, ``1:02:30``), as Studio's timeline writes them; the page itself keeps clock times.
  An optional ``progress_key`` (8 to 64 letters, digits, ``-`` or ``_``, made up by Studio) names the ask
  for ``GET /api/v1/ask/progress?key=…``, which returns an agent run's step labels while it runs, so
  Studio can show them live as the page does.

Studio is served by this same server (``/studio``), so it shows chat as the page does, under the
same text expiry (C19): while a Moment's text shows, the world carries up to ``PREVIEW_LINES`` of
its chat lines nearest its anchor, and ``GET /api/v1/moments/<window_id>/lines`` returns all of
them (at most ``LINES_MAX``) for the opened Moment. A line is its time into the stream, its
per-window speaker (``s1``…), its text and its emote IDs; once the text expires both send none.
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

The three World routes are built from one kept reply (``WorldCache``) and sent gzipped to a client
that accepts it: the whole World of the owner's real size is 6.2 MB of JSON, its index 46 kB.
"""

from __future__ import annotations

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
    eid = (emote_id or "").lower()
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
    (emote counts included) change."""
    with page.store.lock:
        row = page.store.conn.execute(
            "SELECT (SELECT COUNT(*) FROM windows), (SELECT COALESCE(MAX(id), 0) FROM labels),"
            " (SELECT COUNT(*) FROM predictions), (SELECT COUNT(*) FROM suggestions WHERE error IS NULL),"
            " (SELECT COUNT(*) FROM stream_activity), (SELECT COUNT(*) FROM stream_activity_expired),"
            " (SELECT COUNT(*) FROM windows WHERE text_state = 'expired'),"
            # a re-export's newer counts, and a stream that gained (or lost) its emote counts
            " (SELECT MAX(imported_at) FROM stream_activity), (SELECT COUNT(emotes_json) FROM stream_activity)"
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
# the line's place in its window, as in ``_LINES_SQL``, and ties go to the earlier line.
_PREVIEW_SQL = (
    "WITH a(window_id, anchor_ms) AS (SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?)),"
    " numbered AS (SELECT m.window_id, ROW_NUMBER() OVER (PARTITION BY m.window_id ORDER BY m.rel_ms, m.message_id) AS i,"
    " m.rel_ms, m.speaker, m.text, m.emotes_json, a.anchor_ms FROM a JOIN messages m ON m.window_id = a.window_id),"
    " near AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY window_id ORDER BY ABS(rel_ms - anchor_ms), i) AS k FROM numbered)"
    " SELECT window_id, i, rel_ms, speaker, text, emotes_json FROM near WHERE k <= ?"
)


def _previews(page: app_mod.Page, ms: list[app_mod.Moment]) -> dict[str, list[tuple]]:
    """The preview rows of every Moment in ``ms`` whose text shows and has chat, by window ID."""
    want = [[m.win.window_id, (m.win.anchor - m.win.start).total_seconds() * 1000] for m in ms if m.visible and m.chat]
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
    the text shows, a few chat lines each."""
    now = page.now()
    p = page.plan()
    out = []
    emotes = _Emotes()
    streams = page.streams(now)
    # One read each for every stream's Moments, their shown labels and their preview lines, not
    # one per stream or per Moment (a store of 3,400 Moments took 2.7 s that way).
    wins_by: dict[str, list[app_mod.Win]] = {}
    for w in page.moment_windows():
        wins_by.setdefault(w.stream_id, []).append(w)
    ms_by: dict[str, list[app_mod.Moment]] = {}
    for m in page.moments([w for s in streams for w in wins_by.get(s.stream_id, [])], now, p):
        ms_by.setdefault(m.win.stream_id, []).append(m)
    previews = _previews(page, [m for ms in ms_by.values() for m in ms])
    names_by: dict[str, dict[str, str]] = {}
    usual_by: dict[str, float | None] = {}
    for s in streams:
        state, act = page.counts(s.stream_id, now)
        base = act.started_at if act is not None else s.start
        end = max(s.end, act.ended_at) if act is not None else s.end
        wins = wins_by.get(s.stream_id, [])
        ms = ms_by.get(s.stream_id, [])
        app_mod._number(ms, wins, act)
        people = None
        if s.channel not in names_by:
            names_by[s.channel] = _emote_names(page, s.channel)
        names = names_by[s.channel]
        if act is not None:
            lead = round((act.started_at - base).total_seconds())  # 0: the counts set the base
            people = {"first_s": lead, "bins": list(act.chatters), **_emote_bins(act, names, emotes)}
            if s.channel not in usual_by:
                usual_by[s.channel] = page.usual(s.channel, now)
        moments = []
        for m in ms:
            row = _moment(m, base)
            row["emotes"] = _top_emotes(m, names, emotes)
            row["text"] = _text_state(m)
            rows = previews.get(m.win.window_id)
            row["lines"] = _lines(rows, m.win, base, emotes) if rows else []
            moments.append(row)
        out.append(
            {
                "stream_id": s.stream_id,
                "channel": s.channel,
                "title": act.title if act is not None else None,
                "started_at": iso(base),
                "duration_s": round((end - base).total_seconds(), 3),
                "bin_s": act.bin_s if act is not None else 10,
                "counts": state,
                "people": people,
                "usual": usual_by[s.channel] if act is not None else None,
                "avatar": page.pictures.get(s.channel),
                "moments": moments,
            }
        )
    return {
        "version": API_VERSION,
        "rev": world_rev(page),
        "made_up": p.made_up,
        "model": page.narrator is not None,
        "model_provider": getattr(page.narrator, "provider", "ollama") if page.narrator is not None else "none",
        "model_provider_label": _provider_label(page.narrator),
        "model_name": page.narrator.model if page.narrator is not None else None,
        "streams": out,
        "emotes": emotes.out,
    }


WORLD_KEEP = timedelta(minutes=10)  # a kept World reply is built again at least this often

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


INDEX_LEAVES = ("people", "moments")  # what the index leaves out of each stream: the bulk of the World
STREAM_IDS_MAX = 1000  # stream IDs one ``/api/v1/world/streams`` read takes at most
GZIP_MIN = 1024  # bytes: a smaller reply goes as it is
GZIP_LEVEL = 6


def world_index(full: dict[str, Any], accounts: bool) -> dict[str, Any]:
    """The World without each stream's counts and Moments: every stream's ID, channel, title, times,
    counts state, usual pace and picture, with ``moment_count``; ``accounts`` says whether the
    sign-in routes are on."""
    streams = [
        {**{k: v for k, v in s.items() if k not in INDEX_LEAVES}, "moment_count": len(s["moments"])}
        for s in full["streams"]
    ]
    head = {k: v for k, v in full.items() if k not in ("streams", "emotes")}
    return {**head, "accounts": accounts, "streams": streams}


def _stream_emote_ids(s: dict[str, Any]) -> set[str]:
    """Every emote ID one World stream names: its top emotes per 10 s, its Moments' and their lines'."""
    ids = set((s.get("people") or {}).get("top_emote_ids") or [])
    for m in s["moments"]:
        ids.update(e["id"] for e in m.get("emotes") or [])
        for ln in m.get("lines") or []:
            ids.update(ln["emotes"])
    return ids


def world_streams(full: dict[str, Any], ids: list[str] | None) -> dict[str, Any]:
    """The streams ``ids`` names (all of them for None), whole and newest first, with the emotes they
    name; ``missing`` lists the IDs the World has no stream for."""
    if ids is None:
        streams = full["streams"]
    else:
        want = set(ids)
        streams = [s for s in full["streams"] if s["stream_id"] in want]
    named: set[str] = set()
    for s in streams:
        named |= _stream_emote_ids(s)
    have = {s["stream_id"] for s in streams}
    return {
        "version": full["version"],
        "rev": full["rev"],
        "streams": streams,
        "emotes": {k: v for k, v in full["emotes"].items() if k in named},
        "missing": [] if ids is None else [i for i in dict.fromkeys(ids) if i not in have],
    }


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
    """The World reply, kept while nothing it reads has changed: building it reads every stream (2 s
    on 3,400 Moments), so a reload or a second tab gets it at once. The index and each stream's part
    are cut from the same kept reply, and the whole reply and the index are kept gzipped too.

    It is built again when ``world_rev`` or the models, emote names, emote tallies or channel
    pictures change, when a Moment's text or a stream's counts expire, when the clock goes back, and
    at least every ``WORLD_KEEP``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[Any, ...] | None = None
        self._world: dict[str, Any] = {}
        self._body = b""
        self._gz: bytes | None = None
        self._index: dict[bool, tuple[bytes, bytes | None]] = {}
        self._since: datetime | None = None
        self._until: datetime | None = None

    def _key_now(self, page: app_mod.Page) -> tuple[Any, ...]:
        with page.store.lock:
            extra = tuple(page.store.conn.execute(_WORLD_KEY_SQL).fetchone())
        return (world_rev(page), extra, page.pictures.known())

    def _fresh(self, page: app_mod.Page) -> None:
        """Build the kept reply again unless it still holds (call with ``_lock`` held)."""
        now = page.now()
        key = self._key_now(page)
        if key == self._key and self._since is not None and self._until is not None:
            if self._since <= now < self._until:
                return
        full = world(page)
        body = _dumps(full)
        with page.store.lock:
            turn = page.store.conn.execute(_WORLD_TURN_SQL, (iso(now),)).fetchone()[0]
        until = now + WORLD_KEEP
        if turn:
            until = min(until, parse_dt(turn, "expires_at"))
        self._key, self._world, self._body, self._since, self._until = key, full, body, now, until
        self._gz = None
        self._index = {}

    def get(self, page: app_mod.Page) -> bytes:
        """The whole World reply's bytes."""
        with self._lock:
            self._fresh(page)
            return self._body

    def full(self, page: app_mod.Page) -> tuple[bytes, bytes | None]:
        """The whole World reply and its gzip."""
        with self._lock:
            self._fresh(page)
            if self._gz is None:
                self._gz = _gzip(self._body)
            return self._body, self._gz

    def index(self, page: app_mod.Page, accounts: bool) -> tuple[bytes, bytes | None]:
        """The index (``world_index``) and its gzip."""
        with self._lock:
            self._fresh(page)
            if accounts not in self._index:
                body = _dumps(world_index(self._world, accounts))
                self._index[accounts] = (body, _gzip(body))
            return self._index[accounts]

    def streams(self, page: app_mod.Page, ids: list[str] | None) -> tuple[bytes, bytes | None]:
        """Whole streams (``world_streams``) and their gzip."""
        with self._lock:
            self._fresh(page)
            full = self._world
        body = _dumps(world_streams(full, ids))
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


def asked(page: app_mod.Page, thread_id: str, ask_id: int) -> dict[str, Any]:
    """One stored ask, re-run now, as the reply to ``POST /api/v1/ask``."""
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
        "caption": _caption_text(x.caption),
        "refined": bool(x.refined),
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
    def api_world_streams(request: Request, ids: str | None = None) -> Response:
        """The streams ``ids`` names (comma-separated), whole; every stream without ``ids``."""
        want = None if ids is None else [i for i in (x.strip() for x in ids.split(",")) if i]
        if want is not None and len(want) > STREAM_IDS_MAX:
            return _error(400, f"Ask for at most {STREAM_IDS_MAX} streams at once.")
        return _json_bytes(request, *cache.streams(page, want))

    @app.get("/api/v1/moments/{window_id}/lines")
    def api_moment_lines(window_id: str) -> JSONResponse:
        """All of an opened Moment's chat lines (at most ``LINES_MAX``) while its text shows."""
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
                tagged_emotes=tagged_emotes, span=span,
            )  # fmt: skip
            if progress_key is not None:
                keys = page.api_progress_keys
                keys[progress_key] = ask_id
                while len(keys) > PROGRESS_KEYS_MAX:
                    keys.pop(next(iter(keys)))
            await run_in_threadpool(_finish_model_steps, page, ask_id)
            return JSONResponse(await run_in_threadpool(asked, page, thread_id, ask_id))
        except app_mod.Refused as e:
            return _error(e.status, e.message)
