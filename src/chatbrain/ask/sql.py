"""Read-only SQL for asking (ruling B14): one connection per answer, one template per intent.

The connection opens the store as ``file:<db>?mode=ro`` (URI) with ``PRAGMA query_only=ON``, then a
deny-by-default authorizer: plain reads of the approved tables and columns below, and the listed
functions. Everything else (ATTACH, PRAGMA, writes, DDL, any other table or column, any other
function) is refused and raises ``Denied``. A progress handler stops a statement after
``DEADLINE_S`` (``TooSlow``) and ``rows`` fetches at most a row cap (``ReadOnly.capped``).

SQL here is built by our code from a validated query object (``query.check``): keys pick fixed
fragments and every value is bound. The typed question never reaches this module; ``phrase``
(a word-for-word part of it, checked by the validator) is a bound ``LIKE`` pattern and reaches
only windows whose text still exists.

``Scope`` is the shared prefix: page ``shown`` (``page.shown.cte``), pivoted to one row per window,
joined with the window and its counts, narrowed by time, channel and kind, then ``keep`` (the
definite filters), ``hit`` (``keep`` and every value filter matched) and ``maybe`` (``keep``, no value
filter contradicted, one or more not sure). A not-sure answer never matches a value.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from typing import Any

from ..export_format import iso, parse_dt

DEADLINE_S = 2.0
ROW_CAP = 2000
STEPS = 1000  # virtual-machine steps between deadline checks
AT_SLACK = timedelta(minutes=5)  # "at 22:03" reaches windows within 5 minutes of 22:03
TIME_SPAN = {"24h": timedelta(hours=24), "7d": timedelta(days=7), "14d": timedelta(days=14)}

APPROVED: dict[str, frozenset[str]] = {
    "windows": frozenset(
        ("window_id", "channel", "stream_id", "anchor_kind", "anchor_at", "start_at", "end_at", "text_expires_at",
         "text_state")  # fmt: skip
    ),
    "features": frozenset(("window_id", "json")),
    "stream_activity": frozenset(("stream_id", "channel", "expires_at", "games_json", "start_at", "bin_s", "counts_json")),
    "stream_activity_expired": frozenset(("stream_id",)),
    "labels": frozenset(
        ("id", "window_id", "origin", "labels_version", "answers_json", "not_sure_json", "provenance", "cause_note",
         "created_at")  # fmt: skip
    ),
    "predictions": frozenset(("id", "window_id", "model_id", "question", "value_json", "confidence", "created_at")),
    "messages": frozenset(("id", "window_id", "rel_ms", "text")),
    # The text index (store.TEXT_INDEX): the MATCH column, its rowid and rank, and the shadow tables
    # FTS5 itself reads while answering a MATCH. They hold the words of kept text, nothing more.
    "messages_fts": frozenset(("messages_fts", "text", "rank", "rowid", "ROWID")),
    "messages_fts_config": frozenset(("k", "v")),
    "messages_fts_docsize": frozenset(("id", "sz")),
    "messages_fts_idx": frozenset(("segid", "term", "pgno")),
    "messages_fts_data": frozenset(("id", "block")),
    "emote_names": frozenset(("channel", "emote_id", "name")),
    "json_each": frozenset(("key", "value", "type", "atom", "id", "parent", "fullkey", "path", "json", "root")),
}
FUNCTIONS = frozenset(
    ("json_extract", "json_type", "json_each", "json", "json_array_length", "->", "->>", "row_number", "coalesce",
     "count", "sum", "max", "min", "total", "avg", "abs", "julianday", "date", "like", "lower", "ifnull", "iif",
     "nullif", "length", "round", "match", "bm25", "highlight")  # fmt: skip
)
PRAGMAS = frozenset(("data_version",))  # FTS5 reads it before each MATCH

# value key -> (scheme question, shown column)
VALUE_COLUMNS = {"doing": ("doing", "v_doing"), "aimed": ("aimed_at", "v_aimed"), "feels": ("feeling", "v_feels"),
                 "tone": ("tone", "v_tone")}  # fmt: skip
IS_SQL = {
    "not_sure": "k.n_unsure > 0",
    "needs_review": "k.review",
    "labeled": "k.labeled",
    "has_cause": "k.has_cause",
    "has_text": "k.has_text",
}
ORDER_SQL = {
    "posters": "posters DESC, anchor_at, window_id",
    "lines": "lines DESC, anchor_at, window_id",
    "rate": "rate DESC, anchor_at, window_id",
    "newest": "anchor_at DESC, window_id",
    "oldest": "anchor_at, window_id",
    "least_sure": "n_unsure DESC, COALESCE(min_conf, 2), posters DESC, anchor_at, window_id",
}


class Denied(Exception):
    """The read-only connection refused a statement."""


class TooSlow(Exception):
    """A statement ran past the deadline and was stopped."""


_SUGGESTIONS_COLUMNS = frozenset(
    ("id", "window_id", "labels_version", "answers_json", "error", "teacher_model", "created_at")
)


def _make_authorizer(*, allow_suggestions: bool = False):
    allowed = {**APPROVED, "suggestions": _SUGGESTIONS_COLUMNS} if allow_suggestions else APPROVED

    def _auth(action: int, arg1: str | None, arg2: str | None, db: str | None, _trigger: str | None) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            cols = allowed.get(arg1 or "")
            if cols is not None and db in ("main", None) and (arg2 == "" or arg2 in cols):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_OK if (arg2 or "").lower() in FUNCTIONS else sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_PRAGMA:
            return sqlite3.SQLITE_OK if arg1 in PRAGMAS and arg2 is None and db in ("main", None) else sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    return _auth


_authorize = _make_authorizer(allow_suggestions=False)


_DENIED_WORDS = ("not authorized", "no such function", "readonly", "read-only", "attempt to write", "prohibited")


class ReadOnly:
    """One read-only connection; ``rows`` runs one statement under the deadline and row cap."""

    def __init__(self, conn: sqlite3.Connection, deadline_s: float, cap: int) -> None:
        self.conn = conn
        self.deadline_s = deadline_s
        self.cap = cap
        self.capped = False
        self.statements = 0  # statements run (the answer's step line counts them)
        self._deadline = 0.0
        conn.set_progress_handler(self._progress, STEPS)

    def _progress(self) -> int:
        return 1 if time.monotonic() > self._deadline else 0

    def rows(self, sql: str, params: Sequence[Any], cap: int | None = None) -> list[tuple[Any, ...]]:
        """At most ``cap`` rows (default the connection's); ``capped`` says whether more were there."""
        limit = self.cap if cap is None else cap
        self.statements += 1
        self._deadline = time.monotonic() + self.deadline_s
        try:
            cur = self.conn.execute(sql, list(params))
            got = cur.fetchmany(limit + 1)
            cur.close()
        except sqlite3.DatabaseError as e:
            msg = str(e).lower()
            if "interrupted" in msg:
                raise TooSlow(f"stopped after {self.deadline_s:g} s") from None
            if any(w in msg for w in _DENIED_WORDS):
                raise Denied(str(e)) from None
            raise
        self.capped = len(got) > limit
        return got[:limit]

    def one(self, sql: str, params: Sequence[Any]) -> tuple[Any, ...]:
        found = self.rows(sql, params, cap=1)
        return found[0] if found else ()


@contextmanager
def readonly(
    path: str | Path,
    *,
    deadline_s: float = DEADLINE_S,
    cap: int = ROW_CAP,
    allow_suggestions: bool = False,
) -> Iterator[ReadOnly]:
    """A separate read-only connection to the store at ``path``; closed on exit."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=1.0, check_same_thread=False, isolation_level=None)
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.set_authorizer(_make_authorizer(allow_suggestions=allow_suggestions) if allow_suggestions else _authorize)
        yield ReadOnly(conn, deadline_s, cap)
    finally:
        conn.close()


# --- the shared prefix -------------------------------------------------------------------------


@dataclass
class Scope:
    """``sql`` is a ``WITH`` prefix ending in ``scored``; append a ``SELECT ... FROM scored``."""

    sql: str
    params: list[Any]
    stream_id: str | None = None  # the stream "last stream" means, when the query says so
    instants: list[datetime] = field(default_factory=list)  # "at": the clock time on each date in reach
    period: bool = False  # ``cur`` marks the query's time range; the rest of the scope is "before"
    at_fallback: tuple[str, str] | None = None  # ("1:42", "1:42:00") when bare M:SS fell back to H:MM:00

    def rows(self, ro: ReadOnly, select: str, params: Sequence[Any] = (), cap: int | None = None) -> list[tuple]:
        return ro.rows(self.sql + "\n" + select, [*self.params, *params], cap)

    def one(self, ro: ReadOnly, select: str, params: Sequence[Any] = ()) -> tuple:
        found = self.rows(ro, select, params, cap=1)
        return found[0] if found else ()


def last_stream(ro: ReadOnly, channels: Sequence[str]) -> str | None:
    """The newest stream (by its last window's end) among ``channels`` (all when empty)."""
    where, params = ("WHERE channel IN (SELECT value FROM json_each(?))", [json.dumps(list(channels))]) if channels else ("", [])
    row = ro.one(
        f"SELECT stream_id FROM windows {where} GROUP BY stream_id ORDER BY MAX(end_at) DESC, stream_id LIMIT 1", params
    )
    return row[0] if row else None


def _parse_at(at: str) -> tuple[int, int, int, bool]:
    """Return ``(h, m, s, has_seconds)`` from ``HH:MM`` or ``H:MM:SS``."""
    parts = at.split(":")
    if len(parts) == 3:
        return int(parts[0]), int(parts[1]), int(parts[2]), True
    return int(parts[0]), int(parts[1]), 0, False


def _clock(at: str) -> dtime:
    h, m, s, _ = _parse_at(at)
    return dtime(h, m, s)


def instants(start: datetime, end: datetime, at: str) -> list[datetime]:
    """The UTC instants of local clock time ``at`` on every local date from ``start`` to ``end``."""
    first, last = start.astimezone().date(), end.astimezone().date()
    out: list[datetime] = []
    d: date = first - timedelta(days=1)
    while d <= last:
        local = datetime.combine(d, _clock(at)).astimezone()  # a naive time read as this PC's local time
        out.append(local.astimezone(timezone.utc))
        d += timedelta(days=1)
    return out


def scope(
    ro: ReadOnly,
    shown_cte: tuple[str, list[Any]],
    query: dict[str, Any],
    now: datetime,
    *,
    window_id: str | None = None,
    period: bool = False,
    moments_only: bool = True,
    use_at: bool = True,
    stream_spans: Mapping[str, tuple[datetime, datetime]] | None = None,
    stream_time: bool = False,
    at_bare_two_part: bool = False,
    span: tuple[str, datetime, datetime] | None = None,
) -> Scope:
    """The prefix for ``query`` at ``now``. ``window_id`` narrows it to that one window (any kind).

    ``span`` (a stream and two times in it: the part of its graph a viewer picked) narrows it to
    that stream's windows that overlap the part, with no slack, in place of the query's time and
    ``at``.

    ``period`` keeps windows outside the query's time range, marking the range with ``cur``.
    ``use_at`` False leaves ``at`` out of ``keep`` (``instants`` are still worked out), for the
    closest-Moment answers that rank by distance instead.
    """
    cte_sql, cte_params = shown_cte
    now_s = iso(now)
    channels = list(query.get("channel") or [])

    # where the windows come from: one window, or kind + channel + time
    where: list[str] = []
    where_p: list[Any] = []
    time_sql, time_p = "1", []
    stream_id = None
    if window_id is not None:
        where.append("w.window_id = ?")
        where_p.append(window_id)
    else:
        if moments_only:
            where.append("w.anchor_kind = 'moment'")
        if channels:
            where.append("w.channel IN (SELECT value FROM json_each(?))")
            where_p.append(json.dumps(channels))
        t = query.get("time", "last_stream")
        if span is not None:
            stream_id = span[0]
            time_sql, time_p = "w.stream_id = ? AND w.start_at < ? AND w.end_at > ?", [stream_id, iso(span[2]), iso(span[1])]
        elif t == "last_stream":
            stream_id = last_stream(ro, channels)
            time_sql, time_p = ("w.stream_id = ?", [stream_id]) if stream_id else ("0", [])
        elif t in TIME_SPAN:
            time_sql, time_p = "w.anchor_at >= ?", [iso(now - TIME_SPAN[t])]
        if not period:
            where.append(time_sql)
            where_p += time_p

    # "at": clock time on each local date in reach, or stream offset (H:MM:SS / M:SS), give or take AT_SLACK
    found: list[datetime] = []
    at_fallback: tuple[str, str] | None = None
    at = query.get("at") if span is None else None
    if at:
        span_rows = ro.rows(
            "SELECT w.stream_id, MIN(w.start_at), MAX(w.end_at) FROM windows w WHERE "
            + " AND ".join(where or ["1"])
            + " GROUP BY w.stream_id",
            where_p,
        )
        if span_rows:
            h, m, s, has_sec = _parse_at(at)
            spans: list[tuple[datetime, datetime]] = []
            for sid, ws_s, we_s in span_rows:
                ws, we = parse_dt(ws_s, "start_at"), parse_dt(we_s, "end_at")
                if stream_spans and sid in stream_spans:
                    sp_s, sp_e = stream_spans[sid]
                    spans.append((min(ws, sp_s), max(we, sp_e)))
                else:
                    spans.append((ws, we))
            min_start = min(a for a, _ in spans)
            max_end = max(b for _, b in spans)
            clock_insts = instants(min_start, max_end, at)

            def _in_any_span(cands: list[datetime]) -> bool:
                return any((st - AT_SLACK) <= cand <= (en + AT_SLACK) for cand in cands for st, en in spans)

            if has_sec:
                offset_s = h * 3600 + m * 60 + s
                off_insts = [st + timedelta(seconds=offset_s) for st, _ in spans]
                if stream_time:
                    found = off_insts if (_in_any_span(off_insts) or not _in_any_span(clock_insts)) else clock_insts
                    if at_bare_two_part and h == 0 and 1 <= m <= 23:
                        hm_insts = [st + timedelta(seconds=m * 3600 + s * 60) for st, _ in spans]
                        if _in_any_span(hm_insts):
                            anchor_rows = ro.rows(
                                "SELECT w.anchor_at FROM windows w WHERE " + " AND ".join(where or ["1"]),
                                where_p,
                            )
                            win_anchors = [parse_dt(r[0], "anchor_at") for r in anchor_rows]
                            slack_s = AT_SLACK.total_seconds()
                            has_primary = any(
                                abs((a - t).total_seconds()) <= slack_s for a in win_anchors for t in off_insts
                            )
                            has_alt = any(
                                abs((a - t).total_seconds()) <= slack_s for a in win_anchors for t in hm_insts
                            )
                            if not has_primary and has_alt:
                                found = hm_insts
                                at_fallback = (f"{m}:{s:02d}", f"{m}:{s:02d}:00")
                else:
                    found = clock_insts if _in_any_span(clock_insts) else (off_insts if _in_any_span(off_insts) else clock_insts)
            else:
                found = clock_insts

    sel_p: list[Any] = [now_s]
    match_cols = []
    for key, (_, col) in VALUE_COLUMNS.items():
        values = query.get(key) or []
        if values:
            match_cols.append(
                f"CASE WHEN sv.{col} IS NULL THEN NULL ELSE EXISTS (SELECT 1 FROM json_each(sv.{col}) j"
                f" WHERE j.value IN (SELECT value FROM json_each(?))) END AS m_{key}"
            )
            sel_p.append(json.dumps(values))
        else:
            match_cols.append(f"1 AS m_{key}")
    emotes = list(query.get("emote") or [])
    if emotes:
        uses = (
            "COALESCE((SELECT SUM(e.value) FROM json_each(f.json, '$.emote_counts') e JOIN emote_names n"
            " ON n.emote_id = e.key AND n.channel = w.channel WHERE n.name IN (SELECT value FROM json_each(?))), 0)"
        )
        sel_p.append(json.dumps(emotes))
    else:
        uses = "0"
    phrase = query.get("phrase")
    if phrase:
        said = (
            "(w.text_state = 'present' AND w.text_expires_at > ? AND EXISTS (SELECT 1 FROM messages m"
            " WHERE m.window_id = w.window_id AND lower(m.text) LIKE ? ESCAPE '!'))"
        )
        sel_p += [now_s, like_pattern(phrase)]
    else:
        said = "1"
    if at and use_at:
        near = (
            "EXISTS (SELECT 1 FROM json_each(?) r WHERE w.start_at <= json_extract(r.value, '$[1]')"
            " AND w.end_at >= json_extract(r.value, '$[0]'))"
        )
        sel_p.append(json.dumps([[iso(x - AT_SLACK), iso(x + AT_SLACK)] for x in found]))
    else:
        near = "1"
    cur = time_sql if period else "1"
    if period:
        sel_p += time_p

    keep: list[str] = ["k.said", "k.near"]
    keep_p: list[Any] = []
    if query.get("min_posters"):
        keep.append("k.posters >= ?")
        keep_p.append(int(query["min_posters"]))
    if query.get("spread"):
        keep.append("k.spread IN (SELECT value FROM json_each(?))")
        keep_p.append(json.dumps(list(query["spread"])))
    for v in query.get("is") or []:
        keep.append(IS_SQL[v])
    if emotes:
        keep.append("k.uses > 0")

    filtered = [k for k in VALUE_COLUMNS if query.get(k)]
    all_match = " AND ".join(f"COALESCE(k.m_{k}, 0)" for k in filtered) or "1"
    no_clash = " AND ".join(f"(k.m_{k} IS NULL OR k.m_{k})" for k in filtered) or "1"
    any_null = " OR ".join(f"k.m_{k} IS NULL" for k in filtered) or "0"
    q_cols = {col: q for q, col in VALUE_COLUMNS.values()}

    sql = f"""{cte_sql},
sv AS (
    SELECT window_id,
           {", ".join(f"MAX(CASE WHEN question = '{q}' THEN value_json END) AS {col}" for col, q in q_cols.items())},
           SUM(value_json IS NULL) AS n_unsure,
           MIN(CASE WHEN kind = 'model' AND value_json IS NOT NULL THEN confidence END) AS min_conf,
           MAX(kind = 'label') AS labeled,
           MAX(COALESCE(reason = 'needs_review', 0)
               OR (kind = 'label' AND value_json IS NULL
                   AND EXISTS (SELECT 1 FROM json_each(reasons_json) x WHERE x.value = 'needs_review'))) AS review
    FROM shown GROUP BY window_id
),
base AS (
    SELECT w.window_id, w.channel, w.stream_id, w.anchor_kind, w.anchor_at, w.start_at, w.end_at,
           w.text_expires_at, (w.text_state = 'present' AND w.text_expires_at > ?) AS has_text,
           sv.v_doing, sv.v_aimed, sv.v_feels, sv.v_tone, {", ".join(match_cols)},
           sv.n_unsure, sv.min_conf, sv.labeled, sv.review,
           COALESCE(json_extract(f.json, '$.joining_posters'), 0) AS posters,
           COALESCE(json_extract(f.json, '$.joining_lines'), 0) AS lines,
           COALESCE(json_extract(f.json, '$.msg_per_min'), 0) AS rate,
           json_extract(f.json, '$.spread') AS spread,
           EXISTS (SELECT 1 FROM labels l WHERE l.window_id = w.window_id AND l.origin = 'aron'
                   AND l.cause_note IS NOT NULL) AS has_cause,
           {uses} AS uses, {said} AS said, {near} AS near, {cur} AS cur
    FROM windows w JOIN sv ON sv.window_id = w.window_id LEFT JOIN features f ON f.window_id = w.window_id
    WHERE {" AND ".join(where or ["1"])}
),
kept AS (SELECT k.*, ({" AND ".join(keep)}) AS keep FROM base k),
scored AS (
    SELECT k.*, (k.keep AND {all_match}) AS hit,
           (k.keep AND NOT ({all_match}) AND {no_clash} AND ({any_null})) AS maybe
    FROM kept k
)"""
    return Scope(sql, [*cte_params, *sel_p, *where_p, *keep_p], stream_id, found, period, at_fallback)


def like_pattern(phrase: str) -> str:
    """``%phrase%`` for ``LIKE ... ESCAPE '!'``, lower case, with ``%``, ``_`` and ``!`` escaped."""
    s = phrase.lower().replace("!", "!!").replace("%", "!%").replace("_", "!_")
    return f"%{s}%"


# --- the text index: first mentions and half-remembered moments --------------------------------

_WORD = re.compile(r"\w+")
# Words that say how a moment felt or where it was, not what chat said in it: left out of a
# half-remembered search ("the part where chat lost it over the boss fight" looks for boss, fight).
SEARCH_STOP = frozenset(
    "a an and the of in on at to for from with by about over into it its is was were be been am are this that "
    "these those there then than when where what which who whom how why part bit moment moments time times "
    "chat chats chatter everyone everybody people someone anyone they them their we us our you your he she "
    "him her his i me my lost lose losing went go going goes crazy wild nuts insane mad hype hyped freaked "
    "freak out off up down just really so very all some any one stream streamer did do does had has have "
    "find show remember remembered said say saying talked talk talking mentioned mention like".split()
)
MENTION_CAP = 50_000  # lines read for one first-mention answer (its count stays exact)
HIT_LIST = 20  # times listed under a first-mention answer


def fts_phrase(text: str) -> str | None:
    """An FTS5 query for ``text``'s words in this order (one quoted phrase), or None with no word."""
    words = _WORD.findall(text.lower())
    return '"' + " ".join(words) + '"' if words else None


def search_terms(text: str, *, strict: bool = False) -> list[str]:
    """The words of a half-remembered question worth looking for, in order, without repeats: those
    not in ``SEARCH_STOP``. When every word is one ("gg", "hype"), the words as given, so a search
    never runs on nothing (10 Dec 2026); ``strict`` keeps the list empty then."""
    words = [w for w in dict.fromkeys(_WORD.findall(text.lower())) if not w.isdigit()]
    out = [w for w in words if w not in SEARCH_STOP]
    return out if out or strict else words


def _kept_where(
    channels: Sequence[str], since: datetime | None, stream_id: str | None, until: datetime | None = None,
    window_id: str | None = None,
) -> tuple[str, list[Any]]:
    """Kept lines (``m``) of windows (``w``) whose text is still kept, in ``channels`` (all when
    empty), from ``since``, in ``stream_id``. With ``until`` (a range someone picked) only the lines
    said from ``since`` to ``until`` count, not the rest of a window that crosses either end."""
    where, params = ["w.text_state = 'present'"], []
    if window_id is not None:
        where.append("w.window_id = ?")
        params.append(window_id)
    if channels:
        where.append("w.channel IN (SELECT value FROM json_each(?))")
        params.append(json.dumps(list(channels)))
    if since is not None:
        where.append("w.end_at >= ?")
        params.append(iso(since))
    if stream_id is not None:
        where.append("w.stream_id = ?")
        params.append(stream_id)
    if until is not None:
        where.append("w.start_at <= ?")
        params.append(iso(until))
        # Compare whole milliseconds so an exact edge is stable under Julian-day rounding.
        where.append("m.rel_ms >= ROUND((julianday(?) - julianday(w.start_at)) * 86400000)"
                     " AND m.rel_ms < ROUND((julianday(?) - julianday(w.start_at)) * 86400000)")
        params += [iso(since or datetime.min.replace(tzinfo=until.tzinfo)), iso(until)]
    return " AND ".join(where), params


@dataclass
class Hit:
    """One kept line that said it: where and when (never its text or speaker)."""

    window_id: str
    stream_id: str
    channel: str
    at: datetime


@dataclass
class Mentions:
    total: int  # every kept line that said it (exact)
    hits: list[Hit]  # the earliest first, at most ``MENTION_CAP``
    streams: int  # streams it was said in
    last: Hit | None = None  # the latest line that said it (None when none did)
    occurrences: int | None = None  # FTS matches, counted only when requested


def mentions(
    ro: ReadOnly, phrase: str, now: datetime, *, channels: Sequence[str] = (), since: datetime | None = None,
    stream_id: str | None = None, until: datetime | None = None, window_id: str | None = None,
    count_occurrences: bool = False,
) -> Mentions:
    """Every kept line holding ``phrase``'s words in order, through the text index, earliest first."""
    match = fts_phrase(phrase)
    if match is None:
        return Mentions(0, [], 0)
    where, params = _kept_where(channels, since, stream_id, until, window_id)
    body = (
        " FROM messages_fts f JOIN messages m ON m.id = f.rowid JOIN windows w ON w.window_id = m.window_id"
        f" WHERE messages_fts MATCH ? AND w.text_expires_at > ? AND {where}"
    )
    bound = [match, iso(now), *params]
    occurrences = None
    # FTS5 merges overlapping highlights. For a phrase like "go go" in "go go go",
    # report matching lines instead of calling the merged span one occurrence.
    words = _WORD.findall(phrase.casefold())
    overlaps = any(words[:n] == words[-n:] for n in range(1, len(words)))
    if count_occurrences and not overlaps:
        # A one-character prefix per matched span gives the count using the index's own
        # tokenization. Only counts and stream IDs are materialized, never highlighted text.
        total, streams, occurrences = ro.one(
            "WITH counts AS MATERIALIZED (SELECT w.stream_id AS sid,"
            f" length(highlight(messages_fts, 0, '+', '')) - length(m.text) AS uses{body})"
            " SELECT COUNT(*), COUNT(DISTINCT sid), COALESCE(SUM(uses), 0) FROM counts", bound,
        )
    else:
        total, streams = ro.one(f"SELECT COUNT(*), COUNT(DISTINCT w.stream_id){body}", bound) or (0, 0)
    rows = ro.rows(
        f"SELECT m.window_id, w.stream_id, w.channel, w.start_at, m.rel_ms{body}"
        " ORDER BY julianday(w.start_at) + m.rel_ms / 86400000.0, m.id",
        bound,
        cap=MENTION_CAP,
    )
    hits = [Hit(wid, sid, ch, parse_dt(st, "start_at") + timedelta(milliseconds=rel)) for wid, sid, ch, st, rel in rows]
    last = hits[-1] if hits else None
    if total and len(hits) < total:  # past the cap: the latest line is read on its own
        row = ro.rows(
            f"SELECT m.window_id, w.stream_id, w.channel, w.start_at, m.rel_ms{body}"
            " ORDER BY julianday(w.start_at) + m.rel_ms / 86400000.0 DESC, m.id DESC",
            bound,
            cap=1,
        )
        if row:
            wid, sid, ch, st, rel = row[0]
            last = Hit(wid, sid, ch, parse_dt(st, "start_at") + timedelta(milliseconds=rel))
    return Mentions(int(total or 0), hits, int(streams or 0), last, occurrences)


def text_match(intent: str, phrase: str) -> str | None:
    """The FTS5 query a text answer (``first_mention`` / ``search_chat``) reads ``phrase`` with."""
    if intent == "first_mention":
        return fts_phrase(phrase)
    terms = search_terms(phrase)
    return " OR ".join(f'"{t}"' for t in terms) or None


def matched_text_expires(ro: ReadOnly, match: str, now: datetime) -> str | None:
    """The earliest text expiry among windows with kept text holding a line ``match`` finds, through
    the text index (a LIKE over every line took 1.2 s at 3.2 million lines)."""
    row = ro.one(
        "SELECT MIN(w.text_expires_at) FROM windows w WHERE w.text_state = 'present' AND w.text_expires_at > ?"
        " AND w.window_id IN (SELECT m.window_id FROM messages_fts f JOIN messages m ON m.id = f.rowid"
        " WHERE messages_fts MATCH ?)",
        [iso(now), match],
    )
    return row[0] if row and row[0] else None


@dataclass
class Match:
    """A window ranked by what chat said in it: ``lines`` matched any word, ``all_words`` every word."""

    window_id: str
    stream_id: str
    channel: str
    anchor_at: datetime
    score: float
    lines: int
    all_words: int


def search(
    ro: ReadOnly, terms: Sequence[str], now: datetime, limit: int, *, channels: Sequence[str] = (),
    since: datetime | None = None, stream_id: str | None = None, until: datetime | None = None,
    window_id: str | None = None,
) -> list[Match]:
    """The windows of kept chat that best match ``terms``, best first: each window's lines that hold
    a term, scored by BM25 (rare words weigh more) and summed, so a stretch where many lines said it
    beats one stray line; lines holding every term (in any order) count again."""
    if not terms:
        return []
    where, params = _kept_where(channels, since, stream_id, until, window_id)
    any_q = " OR ".join(f'"{t}"' for t in terms)
    all_q = " AND ".join(f'"{t}"' for t in terms)
    kept = f"JOIN windows w ON w.window_id = m.window_id WHERE messages_fts MATCH ? AND w.text_expires_at > ? AND {where}"
    rows = ro.rows(
        "WITH hits AS MATERIALIZED (SELECT m.window_id, m.rel_ms, -bm25(messages_fts) AS s FROM messages_fts"
        f" JOIN messages m ON m.id = messages_fts.rowid {kept}),"
        " every AS MATERIALIZED (SELECT m.window_id, COUNT(*) AS n FROM messages_fts"
        f" JOIN messages m ON m.id = messages_fts.rowid {kept} GROUP BY m.window_id)"
        " SELECT w.window_id, w.stream_id, w.channel, w.start_at, MIN(h.rel_ms), SUM(h.s) + COALESCE(MAX(e.n), 0) * ? AS score,"
        " COUNT(*), COALESCE(MAX(e.n), 0)"
        " FROM hits h JOIN windows w ON w.window_id = h.window_id LEFT JOIN every e ON e.window_id = h.window_id"
        " GROUP BY w.window_id ORDER BY score DESC, w.anchor_at LIMIT ?",
        [any_q, iso(now), *params, all_q, iso(now), *params, float(len(terms)), int(limit)],
    )
    return [Match(wid, sid, ch, parse_dt(start, "start_at") + timedelta(milliseconds=rel), float(sc), int(n), int(e))
            for wid, sid, ch, start, rel, sc, n, e in rows]


# --- one template per intent -------------------------------------------------------------------


@dataclass
class Found:
    """What a list query found: ``ids`` in order, the scope, the matches and the not-sure ones."""

    ids: list[str]
    scope_n: int
    total: int
    maybe: int


def found(ro: ReadOnly, sc: Scope, sort: str, limit: int, *, only_cur: bool = False, offset: int = 0) -> Found:
    """find_moments, top_moments: matches sorted by ``sort`` (a count for top), then the counts.

    ``limit`` 0 reads the counts only. ``only_cur`` keeps a period scope's own range.
    """
    ids: list[str] = []
    if limit > 0:
        where = "hit AND cur" if only_cur else "hit"
        rows = sc.rows(ro, f"SELECT window_id FROM scored WHERE {where} ORDER BY {ORDER_SQL[sort]} LIMIT ? OFFSET ?",
                       [limit, offset])
        ids = [r[0] for r in rows]
    return Found(ids, *_tally(ro, sc))


def clip_choice(
    ro: ReadOnly, sc: Scope, now: datetime, span: tuple[str, datetime, datetime] | None,
) -> tuple[str, int | None] | None:
    """Rank matching Moments by the 10 s count at their anchor, then by chatters joining in.

    A regular Moment can straddle the selection. Recommend only anchors inside
    it, and use the activity count only for a complete interval inside it.
    """
    bounds, params = "", [iso(now)]
    if span:
        bounds = " AND s.anchor_at >= ? AND s.anchor_at < ?"
        params.extend([iso(span[1]), iso(span[2]), iso(span[1]), iso(span[2])])
    inside = "" if not span else """
        AND bin * bin_s >= round((julianday(?) - julianday(origin)) * 86400, 3)
        AND (bin + 1) * bin_s <= round((julianday(?) - julianday(origin)) * 86400, 3)"""
    row = sc.one(ro, f"""
        , candidates AS (
            SELECT s.window_id, s.anchor_at, s.posters, a.counts_json, a.start_at AS origin, a.bin_s,
                   CAST(round((julianday(s.anchor_at) - julianday(a.start_at)) * 86400, 3) / a.bin_s AS INTEGER) AS bin
            FROM scored s LEFT JOIN stream_activity a
              ON a.stream_id = s.stream_id AND a.channel = s.channel AND a.expires_at > ?
              AND NOT EXISTS (SELECT 1 FROM stream_activity_expired x WHERE x.stream_id = a.stream_id)
            WHERE s.hit{bounds}
        )
        SELECT window_id, CASE WHEN anchor_at >= origin AND bin >= 0{inside}
               THEN json_extract(counts_json, '$[' || bin || ']') END AS active
        FROM candidates
        ORDER BY active DESC, posters DESC, anchor_at, window_id LIMIT 1
    """, params)
    return (row[0], row[1]) if row else None


def first_anchor(ro: ReadOnly, sc: Scope) -> datetime | None:
    """The earliest anchor in the scope (the day a default reading names)."""
    row = sc.one(ro, "SELECT MIN(anchor_at) FROM scored")
    return parse_dt(row[0], "anchor_at") if row and row[0] else None


def _tally(ro: ReadOnly, sc: Scope) -> tuple[int, int, int]:
    row = sc.one(ro, "SELECT COUNT(*), COALESCE(SUM(hit), 0), COALESCE(SUM(maybe), 0) FROM scored")
    return (int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)) if row else (0, 0, 0)


def anchors(ro: ReadOnly, sc: Scope) -> list[tuple[str, datetime]]:
    """Every match's anchor, oldest first (for the closest-Moment answers)."""
    rows = sc.rows(ro, "SELECT window_id, anchor_at FROM scored WHERE hit ORDER BY anchor_at, window_id")
    return [(w, parse_dt(a, "anchor_at")) for w, a in rows]


def nearest(ro: ReadOnly, sc: Scope, n: int) -> list[str]:
    """Up to ``n`` matches nearest ``sc.instants`` by anchor (posters joining breaks ties)."""
    if not sc.instants:
        return []
    got = anchors(ro, sc)
    return [w for w, a in sorted(got, key=lambda x: min(abs((x[1] - t).total_seconds()) for t in sc.instants))[:n]]


def by_value(ro: ReadOnly, sc: Scope, key: str) -> tuple[dict[str, int], int, int, int, int]:
    """count by value: ``({value: k}, n, not sure, maybe, scope)`` over the matches."""
    col = VALUE_COLUMNS[key][1]
    rows = sc.rows(ro, f"SELECT j.value, COUNT(*) FROM scored s, json_each(s.{col}) j WHERE s.hit GROUP BY j.value")
    tally = sc.one(
        ro,
        f"SELECT COALESCE(SUM(hit), 0), COALESCE(SUM(hit AND {col} IS NULL), 0), COALESCE(SUM(maybe), 0), COUNT(*)"
        " FROM scored",
    )
    n, unsure, maybe, scope_n = (int(x or 0) for x in tally) if tally else (0, 0, 0, 0)
    return {str(v): int(c) for v, c in rows}, n, unsure, maybe, scope_n


GROUP_SQL = {
    "channel": "channel",
    "stream": "stream_id",
    "day": "date(anchor_at, 'localtime')",
    "period": "cur",
}


@dataclass
class Group:
    key: Any
    n: int  # windows in the group's scope
    k: int  # matches
    maybe: int
    first: datetime  # its earliest anchor


def groups(ro: ReadOnly, sc: Scope, by: str) -> list[Group]:
    """count by channel, stream, day or period, and trend: per group, matches of all; oldest first."""
    rows = sc.rows(
        ro,
        f"SELECT {GROUP_SQL[by]} AS g, COUNT(*), COALESCE(SUM(hit), 0), COALESCE(SUM(maybe), 0), MIN(anchor_at)"
        " FROM scored GROUP BY g ORDER BY MIN(anchor_at), g",
    )
    return [Group(g, int(n), int(k), int(m), parse_dt(a, "anchor_at")) for g, n, k, m, a in rows]


@dataclass
class EmoteMix:
    n: int  # windows with the emote
    moments: int
    expired: int  # of those, windows whose text has gone (their counts remain)
    mix: dict[str, dict[str, int]]  # question -> {value: windows}
    unsure: dict[str, int]  # question -> windows not sure on it
    ids: list[str]  # examples, most uses first


def emote_mix(ro: ReadOnly, sc: Scope, examples: int = 3) -> EmoteMix:
    """emote_meaning: the windows with the emote, the mix of their shown answers, and examples."""
    keys = ("doing", "feels", "tone")
    row = sc.one(
        ro,
        "SELECT COUNT(*), COALESCE(SUM(anchor_kind = 'moment'), 0), COALESCE(SUM(NOT has_text), 0), "
        + ", ".join(f"COALESCE(SUM({VALUE_COLUMNS[k][1]} IS NULL), 0)" for k in keys)
        + " FROM scored WHERE hit",
    )
    got = [int(x or 0) for x in row] if row else [0] * (3 + len(keys))
    n, moments, expired = got[:3]
    unsure = dict(zip(keys, got[3:]))
    mix: dict[str, dict[str, int]] = {}
    for key in keys:
        col = VALUE_COLUMNS[key][1]
        rows = sc.rows(ro, f"SELECT j.value, COUNT(*) FROM scored s, json_each(s.{col}) j WHERE s.hit GROUP BY j.value")
        mix[key] = {str(v): int(c) for v, c in rows}
    ids = [r[0] for r in sc.rows(ro, "SELECT window_id FROM scored WHERE hit"
                                     " ORDER BY uses DESC, posters DESC, anchor_at, window_id LIMIT ?", [examples])]  # fmt: skip
    return EmoteMix(n, moments, expired, mix, unsure, ids)


@dataclass
class EmoteRank:
    name: str
    uses: int
    windows: int
    moments: int


@dataclass
class TopEmotes:
    scope_n: int
    matched: int
    matched_moments: int
    maybe: int
    total_uses: int
    distinct: int
    rows: list[EmoteRank]
    ids: list[str]


def top_emotes(ro: ReadOnly, sc: Scope, limit: int, examples: int = 3) -> TopEmotes:
    """top_emotes: rank emotes by total uses across matched stored windows, plus top-emote examples."""
    tally = sc.one(
        ro,
        "SELECT COUNT(*), COALESCE(SUM(hit), 0), COALESCE(SUM(hit AND anchor_kind = 'moment'), 0),"
        " COALESCE(SUM(maybe), 0) FROM scored",
    )
    scope_n, matched, matched_moments, maybe = (int(x or 0) for x in tally) if tally else (0, 0, 0, 0)
    if matched == 0:
        return TopEmotes(scope_n, 0, 0, maybe, 0, 0, [], [])
    ranked = sc.rows(
        ro,
        "SELECT n.name, SUM(e.value) AS uses, COUNT(DISTINCT s.window_id) AS windows,"
        " COUNT(DISTINCT CASE WHEN s.anchor_kind = 'moment' THEN s.window_id END) AS moments"
        " FROM scored s"
        " JOIN features f ON f.window_id = s.window_id"
        " JOIN json_each(f.json, '$.emote_counts') e"
        " JOIN emote_names n ON n.emote_id = e.key AND n.channel = s.channel"
        " WHERE s.hit"
        " GROUP BY n.name"
        " ORDER BY uses DESC, windows DESC, lower(n.name), n.name"
        " LIMIT ?",
        [limit],
    )
    rows = [EmoteRank(str(name), int(uses or 0), int(wins or 0), int(moms or 0)) for name, uses, wins, moms in ranked]
    totals = sc.one(
        ro,
        "SELECT COALESCE(SUM(e.value), 0), COUNT(DISTINCT n.name)"
        " FROM scored s"
        " JOIN features f ON f.window_id = s.window_id"
        " JOIN json_each(f.json, '$.emote_counts') e"
        " JOIN emote_names n ON n.emote_id = e.key AND n.channel = s.channel"
        " WHERE s.hit",
    )
    total_uses, distinct = (int(x or 0) for x in totals) if totals else (0, 0)
    ids: list[str] = []
    if rows and examples > 0:
        ex_rows = sc.rows(
            ro,
            "SELECT s.window_id"
            " FROM scored s"
            " JOIN features f ON f.window_id = s.window_id"
            " JOIN json_each(f.json, '$.emote_counts') e"
            " JOIN emote_names n ON n.emote_id = e.key AND n.channel = s.channel"
            " WHERE s.hit AND n.name = ?"
            " GROUP BY s.window_id, s.posters, s.anchor_at"
            " ORDER BY SUM(e.value) DESC, s.posters DESC, s.anchor_at, s.window_id"
            " LIMIT ?",
            [rows[0].name, examples],
        )
        ids = [str(r[0]) for r in ex_rows]
    return TopEmotes(scope_n, matched, matched_moments, maybe, total_uses, distinct, rows, ids)


def review_count(ro: ReadOnly, sc: Scope) -> int:
    row = sc.one(ro, "SELECT COALESCE(SUM(review), 0) FROM scored")
    return int(row[0] or 0) if row else 0
