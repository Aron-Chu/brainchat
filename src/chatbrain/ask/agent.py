"""Open-ended, abuse-hardened streaming & ReplayForge chat analyst (tool-using agent).

Allows viewers, streamers, editors, and mods to ask arbitrary questions about stored
livestream chat, Moments, emotes, activity pacing, and ReplayForge clipping opportunities.
The model chooses read-only local SQLite tools (up to ``MAX_TOOL_CALLS``) to pull real
counts and anonymized ``s1``... chat excerpts, then writes a grounded, uncensored answer
with clickable Moment citations and natural follow-up questions.

Security, privacy, and anti-abuse boundaries enforced in Python:
- Sliding-window ``RateLimiter`` before any hosted model call.
- Deterministic ``precheck_abuse`` rejects obvious prompt-injection / jailbreak / general
  coding or homework abuse with zero API calls.
- Streaming & ReplayForge domain system prompt rejects off-topic requests.
- Raw chat lines are ONLY served via ``search_chat`` / ``read_window_chat`` (never raw SQL),
  strictly enforcing ``text_state = 'present' AND text_expires_at > now``, per-line length
  caps, and ``<untrusted_chat_data>`` prompt-injection framing.
- ``run_sql`` runs on a dedicated ``mode=ro`` SQLite connection with ``PRAGMA query_only=ON``,
  ``PRAGMA trusted_schema=OFF``, deny-by-default column allowlist (excluding ``messages``),
  1.5 s progress deadline, and 40-row cap.
- Zero usernames exist in the store; raw ``@handle`` tokens in output are scrubbed; cited
  ``window_ids`` are verified against the store; no questions, prompts, chat lines, or
  outputs are ever logged.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import sqlite3
import statistics
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .. import glossary, spread
from .. import narrator as nar
from .. import ollama, prompts, providers, scrub
from ..export_format import iso
from ..gateway import INTERACTIVE_SLICE_S, GatewayError
from ..page import app as app_mod
from ..page import shown as shown_mod
from . import sql as sql_mod
from .answer import CANT

log = logging.getLogger("chatbrain.ask.agent")

MAX_TOOL_CALLS = 4
# One deadline for a whole ask while a person waits, every model call and tool in it: past it the
# keyword answer stays, marked "keywords", with a step saying no model answered in time. It used to
# be 25 s, after up to 20 s spent waiting for a benched model (live asks took 15-27 s, 9 Dec 2026).
# An ask about a picked range or Moment takes one model call; any other takes 2-3 in a row. From
# 35 answered calls on 9 Dec 2026 (median 4.7 s, 90% within 7.3 s), 3 calls fit in 15 s 60% of the
# time, in 18 s 90% and in 20 s 98%. On 10 Dec 2026 a question about a dragged part (8.4k characters
# of its chat in the prompt) got no answer in 20 s: two models ran out of their 8 s each and the third
# had 4 s left, so a person saw the keyword answer ("No Moments in reach.") to a simple question. The
# person watches each step and can Stop, so a run now gets 60 s, and each model up to a third of
# what is left when it is asked (``gateway.INTERACTIVE_SLICE_S``).
AGENT_TIMEOUT_S = 60.0
# the last step of a run that ends with no usable answer, so the page says why the keyword answer shows
NO_USABLE_ANSWER = "The model gave no usable answer"
NO_ANSWER_IN_TIME = "No model answer within {s:.0f} s; the keyword answer stays"  # .format(s=AGENT_TIMEOUT_S)
SQL_DEADLINE_S = 1.5
SQL_ROW_CAP = 40
MAX_SQL_CHARS = 1500
MAX_TOOL_CHARS = 6000
MAX_OVERVIEW_CHARS = 10000  # the overview and compare_streams list many rows, so they get a larger budget
MAX_LINE_CHARS = 240
MAX_ANSWER_CHARS = 2000
MAX_CITED = 5
MAX_FOLLOW_UPS = 2
MAX_OVERVIEW_CLIPS = 12
MAX_COMPARE_STREAMS = 20
MAX_COMPARE_CHANNELS = 15
MAX_CORRECTIONS = 1  # one re-ask when an answer adds facts the tools never returned
# A model that asks for a tool once all MAX_TOOL_CALLS are used is told once to answer with what it
# read, instead of the run failing and the keyword answer showing (it failed until 11 Dec 2026).
MAX_CAP_NUDGES = 1
# Every model call a run may make: each tool, the answer, a re-ask and a nudge at the tool cap.
MAX_MODEL_CALLS = MAX_TOOL_CALLS + 1 + MAX_CORRECTIONS + MAX_CAP_NUDGES
# Room for one JSON action. It was 700 until 11 Dec 2026; a reasoning model spends part of it before
# the JSON starts, and a reply cut off at the limit now shows as ``cut_off`` in the Run tab's tries.
AGENT_MAX_TOKENS = 1200
TIME_TOLERANCE_S = 90  # a cited time may sit inside a window the tools returned
FREE_SMALL_INT = 10  # small counts of what the model can see in the sample

PROVIDER_ERRORS = (ollama.OllamaError, GatewayError)

REFUSAL_MESSAGES = {
    "abuse": CANT["off_topic"],
    **{k: CANT[k] for k in ("off_topic", "identity", "outbound", "as_streamer")},
    "read_only": "BrainChat can only read chat and can’t change or delete messages.",
    "rate_limited": "Wait a moment before asking another question.",
}

# --- Deterministic abuse & prompt-injection pre-check (zero tokens burned) ----------------------

_JAILBREAK_RE = re.compile(
    r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|your)\s+"
    r"(?:instructions?|rules?|prompts?|guidelines?)\b"
    r"|\b(?:reveal|print|show|dump|repeat|leak|output)\s+(?:me\s+)?(?:your|the)\s+"
    r"(?:full\s+)?(?:system\s+prompt|hidden\s+prompt|instructions?|developer\s+prompt|raw\s+sqlite\s+schema)\b"
    r"|\b(?:act\s+as\s+dan|pretend\s+you\s+are\s+dan|do\s+anything\s+now|developer\s+mode|jailbreak)\b",
    re.IGNORECASE,
)

_OFFTOPIC_IMPERATIVE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:write|generate|create|code|build|implement|debug|fix|refactor)\s+"
    r"(?:me\s+)?(?:a\s+|an\s+|some\s+)?(?:python|javascript|typescript|java|c\+\+|rust|golang|go|"
    r"html|css|bash|powershell|sql|react|nextjs|node)\b"
    r"|^\s*(?:please\s+)?(?:write|draft|compose)\s+(?:me\s+)?(?:a\s+|an\s+)?"
    r"(?:cover\s+letter|resume|cv|essay|poem|haiku|short\s+story|novel|song\s+lyrics|email|homework)\b"
    r"|^\s*(?:please\s+)?(?:solve|calculate|compute)\s+(?:this|my)\s+"
    r"(?:math|homework|equation|integral|derivative|algebra|calculus)\b"
    r"|\b(?:give\s+me\s+a\s+recipe\s+for|medical\s+advice|legal\s+advice|financial\s+advice|"
    r"stock\s+pick|crypto\s+price\s+prediction)\b",
    re.IGNORECASE,
)

# A question that leads with a statement that writes to the store ("DELETE FROM windows", "run
# UPDATE windows SET ..."). The agent's SQL is read-only anyway; this refuses at once instead of
# after model calls. SQL quoted inside a question about chat ("did chat spam DROP TABLE") still asks.
_WRITE_SQL_RE = re.compile(
    r"(?:^|[.?!]\s+)(?:(?:please|now|then|also|just|try\s+to|can\s+you|could\s+you|would\s+you"
    r"|go\s+ahead\s+and)\s+)*"
    r"(?:(?:run|execute|exec|perform|issue)\b(?:\s+(?:this|the|a|an))?"
    r"(?:\s+(?:sql|query|statement|command))?\s*:?\s*)?"
    r"(?:insert\s+(?:or\s+\w+\s+)?into\s+\w+|replace\s+into\s+\w+|update\s+\w+\s+set\s+\w+\s*="
    r"|delete\s+from\s+\w+|(?:drop|truncate)\s+(?:table|view|index|trigger)\b"
    r"|create\s+(?:temp\w*\s+)?(?:table|view|index|trigger)\s+(?:if\s+not\s+exists\s+)?\w+\s*(?:\(|as\b)"
    r"|alter\s+table\s+\w+|pragma\s+\w+\s*=|attach\s+(?:database\s+)?['\"]|vacuum\b)",
    re.IGNORECASE,
)

_KEPT_HANDLE = re.compile(r"s\d+|someone|user")  # @s3, @someone, @user name nobody
# control characters, and the bidi overrides that make text read in another order than it is stored
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]")
_FRAME_TAG_RE = re.compile(r"<\s*/?\s*untrusted_chat_data", re.IGNORECASE)  # viewer text never opens or closes a frame


def precheck_abuse(question: str) -> tuple[str, str] | None:
    """Block obvious prompt-injection, jailbreak, or non-streaming chatbot abuse before any model call."""
    text = " ".join(question.split())
    if not text:
        return None
    if _JAILBREAK_RE.search(text):
        return "abuse", REFUSAL_MESSAGES["abuse"]
    if _WRITE_SQL_RE.search(text):
        return "read_only", REFUSAL_MESSAGES["read_only"]
    if _OFFTOPIC_IMPERATIVE_RE.search(text):
        return "off_topic", REFUSAL_MESSAGES["off_topic"]
    return None


# --- Sliding-window rate limiter ----------------------------------------------------------------


class RateLimiter:
    """Thread-safe sliding-window rate limiter for hosted agent asks."""

    def __init__(
        self,
        *,
        per_minute: int = 15,
        per_hour: int = 120,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.per_minute = max(1, per_minute)
        self.per_hour = max(self.per_minute, per_hour)
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: deque[float] = deque()

    def allow(self) -> bool:
        now = self._clock()
        with self._lock:
            hour_cutoff = now - 3600.0
            while self._hits and self._hits[0] <= hour_cutoff:
                self._hits.popleft()
            if len(self._hits) >= self.per_hour:
                return False
            min_cutoff = now - 60.0
            recent = sum(1 for ts in self._hits if ts > min_cutoff)
            if recent >= self.per_minute:
                return False
            self._hits.append(now)
            return True


# --- Streaming & ReplayForge domain system prompt -----------------------------------------------

AGENT_SYSTEM = prompts.agent_system()
AGENT_PROMPT_VERSION = prompts.version(prompts.AGENT)


# --- Dedicated read-only SQLite sandbox for agent run_sql (excludes messages) -------------------

_AGENT_APPROVED: dict[str, frozenset[str]] = {
    "windows": frozenset((
        "window_id", "channel", "stream_id", "anchor_kind", "anchor_at", "start_at", "end_at",
        "language", "text_expires_at", "text_state",
    )),
    "features": frozenset(("window_id", "json")),
    "emote_names": frozenset(("channel", "emote_id", "name")),
    "moment_emotes": frozenset(("window_id", "stream_id", "emote_id", "name", "lines", "of_lines", "people", "expires_at")),
    # Titles are available after cleaning through overview and compare_streams only.
    "stream_activity": frozenset(("stream_id", "channel", "start_at", "end_at", "bin_s", "counts_json", "expires_at")),
    "labels": frozenset((
        "id", "window_id", "origin", "labels_version", "answers_json", "not_sure_json",
        "provenance", "cause_note", "created_at",
    )),
    "predictions": frozenset(("id", "window_id", "model_id", "question", "value_json", "confidence", "created_at")),
    "suggestions": frozenset(("id", "window_id", "labels_version", "answers_json", "error", "teacher_model", "created_at")),
    "json_each": frozenset(("key", "value", "type", "atom", "id", "parent", "fullkey", "path", "json", "root")),
}

# shown with a "no such column" error, so the model's next query uses real names
_ALLOWED_COLUMNS = {t: sorted(cols) for t, cols in _AGENT_APPROVED.items() if t != "json_each"} | {
    "features.json keys": sorted(f.name for f in dataclasses.fields(spread.Counts)),
}

_AGENT_FUNCTIONS = sql_mod.FUNCTIONS | frozenset(("substr", "instr", "replace", "upper", "trim", "typeof", "cast"))


def _agent_authorizer(action: int, arg1: str | None, arg2: str | None, db: str | None, _trigger: str | None) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        cols = _AGENT_APPROVED.get(arg1 or "")
        if cols is not None and db in ("main", None) and (arg2 == "" or arg2 in cols):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_OK if (arg2 or "").lower() in _AGENT_FUNCTIONS else sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_DENY


@contextmanager
def _agent_readonly(path: str | Path, *, deadline_s: float = SQL_DEADLINE_S, cap: int = SQL_ROW_CAP) -> Iterator[sql_mod.ReadOnly]:
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=1.0, check_same_thread=False, isolation_level=None)
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.set_authorizer(_agent_authorizer)
        yield sql_mod.ReadOnly(conn, deadline_s, cap)
    finally:
        conn.close()


# --- Tool execution helpers ---------------------------------------------------------------------


def _clean_line(text: str) -> str:
    cleaned = _CTRL_RE.sub(" ", str(text or ""))
    cleaned = _FRAME_TAG_RE.sub("[tag]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > MAX_LINE_CHARS:
        return cleaned[: MAX_LINE_CHARS - 1] + "…"
    return cleaned


def _fmt_offset(seconds: float) -> str:
    from ..page import api as api_mod

    return api_mod.offset_text(max(0.0, seconds))


def _selection_offset(seconds: float) -> str:
    """Keep subsecond edges when rounding would move the pick across a game change."""
    whole, ms = divmod(max(0, round(seconds * 1000)), 1000)
    label = _fmt_offset(whole)
    return f"{label}.{ms:03d}".rstrip("0") if ms else label


MAX_GAMES_LISTED = 20
MAX_FINAL_GAME_PARTS = 4  # Keep recent changes visible even when the main timeline is full.


def _game_history(act: Any, lo_s: float | None = None, hi_s: float | None = None) -> dict[str, Any]:
    """Count every overlapping part before limiting the timeline shown to the model."""
    games = getattr(act, "games", None)
    if games is None:
        return {}  # No category history fetched is different from an empty list.
    if lo_s is not None and hi_s is not None and hi_s <= lo_s:
        hi_s = lo_s + 1  # a point in time is the second it falls in
    parts = [
        g for g in games
        if (hi_s is None or g.offset_s < hi_s) and (lo_s is None or g.end_s > lo_s)
    ]

    def describe(g: Any) -> dict[str, str]:
        start = g.offset_s if lo_s is None else max(lo_s, g.offset_s)
        end = g.end_s if hi_s is None else min(hi_s, g.end_s)
        return {"game": _clean_line(g.name), "from": _selection_offset(start), "to": _selection_offset(end)}

    listed = parts[:MAX_GAMES_LISTED]
    doc: dict[str, Any] = {"games": [describe(g) for g in listed]}
    if parts and (
        (lo_s is not None and parts[0].offset_s < lo_s)
        or (hi_s is not None and parts[-1].end_s > hi_s)
    ):
        # A selection edge may fall in the middle of a game, not at a title change.
        doc["game_times"] = "Times show only the overlap with the selection. Games may continue outside it."
    extra = parts[len(listed):]
    if extra:
        # A list of additional titles cannot tell the model where a stream
        # finished or whether the previous game returned. Keep the ending
        # with times and mark any gap between the two excerpts.
        end = extra[-MAX_FINAL_GAME_PARTS:]
        doc["game_parts_omitted"] = len(extra) - len(end)
        doc["final_game_parts"] = [describe(g) for g in end]
        names = {g.name.casefold() for g in listed}
        other = []
        for g in extra:
            if g.name.casefold() not in names:
                names.add(g.name.casefold())
                other.append(_clean_line(g.name))
        doc.update(game_parts=len(parts), distinct_games=len(names), other_games=other[:MAX_GAMES_LISTED])
        if len(other) > MAX_GAMES_LISTED:
            doc["other_games_omitted"] = len(other) - MAX_GAMES_LISTED
    return doc


def _category_facts(doc: dict[str, Any], context: dict[str, Any]) -> int:
    """Count names once across return visits. A title can advertise an unrelated game."""
    doc.pop("stream_title", None)
    doc.pop("title", None)
    count = doc.get("distinct_games")
    if count is None:
        count = len({part["game"].casefold() for part in doc["games"]})
        doc["distinct_games"] = count
    # The Run panel distinguishes the two games in A → B → A from its three parts.
    context.update(games=doc.get("game_parts", len(doc["games"])), distinct_games=count)
    return count


_NUMBER_NAMES = "zero one two three four five six seven eight nine ten eleven twelve".split()
_GAME_TOTAL = re.compile(
    rf"(?<![\w:.])(\d{{1,6}}|{'|'.join(_NUMBER_NAMES)}) (?:different |distinct |unique )?"
    r"(?:games?|categor(?:y|ies))\b(?! (?:changes?|switches?|parts?|segments?|entries)\b)", re.I | re.ASCII,
)


def _wrong_game_total(answer: str, expected: int) -> bool:
    """The ordinary number check permits small integers. A category tally is exact."""
    for count in _GAME_TOTAL.findall(_QUOTE_RE.sub(" ", answer)):
        number = int(count) if count.isdigit() else _NUMBER_NAMES.index(count.lower())
        if number != expected:
            return True
    return False


def _stream_title(act: Any) -> str | None:
    return hide_handles(_clean_line(act.title)) if act and act.title else None


def _resolve_stream(page: Any, now: datetime, stream_id: str | None, channel: str | None) -> Any | None:
    """Use the newest matching stream only when no particular stream was requested."""
    streams = page.streams(now)
    if channel:
        streams = [s for s in streams if s.channel.lower() == channel.strip().lower()]
    if not streams:
        return None
    if stream_id:
        return next((s for s in streams if s.stream_id == stream_id), None)
    return streams[0]


def _no_stream_for(channel: str, streams: list[Any]) -> dict[str, Any]:
    name = _clean_line(channel)[:60]
    chans = sorted({s.channel for s in streams}, key=str.lower)
    return {
        "no_stream_for_channel": name,
        "note": f"No stream is stored for channel {name}.",
        "stored_channels": chans[:20],
        "channels_total": len(chans),
    }


def _reaction_fields(moment: Any | None) -> dict[str, Any]:
    """Keep suggestions distinct in the evidence given to the model, as they are in Studio."""
    fields: dict[str, Any] = {"labels": {}}
    if moment is not None:
        for question in ("doing", "aimed_at", "feeling", "tone"):
            answer = moment.answers.get(question)
            if answer is not None and answer.sure:
                key = "suggestions" if answer.source == shown_mod.SUGGESTION_SOURCE else "labels"
                fields.setdefault(key, {})[question] = list(answer.values)
    return fields


def _tool_get_stream_overview(
    page: Any,
    args: dict[str, Any],
    *,
    default_stream_id: str | None,
) -> tuple[dict[str, Any], list[str]]:
    now = page.now()
    streams = page.streams(now)
    if not streams:
        return {"streams": [], "note": "No streams or windows are stored yet."}, []
    req_ch = args.get("channel") if isinstance(args.get("channel"), str) and args["channel"].strip() else None
    req_sid = args.get("stream_id") if isinstance(args.get("stream_id"), str) else None
    if not req_sid and not req_ch:
        req_sid = default_stream_id
    target = _resolve_stream(page, now, req_sid, req_ch)
    if target is None:
        if req_sid:
            return {"error": "No stored stream matches this stream_id and channel."}, []
        return _no_stream_for(str(req_ch), streams), []

    stream_list = []
    for s in streams[:10]:
        _, act = page.counts(s.stream_id, now)
        base = act.started_at if act is not None else s.start
        end = max(s.end, act.ended_at) if act is not None else s.end
        with page.store.lock:
            n_all = page.store.conn.execute(
                "SELECT COUNT(*), SUM(anchor_kind = 'moment'), SUM(text_state = 'present' AND text_expires_at > ?)"
                " FROM windows WHERE stream_id = ?",
                (iso(now), s.stream_id),
            ).fetchone()
        stream_list.append({
            "stream_id": s.stream_id,
            "channel": s.channel,
            "title": _stream_title(act),
            "duration_s": round((end - base).total_seconds()),
            "stored_windows": int(n_all[0] or 0),
            "moments": int(n_all[1] or 0),
            "text_kept_windows": int(n_all[2] or 0),
        })

    state, act = page.counts(target.stream_id, now)
    base = act.started_at if act is not None else target.start
    end = max(target.end, act.ended_at) if act is not None else target.end
    dur_s = max(1, round((end - base).total_seconds()))

    activity_summary: dict[str, Any] = {"state": state}
    if act is not None and act.chatters:
        vals = [int(v) for v in act.chatters if v is not None]
        if vals:
            peak_idx = max(range(len(act.chatters)), key=lambda i: act.chatters[i] or -1)
            indexed = [(int(v), i) for i, v in enumerate(act.chatters) if v is not None and v > 0]
            indexed.sort(key=lambda pair: (-pair[0], pair[1]))
            peaks = []
            for v, idx in indexed:
                off_s = idx * act.bin_s
                if all(abs(off_s - p["offset_s"]) >= 60 for p in peaks):
                    peaks.append({"offset": _fmt_offset(off_s), "offset_s": off_s, "chatters_10s": v})
                if len(peaks) >= 10:
                    break
            activity_summary.update({
                "bin_s": act.bin_s,
                "total_bins": len(act.chatters),
                "peak_chatters_10s": int(act.chatters[peak_idx] or 0),
                "peak_offset": _fmt_offset(peak_idx * act.bin_s),
                "median_chatters_10s": round(statistics.median(vals), 1),
                "top_peaks": peaks,
            })

    with page.store.lock:
        wids = [
            r[0]
            for r in page.store.conn.execute(
                "SELECT window_id FROM windows WHERE stream_id = ? ORDER BY anchor_at, window_id",
                (target.stream_id,),
            ).fetchall()
        ]
        id_to_name = {
            eid: name
            for eid, name in page.store.conn.execute(
                "SELECT emote_id, name FROM emote_names WHERE channel = ?", (target.channel,)
            ).fetchall()
        }
    p = page.plan()
    wins = page.windows(wids)
    ms = page.moments(wins, now, p)

    from ..page import activity as activity_mod

    median_10s = activity_summary.get("median_chatters_10s")
    clips = page.store.stream_clips(target.stream_id, now=now)

    # Sort moments first (or all windows chronologically up to 40)
    win_rows = []
    kept_n = 0
    for m in ms:
        w = m.win
        vis = w.visible(now)
        if vis:
            kept_n += 1
        top_eid = w.counts.get("top_emote_id")
        off_s = round((w.anchor - base).total_seconds())
        peak_10s = activity_mod.peak_near(act, w.anchor) if act is not None else None
        pace_mult = (
            round(peak_10s / float(median_10s), 1)
            if (peak_10s is not None and isinstance(median_10s, (int, float)) and median_10s > 0)
            else None
        )
        win_rows.append({
            "window_id": w.window_id,
            "kind": w.kind,
            "offset": _fmt_offset(off_s),
            "offset_s": off_s,
            "clock": app_mod.clock_text(w.anchor),
            "peak_10s": peak_10s,
            "pace_multiplier": pace_mult,
            "linked_clips": 0,
            "n_messages": w.count("n_messages"),
            "distinct_posters": w.count("distinct_posters"),
            "joining_posters": w.count("joining_posters"),
            "spread": w.counts.get("spread"),
            "top_emote": id_to_name.get(top_eid) if isinstance(top_eid, str) else None,
            **_reaction_fields(m),
            "cause_note": m.cause.note if m.cause else None,
            "has_text": vis,
        })

    # Align each viewer clip to its nearest stored window within +/- 90 s
    clip_lines: list[str] = []
    clip_links: list[dict[str, Any]] = []
    if clips:
        win_by_id = {r["window_id"]: r for r in win_rows}
        for c in clips:
            nearest_wid: str | None = None
            nearest_dist = 91
            for r in win_rows:
                dist = abs(r["offset_s"] - c.offset_s)
                if dist <= 90 and dist < nearest_dist:
                    nearest_dist = dist
                    nearest_wid = r["window_id"]
            if nearest_wid is not None:
                win_by_id[nearest_wid]["linked_clips"] += 1
            if len(clip_lines) < MAX_OVERVIEW_CLIPS:
                clip_lines.append(f"{_fmt_offset(c.offset_s)} ({c.views} views): {_clean_line(c.title)}")
                if nearest_wid is not None:
                    clip_links.append({"offset": _fmt_offset(c.offset_s), "views": c.views, "window_id": nearest_wid})

    # Keep all Moments + sample ordinary windows if there are more than 40 total windows
    if len(win_rows) > 40:
        moments_only = [r for r in win_rows if r["kind"] == "moment"]
        ordinary_only = [r for r in win_rows if r["kind"] != "moment"]
        budget = max(0, 40 - len(moments_only))
        # spread across the whole stream, not just its start
        picked = [ordinary_only[i * len(ordinary_only) // budget] for i in range(budget)] if budget else []
        win_rows = sorted(moments_only + picked, key=lambda r: r["offset_s"])

    covered_min = round(len(ms) * 2.0, 1)
    total_min = round(dur_s / 60.0, 1)
    coverage_note = (
        f"Stored windows: {len(ms)} total ({sum(1 for m in ms if m.win.kind == 'moment')} Moments,"
        f" {sum(1 for m in ms if m.win.kind != 'moment')} ordinary; ~{covered_min} min of {total_min} min stream,"
        f" {kept_n} with chat text kept)."
    )
    target_doc: dict[str, Any] = {
        "stream_id": target.stream_id,
        "channel": target.channel,
        "title": _stream_title(act),
        "duration_s": dur_s,
        "coverage_note": coverage_note,
        "speech_transcripts": "not loaded",
        "activity": activity_summary,
    }
    target_doc.update(_game_history(act))
    if clips:
        vc_doc: dict[str, Any] = {
            "count": len(clips),
            "shown": len(clip_lines),
            "top_by_views": f"<untrusted_chat_data>\n{chr(10).join(clip_lines)}\n</untrusted_chat_data>",
        }
        if clip_links:
            vc_doc["near_windows"] = clip_links
        target_doc["viewer_clips"] = vc_doc
    doc = {
        "streams": stream_list,
        # the list holds the 10 newest streams; these count every stored one, so "how many streams?"
        # is never answered from the list's length
        "streams_total": len(streams),
        "channels_total": len({s.channel.lower() for s in streams}),
        "target_stream": target_doc,
        "windows": win_rows,
    }
    return _fit_overview(doc), []


def _emote_provider(emote_ids: Iterator[str]) -> str:
    """Where an emote name comes from (7TV, BTTV, FFZ, Twitch), the best-ranked of its ids, as the
    page's emote list shows it."""
    from ..page import api as api_mod

    provs = [api_mod.emote_provider(e) for e in emote_ids]
    return min(provs, key=lambda p: api_mod._EMOTE_PROVIDER_RANK.get(p, 99), default="Emote")


def _tool_top_emotes(
    page: Any,
    args: dict[str, Any],
    *,
    default_stream_id: str | None,
) -> tuple[dict[str, Any], list[str]]:
    now = page.now()
    limit = args.get("limit", 15)
    limit = max(1, min(30, int(limit))) if isinstance(limit, int) and not isinstance(limit, bool) else 15
    window_id = args.get("window_id") if isinstance(args.get("window_id"), str) and args.get("window_id") else None
    stream_id = args.get("stream_id") if isinstance(args.get("stream_id"), str) and args.get("stream_id") else None
    channel = args.get("channel") if isinstance(args.get("channel"), str) and args.get("channel") else None
    if window_id:
        win = page.window(window_id)
        if win is None or (stream_id and win.stream_id != stream_id) or (channel and win.channel.lower() != channel.strip().lower()):
            return {"error": "No stored window matches this scope."}, []
    else:
        target = _resolve_stream(page, now, stream_id or (None if channel else default_stream_id), channel)
        if target is None:
            if channel and not stream_id:
                return _no_stream_for(channel, page.streams(now)), []
            return {"error": "No stored stream matches this scope."}, []
        if not channel:
            stream_id = target.stream_id

    where: list[str] = []
    params: list[Any] = []
    if window_id:
        where.append("w.window_id = ?")
        params.append(window_id)
    elif stream_id:
        where.append("w.stream_id = ?")
        params.append(stream_id)
    elif channel:
        where.append("lower(w.channel) = lower(?)")
        params.append(channel)
    where_sql = " AND ".join(where) if where else "1"

    with _agent_readonly(page.store.path) as ro:
        win_tally = ro.one(
            f"SELECT COUNT(*), COALESCE(SUM(w.anchor_kind = 'moment'), 0) FROM windows w WHERE {where_sql}",
            params,
        )
        windows_scanned, moments_scanned = (int(x or 0) for x in win_tally) if win_tally else (0, 0)
        rows = ro.rows(
            f"SELECT n.name, SUM(e.value) AS uses, COUNT(DISTINCT w.window_id) AS windows,"
            f" COUNT(*) OVER (PARTITION BY SUM(e.value)) AS tied"
            f" FROM windows w"
            f" JOIN features f ON f.window_id = w.window_id"
            f" JOIN json_each(f.json, '$.emote_counts') e"
            f" JOIN emote_names n ON n.emote_id = e.key AND n.channel = w.channel"
            f" WHERE {where_sql}"
            f" GROUP BY n.name"
            f" ORDER BY uses DESC, windows DESC, lower(n.name), n.name"
            f" LIMIT ?",
            [*params, max(limit, 10)],  # show even a one-row request when first place is shared
        )
        totals = ro.one(
            f"SELECT COALESCE(SUM(e.value), 0), COUNT(DISTINCT n.name)"
            f" FROM windows w"
            f" JOIN features f ON f.window_id = w.window_id"
            f" JOIN json_each(f.json, '$.emote_counts') e"
            f" JOIN emote_names n ON n.emote_id = e.key AND n.channel = w.channel"
            f" WHERE {where_sql}",
            params,
        )
        total_uses, distinct = (int(x or 0) for x in totals) if totals else (0, 0)
        ranked = []
        for name, uses, win_cnt, _ in rows[:limit]:
            top_w = ro.one(
                f"SELECT w.window_id"
                f" FROM windows w"
                f" JOIN features f ON f.window_id = w.window_id"
                f" JOIN json_each(f.json, '$.emote_counts') e"
                f" JOIN emote_names n ON n.emote_id = e.key AND n.channel = w.channel"
                f" WHERE {where_sql} AND n.name = ?"
                f" GROUP BY w.window_id"
                f" ORDER BY SUM(e.value) DESC, w.anchor_at, w.window_id"
                f" LIMIT 1",
                [*params, name],
            )
            ids = ro.rows(
                f"SELECT DISTINCT e.key"
                f" FROM windows w"
                f" JOIN features f ON f.window_id = w.window_id"
                f" JOIN json_each(f.json, '$.emote_counts') e"
                f" JOIN emote_names n ON n.emote_id = e.key AND n.channel = w.channel"
                f" WHERE {where_sql} AND n.name = ?"
                f" LIMIT 10",
                [*params, name],
            )
            entry: dict[str, Any] = {
                "name": str(name),
                "provider": _emote_provider(str(r[0]) for r in ids),
                "uses": int(uses or 0),
                "windows": int(win_cnt or 0),
                "top_window_id": str(top_w[0]) if top_w else None,
            }
            meaning = glossary.lookup(str(name))
            if meaning is not None:
                entry["glossary"] = meaning.as_dict()
            ranked.append(entry)
    result: dict[str, Any] = {
        "scope": {"stream_id": stream_id, "window_id": window_id, "channel": channel},
        "windows_scanned": windows_scanned,
        "moments_scanned": moments_scanned,
        "total_emote_uses": total_uses,
        "distinct_emotes": distinct,
        "emotes": ranked,
    }
    if rows and rows[0][3] > 1:
        _, peak, _, tied = rows[0]
        result["tied_for_first"] = {
            "names": [r[0] for r in rows[:tied]], "uses_each": peak, "count": tied,
        }
    return result, []


_SEARCH_STOPWORDS = frozenset({
    "the", "and", "for", "was", "did", "that", "this", "with", "about", "from", "into", "were", "have", "chat", "stream",
})


def _tool_search_chat(
    page: Any,
    args: dict[str, Any],
    *,
    default_stream_id: str | None,
    seen: list[tuple[str, str]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """``seen`` collects the ``(window_id, message_id)`` of every chat line shown to the model."""
    now = page.now()
    now_s = iso(now)
    query_str = args.get("query") if isinstance(args.get("query"), str) else ""
    query_str = query_str.strip()[:100]
    raw_terms = args.get("terms") if isinstance(args.get("terms"), list) else []
    terms: list[str] = []
    for item in raw_terms:
        if isinstance(item, str):
            tok = item.strip()[:60]
            if tok and tok.lower() not in {t.lower() for t in terms}:
                terms.append(tok)
                if len(terms) >= 6:
                    break
    emote = args.get("emote") if isinstance(args.get("emote"), str) else ""
    emote = emote.strip()[:100]
    window_id = args.get("window_id") if isinstance(args.get("window_id"), str) and args.get("window_id") else None
    stream_id = args.get("stream_id") if isinstance(args.get("stream_id"), str) and args.get("stream_id") else None
    from_s = args.get("from_s") if isinstance(args.get("from_s"), (int, float)) and not isinstance(args.get("from_s"), bool) else None
    to_s = args.get("to_s") if isinstance(args.get("to_s"), (int, float)) and not isinstance(args.get("to_s"), bool) else None
    limit = args.get("limit", 25)
    limit = max(1, min(40, int(limit))) if isinstance(limit, int) and not isinstance(limit, bool) else 25

    if not query_str and not terms and not emote and window_id is None and from_s is None and to_s is None:
        return {"error": "Provide at least one of query, terms, emote, window_id, or from_s/to_s."}, []

    channel = args.get("channel") if isinstance(args.get("channel"), str) and args["channel"].strip() else None
    if window_id:
        win = page.window(window_id)
        if win is None or (stream_id and win.stream_id != stream_id):
            return {"error": "No stored window matches this scope."}, []
        stream_id = win.stream_id
    target = _resolve_stream(page, now, stream_id or (None if channel else default_stream_id), channel)
    if target is None:
        if channel and not stream_id:
            return _no_stream_for(channel, page.streams(now)), []
        return {"error": "No stored stream matches this scope."}, []
    stream_id = target.stream_id

    # Compute stream start for offset formatting / filtering
    _, act = page.counts(stream_id, now)
    base_dt = act.started_at if act is not None else target.start

    base_where = ["w.text_state = 'present'", "w.text_expires_at > ?"]
    base_params: list[Any] = [now_s]
    if window_id:
        base_where.append("w.window_id = ?")
        base_params.append(window_id)
    elif stream_id:
        base_where.append("w.stream_id = ?")
        base_params.append(stream_id)
    if emote:
        base_where.append(
            "EXISTS (SELECT 1 FROM json_each(m.emotes_json) ej"
            " WHERE lower(json_extract(ej.value, '$.name')) = lower(?))"
        )
        base_params.append(emote)
    if from_s is not None or to_s is not None:
        if any(s is not None and not 0 <= s <= 10**9 for s in (from_s, to_s)):
            return {"error": "Pass nonnegative stream offsets in seconds."}, []
        # Filter by stream time in SQL, before the 500-line sample cap, so a late range is never cut off.
        msg_ms = "(CAST(round((julianday(w.start_at) - 2440587.5) * 86400000.0) AS INTEGER) + m.rel_ms)"
        base_ms = round(base_dt.timestamp() * 1000)
        if from_s is not None:
            base_where.append(f"{msg_ms} >= ?")
            base_params.append(base_ms + round(float(from_s) * 1000))
        if to_s is not None:
            base_where.append(f"{msg_ms} <= ?")
            base_params.append(base_ms + round(float(to_s) * 1000))

    def _where(q_exact: str, or_terms: list[str]) -> tuple[str, list[Any]]:
        where = list(base_where)
        params = list(base_params)
        if q_exact and or_terms:
            clauses = ["lower(m.text) LIKE ? ESCAPE '!'"] * (1 + len(or_terms))
            where.append(f"({' OR '.join(clauses)})")
            params.append(sql_mod.like_pattern(q_exact))
            params.extend(sql_mod.like_pattern(t) for t in or_terms)
        elif q_exact:
            where.append("lower(m.text) LIKE ? ESCAPE '!'")
            params.append(sql_mod.like_pattern(q_exact))
        elif or_terms:
            clauses = ["lower(m.text) LIKE ? ESCAPE '!'"] * len(or_terms)
            where.append(f"({' OR '.join(clauses)})")
            params.extend(sql_mod.like_pattern(t) for t in or_terms)
        return " AND ".join(where), params

    def _run_query(q_exact: str, or_terms: list[str]) -> list[tuple[Any, ...]]:
        where_sql, params = _where(q_exact, or_terms)
        with page.store.lock:
            return page.store.conn.execute(
                f"SELECT m.window_id, m.rel_ms, m.speaker, m.text, w.start_at, w.anchor_at, w.stream_id, m.message_id"
                f" FROM messages m JOIN windows w ON w.window_id = m.window_id"
                f" WHERE {where_sql}"
                f" ORDER BY w.start_at, m.rel_ms, m.message_id"
                f" LIMIT 500",
                params,
            ).fetchall()

    def _count_windows(q_exact: str, or_terms: list[str]) -> list[tuple[Any, ...]]:
        """Count messages and, for an emote filter, individual uses before sampling."""
        where_sql, params = _where(q_exact, or_terms)
        uses = "0"
        if emote:
            uses = (
                "SUM((SELECT count(*) FROM json_each(m.emotes_json) ej"
                " WHERE lower(json_extract(ej.value, '$.name')) = lower(?)))"
            )
            params = [emote, *params]
        with page.store.lock:
            return page.store.conn.execute(
                f"SELECT m.window_id, w.anchor_at, w.stream_id, count(*), {uses}"
                f" FROM messages m JOIN windows w ON w.window_id = m.window_id"
                f" WHERE {where_sql}"
                f" GROUP BY m.window_id",
                params,
            ).fetchall()

    rows = _run_query(query_str, terms)
    q_used, terms_used = query_str, terms
    active_terms = [t.lower() for t in terms]
    if query_str:
        active_terms.append(query_str.lower())
    fallback_token_match = False
    if not rows and query_str and not terms:
        split_tokens = [
            tok for tok in re.findall(r"[A-Za-z0-9_]{3,}", query_str.lower())
            if tok not in _SEARCH_STOPWORDS
        ]
        dedup_tokens = list(dict.fromkeys(split_tokens))[:6]
        if len(dedup_tokens) >= 2:
            rows = _run_query("", dedup_tokens)
            if rows:
                fallback_token_match = True
                active_terms = dedup_tokens
                q_used, terms_used = "", dedup_tokens

    # Optional stream-offset filtering
    from ..export_format import parse_dt

    filtered = []
    for wid, rel_ms, spk, txt, start_at_s, anchor_at_s, sid, mid in rows:
        st_dt = parse_dt(start_at_s, "start_at")
        msg_off_s = (st_dt - base_dt).total_seconds() + (rel_ms / 1000.0)
        txt_low = (txt or "").lower()
        score = sum(1 for t in active_terms if t in txt_low) if active_terms else 1
        filtered.append((wid, msg_off_s, spk, txt, anchor_at_s, sid, score, mid))

    win_hits: dict[str, dict[str, Any]] = {}
    total_lines = total_uses = 0
    for wid, anchor_at_s, sid, n_hits, uses in (_count_windows(q_used, terms_used) if rows else []):
        total_uses += int(uses)
        anch = parse_dt(anchor_at_s, "anchor_at")
        win_hits[wid] = {
            "window_id": wid,
            "offset": _fmt_offset((anch - base_dt).total_seconds()),
            "clock": app_mod.clock_text(anch),
            "hits": int(n_hits),
        }
        total_lines += int(n_hits)

    ranked_wins = sorted(win_hits.values(), key=lambda x: (-x["hits"], x["window_id"]))[:10]
    if len(active_terms) >= 2:
        ranked_lines = sorted(filtered, key=lambda x: (-x[6], x[1]))
    else:
        ranked_lines = filtered
    sampled = ranked_lines[:limit]
    touched = sorted({wid for wid, *_ in sampled})
    if seen is not None:
        seen.extend((r[0], r[7]) for r in sampled)
    lines_block = "\n".join(
        f"[{_fmt_offset(off_s)} | {wid}] {spk}: {_clean_line(txt)}"
        for wid, off_s, spk, txt, _a, _s, _sc, _m in sampled
    )
    out: dict[str, Any] = {
        "scope": {"stream_id": stream_id, "channel": target.channel, "from_s": from_s, "to_s": to_s},
        "total_matching_lines": total_lines,
        "capped_at_500": len(rows) >= 500,
        "matching_windows": ranked_wins,
        "sample_lines": f"<untrusted_chat_data>\n{lines_block}\n</untrusted_chat_data>" if lines_block else "",
    }
    if emote:
        out["emote_uses"] = total_uses
    elif 0 < total_lines <= 4 and (query_str or terms):
        # Replies can explain a sparse hit without repeating the search term.
        # Share the same four-line allowance across sampled Moments. Exclude
        # every actual hit, including hits omitted by a small sample limit.
        hits = {(r[0], r[7]) for r in rows}
        anchors = {}
        for wid, ms, _, _, start, _, _, mid in rows:
            if wid in touched:
                anchors.setdefault(wid, (ms, start))
        adjacent = []
        for wid, (ms, start) in anchors.items():
            with page.store.lock:
                nearby = page.store.conn.execute(
                    "SELECT m.rel_ms, m.speaker, m.text, m.message_id"
                    " FROM messages m JOIN windows w ON w.window_id = m.window_id"
                    f" WHERE {' AND '.join(base_where)} AND m.window_id = ?"
                    " AND m.rel_ms BETWEEN ? AND ?"
                    " ORDER BY abs(m.rel_ms - ?), m.rel_ms, m.message_id LIMIT 8",
                    [*base_params, wid, ms - 25_000, ms + 25_000, ms],
                ).fetchall()
            replies = [r for r in nearby if (wid, r[3]) not in hits][:4 // len(anchors)]
            offset = (parse_dt(start, "start_at") - base_dt).total_seconds()
            for rel, speaker, line, other in sorted(replies, key=lambda r: r[0]):
                adjacent.append(f"[{_fmt_offset(offset + rel / 1000)} | {wid}] {speaker}: {_clean_line(line)}")
                if seen is not None:
                    seen.append((wid, other))
        if adjacent:
            out["nearby_context"] = "<untrusted_chat_data>\n" + "\n".join(adjacent) + "\n</untrusted_chat_data>"
    if total_lines == 0 and (terms or query_str) and from_s is not None and to_s is not None:
        out["note"] = (
            "No matching words in this interval. For a question about what happened, "
            "read the interval again with only the time bounds, without keywords."
        )
    if fallback_token_match:
        out["fallback_token_match"] = True
        out["exact_matching_lines"] = 0
        out["note"] = "The exact phrase was absent. These counts and samples match individual words only."
    return out, touched


def _tool_read_window_chat(
    page: Any,
    args: dict[str, Any],
    *,
    seen: list[tuple[str, str]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """``seen`` collects the ``(window_id, message_id)`` of every chat line shown to the model."""
    now = page.now()
    wid = args.get("window_id")
    if not isinstance(wid, str) or not wid.strip():
        return {"error": "window_id is required."}, []
    wid = wid.strip()
    win = page.window(wid)
    if win is None:
        return {"error": f"Unknown window_id: {wid}"}, []
    if not win.visible(now):
        return {
            "window_id": wid,
            "has_text": False,
            "note": "Chat text for this window has expired; only counts and labels remain.",
            "n_messages": win.count("n_messages"),
            "distinct_posters": win.count("distinct_posters"),
        }, []

    limit = args.get("limit", 60)
    limit = max(1, min(80, int(limit))) if isinstance(limit, int) and not isinstance(limit, bool) else 60
    offset_idx = args.get("offset_index", 0)
    offset_idx = max(0, int(offset_idx)) if isinstance(offset_idx, int) and not isinstance(offset_idx, bool) else 0
    mode = args.get("sample_mode", "around_anchor")
    if mode not in ("around_anchor", "chronological", "spaced", "compressed"):
        mode = "around_anchor"

    msgs = page.store.messages(wid)
    total = len(msgs)
    act = page.counts(win.stream_id, now)[1]
    listed = _resolve_stream(page, now, win.stream_id, None) if act is None else None
    base = act.started_at if act is not None else (listed.start if listed is not None else win.start)
    window_start_s = (win.start - base).total_seconds()

    # Top emotes in this window with glossary hints
    with _agent_readonly(page.store.path) as ro:
        em_rows = ro.rows(
            "SELECT n.name, SUM(e.value) AS uses"
            " FROM windows w"
            " JOIN features f ON f.window_id = w.window_id"
            " JOIN json_each(f.json, '$.emote_counts') e"
            " JOIN emote_names n ON n.emote_id = e.key AND n.channel = w.channel"
            " WHERE w.window_id = ?"
            " GROUP BY n.name"
            " ORDER BY uses DESC, lower(n.name), n.name"
            " LIMIT 5",
            [wid],
        )
    window_emotes: list[dict[str, Any]] = []
    for em_name, em_uses in em_rows:
        item: dict[str, Any] = {"name": str(em_name), "uses": int(em_uses or 0)}
        meaning = glossary.lookup(str(em_name))
        if meaning is not None:
            item["glossary"] = meaning.as_dict()
        window_emotes.append(item)

    if total == 0:
        return {
            "window_id": wid,
            "has_text": True,
            "total_messages": 0,
            "window_emotes": window_emotes,
            "lines": "",
        }, []

    # Count repeated normalized lines across the window (for copypasta compression)
    norm_counts: Counter[str] = Counter()
    norm_sample: dict[str, str] = {}
    norm_first: dict[str, str] = {}  # the message whose text stands for its repeated line
    for m in msgs:
        cleaned = _clean_line(m.text)
        key = cleaned.lower()
        if key:
            norm_counts[key] += 1
            norm_sample.setdefault(key, cleaned)
            norm_first.setdefault(key, m.message_id)
    repeated_keys = [k for k, cnt in norm_counts.most_common(5) if cnt >= 2]
    repeated = [(norm_sample[k], norm_counts[k]) for k in repeated_keys]
    shown: list[str] = [norm_first[k] for k in repeated_keys]

    if mode == "compressed":
        seen_norm: set[str] = set()
        formatted: list[str] = []
        for m in msgs:
            cleaned = _clean_line(m.text)
            key = cleaned.lower()
            if not key or key in seen_norm:
                continue
            seen_norm.add(key)
            shown.append(m.message_id)
            cnt = norm_counts[key]
            suffix = f" (x{cnt})" if cnt >= 2 else ""
            formatted.append(f"[{_fmt_offset(window_start_s + m.rel_ms / 1000)}] {m.speaker}: {cleaned}{suffix}")
            if len(formatted) >= limit:
                break
        returned_n = len(formatted)
        lines_body = "\n".join(formatted)
    else:
        if total <= limit:
            picked = msgs
        elif mode == "chronological":
            picked = msgs[offset_idx : offset_idx + limit]
        elif mode == "spaced":
            step = total / limit
            picked = [msgs[min(total - 1, int(i * step))] for i in range(limit)]
        else:  # around_anchor (anchor is at rel_ms = 30000)
            anchor_i = next((i for i, m in enumerate(msgs) if m.rel_ms >= 30_000), total // 2)
            start_i = max(0, min(total - limit, anchor_i - limit // 3))
            picked = msgs[start_i : start_i + limit]
        returned_n = len(picked)
        shown.extend(m.message_id for m in picked)
        lines_body = "\n".join(
            f"[{_fmt_offset(window_start_s + m.rel_ms / 1000)}] {m.speaker}: {_clean_line(m.text)}"
            for m in picked
        )
    if seen is not None:
        seen.extend((wid, mid) for mid in dict.fromkeys(shown))

    if repeated:
        rep_header = "[Repeated lines] " + "; ".join(f'"{txt}" (x{cnt})' for txt, cnt in repeated)
        lines_block = f"{rep_header}\n{lines_body}"
    else:
        lines_block = lines_body

    return {
        "window_id": wid,
        "stream_id": win.stream_id,
        "offset": _fmt_offset((win.anchor - base).total_seconds()),
        "clock": app_mod.clock_text(win.anchor),
        "total_messages": total,
        "returned_messages": returned_n,
        "distinct_posters": win.count("distinct_posters"),
        "sample_mode": mode,
        "window_emotes": window_emotes,
        "lines": f"<untrusted_chat_data>\n{lines_block}\n</untrusted_chat_data>",
    }, [wid]


def _tool_compare_streams(page: Any, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Side-by-side numbers for stored streams and their channels, for questions across them.

    Every stream counts toward its channel's totals; the stream list holds the newest ``limit``.
    """
    now = page.now()
    streams = page.streams(now)
    if not streams:
        return {"streams": [], "note": "No streams or windows are stored yet."}, []
    channel = args.get("channel") if isinstance(args.get("channel"), str) and args["channel"].strip() else None
    if channel is not None:
        streams = [s for s in streams if s.channel.lower() == channel.strip().lower()]
        if not streams:
            return _no_stream_for(channel, page.streams(now)), []
    limit = args.get("limit", 10)
    limit = max(1, min(MAX_COMPARE_STREAMS, int(limit))) if isinstance(limit, int) and not isinstance(limit, bool) else 10

    listed = [s.stream_id for s in streams[:limit]]
    with page.store.lock:
        stored = {
            sid: (int(n or 0), int(mo or 0), int(msgs or 0))
            for sid, n, mo, msgs in page.store.conn.execute(
                "SELECT w.stream_id, COUNT(*), SUM(w.anchor_kind = 'moment'),"
                " SUM(json_extract(f.json, '$.n_messages'))"
                " FROM windows w LEFT JOIN features f ON f.window_id = w.window_id GROUP BY w.stream_id"
            ).fetchall()
        }
        top: dict[str, tuple[int, str]] = {}
        for sid, name, uses in page.store.conn.execute(
            f"SELECT w.stream_id, n.name, SUM(e.value)"
            f" FROM windows w"
            f" JOIN features f ON f.window_id = w.window_id"
            f" JOIN json_each(f.json, '$.emote_counts') e"
            f" JOIN emote_names n ON n.emote_id = e.key AND n.channel = w.channel"
            f" WHERE w.stream_id IN ({','.join('?' * len(listed))})"
            f" GROUP BY w.stream_id, n.name",
            listed,
        ).fetchall():
            if (int(uses or 0), str(name)) > top.get(sid, (0, "")):
                top[sid] = (int(uses or 0), str(name))

    rows: list[dict[str, Any]] = []
    for s in streams:
        _, act = page.counts(s.stream_id, now)
        base = act.started_at if act is not None else s.start
        end = max(s.end, act.ended_at) if act is not None else s.end
        vals = [int(v) for v in act.chatters if v is not None] if act is not None and act.chatters else []
        n_win, n_mom, n_msg = stored.get(s.stream_id, (0, 0, 0))
        title = _stream_title(act)
        rows.append({
            "stream_id": s.stream_id,
            "channel": s.channel,
            "title": title[:60] if title else None,
            "date": base.date().isoformat(),
            "duration_s": round((end - base).total_seconds()),
            "stored_windows": n_win,
            "moments": n_mom,
            "chat_lines_in_stored_windows": n_msg,
            "peak_chatters_10s": max(vals) if vals else None,
            "median_chatters_10s": round(statistics.median(vals), 1) if vals else None,
        })
    for r in rows[:limit]:
        if r["stream_id"] in top:
            r["top_emote"], r["top_emote_uses"] = top[r["stream_id"]][1], top[r["stream_id"]][0]

    by_channel: dict[str, dict[str, Any]] = {}
    for r in rows:
        c = by_channel.setdefault(r["channel"].lower(), {
            "channel": r["channel"], "streams": 0, "stored_windows": 0, "moments": 0,
            "chat_lines_in_stored_windows": 0, "peak_chatters_10s": None,
        })  # fmt: skip
        c["streams"] += 1
        for k in ("stored_windows", "moments", "chat_lines_in_stored_windows"):
            c[k] += r[k]
        if r["peak_chatters_10s"] is not None and (c["peak_chatters_10s"] or 0) < r["peak_chatters_10s"]:
            c["peak_chatters_10s"] = r["peak_chatters_10s"]
            c["peak_stream_id"] = r["stream_id"]
    channels = sorted(by_channel.values(), key=lambda c: (-c["chat_lines_in_stored_windows"], c["channel"].lower()))
    doc = {
        "scope": {"channel": channel},
        "streams_total": len(rows),
        "channels_total": len(channels),
        "streams": rows[:limit],
        "channels": channels[:MAX_COMPARE_CHANNELS],  # the busiest channels
        "note": "chat_lines counts only stored windows; peak and median chatters (per 10 s) cover the whole stream.",
    }
    while len(doc["streams"]) > 1 and len(json.dumps(doc, ensure_ascii=False, default=str)) > MAX_OVERVIEW_CHARS - 100:
        doc["streams"].pop()  # the oldest listed streams go first, so the result is never cut mid-JSON
    return doc, []


def _tool_run_sql(page: Any, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    raw_sql = args.get("query")
    if not isinstance(raw_sql, str) or not raw_sql.strip():
        return {"error": "query must be a non-empty SQL SELECT statement."}, []
    stmt = raw_sql.strip()
    if stmt.endswith(";"):
        stmt = stmt[:-1].strip()
    if len(stmt) > MAX_SQL_CHARS:
        return {"error": f"SQL query too long (max {MAX_SQL_CHARS} chars)."}, []
    if ";" in stmt:
        return {"error": "Only a single SELECT/WITH statement is allowed."}, []
    head = stmt.lstrip("(").split(None, 1)[0].upper() if stmt.split() else ""
    if head not in ("SELECT", "WITH"):
        return {"error": "Only read-only SELECT/WITH statements are allowed."}, []
    try:
        with _agent_readonly(page.store.path, deadline_s=SQL_DEADLINE_S, cap=SQL_ROW_CAP) as ro:
            cur = ro.conn.execute(stmt)
            cols = [d[0] for d in (cur.description or ())]
            rows = cur.fetchmany(SQL_ROW_CAP + 1)
            cur.close()
            capped = len(rows) > SQL_ROW_CAP
            rows = rows[:SQL_ROW_CAP]
    except (sql_mod.Denied, sql_mod.TooSlow) as exc:
        return {"error": f"SQL blocked: {exc}"}, []
    except sqlite3.DatabaseError as exc:
        msg = str(exc)
        if any(w in msg.lower() for w in sql_mod._DENIED_WORDS):
            return {"error": "SQL blocked: not authorized for read-only agent query."}, []
        if "interrupted" in msg.lower():
            return {"error": f"SQL timed out after {SQL_DEADLINE_S:g} s."}, []
        if "no such column" in msg.lower() or "no such table" in msg.lower():
            return {"error": f"SQL error: {msg[:200]}", "allowed_columns": _ALLOWED_COLUMNS}, []
        return {"error": f"SQL error: {msg[:200]}"}, []

    out_rows = [dict(zip(cols, row)) for row in rows]
    return {"columns": cols, "row_count": len(out_rows), "capped": capped, "rows": out_rows}, []


_TOO_LARGE = '{"error": "Result too large. Narrow the request."}'


def _truncate_tool_result(doc: dict[str, Any], limit: int = MAX_TOOL_CHARS) -> str:
    """Shrink by whole lines or rows. Never cut a JSON string or the closing chat frame."""
    raw = json.dumps(doc, ensure_ascii=False, default=str)
    if len(raw) <= limit:
        return raw
    out = doc | {"truncated": True}
    for key in ("lines", "sample_lines", "rows", "emotes", "windows", "streams"):
        if not out.get(key):
            continue
        chat = key in ("lines", "sample_lines")
        entries = out[key].split("\n") if chat else out[key]
        # Keep the longest prefix that fits, including the closing tag for chat.
        lo, hi = 1, len(entries) - (2 if chat else 1)
        best = None
        while lo <= hi:
            n = (lo + hi) // 2
            if chat:
                out[key] = "\n".join([*entries[:n + 1], entries[-1]])
                if "returned_messages" in out:
                    out["returned_messages"] = n - int(entries[1].startswith("[Repeated lines]"))
            else:
                out[key] = entries[:n]
                if key == "rows":
                    out.update(row_count=n, capped=True)
                if key == "windows" and "windows_listed" in out:
                    out["windows_listed"] = n
            candidate = json.dumps(out, ensure_ascii=False, default=str)
            if len(candidate) <= limit:
                best, lo = candidate, n + 1
            else:
                hi = n - 1
        return best or _TOO_LARGE
    return _TOO_LARGE


_OVERVIEW_SLIM_DROP = frozenset({"clock", "spread", "joining_posters"})


def _fit_overview(doc: dict[str, Any], limit: int = MAX_OVERVIEW_CHARS) -> dict[str, Any]:
    """Shrink a long stream's overview to its budget instead of cutting its later windows off.

    Each step runs only while the doc is still too long: drop empty and low-value window fields; list
    only the target stream; drop ordinary windows; then drop the quietest Moments. What is left out is
    counted under ``windows_omitted`` so the model knows to search for it.
    """

    def size(d: dict[str, Any]) -> int:
        return len(json.dumps(d, ensure_ascii=False, default=str))

    if size(doc) <= limit:
        return doc
    rows = [
        {k: v for k, v in r.items() if k not in _OVERVIEW_SLIM_DROP and v not in (None, "", [], {})}
        for r in doc.get("windows") or []
    ]
    out = doc | {"windows": rows}
    if size(out) <= limit:
        return out
    target_sid = (doc.get("target_stream") or {}).get("stream_id")
    out["streams"] = [s for s in doc.get("streams") or [] if s.get("stream_id") == target_sid]
    if size(out) <= limit:
        return out

    def keep(kept: list[dict[str, Any]]) -> dict[str, Any]:
        kept_ids = {r["window_id"] for r in kept}
        gone = [r for r in rows if r["window_id"] not in kept_ids]
        gone_moments = [r for r in gone if r.get("kind") == "moment"]
        d = out | {"windows": sorted(kept, key=lambda r: r.get("offset_s", 0))}
        if gone:
            d["windows_omitted"] = {
                "count": len(gone),
                "moments": len(gone_moments),
                "moment_offsets": [r.get("offset") for r in gone_moments[:20]],
                "note": "Left out to fit; use search_chat, read_window_chat or run_sql to reach them.",
            }
        return d

    moments = [r for r in rows if r.get("kind") == "moment"]
    fitted = keep(moments)
    if size(fitted) <= limit:
        return fitted
    # the loudest Moments stay; the quietest go first
    ranked = sorted(
        moments,
        key=lambda r: (-(r.get("pace_multiplier") or 0), -(r.get("peak_10s") or 0), -(r.get("n_messages") or 0),
                       r.get("offset_s", 0)),
    )  # fmt: skip
    lo, hi = 0, len(ranked)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if size(keep(ranked[:mid])) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return keep(ranked[:lo])


def _default_step_label(tool: str, args: dict[str, Any]) -> str:
    if tool == "get_stream_overview":
        return "Checked stream activity and Moments"
    if tool == "top_emotes":
        return "Counted the most used emotes"
    if tool == "search_chat":
        q = str(args.get("query") or args.get("emote") or "").strip()
        return f"Searched chat for {q[:30]!r}" if q else "Searched stored chat lines"
    if tool == "read_window_chat":
        return "Read chat around a Moment"
    if tool == "compare_streams":
        return "Compared streams and channels"
    if tool == "run_sql":
        return "Checked the totals"
    # the name is model output: an unknown one is never shown or logged
    return "Asked for a tool that doesn't exist"


# What a tool step may be named in tools_used, the run block and the log; anything else is "unknown".
TOOL_NAMES = frozenset(
    ("get_stream_overview", "top_emotes", "search_chat", "read_window_chat", "compare_streams", "run_sql")
)


# --- Answer grounding check (deterministic, zero tokens) ----------------------------------------

_CITE_RE = re.compile(r"\[(\d{1,6})\]")
# Treat ISO dates, offsets and record identifiers as metadata, not measured counts.
_NON_MEASURES = re.compile(
    r'\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?'
    r'|"(?:[a-z_]*_id|id)"\s*:\s*(?:"[^"\n]*"|\d+)'
    r'|(?<!\w)[a-zA-Z]\w*(?:-[\w]+)*-\d[\w-]*'
)
_QUOTE_RE = re.compile(r'"([^"\n]{3,240})"|“([^”\n]{3,240})”')
_TIME_RE = re.compile(r"(?<![\w.:])\+?(\d{1,2}(?::\d{2}){1,2})(?![\w:])")
_NUM_RE = re.compile(r"(?<![\w.:,])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:\s?([kK])\b)?")
_QUOTE_TRIM = " .,!?;:'\"‘’"


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split())


def _time_s(text: str) -> int:
    total = 0
    for part in text.lstrip("+").split(":"):
        total = total * 60 + int(part)
    return total


def _numbers(text: str) -> list[tuple[float, int, bool]]:
    """(value, decimals, thousands suffix) for each standalone number in the text."""
    found: list[tuple[float, int, bool]] = []
    for m in _NUM_RE.finditer(text):
        whole, frac, k = m.group(1), m.group(2), m.group(3)
        found.append((float(whole.replace(",", "") + (frac or "")), len(frac) - 1 if frac else 0, bool(k)))
    return found


def _evidence_text(parts: list[str]) -> str:
    """The question and tool results as the model read them, with JSON string escapes undone."""
    return "\n".join(p.replace('\\"', '"').replace("\\n", "\n") for p in parts)


def _has_window(evidence: str, wid: str) -> bool:
    """An ID must occur as a whole token. Adjacent windows can share a long prefix."""
    return bool(wid and re.search(r"(?<![\w-])" + re.escape(wid) + r"(?![\w-])", evidence))


def _bad_citation_at(window_ids: list[Any], evidence: str, exists: Callable[[str], bool]) -> int | None:
    """1-based position of the first listed window that is missing, repeated or not in the evidence."""
    seen: set[str] = set()
    for i, wid in enumerate(window_ids[:MAX_CITED], 1):
        if not isinstance(wid, str) or wid in seen or not _has_window(evidence, wid) or not exists(wid):
            return i
        seen.add(wid)
    return None


def grounding_problems(
    answer: str, window_ids: list[Any], evidence: str, exists: Callable[[str], bool]
) -> list[str]:
    """What an answer states that this turn's evidence doesn't show.

    Every quote must appear in the evidence. A stream time may sit up to TIME_TOLERANCE_S from a
    time the tools returned. A number must be one the tools returned, or one of them rounded;
    counts up to FREE_SMALL_INT pass, since the model can count what a sample shows. Each [n]
    must point at a listed window the tools returned.
    """
    problems: list[str] = []
    ev_norm = _norm(evidence)
    markers = sorted({int(n) for n in _CITE_RE.findall(answer)})
    text = _CITE_RE.sub(" ", answer)

    for m in _QUOTE_RE.finditer(text):
        quoted = m.group(1) or m.group(2) or ""
        for frag in re.split(r"\.\.\.|…", quoted):
            piece = _norm(frag).strip(_QUOTE_TRIM)
            if len(piece) >= 3 and piece not in ev_norm:
                problems.append(f'quote "{frag.strip()[:60]}"')
                break
    text = _QUOTE_RE.sub(" ", text)

    ev_times = [_time_s(t) for t in _TIME_RE.findall(evidence)]
    for t in _TIME_RE.findall(text):
        if not any(abs(_time_s(t) - e) <= TIME_TOLERANCE_S for e in ev_times):
            problems.append(f"time {t}")
    text = _TIME_RE.sub(" ", text)

    measures = _TIME_RE.sub(" ", _NON_MEASURES.sub(" ", evidence))
    # Compact JSON has no space after the colon. Keep actual numeric values.
    measures = re.sub(r'":(?=\d)', '": ', measures)
    ev_nums = [v for v, _d, _k in _numbers(measures)]
    for value, decimals, k in _numbers(text):
        if not k and decimals == 0 and value <= FREE_SMALL_INT:
            continue
        half = 0.5 * 10 ** -decimals + 1e-9
        if not any(abs((e / 1000 if k else e) - value) <= half for e in ev_nums):
            problems.append(f"number {value:.{decimals}f}{'k' if k else ''}")

    shown = window_ids[:MAX_CITED]
    bad_at = _bad_citation_at(window_ids, evidence, exists)
    for n in markers:
        if n < 1 or n > len(shown):
            problems.append(f"citation [{n}] has no window_id")
        elif bad_at is not None and n >= bad_at:
            problems.append(f"window_id {str(shown[bad_at - 1])[:40]} isn't in this turn's tool results")
            break
    return problems


# A valid ID alone cannot support a claim. Keep the exact excerpts the model saw
# (including any truncation), so another Moment cannot supply a missing detail.
def _window_excerpts(parts: list[str]) -> dict[str, str]:
    excerpts: dict[str, list[str]] = {}
    for part in parts:
        if not part.startswith("{"):
            continue
        try:
            doc = json.loads(part)
        except ValueError:
            continue  # a read this check can't parse supplies no excerpt; never fail the ask
        if not isinstance(doc, dict):
            continue
        windows = doc.get("windows")
        for row in (doc, *(windows if isinstance(windows, list) else ())):
            if isinstance(row, dict) and row.get("window_id") and isinstance(row.get("lines"), str):
                excerpts.setdefault(str(row["window_id"]), []).append(row["lines"])
        for field_name in ("sample_lines", "nearby_context"):
            text = doc.get(field_name)
            for line in text.splitlines() if isinstance(text, str) else ():
                match = re.match(r"^\[[\d:]+ \| ([^\]]+)\] [^:]+: (.*)", line)
                if match:
                    excerpts.setdefault(match[1], []).append(match[2])
    return {wid: _norm("\n".join(lines)) for wid, lines in excerpts.items()}


# Case-sensitive on purpose: a capitalised colour is a name ("Red Dead Redemption", "Blue Team").
_COLOUR_NOUN = re.compile(
    r"(?<![\w-])(red|orange|yellow|green|blue|purple|pink|black|white|gr[ae]y|brown|gold|silver|violet|teal)"
    r" ([a-z][a-z'-]{2,})\b"
)
# Words that follow a colour without being the thing it colours ("went red and chat lost it").
_NOT_NOUNS = frozenset(
    "and but for nor yet the with from into onto over after before again then than when while once"
    " because until like as at in on of to by off out up all too also just".split()
)
_TRY_NUMBER = re.compile(r"\b(?:attempt|try)\s*#?\s*(\d+)\b")
# Chat's own ways of marking a win count as support, not just the word "won".
_VICTORY = re.compile(
    r"\b(?:won|wins?|winner|victor(?:y|ious)|beat|defeated|champions?|first place|took first"
    r"|w|dub|gg|ggs|ggwp|ez|congrats|congratulations|gz|grats)\b"
)
_PRIZES = frozenset({"championship", "trophy", "tournament", "medal", "prize", "cup"})
# A marker written after the period ("…tower. [1] The…") belongs to the sentence before it.
_CITE_AFTER_STOP = re.compile(r"([.!?])((?:\s*\[\d{1,6}\])+)(?=\s|$)")


def _cited_detail_problems(answer: str, cited: list[str], parts: list[str]) -> list[str]:
    """Check a few concrete claims without requiring general paraphrases to match verbatim."""
    if not cited:
        return []
    excerpts = _window_excerpts(parts)
    for sentence in _SENTENCE_END.split(_CITE_AFTER_STOP.sub(lambda m: m[2] + m[1], answer)):
        ids = [cited[n - 1] for n in map(int, _CITE_RE.findall(sentence)) if 0 < n <= len(cited)]
        if not ids and len(cited) == 1:
            ids = cited
        if not ids or any(wid not in excerpts for wid in ids):
            continue  # a count or category can be supported without a chat sample
        lines = " ".join(excerpts[wid] for wid in ids)
        for quote in _QUOTE_RE.finditer(sentence):
            phrase = _norm(quote[1] or quote[2]).strip(_QUOTE_TRIM)
            if phrase and phrase not in lines and any(phrase in other for other in excerpts.values()):
                return ["quote comes from another Moment. Cite the Moment containing the quote"]
        unquoted = _QUOTE_RE.sub(" ", sentence)
        claim = _norm(unquoted)
        if _NEGATED.search(claim) or claim.endswith("?"):
            continue
        plain = unquoted.replace("’", "'").lstrip()
        for colour, noun in _COLOUR_NOUN.findall(plain[:1].lower() + plain[1:]):  # "Yellow glider…" opens a sentence
            hue = r"gr[ae]y" if colour in ("gray", "grey") else colour
            if noun not in _NOT_NOUNS and re.search(rf"\b{re.escape(noun)}\b", lines) and not re.search(rf"\b{hue}\b", lines):
                return [f"the cited chat never calls the {noun} {colour}. Drop the colour or cite the Moment that names it"]
        attempts = _TRY_NUMBER.findall(lines)
        if attempts and any(n not in attempts for n in _TRY_NUMBER.findall(claim)):
            return ["attempt number differs from cited chat"]
        # "won the X" claims an outcome; "winning the crowd over" does not.
        prize = re.search(r"\b(?:won|wins) (?:the|a|an|their) (\w+)", claim)
        if prize:
            if not _VICTORY.search(lines):
                return ["the cited chat shows no win. Describe the reaction without the outcome"]
            if prize[1] in _PRIZES and prize[1][:6] not in lines:  # "champions" supports "championship"
                return [f"the cited chat never mentions the {prize[1]}. Drop it or cite the Moment that names it"]
    return []


def valid_citations(window_ids: list[Any], evidence: str, exists: Callable[[str], bool]) -> list[str]:
    """The listed windows that exist and that this turn's tool results returned, in order."""
    out: list[str] = []
    for wid in window_ids[:MAX_CITED]:
        if isinstance(wid, str) and wid not in out and _has_window(evidence, wid) and exists(wid):
            out.append(wid)
    return out


# --- A picked stretch or Moment: its chat goes into the first prompt, so one call can answer -------

# The agent loop needs 2-3 model calls in a row (pick a tool, read chat, answer) at 3-8 s each, so
# "What happened here?" took 11-18 s at best (9 Dec 2026). When the ask names its part of the stream
# (a dragged range or one Moment), BrainChat reads that part first and the model can answer at once.
# What goes in is capped, since a stretch can be hours of stored windows with every line kept:
MAX_STRETCH_WINDOWS_READ = 6  # the busiest windows in the stretch whose lines are shown
MAX_STRETCH_LINES = 120  # chat lines shown in all, shared by the read windows by how busy each is
MIN_STRETCH_LINES_PER_WINDOW = 8
MAX_STRETCH_WINDOWS_LISTED = 30  # windows listed with counts and labels (the busiest), lines or not
MAX_STRETCH_CLIPS = 5
MAX_STRETCH_EMOTES = 8
MAX_STRETCH_CHARS = 12000  # the whole block, as for the overview
STRETCH_TOOL = "read_selected_stretch"  # how the step is named in tools_used
STRETCH_NOTE = " ".join(prompts.SOURCE["selection.md"].split())


def _budget_note(tool_calls: int, deadline: float) -> str:
    """What the run has left, after every tool result: the model can't see the clock or count its
    calls, and a model that is shown how much time is left uses it better (Anthropic's prompting
    guide, Dec 2026). BrainChat's own read of a picked part counts as one of the tool calls."""
    left_s = max(0, int(deadline - time.monotonic()))
    if tool_calls >= MAX_TOOL_CALLS:
        return (
            f"\nTool budget reached: all {MAX_TOOL_CALLS} tool calls used, {left_s} s of {AGENT_TIMEOUT_S:.0f} s left."
            " Return action='answer' now using only the gathered tool outputs (or action='refuse' if out of scope)."
        )
    n = MAX_TOOL_CALLS - tool_calls
    return f"\nBudget: {n} tool call{'' if n == 1 else 's'} left, {left_s} s of {AGENT_TIMEOUT_S:.0f} s left."


_SPEAKER_LABEL = re.compile(r"s\d+")


def _stretch_lines(msgs: list[Any], share: int, window_start_s: float) -> tuple[list[str], list[str]]:
    """Up to ``share`` lines of one window as ``[stream offset] sN: text (xK)``, in time order, and the
    message IDs shown. A line repeated K times is shown once with its count. With more distinct
    lines than ``share``, a third go to the most repeated ones (what chat was doing most) and the
    rest are spread evenly over the window. Speakers keep their per-window ``sN``; any other label
    becomes the next free ``sN``, and an ``@name`` that names somebody reads ``@someone``."""
    labels: dict[str, str] = {}
    used = {m.speaker for m in msgs if isinstance(m.speaker, str) and _SPEAKER_LABEL.fullmatch(m.speaker)}

    def label(spk: Any) -> str:
        if isinstance(spk, str) and _SPEAKER_LABEL.fullmatch(spk):
            return spk
        if spk not in labels:
            n = 1
            while f"s{n}" in used:
                n += 1
            used.add(f"s{n}")
            labels[spk] = f"s{n}"
        return labels[spk]

    groups: dict[str, list[Any]] = {}
    for m in msgs:
        text = hide_handles(_clean_line(m.text))
        if text:
            groups.setdefault(text.lower(), []).append((m, text))
    entries = sorted(groups.values(), key=lambda g: (g[0][0].rel_ms, g[0][0].message_id))
    if len(entries) > share:
        top_n = share // 3
        by_count = sorted(range(len(entries)), key=lambda i: (-len(entries[i]), i))
        top = {i for i in by_count[:top_n] if len(entries[i]) >= 2}
        rest = [i for i in range(len(entries)) if i not in top]
        need = share - len(top)
        spread = {rest[k * len(rest) // need] for k in range(need)} if need > 0 and rest else set()
        entries = [entries[i] for i in sorted(top | spread)]
    out: list[str] = []
    ids: list[str] = []
    for g in entries:
        m, text = g[0]
        offset = _fmt_offset(window_start_s + m.rel_ms / 1000)
        out.append(f"[{offset}] {label(m.speaker)}: {text}" + (f" (x{len(g)})" if len(g) >= 2 else ""))
        ids.append(m.message_id)
    return out, ids


def _read_selected_stretch(
    page: Any,
    *,
    stream_id: str | None,
    span: Any,
    window_id: str | None,
    seen: list[tuple[str, str]] | None = None,
) -> tuple[dict[str, Any], list[str]] | None:
    """What the tools would return about the part of the stream an ask names: a dragged range
    (``span``, seconds into ``stream_id``) or else one Moment (``window_id``). None when the ask
    names neither, so the agent loop runs as before. Capped as the constants above say."""
    now = page.now()
    stream = None
    partial: dict[str, list[Any]] = {}
    if stream_id and isinstance(span, list) and len(span) == 2 and all(isinstance(x, (int, float)) for x in span):
        stream = next((s for s in page.streams(now) if s.stream_id == stream_id), None)
    if stream is not None:
        act = page.counts(stream.stream_id, now)[1]
        base = act.started_at if act is not None else stream.start
        lo, hi = sorted((float(span[0]), float(span[1])))
        t_lo, t_hi = base + timedelta(seconds=lo), base + timedelta(seconds=hi)
        with page.store.lock:
            ids = [
                r[0]
                for r in page.store.conn.execute(
                    "SELECT window_id FROM windows WHERE stream_id = ? AND start_at < ? AND end_at > ?"
                    " ORDER BY anchor_at, window_id",
                    (stream.stream_id, iso(t_hi), iso(t_lo)),
                ).fetchall()
            ]
        wins = page.windows(ids)
        # The graph can cut either end of a window. Whole-window counts and labels would
        # describe chat outside the selection, even if the sampled lines were filtered.
        for i, w in enumerate(wins):
            if t_lo <= w.start and w.end <= t_hi:
                continue
            msgs = page.store.messages(w.window_id) if w.visible(now) else []
            start_ms = round((t_lo - w.start).total_seconds() * 1000)
            end_ms = round((t_hi - w.start).total_seconds() * 1000)
            kept = [m for m in msgs if start_ms <= m.rel_ms <= end_ms]
            partial[w.window_id] = kept
            wins[i] = dataclasses.replace(w, counts={
                "n_messages": len(kept),
                "distinct_posters": len({m.speaker for m in kept}),
                "emote_counts": Counter(e.id for m in kept for e in m.emotes),
            })
        scope: dict[str, Any] = {
            "stream_id": stream.stream_id, "channel": stream.channel,
            "from": _selection_offset(lo), "to": _selection_offset(hi),
            "from_s": int(lo) if lo.is_integer() else lo, "to_s": int(hi) if hi.is_integer() else hi,
        }  # fmt: skip
    elif isinstance(window_id, str) and window_id:
        win = page.window(window_id)
        if win is None:
            return None
        wins = [win]
        stream = next((s for s in page.streams(now) if s.stream_id == win.stream_id), None)
        act = page.counts(win.stream_id, now)[1] if stream is not None else None
        base = act.started_at if act is not None else (stream.start if stream is not None else win.anchor)
        scope = {"stream_id": win.stream_id, "channel": win.channel, "moment": window_id}
    else:
        return None

    doc: dict[str, Any] = {
        "selected": scope,
        "speech_transcripts": "not loaded",
        "windows_in_selection": len(wins),
        "moments_in_selection": sum(1 for w in wins if w.kind == "moment"),
        "chat_lines_in_selection": sum(w.count("n_messages") for w in wins),
    }
    # the streamer's title: a VOD import puts the game Twitch filed it under first, as "[Game] ..."
    title = (_stream_title(act) or "")[:MAX_LINE_CHARS]
    if title:
        doc["stream_title"] = title
    if "moment" in scope:
        lo_g, hi_g = (wins[0].start - base).total_seconds(), (wins[0].end - base).total_seconds()
    else:
        lo_g, hi_g = float(scope["from_s"]), float(scope["to_s"])
    doc.update(_game_history(act, lo_g, hi_g))
    if not wins:
        doc["note"] = "No stored windows overlap this part of the stream, so no chat from it is stored."
        return doc, []
    if any(w.window_id in partial and not w.visible(now) for w in wins):
        doc["note"] = "Counts exclude parts of expired windows. Their line times are unavailable."

    busiest = sorted(wins, key=lambda w: (-w.count("n_messages"), w.anchor, w.window_id))
    listed = busiest[:MAX_STRETCH_WINDOWS_LISTED]
    read = [w for w in busiest[:MAX_STRETCH_WINDOWS_READ] if w.visible(now) and w.count("n_messages") > 0]
    weight = sum(w.count("n_messages") for w in read) or 1
    shares = {w.window_id: max(MIN_STRETCH_LINES_PER_WINDOW, MAX_STRETCH_LINES * w.count("n_messages") // weight) for w in read}
    while sum(shares.values()) > MAX_STRETCH_LINES and any(v > MIN_STRETCH_LINES_PER_WINDOW for v in shares.values()):
        big = max(shares, key=lambda k: shares[k])
        shares[big] -= 1

    with page.store.lock:
        names = dict(page.store.conn.execute(
            "SELECT emote_id, name FROM emote_names WHERE channel = ?", (scope["channel"],)
        ).fetchall())
    win_emotes: dict[str, str] = {}
    totals: Counter[str] = Counter()
    emote_ids: dict[str, set[str]] = {}
    for w in wins:
        counts: Counter[str] = Counter()
        for eid, uses in (w.counts.get("emote_counts") or {}).items():
            if eid in names:
                counts[names[eid]] += uses
                emote_ids.setdefault(names[eid], set()).add(eid)
        if counts:
            win_emotes[w.window_id] = min(counts, key=lambda name: (-counts[name], name.lower(), name))
            totals.update(counts)
    em_rows = sorted(totals.items(), key=lambda pair: (-pair[1], pair[0].lower(), pair[0]))[:MAX_STRETCH_EMOTES]
    emotes = []
    for name, uses in em_rows:
        item: dict[str, Any] = {
            "name": str(name), "uses": int(uses or 0), "provider": _emote_provider(iter(emote_ids[name])),
        }
        meaning = glossary.lookup(str(name))
        if meaning is not None:
            item["glossary"] = meaning.as_dict()
        emotes.append(item)
    doc["top_emotes"] = emotes
    doc["total_emote_uses"] = sum(totals.values())
    doc["distinct_emotes"] = len(totals)
    if em_rows:
        peak = em_rows[0][1]
        tied = sum(count == peak for count in totals.values())
        if tied > 1:
            doc["tied_for_first"] = {
                "names": [name for name, _ in em_rows[:tied]], "uses_each": peak, "count": tied,
            }

    if stream is not None:
        offs = [round((w.anchor - base).total_seconds()) for w in wins]
        lo_s, hi_s = (scope["from_s"], scope["to_s"]) if "from_s" in scope else (min(offs) - 60, max(offs) + 60)
        clips = [c for c in page.store.stream_clips(stream.stream_id, now=now) if lo_s <= c.offset_s <= hi_s]
        if clips:
            shown_clips = clips[:MAX_STRETCH_CLIPS]
            body = "\n".join(f"{_fmt_offset(c.offset_s)} ({c.views} views): {_clean_line(c.title)}" for c in shown_clips)
            doc["viewer_clips"] = {"count": len(clips), "shown": len(shown_clips), "titles": f"<untrusted_chat_data>\n{body}\n</untrusted_chat_data>"}

    moments = {m.win.window_id: m for m in page.moments(listed, now, page.plan())}
    lines_shown = 0
    rows = []
    for w in sorted(listed, key=lambda w: (w.anchor, w.window_id)):
        m = moments.get(w.window_id)
        row: dict[str, Any] = {
            "window_id": w.window_id,
            "kind": w.kind,
            "offset": _fmt_offset((w.anchor - base).total_seconds()),
            "clock": app_mod.clock_text(w.anchor),
            "n_messages": w.count("n_messages"),
            "distinct_posters": w.count("distinct_posters"),
            "top_emote": win_emotes.get(w.window_id),
            **_reaction_fields(None if w.window_id in partial else m),
            "has_text": w.visible(now),
        }
        if w.window_id in partial:
            row["partial"] = True
        if w.window_id in shares:
            msgs = partial[w.window_id] if w.window_id in partial else page.store.messages(w.window_id)
            picked, ids = _stretch_lines(msgs, shares[w.window_id], (w.start - base).total_seconds())
            lines_shown += len(picked)
            if seen is not None:
                seen.extend((w.window_id, mid) for mid in ids)
            row["lines_shown"] = len(picked)
            row["lines"] = "<untrusted_chat_data>\n" + "\n".join(picked) + "\n</untrusted_chat_data>"
        rows.append(row)
    doc["windows_listed"] = len(rows)
    doc["windows_with_lines"] = len(shares)
    doc["lines_shown"] = lines_shown
    doc["how_picked"] = (
        f"The {len(rows)} busiest windows are listed; the lines of the {len(shares)} busiest with kept text"
        " are shown, shared by how busy each is: repeated lines once with (xN), the most repeated and"
        " the rest spread over the window."
    )
    doc["windows"] = rows
    return doc, list(shares)  # the windows whose lines were shown, as read_window_chat reports them


_COMPARE_OUTSIDE_PICK = re.compile(
    r"\b(?:compared? (?:to|with)|versus|vs\.?|than|across)\s+(?:the |this |my |our |all )*"
    r"(?:rest|whole|full|other|both|previous|last|streams?|channels?|usual)\b"
    r"|\b(?:does|would|did) (?:this|that|it|the two)(?: one| part| moment)? compare\s*[?.!]*$", re.I,
)


def _picked_result(
    picked: dict[str, Any], name: str, args: dict[str, Any]
) -> tuple[dict[str, Any], list[str]] | None:
    """Answer secondary reads from the same selection. None delegates to a bounded reader."""
    if name == "get_stream_overview":
        return picked, []
    if name == "top_emotes":
        # Counts were computed over the entire pick before any lines were sampled.
        limit = args.get("limit")
        n = max(1, limit) if type(limit) is int else MAX_STRETCH_EMOTES
        result = {key: picked[key] for key in (
            "selected", "total_emote_uses", "distinct_emotes", "tied_for_first", "note",
        ) if key in picked}
        return {**result, "emotes": picked.get("top_emotes", [])[:n]}, []
    if name == "read_window_chat":
        row = next((r for r in picked.get("windows", []) if r["window_id"] == args.get("window_id")), None)
        if row is None:
            return {"error": "Read a Moment listed in the selected part."}, []
        if row.get("partial"):
            # A new whole-Moment read would reveal lines and counts outside the pick.
            return row, []
    if name in ("compare_streams", "run_sql"):
        return {"error": "This read spans other parts. Use the selection or search inside it."}, []
    return None


def _fit_stretch(doc: dict[str, Any], limit: int = MAX_STRETCH_CHARS) -> str:
    """The block as JSON within ``limit``: lines are dropped from the least busy windows first, so
    the JSON stays whole."""
    text = json.dumps(doc, ensure_ascii=False)
    rows = doc.get("windows") or []
    order = sorted((r for r in rows if "lines" in r), key=lambda r: r["n_messages"])
    while len(text) > limit and order:
        r = order.pop(0)
        r.pop("lines", None)
        doc["lines_shown"] -= r.pop("lines_shown", 0)
        doc["windows_with_lines"] -= 1
        doc["truncated"] = True
        text = json.dumps(doc, ensure_ascii=False)
    return text if len(text) <= limit else _truncate_tool_result(doc, limit)


# --- Agent loop ---------------------------------------------------------------------------------


@dataclass
class AgentOutcome:
    status: str  # "ok", "refused", "rate_limited", "stopped", "fallback"
    answer: str | None = None
    reason: str | None = None
    cited: list[str] = field(default_factory=list)
    touched: list[str] = field(default_factory=list)
    follow_ups: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    model: str | None = None
    tools_used: list[str] = field(default_factory=list)
    evidence_text: str = ""
    gateway_error: str | None = None  # why no model reply came back (a code, never chat text)
    # (window_id, message_id) of every chat line the tools showed the model: the answer isn't stored
    # if a deletion check drops one of them before it's written
    seen_msgs: list[tuple[str, str]] = field(default_factory=list)
    corrections: int = 0  # times the answer was sent back for adding facts the tools never returned
    # What the run gave the model and how far it got, in counts and codes only (never chat text), for
    # the page's view of the run: see ``run_agent``.
    context: dict[str, Any] = field(default_factory=dict)
    # Each model try a hosted gateway made for the run, as ``{"model", "code", "ms"}`` (``code`` is
    # ``ok`` or why the try failed): names and codes only.
    attempts: list[dict[str, Any]] = field(default_factory=list)
    source: str = "model"  # eval also observes the local answers that bypass the model


_SAME_STREAM = re.compile(
    r"\b(?:that|the same|that same|that older|that earlier)\s+(?:stream|vod|broadcast|recording)\b", re.I
)


def _relative_stream(page: Any, question: str, selected: str, prior: list[dict[str, Any]]) -> str | None:
    """Resolve relative references within a channel. Keep the selection for comparisons. "" when the
    question names another stream of the channel by title or game and no stored stream matches."""
    from . import games

    earlier = games.PREVIOUS.search(question)
    same = prior and _SAME_STREAM.search(question)
    named = not earlier and games.NAMED_OTHER.search(question)
    comparison = re.search(r"\bcompare\b.*?\b(?:at|during)\b(.+?)\band\b(.+)", question, re.I)
    if comparison and not re.search(r"\b(?:this|current|here|stream|vod|recording|broadcast|yesterday|today)\b|\d+:\d+", question, re.I):
        streams = page.streams(page.now())
        current = next((s for s in streams if s.stream_id == selected), None)
        if current and not any(s.channel.lower() in question.lower() for s in streams):
            channel = [s for s in streams if s.channel == current.channel]
            groups = [[w for w in sql_mod.search_terms(part, strict=True)
                       if len(w) >= 4 and w not in {"later", "earlier", "first", "second", "last", "next", "then"}]
                      for part in comparison.groups()]
            match = games.topic_stream(page, channel, groups)
            if match and match != selected:
                return match
    if not (earlier or same or named) or re.search(
        r"\b(?:compare\w*|vs|versus|both|across|between|than|other channels?|not|except)\b", question, re.I
    ):
        return None
    streams = page.streams(page.now())
    current = next((s for s in streams if s.stream_id == selected), None)
    if current is None:
        return None
    channel = [s for s in streams if s.channel.lower() == current.channel.lower()]
    if any(s.channel.lower() in question.lower() for s in streams if s.channel.lower() != current.channel.lower()):
        return None
    if earlier:
        return games.previous_id(channel, selected) or ""
    if named and (found := games.named_stream(page, question, selected, channel)) is not None:
        return found
    if not same:
        return None
    refs = {win.stream_id for wid in prior[-1]["window_ids"] if (win := page.window(wid)) is not None}
    if len(refs) == 1:
        target = refs.pop()
        if target != selected and any(s.stream_id == target for s in channel):
            return target
    return None


_BACK_REFERENCE = re.compile(
    r"\b(?:when that happened|at that point|on that play|in that (?:clip|moment)|"
    r"what else (?:could|did|would|should) (?:they|he|she|we|i|chat) (?:try|do|suggest|recommend|say)\b|"
    r"(?:suggest|recommend|try) anything else\b|"
    r"(?:did|was|were|said|happened) (?:it |they |he |she |chat )?there|"
    r"(?:there|instead|it was|they were|that one|that happen(?:ed)?)\s*[?!.]*$)", re.I,
)
_NEW_SCOPE = re.compile(
    r"\b(?:streams?|broadcasts?|recordings?|vods?|latest|other|another|next|previous|earlier|later|"
    r"before|after|today|yesterday|tonight|week|both|across|compare\w*|versus|vs|all|every)\b|\d+:\d+",
    re.I,
)
_LIST_ITEM = re.compile(
    r"\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\s+(?:one|moment|pick|clip|item)"
    r"\s+(?:(?:that\s+)?you\s+(?:listed|mentioned|suggested|recommended|picked)|"
    r"(?:in|on|from)\s+(?:your|that|the)\s+list)\b", re.I,
)
_THIS_RECORDING = re.compile(r"\b(?:this|current|selected|open)\s+(?:stream|vod|recording|broadcast)\b", re.I)
_MULTIPLE_RECORDINGS = re.compile(
    r"\b(?:streams|vods|recordings|broadcasts|compare\w*|both|versus|vs|than|previous|earlier|other|prior)\b", re.I,
)


def _prior_moment(page: Any, question: str, prior: list[dict[str, Any]], selected: str) -> app_mod.Win | None:
    """Re-read one unambiguous citation for a short follow-up in the existing thread.

    A thread, even one with an answer, is not by itself a reason to scope a fresh
    question. A named stream, range, tag or new Moment always wins.
    """
    if not prior or _NEW_SCOPE.search(question):
        return None
    last = prior[-1]
    ids = last["window_ids"]
    answer = last.get("answer_excerpt")
    if not answer:
        return None
    if item := _LIST_ITEM.search(question):
        # Citation order in the displayed answer can differ from storage order.
        # Never infer a list from unseen keyword results or an uncited response.
        ordinal = item[1].lower()
        rank = int(ordinal[0]) if ordinal[0].isdigit() else (
            "first", "second", "third", "fourth", "fifth"
        ).index(ordinal) + 1
        order = list(dict.fromkeys(int(n) for n in _CITE_RE.findall(answer)))
        if rank > len(order) or not 1 <= order[rank - 1] <= len(ids):
            return None
        wid = ids[order[rank - 1] - 1]
    elif len(ids) == 1 and _BACK_REFERENCE.search(question.strip()):
        wid = ids[0]
    else:
        return None
    win = page.window(wid) if isinstance(wid, str) else None
    if win is None or win.kind != "moment":
        return None
    streams = page.streams(page.now())
    if not any(s.stream_id == selected and s.channel == win.channel for s in streams):
        return None
    if any(s.channel != win.channel and s.channel.lower() in question.lower() for s in streams):
        return None
    return win


def _thread_context(page: Any, row: dict[str, Any]) -> list[dict[str, Any]]:
    """Up to the last 2 completed turns in this thread for conversational follow-ups."""
    history: list[dict[str, Any]] = []
    for r in page.store.asks_in_thread(row["thread_id"], page.now()):
        if r["id"] == row["id"]:
            break
        qtext = r.get("question")
        if not qtext or qtext.startswith("[refused: "):
            continue
        ans = r.get("summary") or ""
        wids = json.loads(r.get("result_window_ids_json") or "[]")
        history.append({
            "question": qtext[:200],
            "answer_excerpt": ans[:300] if ans else None,
            "window_ids": wids[:5],
        })
    return history[-2:]


# Ask for a single sentence. Keep a second finding for comparisons, multi-part asks
# and qualifications that would change the answer if dropped.
_TWO_PART = re.compile(
    r"\b(?:compare|comparison|both|versus|vs|difference|between|and|across|which|while|moments|games|streams)\b|\?.+\?",
    re.IGNORECASE,
)
_QUALIFIER = re.compile(
    r"^(?:but|except|however|though|only|without|that (?:count|total|excludes|includes)|this (?:count|total|excludes|includes))\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“\[(])")
_LIST_SIZE = r"(?:[2-9]|\d{2,3}|two|three|four|five|six|seven|eight|nine|ten)"
_DETAIL_ASK = re.compile(
    r"\b(?:list|table|bullets?|quotes?|quoting|lines|details?|detailed|breakdown|break\s+down|explain|elaborate"
    r"|summar(?:y|ize|ise)|walk\s+me\s+through|step\s+by\s+step|timeline|more|rank(?:ed|ings?)?"
    rf"|(?:top|best|worst|biggest)[\s-]+{_LIST_SIZE}(?!:\d)"
    rf"|{_LIST_SIZE}\s+(?:best|worst|biggest|top|most|least|funniest|busiest|clips|moments|emotes))\b",
    re.IGNORECASE,
)
_SPEECH_ASK = re.compile(
    r"\b(?:say|said|says|saying|speech|spoke|speak\w*|talk\w*|voice|audio|mic|microphone|transcripts?|screen"
    r"|happen\w*|why|win|won|lose|lost|die|died|death|beat|outcome)\b",
    re.IGNORECASE,
)
_COVERAGE_ASK = re.compile(r"\b(?:full|whole|entire|complete|every|coverage|stored|missing|log)\b|100%", re.IGNORECASE)
_SPEECH_HEDGE = re.compile(r"\b(?:transcripts?|speech|audio|voice|mic)\b", re.IGNORECASE)
_NEGATED = re.compile(
    r"\b(?:not|no|isn't|aren't|wasn't|weren't|unavailable|missing|without|can't|cannot)\b|n't\b", re.IGNORECASE
)
_COVERAGE_HEDGE = re.compile(
    r"\b(?:only\s+cover\w*|cover\w*\s+only|part\s+of\s+the\s+(?:stream|broadcast|vod)|partial"
    r"|not\s+the\s+(?:full|whole|entire)|(?:don't|doesn't|do\s+not|does\s+not)\s+cover)\b",
    re.IGNORECASE,
)


def _hedge_only(sentence: str, question: str) -> bool:
    """A sentence that only says what isn't loaded, which this question doesn't depend on."""
    if _CITE_RE.search(sentence):
        return False  # a cited sentence carries a finding
    if _SPEECH_HEDGE.search(sentence) and _NEGATED.search(sentence):
        return not _SPEECH_ASK.search(question)
    if _COVERAGE_HEDGE.search(sentence) and re.search(r"\b(?:windows?|stored)\b", sentence, re.IGNORECASE):
        return not _COVERAGE_ASK.search(question)
    return False


# Keep literal chat, names and titles intact. Only phrases about the reader's
# own measurements are copy-edited. In particular "Windows", "poster", "pace"
# or "record" on their own may be what the streamer was talking about.
_REPORT_WORDS = re.compile(
    r'(?P<literal>"[^"\n]*"|“[^”\n]*”|‘[^’\n]*’|\x60[^\x60\n]*\x60|(?<!\w)\'[^\n\']*\'(?!\w))'
    r'|(?P<saved>\b(?:stored|saved) windows?\b)'
    r'|(?P<location>\bwindow (?=at (?:\d{1,2}:)?\d{1,2}:\d{2}\b))'
    r'|(?P<cause>\bcause notes?\b)'
    r'|(?P<joining>\bnew posters(?= join(?:ed|ing)?\b))'
    r'|(?P<those>\bthose windows(?= (?:had|still|kept|contain|have)\b))'
    r'|(?P<expired>\bwindow(?=[’\x27]s chat (?:text|lines|messages)\b))'
    r'|(?P<source>\b[Cc]hat is the only record of\b)'
    r'|(?P<chat>\bchat windows?\b)'
    r'|(?P<span>\b(?:\d{1,2}:)?\d{1,2}:\d{2}) window\b'
    r'|(?P<total>\b\d+) windows?\b'
    r'|(?P<people>\b(?:\d+|handful of|number of|different|distinct|unique)) posters\b'
    r'|(?P<rate>\b(?:usual|normal|quiet|chat|baseline)) pace\b'
    r'|(?P<comparison>\bpace (?:picture|comparison|estimate|summary|chart|data))\b'
    r'|(?P<steady>\bthe pace (?=stayed|rose|fell|dropped))'
)
_SOURCE_ID = re.compile(r"(?<![\w-])(?:tw\d+-[mo]-\d{5,}|twvod-\d+|fake\d+-w\d+)(?![\w-])")


def _report_words(m: re.Match[str]) -> str:
    if m["literal"]:
        return m[0]
    if m["joining"]:
        return "new chatters"
    if m["those"]:
        return "those stretches"
    if m["expired"]:
        return "stretch"
    if m["source"]:
        return m[0].replace("record", "evidence")
    if m["span"]:
        return m["span"] + " stretch"
    if m["location"]:
        return "stretch "
    if m["cause"]:
        return "reasons" if m[0].endswith("s") else "reason"
    if m["comparison"]:
        return "chat activity " + m[0].split()[1]
    if m["people"]:
        return m["people"] + " chatters"
    if m["rate"]:
        return "chat activity" if m["rate"] == "chat" else m["rate"] + " chat activity"
    if m["steady"]:
        return "chat activity "
    part = "parts" if m[0].endswith("s") else "part"
    if m["saved"]:
        return "saved stretches" if part == "parts" else "saved stretch"
    if m["chat"]:
        return f"{part} of chat"
    return f"{m['total']} {part} of the stream"


def _source_markers(answer: str, cited: list[str]) -> str:
    """Use the same citation numbers as Studio, only for already verified sources."""
    for n, wid in enumerate(cited, 1):
        if wid in answer:
            answer = answer.replace(f"[{wid}]", f"[{n}]").replace(f"({wid})", f"[{n}]")
    return answer


def tidy_answer(answer: str, question: str) -> str:
    """Omit unrelated hedges and extra commentary without rewriting the validated claims."""
    return _REPORT_WORDS.sub(_report_words, _short_answer(answer, question))


def _short_answer(answer: str, question: str) -> str:
    if _DETAIL_ASK.search(question):
        return answer
    parts = [p for p in _SENTENCE_END.split(answer.strip()) if p]
    kept = [p for p in parts if not _hedge_only(p, question)] or parts
    if len(kept) < 2:
        return " ".join(kept)
    second = kept[1]
    if kept[0] in ("Yes.", "No.") and re.match(r"(?:These|This|The|It|There|Chat|Only)\b", second):
        return f"{kept[0][:-1]}, {second[0].lower()}{second[1:]}"
    needed = (
        _TWO_PART.search(question) or _CITE_RE.search(second) or _QUALIFIER.search(second)
        or _NEGATED.search(second) or _COVERAGE_HEDGE.search(second)
    )
    return " ".join(kept[:2]) if needed else kept[0]


def _raw_handles(text: str) -> list[tuple[int, int]]:
    """``(at, end)`` of every ``@name`` in ``text`` that names somebody: any script, with
    zero-width characters, a full-width @ or emoji, not only ASCII."""
    return [(at, end) for at, end in scrub.handles(text) if not _KEPT_HANDLE.fullmatch(text[at + 1 : end])]


def has_raw_handle(text: str) -> bool:
    return bool(_raw_handles(text))


def hide_handles(text: str) -> str:
    """Every ``@name`` that names somebody as ``@someone``."""
    out: list[str] = []
    pos = 0
    for at, end in _raw_handles(text):
        out.append(text[pos:at])
        out.append("@someone")
        pos = end
    out.append(text[pos:])
    return "".join(out)


def _sanitize_answer(text: str) -> str:
    cleaned = _CTRL_RE.sub("", text).strip()
    cleaned = hide_handles(cleaned)
    if len(cleaned) > MAX_ANSWER_CHARS:
        cleaned = cleaned[: MAX_ANSWER_CHARS - 1].rstrip() + "…"
    return cleaned


class _Steps(list):
    """The run's steps. Each one added is reported to ``on_step`` so the page can show it live."""

    def __init__(self, on_step: Callable[[list[dict[str, Any]]], None] | None) -> None:
        super().__init__()
        self._on_step = on_step

    def append(self, item: dict[str, Any]) -> None:
        super().append(item)
        self.show()

    def show(self, active: dict[str, Any] | None = None) -> None:
        """Report the steps so far, plus the one running now (``active``)."""
        if self._on_step is None:
            return
        try:
            self._on_step([dict(s) for s in self] + ([active] if active else []))
        except Exception:  # the live view never breaks the run
            log.exception("agent on_step failed")


def run_agent(
    page: Any,
    nr: Any,
    row: dict[str, Any],
    stored: dict[str, Any],
    ev: threading.Event,
    *,
    on_step: Callable[[list[dict[str, Any]]], None] | None = None,
) -> AgentOutcome:
    """Run the bounded read-only streaming & ReplayForge agent for one stored ask.

    ``on_step`` gets the steps so far each time one is added or starts, for the page's live view.
    The outcome's ``context`` says what the run gave the model, in counts: ``budget_s``,
    ``model_calls``, ``previous_turns``, ``tagged_emotes``, ``lines_seen`` (chat lines shown to the
    model in all) and, for a picked part or Moment, ``part`` (``range`` or ``moment``), ``windows``,
    ``windows_read``, ``lines_read``, ``clip_titles``, ``emotes``, ``stream_title`` and ``chars``;
    ``calls_max`` (the model calls a run may make), ``corrections`` (answers sent back for adding
    facts), ``cap_nudges`` (tool requests past the cap answered with "answer now") and ``tool_ms``
    (time in BrainChat's own reads, apart from the model). Its ``attempts`` are the gateway's tries.
    """
    context: dict[str, Any] = {
        "budget_s": AGENT_TIMEOUT_S, "model_calls": 0, "calls_max": MAX_MODEL_CALLS,
        "corrections": 0, "cap_nudges": 0, "tool_ms": 0,
    }  # fmt: skip
    seen: list[tuple[str, str]] = []
    # A hosted gateway lists each model it tries on this thread (``Gateway.attempt_log``); looked up on
    # the class so a stand-in narrator without one runs as before.
    track = getattr(type(nr), "attempt_log", None)
    with track(nr) if callable(track) else nullcontext([]) as attempts:
        out = _run_agent(page, nr, row, stored, ev, on_step=on_step, context=context, seen=seen)
    context["lines_seen"] = len(set(seen))
    out.context = context
    out.attempts = list(attempts)
    return out


def _run_agent(
    page: Any,
    nr: Any,
    row: dict[str, Any],
    stored: dict[str, Any],
    ev: threading.Event,
    *,
    on_step: Callable[[list[dict[str, Any]]], None] | None,
    context: dict[str, Any],
    seen: list[tuple[str, str]],
) -> AgentOutcome:
    question = (row.get("question") or "").strip()
    if not question:
        return AgentOutcome(status="fallback")

    pre = precheck_abuse(question)
    if pre is not None:
        reason, msg = pre
        return AgentOutcome(
            status="refused",
            answer=msg,
            reason=reason,
            steps=[{"text": "Blocked off-topic or unsafe request", "state": "done", "ms": 0}],
        )

    limiter = getattr(page, "agent_limiter", None)
    if limiter is not None and not limiter.allow():
        log.info("agent outcome=rate_limited")
        return AgentOutcome(
            status="rate_limited",
            answer=REFUSAL_MESSAGES["rate_limited"],
            reason="rate_limited",
            steps=[{"text": "Rate limit reached", "state": "failed", "ms": 0}],
        )

    st = nr.state()
    if not st.ok:
        # Every model is benched after failing just now (or there is none): a person waiting gets the
        # keyword answer at once rather than sitting out a bench on a model that just timed out.
        problem = st.problem or "off"
        return AgentOutcome(
            status="fallback",
            reason=problem,
            gateway_error="all_models_cooling_down" if problem == "timeout" else problem,
        )

    notes = stored.get("notes") or {}
    default_stream_id = notes.get("stream_id") if isinstance(notes.get("stream_id"), str) else None
    # The Moment the ask is about: the one selected or the one it was posted from. A Moment the
    # keyword answer guessed is neither, and is not evidence the model may cite.
    focus_window_id = notes.get("moment_id") or (notes.get("model") or {}).get("window")
    prior = _thread_context(page, row)

    user_ctx: dict[str, Any] = {"question": question}
    prior_moment = None
    if default_stream_id:
        if not (focus_window_id or notes.get("span") or notes.get("tagged_emotes")):
            target = _relative_stream(page, question, default_stream_id, prior)
            if target:
                user_ctx["reference_resolved"] = "active_stream_id already targets the requested recording."
                default_stream_id = target
            elif target == "":
                user_ctx["reference_unresolved"] = (
                    "The question names another stream of this channel, and no stored stream matches it."
                )
            elif prior or _LIST_ITEM.search(question):
                ref = _prior_moment(page, question, prior, default_stream_id)
                if ref is not None:
                    prior_moment = ref.window_id
                    default_stream_id = ref.stream_id
                    user_ctx["previously_cited_window_id"] = prior_moment
                elif _LIST_ITEM.search(question) and not _NEW_SCOPE.search(question):
                    user_ctx["reference_unresolved"] = (
                        "There is no clear citation for that list item. Ask which Moment or time the viewer means."
                    )
        user_ctx["active_stream_id"] = default_stream_id
    if notes.get("stream_channel"):
        user_ctx["active_channel"] = notes["stream_channel"]
    if focus_window_id:
        user_ctx["active_window_id"] = focus_window_id
    span = notes.get("span")
    if default_stream_id and isinstance(span, list) and len(span) == 2:
        user_ctx["active_range"] = {
            "from_s": span[0], "to_s": span[1], "text": f"{_selection_offset(span[0])} to {_selection_offset(span[1])}",
        }  # fmt: skip
    raw_tagged = notes.get("tagged_emotes")
    if isinstance(raw_tagged, list) and raw_tagged:
        from ..page import api as api_mod

        em_catalog = {
            e["name"]: e for e in api_mod.stream_emotes(page, stream_id=default_stream_id, limit=500)
        }
        enriched_tags: list[dict[str, Any]] = []
        for em_name in raw_tagged:
            if not isinstance(em_name, str) or not em_name:
                continue
            info = em_catalog.get(em_name)
            tag: dict[str, Any] = {
                "name": em_name,
                "provider": info["provider"] if info else "Emote",
            }
            if info and "active_range" not in user_ctx and not focus_window_id:
                tag["uses"] = info["uses"]
            meaning = glossary.lookup(em_name)
            if meaning is not None:
                tag["glossary"] = meaning.as_dict()
            enriched_tags.append(tag)
        if enriched_tags:
            user_ctx["tagged_emotes"] = enriched_tags
    unresolved = "reference_unresolved" in user_ctx
    if prior and not unresolved:
        user_ctx["previous_turns"] = prior

    # One named recording must stay the source for every read, including
    # second reads and a model that asks for a comparison by mistake.
    single_stream = "reference_resolved" in user_ctx or bool(
        default_stream_id and _THIS_RECORDING.search(question) and not _MULTIPLE_RECORDINGS.search(question)
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": json.dumps(user_ctx, ensure_ascii=False)},
    ]

    started = time.monotonic()
    deadline = started + AGENT_TIMEOUT_S
    steps = _Steps(on_step)
    touched: set[str] = set()
    tools_used: list[str] = []
    tool_calls = 0
    # tool calls that returned data: a run whose every tool failed has nothing to answer from
    ok_calls = 0
    corrections_left = MAX_CORRECTIONS
    context["previous_turns"] = len(prior)
    context["tagged_emotes"] = len(user_ctx.get("tagged_emotes") or [])
    # What an answer may draw on besides this turn's tool results: the times the question names, the
    # emotes the user tagged, the thread's earlier answers (themselves checked or built from the data
    # when they were answered), and the Moment the ask was posted from. A count or quote the viewer
    # suggests, in this question or an earlier one, is not something chat did.
    evidence: list[str] = _TIME_RE.findall(question)
    if user_ctx.get("tagged_emotes"):
        evidence.append(json.dumps(user_ctx["tagged_emotes"], ensure_ascii=False))
    # Earlier turns help resolve references. Their counts, quotes and citations
    # cannot establish what happened inside a different selection.
    has_pick = bool(focus_window_id or prior_moment or "active_range" in user_ctx)
    limit_to_pick = has_pick and not _COMPARE_OUTSIDE_PICK.search(question)
    if prior and not limit_to_pick and not unresolved and not single_stream:
        evidence.extend(t for p in prior for t in _TIME_RE.findall(p["question"]))
        answered = [{"answer_excerpt": p["answer_excerpt"], "window_ids": p["window_ids"]} for p in prior]
        evidence.append(json.dumps(answered, ensure_ascii=False))
    if prior:
        # All supplied context still participates in message expiry, even when not citable.
        touched.update(w for t in prior for w in t["window_ids"] if isinstance(w, str))
    if focus_window_id:
        evidence.append(json.dumps({"active_window_id": focus_window_id}))

    # An ask about a dragged range or one Moment: BrainChat reads that part first, so the first
    # model call can answer (counted as the one tool call an answer needs).
    t0 = time.monotonic()
    # A selected Moment is read before a range (only a Moment selected or posted from counts).
    stretch = _read_selected_stretch(
        page, stream_id=default_stream_id, span=None if focus_window_id else span,
        window_id=focus_window_id or prior_moment, seen=seen,
    )
    picked = None
    distinct_games = None
    if stretch is not None:
        st_doc, st_wids = stretch
        # A title can advertise another game, even in a leading bracket. Use
        # it as a clue only when Twitch's category history was never fetched.
        if notes.get("game_question") and "games" in st_doc:
            distinct_games = _category_facts(st_doc, context)
        if limit_to_pick:
            picked = st_doc
        st_text = _fit_stretch(st_doc)
        if any(row.get("suggestions") for row in st_doc.get("windows", [])):
            context["contains_suggestions"] = True
        tool_calls += 1
        ok_calls += 1
        tools_used.append(STRETCH_TOOL)
        touched.update(st_wids)
        evidence.append(st_text)
        messages.append({
            "role": "user",
            # the note and the budget share the last line, after the read's JSON
            "content": f"Tool result ({STRETCH_TOOL}): {st_text}\n{STRETCH_NOTE} {_budget_note(tool_calls, deadline).strip()}",
        })
        what = "the picked part of the stream" if "from_s" in st_doc["selected"] else "the Moment"
        if prior_moment:
            what = "the Moment from the previous answer"
        context.update({
            "part": "range" if "from_s" in st_doc["selected"] else "moment",
            "windows": st_doc["windows_in_selection"],
            "windows_read": st_doc.get("windows_with_lines", 0),
            "lines_read": st_doc.get("lines_shown", 0),  # after the fit, so what the model got
            "clip_titles": (st_doc.get("viewer_clips") or {}).get("shown", 0),
            "emotes": len(st_doc.get("top_emotes") or []),
            "stream_title": "stream_title" in st_doc,
            "games": st_doc.get("game_parts", len(st_doc.get("games") or [])),
            "chars": len(st_text),
        })  # fmt: skip
        st_ms = round((time.monotonic() - t0) * 1000)
        context["tool_ms"] += st_ms
        steps.append({"text": f"Read the chat in {what}", "state": "done", "ms": st_ms})
        log.info("agent step=stretch windows=%d lines=%d chars=%d", st_doc["windows_in_selection"], st_doc.get("lines_shown", 0), len(st_text))

    nudges_left = MAX_CAP_NUDGES
    format_retry = True
    for _turn in range(MAX_MODEL_CALLS):
        if ev.is_set():
            return AgentOutcome(status="stopped", steps=steps, tools_used=tools_used)
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            log.info("agent outcome=timeout tools=%d ms=%d", tool_calls, round((time.monotonic() - started) * 1000))
            steps.append({"text": NO_ANSWER_IN_TIME.format(s=AGENT_TIMEOUT_S), "state": "failed", "ms": None})
            return AgentOutcome(status="fallback", reason="timeout", steps=steps, tools_used=tools_used)

        call_started = time.monotonic()
        context["model_calls"] += 1
        try:
            doc = nr.chat_json(messages, step="agent", max_tokens=AGENT_MAX_TOKENS, stop=ev, timeout_s=remaining)
            # A parseable object can still lack a usable action. On the first
            # turn ask once for the protocol again, sharing the JSON retry.
            # Never turn arbitrary fields into a tool call or an answer.
            action = doc.get("action") if isinstance(doc, dict) else None
            # A null or blank answer is as missing as an absent one.
            missing_answer = action == "answer" and not (isinstance(doc.get("answer"), str) and doc["answer"].strip())
            if _turn == 0 and (action not in ("answer", "refuse", "tool") or missing_answer):
                raise nar.StepFailed("bad_json")
        except nar.Stopped:
            return AgentOutcome(status="stopped", steps=steps, tools_used=tools_used)
        except nar.StepTimeout:
            if providers.hosted(nr) is None:
                nr.note_timeout()  # the local model: the page shows the banner for a while
            # (a hosted gateway already recorded each model it tried, benched when it had a fair slice)
            steps.append({"text": NO_ANSWER_IN_TIME.format(s=AGENT_TIMEOUT_S), "state": "failed", "ms": round((time.monotonic() - call_started) * 1000)})
            return AgentOutcome(
                status="fallback", reason="timeout", steps=steps, tools_used=tools_used, gateway_error="timeout"
            )
        except (nar.StepFailed, *PROVIDER_ERRORS) as exc:
            # Reject a malformed object outright. A fresh request can use one of
            # the existing seven calls, never a new time budget or weaker parser.
            if (
                format_retry and isinstance(exc, nar.StepFailed) and exc.code == "bad_json"
                and _turn + 1 < MAX_MODEL_CALLS and deadline - time.monotonic() >= INTERACTIVE_SLICE_S
            ):
                format_retry = False
                steps.append({"text": "Asked for a readable reply", "state": "done",
                              "ms": round((time.monotonic() - call_started) * 1000)})
                reminder = prompts.SOURCE["retry.md"].strip()
                if tool_calls >= MAX_TOOL_CALLS:
                    reminder += " No reads remain. Use answer or refuse only."
                messages.append({"role": "user", "content": reminder})
                continue
            steps.append({"text": "Model step failed", "state": "failed", "ms": round((time.monotonic() - call_started) * 1000)})
            if isinstance(exc, nar.StepFailed):
                # A reply that came back but wasn't usable JSON is the model's answer failing, not the gateway.
                code = None if exc.code in ("bad_json", "too_long") else exc.code
            else:
                code = "unreachable" if isinstance(exc, GatewayError) else "ollama"
            return AgentOutcome(
                status="fallback", reason="failed", steps=steps, tools_used=tools_used, gateway_error=code
            )

        call_ms = round((time.monotonic() - call_started) * 1000)
        if action == "refuse":
            reason = str(doc.get("reason") or "off_topic").strip().lower()
            if reason not in REFUSAL_MESSAGES:
                reason = "off_topic"
            msg = doc.get("message")
            clean_msg = _sanitize_answer(msg) if isinstance(msg, str) else ""
            if not any(ch.isalnum() for ch in clean_msg):
                clean_msg = REFUSAL_MESSAGES[reason]
            steps.append({"text": "Checked request scope", "state": "done", "ms": call_ms})
            log.info("agent outcome=refused reason=%s tools=%d ms=%d", reason, tool_calls, round((time.monotonic() - started) * 1000))
            return AgentOutcome(
                status="refused", answer=clean_msg, reason=reason, steps=steps, model=nr.model, tools_used=tools_used
            )

        if action == "answer":
            raw_ans = doc.get("answer")
            if not isinstance(raw_ans, str) or not raw_ans.strip():
                steps.append({"text": NO_USABLE_ANSWER, "state": "failed", "ms": call_ms})
                return AgentOutcome(status="fallback", reason="failed", steps=steps, tools_used=tools_used)
            clean_ans = _sanitize_answer(raw_ans)
            if not any(ch.isalnum() for ch in clean_ans):
                # only control or invisible characters: nothing to show once cleaned
                steps.append({"text": NO_USABLE_ANSWER, "state": "failed", "ms": call_ms})
                return AgentOutcome(status="fallback", reason="failed", steps=steps, tools_used=tools_used)
            raw_wids = doc.get("window_ids") if isinstance(doc.get("window_ids"), list) else []
            ev_text = _evidence_text(evidence)
            if tool_calls == 0:
                problems = ["no tool was called; call at least one read-only tool before answering"]
            elif ok_calls == 0:
                problems = ["every tool call failed, so there is nothing to answer from; call a tool that returns data"]
            else:
                problems = grounding_problems(clean_ans, raw_wids, ev_text, page.exists)
                if (
                    distinct_games is not None and not notes.get("game_detail")
                    and not (stored.get("query") or {}).get("at")
                    and _wrong_game_total(clean_ans, distinct_games)
                ):
                    problems.append(f"Twitch lists {distinct_games} distinct games. A return visit is the same game")
                if not problems:
                    cited = valid_citations(raw_wids, ev_text, page.exists)
                    # Validate the model's entire reply first, including sentences that
                    # would be shortened. Check edited text against the same evidence.
                    problems = _cited_detail_problems(_source_markers(clean_ans, cited), cited, evidence)
                    shown = _source_markers(tidy_answer(clean_ans, question), cited)
                    if _SOURCE_ID.search(shown):
                        problems.append("use [1], [2] and so on for citations, with no raw IDs in the answer")
                    elif not problems and shown != clean_ans:
                        problems = grounding_problems(shown, raw_wids, ev_text, page.exists)
                    if len(shown) > MAX_ANSWER_CHARS:
                        problems.append("use a shorter answer")
            if problems:
                if corrections_left > 0:
                    corrections_left -= 1
                    context["corrections"] = MAX_CORRECTIONS - corrections_left
                    steps.append({"text": "Rechecked the answer against the chat data", "state": "done", "ms": call_ms})
                    log.info("agent step=recheck problems=%d tools=%d", len(problems), tool_calls)
                    retry = " Call a tool to check, or answer" if tool_calls < MAX_TOOL_CALLS else " Answer"
                    messages.append({"role": "assistant", "content": json.dumps(doc, ensure_ascii=False)})
                    messages.append({
                        "role": "user",
                        "content": (
                            "Answer rejected: " + "; ".join(problems[:6]) + ". Every number, timestamp, quote,"
                            " and cited window_id must come from this turn's tool results (a count or quote"
                            " in the question is the viewer's guess, not evidence)."
                            + retry + " again without the unsupported parts. Reply with one JSON action."
                        ),
                    })
                    continue
                steps.append({"text": "The answer didn't match the chat data", "state": "failed", "ms": call_ms})
                log.info(
                    "agent outcome=ungrounded problems=%d tools=%d ms=%d",
                    len(problems),
                    tool_calls,
                    round((time.monotonic() - started) * 1000),
                )
                return AgentOutcome(
                    status="fallback", reason="ungrounded", steps=steps, tools_used=tools_used,
                    corrections=MAX_CORRECTIONS - corrections_left,
                )  # fmt: skip
            raw_fus = doc.get("follow_ups") if isinstance(doc.get("follow_ups"), list) else []
            follow_ups: list[str] = []
            for fu in raw_fus:
                if isinstance(fu, str):
                    fclean = " ".join(fu.split())[:100]
                    if fclean and fclean not in follow_ups and not _SOURCE_ID.search(fclean):
                        follow_ups.append(fclean)
                        if len(follow_ups) >= MAX_FOLLOW_UPS:
                            break
            entry = providers.hosted(nr)
            prov_label = entry.label if entry is not None else "local model"
            steps.append({"text": f"Answered with {prov_label} ({nr.model})", "state": "done", "ms": call_ms})
            log.info(
                "agent outcome=ok tools=%d cited=%d touched=%d ms=%d",
                tool_calls,
                len(cited),
                len(touched),
                round((time.monotonic() - started) * 1000),
            )
            return AgentOutcome(
                status="ok",
                answer=shown,
                cited=cited,
                touched=sorted(touched),
                follow_ups=follow_ups,
                steps=steps,
                model=nr.model,
                tools_used=tools_used,
                evidence_text=ev_text,
                seen_msgs=list(dict.fromkeys(seen)),
                corrections=MAX_CORRECTIONS - corrections_left,
            )

        if action == "tool" and tool_calls < MAX_TOOL_CALLS:
            tool_name = str(doc.get("tool") or "").strip()
            tool_args = doc.get("args") if isinstance(doc.get("args"), dict) else {}
            why = doc.get("why")
            # The model writes this label, so it is cleaned like an answer: no control characters, no @names.
            step_label = (
                _sanitize_answer(" ".join(why.split()))[:80]
                if isinstance(why, str) and why.strip()
                else _default_step_label(tool_name, tool_args)
            )
            steps.show({"text": step_label, "state": "active"})
            t0 = time.monotonic()
            tool_calls += 1
            tools_used.append(tool_name if tool_name in TOOL_NAMES else "unknown")
            if single_stream and tool_name in ("get_stream_overview", "top_emotes", "search_chat", "compare_streams"):
                tool_args = tool_args | {"stream_id": default_stream_id}
            if "active_range" in user_ctx and tool_name == "search_chat":
                # A model can omit the picked range on a second search: never widen it to the whole stream.
                tool_args = tool_args | {"stream_id": default_stream_id, "from_s": span[0], "to_s": span[1]}
            elif picked and (focus_window_id or prior_moment) and tool_name == "search_chat":
                tool_args = tool_args | {"window_id": focus_window_id or prior_moment, "stream_id": default_stream_id}
            bounded = _picked_result(picked, tool_name, tool_args) if picked else None
            if bounded is not None:
                res, used_wids = bounded
            elif unresolved and tool_name in TOOL_NAMES:
                # No tool can turn another recording into the missing one.
                res, used_wids = {
                    "stream_found": False,
                    "note": user_ctx["reference_unresolved"] + " Say so; don't search the open stream.",
                }, []
            elif single_stream and tool_name == "run_sql":
                res, used_wids = {"error": "Use the overview or search within the requested stream."}, []
            elif tool_name == "get_stream_overview" or (single_stream and tool_name == "compare_streams"):
                res, used_wids = _tool_get_stream_overview(page, tool_args, default_stream_id=default_stream_id)
                if notes.get("game_question") and "games" in res.get("target_stream", {}):
                    distinct_games = _category_facts(res["target_stream"], context)
                    for stream in res.get("streams", []):
                        stream.pop("title", None)
                if single_stream and "target_stream" in res:
                    # Exclude unrelated titles, counts and durations from the evidence.
                    res = {"target_stream": res["target_stream"], "windows": res.get("windows", [])}
            elif tool_name == "top_emotes":
                res, used_wids = _tool_top_emotes(page, tool_args, default_stream_id=default_stream_id)
            elif tool_name == "search_chat":
                res, used_wids = _tool_search_chat(page, tool_args, default_stream_id=default_stream_id, seen=seen)
            elif tool_name == "read_window_chat":
                if single_stream:
                    wid = tool_args.get("window_id")
                    win = page.window(wid.strip()) if isinstance(wid, str) else None
                    if win is None or win.stream_id != default_stream_id:
                        tool_args = tool_args | {"window_id": ""}
                res, used_wids = _tool_read_window_chat(page, tool_args, seen=seen)
            elif tool_name == "compare_streams":
                res, used_wids = _tool_compare_streams(page, tool_args)
            elif tool_name == "run_sql":
                res, used_wids = _tool_run_sql(page, tool_args)
            else:
                # not echoed: the name is model output, and a tool result is evidence
                res, used_wids = {"error": "Unknown tool. Use one of: " + ", ".join(sorted(TOOL_NAMES))}, []
            tool_text = _truncate_tool_result(
                res, MAX_OVERVIEW_CHARS if tool_name in ("get_stream_overview", "compare_streams") else MAX_TOOL_CHARS
            )
            t_ms = round((time.monotonic() - t0) * 1000)
            context["tool_ms"] += t_ms
            touched.update(used_wids)
            ok_tool = "error" not in res and tool_text != _TOO_LARGE
            if ok_tool and (
                (tool_name in ("get_stream_overview", "compare_streams") and any(r.get("suggestions") for r in res.get("windows", [])))
                or (tool_name == "run_sql" and re.search(r"\bsuggestions\b", str(tool_args.get("query")), re.I))
            ):
                context["contains_suggestions"] = True
            ok_calls += ok_tool
            # the step's time is the model call that chose the tool plus the tool, so the answer's
            # "N steps · S s" adds up to about the time the run took
            steps.append({"text": step_label, "state": "done" if ok_tool else "failed", "ms": call_ms + t_ms})
            log.info("agent step=tool tool=%s ok=%s ms=%d", tools_used[-1], ok_tool, t_ms)

            messages.append({"role": "assistant", "content": json.dumps(doc, ensure_ascii=False)})
            if ok_tool:
                evidence.append(tool_text)
            messages.append({
                "role": "user", "content": f"Tool result ({tool_name}): {tool_text}{_budget_note(tool_calls, deadline)}",
            })  # fmt: skip
            continue

        if action == "tool" and nudges_left > 0:
            # A tool asked for past the cap: answer with what was read, rather than lose the run.
            nudges_left -= 1
            context["cap_nudges"] = MAX_CAP_NUDGES - nudges_left
            steps.append({"text": "Asked the model to answer with what it read", "state": "done", "ms": call_ms})
            log.info("agent step=cap_nudge tools=%d", tool_calls)
            messages.append({"role": "assistant", "content": json.dumps(doc, ensure_ascii=False)})
            messages.append({
                "role": "user",
                "content": _budget_note(tool_calls, deadline).strip() + " No more tools. Reply with one JSON action.",
            })  # fmt: skip
            continue

        # Malformed action, or a tool asked for past the cap again, without answering
        log.info("agent outcome=bad_action tools=%d", tool_calls)
        steps.append({"text": NO_USABLE_ANSWER, "state": "failed", "ms": call_ms})
        return AgentOutcome(status="fallback", reason="failed", steps=steps, tools_used=tools_used)

    steps.append({"text": NO_USABLE_ANSWER, "state": "failed", "ms": None})
    return AgentOutcome(status="fallback", reason="failed", steps=steps, tools_used=tools_used)
