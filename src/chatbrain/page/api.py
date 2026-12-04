"""The page's JSON routes for the Studio front end: one read of the streams, and one ask.

Studio (the design lab's React page) can draw its timeline and answer from this engine instead of
its fixtures. Both routes sit on the same server as the page (``127.0.0.1:14612``, the same Host
check and the same guard against posts from another site), and return numbers and labels only:

- ``GET /api/v1/world``: every stream with its people-chatting counts per 10 s (``null`` where a
  bin was not recorded; no list at all when the counts are missing or expired) and its Moments
  (window ID, number, offsets from the stream's start, peak, the shown labels and message count);
- ``POST /api/v1/ask``: a JSON body ``{"q", "thread_id"?, "window_id"?, "stream_id"?}`` runs and
  stores one ask exactly as ``POST /ask`` does (``ask.submit``) and returns the answer's line,
  result window IDs, counts and steps. Times in the line are times into the window's stream
  (``41:20``, ``1:02:30``), as Studio's timeline writes them; the page itself keeps clock times.

Neither route returns chat text, speaker labels, message IDs or any per-user value. The opened
Moment's chat lines stay on the page itself (``/m/<window_id>``), where text expiry is enforced.

``stream_id`` on an ask names the stream Studio has on screen: when the question names no channel,
the ask is kept to that stream's channel (``ask.submit``'s ``channel``). ``streams`` in the reply
says which streams the result windows came from, so Studio can say when an answer covers another
stream than the one shown.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from ..export_format import iso
from . import app as app_mod

API_VERSION = 1
BODY_MAX = 4096  # bytes: a question is at most 300 characters
ASK_KEYS = ("q", "thread_id", "window_id", "stream_id")


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def world_rev(page: app_mod.Page) -> str:
    """A short tag that changes when the stored windows, labels, predictions, suggestions or counts change."""
    with page.store.lock:
        row = page.store.conn.execute(
            "SELECT (SELECT COUNT(*) FROM windows), (SELECT COALESCE(MAX(id), 0) FROM labels),"
            " (SELECT COUNT(*) FROM predictions), (SELECT COUNT(*) FROM suggestions WHERE error IS NULL),"
            " (SELECT COUNT(*) FROM stream_activity), (SELECT COUNT(*) FROM stream_activity_expired)"
        ).fetchone()
    return hashlib.sha256(json.dumps(list(row)).encode()).hexdigest()[:12]


def _moment(m: app_mod.Moment, base: datetime) -> dict[str, Any]:
    def off(t: datetime) -> float:
        return round((t - base).total_seconds(), 3)

    def first(key: str) -> str | None:
        s = m.answers.get(key)
        return s.values[0] if s is not None and s.values else None

    doing = m.answers.get("doing")
    kind = doing.kind if doing is not None else "none"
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
        # who said it: the owner's label, a model's prediction, or nothing
        "source": {"label": "owner_label", "model": "local_model"}.get(kind, "none"),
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


def world(page: app_mod.Page) -> dict[str, Any]:
    """Every stream, newest first, with its counts and its Moments (numbers and labels only)."""
    now = page.now()
    p = page.plan()
    out = []
    for s in page.streams(now):
        state, act = page.counts(s.stream_id, now)
        base = act.started_at if act is not None else s.start
        end = max(s.end, act.ended_at) if act is not None else s.end
        wins = page.stream_moments(s.stream_id)
        ms = page.moments(wins, now, p)
        app_mod._number(ms, wins, act)
        people = None
        if act is not None:
            lead = round((act.started_at - base).total_seconds())  # 0: the counts set the base
            people = {"first_s": lead, "bins": list(act.chatters)}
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
                "usual": page.usual(s.channel, now) if act is not None else None,
                "moments": [_moment(m, base) for m in ms],
            }
        )
    return {
        "version": API_VERSION,
        "rev": world_rev(page),
        "made_up": p.made_up,
        "model": page.narrator is not None,
        "model_provider": getattr(page.narrator, "provider", "ollama") if page.narrator is not None else "none",
        "model_name": page.narrator.model if page.narrator is not None else None,
        "streams": out,
    }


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


def add_routes(app: FastAPI, page: app_mod.Page) -> None:
    from .. import ask as ask_mod

    @app.get("/api/v1/world")
    def api_world() -> JSONResponse:
        return JSONResponse(world(page))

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
        if any(body.get(k) is not None and not isinstance(body[k], str) for k in ASK_KEYS):
            return _error(400, "Not asked: every field is text.")
        channel = None
        stream_id = body.get("stream_id")
        if stream_id is not None:
            found = next((s for s in page.streams(page.now()) if s.stream_id == stream_id), None)
            if found is None:
                return _error(404, "No such stream.")
            channel = found.channel
        try:
            thread_id, ask_id = await run_in_threadpool(
                ask_mod.submit, page, body.get("q") or "", thread_id=body.get("thread_id"),
                window_id=body.get("window_id"), channel=channel, stream_id=stream_id, stream_time=True,
            )  # fmt: skip
            await run_in_threadpool(_finish_model_steps, page, ask_id)
            return JSONResponse(await run_in_threadpool(asked, page, thread_id, ask_id))
        except app_mod.Refused as e:
            return _error(e.status, e.message)
