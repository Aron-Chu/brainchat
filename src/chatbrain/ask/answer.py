"""One answer: a checked query run read-only, as a line, blocks, chips and two follow-ups (Task 10b).

``run`` takes a query object (``query.check`` has passed it) and answers it from the store with
no model: every number comes from shown answers and counts, read through ``sql.readonly``. The
answer is never stored; a thread re-runs its stored queries on every load, so later labels and
fixes change old answers.

Blocks are plain dicts with a ``kind`` the page renders with one Jinja macro each:

- ``cards``: ``moments`` (``page.app.Moment``) and ``max_posters``;
- ``bars``: ``rows`` of ``{label, k, n, text, v}`` (top: one per Moment; trend: one per stream or day);
- ``count``: ``rows`` of ``{label, k, n, maybe, color, v}``, biggest first, "not sure" last;
- ``mix``: an emote's windows: ``n``, ``moments``, ``ordinary``, ``expired``, and ``groups`` of
  ``(question label, rows)`` for doing, feels and tone (rows as ``count``);
- ``moment``: one Moment ``m`` (panel extras filled), its ``counted`` rows and every ``questions``;
- ``evidence``: one Moment ``m`` (panel extras filled) and the ``questions`` asked about;
- ``notice``: ``text``, plus at most one runnable chip: an ``open`` Moment, or ``run`` =
  ``(label, tokens)`` the page posts like a follow-up (a refusal's nearest thing it can do);
- ``hits``: where kept chat said what a text question (``first_mention``, ``search_chat``) looked
  for, sent with no rows when nothing matched. The answer's sentence holds no link, path or URL;
  the links are here (10 Dec 2026):

  - ``rows``: at most ``sql.HIT_LIST`` places, each ``{stream_id, channel, window_id, at, when,
    offset_s, offset, link}``: ``at`` the time (ISO, UTC; for a search, the window's anchor),
    ``when`` that time as the sentence writes it, ``offset_s`` / ``offset`` seconds into the stream
    (``1:02:30``; None when the stream's start isn't known), ``link`` the Twitch VOD at that second
    for an imported VOD, else the window's page on this PC. A search's rows add ``lines``: how many
    of that window's lines said a word looked for;
  - ``total``: a first mention's every kept line that said it (exact, past the rows listed); a
    search's windows found (as many as ``rows``);
  - ``order``: ``"earliest"`` (rows earliest first) or ``"best"`` (rows best match first);
  - ``asked``: what the sentence answers: ``"first"`` (the first time), ``"count"`` (how many
    times), ``"search"`` (the best match) or ``"recap"`` (what someone missed: the biggest Moments,
    each row one Moment at its anchor, ``total`` the Moments in reach; 11 Dec 2026);
  - ``phrase``: the words looked for, as asked;
  - ``streams``: how many streams those lines (a first mention) or windows (a search) are in;
  - ``last``: a first mention's latest line, a row like the others (None for a search or no match);
  - ``reach``: what was searched, ``{channels, time, stream_id, from_s, to_s}``: ``channels`` the
    channels read (empty: every channel); ``time`` ``"all"`` (the chat BrainChat still keeps),
    ``"24h"`` / ``"7d"`` / ``"14d"`` back from now, ``"last_stream"`` (``stream_id``, the channels'
    newest stream; None when they have none) or ``"range"``: the part of ``stream_id`` someone
    picked, ``from_s`` to ``to_s`` seconds into it, as the stream's times count; only the lines said
    in it are read. ``stream_id`` is None for ``all`` and the spans back from now; ``from_s`` and
    ``to_s`` are None but for ``range``.

Follow-ups are ``(label, tokens)``: the page posts the tokens to ``/ask/<id>/edit``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Literal

from .. import manifest
from ..page import app as app_mod
from ..page import shown as shown_mod
from ..picks.replayforge import API_ENV as REPLAYFORGE_API  # set: the pick bridge is on
from . import query as q_mod
from . import sql as sql_mod

REFUSALS = ("identity", "traits", "single_message", "as_streamer", "outbound")  # stored as "[refused: …]"
PER_WINDOW = ("moment_detail", "explain_answer", "games")
GAMES_SHOWN = 8  # game parts named in one games answer; the rest are counted
LEAD = {"posters": "Biggest", "lines": "Most lines", "rate": "Fastest", "newest": "Newest", "oldest": "First",
        "least_sure": "Least sure"}  # fmt: skip
EXAMPLES = 3  # example cards under a count, a mix or a closest-Moments answer
EMOTE_MIN = 5  # fewer windows than this: too few to say what an emote means
ABOUT_LEAD = {"doing": "chat was ", "aimed_at": "aimed at ", "feeling": "chat felt ", "tone": "tone "}
_UNSURE_ABOUT = {
    "doing": "what chat was doing",
    "aimed_at": "who chat aimed at",
    "feeling": "how chat felt",
    "tone": "the tone",
}
SLOW = "That took too long, so BrainChat stopped it. Try a narrower question."
BANNER = "Asking is limited: the local model isn't running. Words were matched to filters; check the chips."
ON_STREAM = "Chat alone can't show what happened on stream"
SCREEN = "Chat can't show the screen"  # a search for something on stream: the short caveat
CAUSE_UNKNOWN = ON_STREAM + ", so the cause is unknown."
NO_CAUSE = "Cause unknown · no cause note."
VIEWERS = "BrainChat counts people who posted, not viewers."
TRY_WORDS = "BrainChat looks for the words themselves, so try words chat would have typed."  # a search that found nothing
CLIP_PICKS = "BrainChat doesn't make clips; after a stream, its picks go to ReplayForge, where clips are made."


StepState = Literal["done", "skipped", "failed"]


@dataclass
class Step:
    """One step that really ran (F3, G-9): its line, how it ended, and its time when it was measured.

    ``state`` is ``done``, ``skipped`` (it never ran: the model was off or busy) or ``failed`` (it
    ran and didn't finish). ``ms`` is set only from the time stored with the ask when the step ran;
    a re-run on display never measures it again."""

    text: str
    state: StepState = "done"
    ms: int | None = None


@dataclass
class Answer:
    query: dict[str, Any]
    window_id: str | None = None
    ids: list[str] = field(default_factory=list)  # the result windows, in order (stored with the ask)
    line: list[str] = field(default_factory=list)  # the template line's sentences
    more: str | None = None  # "+N more where BrainChat isn't sure."
    blocks: list[dict[str, Any]] = field(default_factory=list)
    chips: list[q_mod.Chip] = field(default_factory=list)
    follow_ups: list[tuple[str, list[str]]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)  # runnable questions when the query was unusable
    total: int = 0  # matches
    maybe: int = 0  # not sure on a value filter, counted apart
    scope_n: int = 0  # windows looked at
    noun: str = "Moment"
    steps: list[Step] = field(default_factory=list)
    seconds: float = 0.0  # this run's own time; stored with the ask when it is asked, never shown from a re-run
    made_up: bool = False
    refused: str | None = None
    closest: bool = False  # the asked time had no Moment within 5 min; kept with the ask so a re-run says so
    at_read_as: tuple[str, str] | None = None  # ("1:42", "1:42:00") when bare M:SS fell back to H:MM:00
    how: str | None = None  # "keywords" when the local model step fell back (Task 10c)
    reach: dict[str, Any] | None = None  # resolved scope for Studio, including zero-result answers
    category_summary: dict[str, Any] | None = None  # local VOD categories and coverage, recomputed on display

    @property
    def line_text(self) -> str:
        return " ".join([*self.line, *([self.more] if self.more else [])])

    @property
    def step_text(self) -> str:
        """The settled line (F3): how many steps ran and, when their times were stored, how long."""
        # G-9: only steps that really ran count. A skipped step never ran (the model was off or busy);
        # a failed one ran and didn't finish, so it counts.
        s = app_mod.plural(sum(x.state != "skipped" for x in self.steps), "step")
        timed = [x.ms for x in self.steps if x.ms is not None]
        if timed:
            s += f" · {sum(timed) / 1000:.1f} s"
        return s + (" · made-up labels" if self.made_up else "") + (f" · {self.how}" if self.how else "")


@dataclass
class _Ctx:
    page: Any
    ro: sql_mod.ReadOnly
    cte: tuple[str, list[Any]]
    now: datetime
    plan: shown_mod.Plan
    clock: Callable[[Any], str]
    stream_spans: dict[str, tuple[datetime, datetime]] = field(default_factory=dict)
    stream_time: bool = False
    at_bare_two_part: bool = False
    span: tuple[str, datetime, datetime] | None = None
    moment_id: str | None = None

    def scope(self, q: dict[str, Any], **kw: Any) -> sql_mod.Scope:
        if self.moment_id:
            kw.setdefault("window_id", self.moment_id)
        return sql_mod.scope(
            self.ro,
            self.cte,
            q,
            self.now,
            stream_spans=self.stream_spans,
            stream_time=self.stream_time,
            at_bare_two_part=self.at_bare_two_part,
            span=self.span,
            **kw,
        )

    def moments(self, ids: list[str]) -> list[Any]:
        return self.page.moments(self.page.windows(ids), self.now, self.plan) if ids else []

    def text(self, v: str) -> str:
        return self.page.scheme.display.get(v, v)


def moment_scope(page: Any, moment: Any, now: datetime) -> dict[str, Any]:
    """Keep the window ID for exact filtering and its stream-relative edges for Studio."""
    act = page.counts(moment.stream_id, now)[1]
    base = act.started_at if act else next(s.start for s in page.streams(now) if s.stream_id == moment.stream_id)
    return {
        "moment_id": moment.window_id, "stream_id": moment.stream_id, "stream_channel": moment.channel,
        "span": [(moment.start - base).total_seconds(), (moment.end - base).total_seconds()],
    }


def run(
    page: Any,
    query: dict[str, Any],
    *,
    window_id: str | None = None,
    notes: dict[str, Any] | None = None,
    previous_ids: list[str] | None = None,
    clock: Callable[[Any], str] | None = None,
) -> Answer:
    """Answer ``query`` on ``page`` at its clock. ``window_id`` is the Moment a per-Moment ask is
    about; ``previous_ids`` resolve ``ref`` ("the 2nd one"). ``notes``: ``kept``, ``ignored`` and
    ``didnt_understand`` (chips), ``default_reading`` and ``edited``. ``clock`` writes a window's time
    in the line: its local clock time by default; Studio's API passes the time into its stream."""
    notes = dict(notes or {})
    started = time.monotonic()
    now = page.now()
    p = page.plan()
    q = dict(query)
    if notes.get("no_earlier"):
        q = q_mod.blank() | {"intent": "cant_answer", "reason": "no_earlier"}
    if window_id and not notes.get("moment_id") and q["intent"] in (*q_mod.TEXT_INTENTS, "top_emotes"):
        # Direct callers can pass a selected window without going through submit().
        moment = page.window(window_id)
        if moment is None:
            return Answer(query=q, line=["That Moment is no longer stored."])
        notes.update(moment_scope(page, moment, now))
    if window_id is None and q.get("ref") and previous_ids and 0 < q["ref"] <= len(previous_ids):
        window_id = previous_ids[q["ref"] - 1]
    moment_id = notes.get("moment_id") if q["intent"] != "cant_answer" else None
    if q["intent"] not in PER_WINDOW:
        window_id = moment_id
    a = Answer(query=q, window_id=window_id, made_up=p.made_up)
    if q["intent"] == "cant_answer" and q.get("reason") in (*REFUSALS, None, "off_topic", "unresolved_ref", "streamer_said", "line_count",
                                                            "make_clip", "clip_activity", "no_earlier"):  # fmt: skip
        a.refused = q["reason"] if q["reason"] in REFUSALS else None
    else:
        a.chips = q_mod.chips(
            q, page.scheme, kept=notes.get("kept", ()), ignored=notes.get("ignored", ()),
            didnt=notes.get("didnt_understand", ()),
        )  # fmt: skip
    use_sug = bool(getattr(page, "show_suggestions", False))
    cte = shown_mod.cte(p, scheme_version=page.scheme.version, review_ids=page.review_ids, use_suggestions=use_sug)
    span = _span(page, notes, now)
    stream_spans: dict[str, tuple[datetime, datetime]] = {}
    if q.get("at") and span is None and q["intent"] != "games":
        for s in page.streams(now):
            _, act = page.counts(s.stream_id, now)
            base = act.started_at if act is not None else s.start
            end = max(s.end, act.ended_at) if act is not None else s.end
            stream_spans[s.stream_id] = (base, end)
    statements = 0
    try:
        with sql_mod.readonly(page.store.path, allow_suggestions=use_sug) as ro:
            ctx = _Ctx(
                page, ro, cte, now, p, clock or local_clock,
                stream_spans=stream_spans,
                stream_time=bool(notes.get("stream_time")),
                at_bare_two_part=bool(notes.get("at_bare_two_part")),
                span=span,
                moment_id=moment_id,
            )
            _INTENTS[q["intent"]](ctx, a, notes)
            if q["intent"] != "cant_answer" and notes.get("stream_time") and a.reach is None:
                a.reach = next((b["reach"] for b in a.blocks if b.get("kind") == "hits"), None)
                if a.reach is None:
                    a.reach = _text_reach(ctx, q, notes).shown
            statements = ro.statements
    except (sql_mod.TooSlow, sql_mod.Denied):
        a.ids, a.line, a.more, a.blocks, a.follow_ups = [], [SLOW], None, [], []
    else:
        if not _one_chip(q) and q["intent"] != "games":
            a.follow_ups = _two(q, [*a.follow_ups, *_fallbacks(q)])
    a.seconds = time.monotonic() - started
    a.steps = [
        Step("Took the edited chips" if notes.get("edited") else "Matched words to filters (no model)"),
        Step(_games_step(a, notes) if q["intent"] == "games"
             else f"Read the shown answers of {app_mod.plural(a.scope_n, a.noun)}"),
    ]  # fmt: skip
    if statements:
        a.steps.append(Step(f"Ran {statements} read-only {'query' if statements == 1 else 'queries'}"))
    return a


def _span(page: Any, notes: dict[str, Any], now: datetime) -> tuple[str, datetime, datetime] | None:
    """The part of a stream the ask is about (``notes["span"]``, seconds into ``notes["stream_id"]``),
    as times; None without one or for a stream the store no longer has."""
    raw, sid = notes.get("span"), notes.get("stream_id")
    if not (isinstance(raw, list) and len(raw) == 2 and isinstance(sid, str)):
        return None
    act = page.counts(sid, now)[1]
    base = act.started_at if act else next((s.start for s in page.streams(now) if s.stream_id == sid), None)
    if base is None:
        return None
    return sid, base + timedelta(seconds=raw[0]), base + timedelta(seconds=raw[1])


def ms_of(value: Any) -> int | None:
    """A stored step time in ms, or None when there is none (an ask stored before steps had times)."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


# --- list answers ---------------------------------------------------------------------------------


def _size(win: Any, sort: str) -> str:
    if sort == "lines":
        return f"{app_mod.plural(win.count('joining_lines'), 'line')} joining"
    if sort == "rate":
        rate = win.counts.get("msg_per_min")
        return f"{rate:.0f} messages per minute" if isinstance(rate, (int, float)) else "rate unknown"
    return f"{app_mod.plural(win.count('joining_posters'), 'poster')} joining"


def local_clock(win: Any) -> str:
    """A window's time as the page writes it: its anchor's local clock time."""
    return app_mod.clock_text(win.anchor)


def _list_line(total: int, ms: list[Any], sort: str, clock: Callable[[Any], str]) -> str:
    if total == 0 or not ms:
        return "0 Moments match."
    first = ms[0]
    where = f"{clock(first.win)}, {_size(first.win, sort)}"
    if total == 1:
        return f"1 Moment: {where}."
    return f"{total} Moments match. {LEAD.get(sort, 'Biggest')}: {where}."


def _cards(ms: list[Any]) -> dict[str, Any]:
    return {"kind": "cards", "moments": ms, "max_posters": max([m.win.count("joining_posters") for m in ms] + [1])}


def _maybe(a: Answer) -> None:
    if a.maybe:
        a.more = f"+{a.maybe} more where BrainChat isn't sure."


def at_read_note(pair: Sequence[str]) -> str:
    """Plain note shown when a bare two-part time like 1:42 was read as 1:42:00."""
    orig, resolved = pair[0], pair[1]
    m, s = (int(x) for x in orig.split(":"))
    return f"Read {orig} as {resolved} (no Moment near 0:{m:02d}:{s:02d})."


def _find(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    if notes.get("catch_up"):
        return _catch_up(ctx, a, notes)
    q = a.query
    sc = ctx.scope(q)
    f = sql_mod.found(ctx.ro, sc, q["sort"], q["limit"])
    a.ids, a.total, a.maybe, a.scope_n = f.ids, f.total, f.maybe, f.scope_n
    ms = ctx.moments(f.ids)
    a.line = [_list_line(a.total, ms, q["sort"], ctx.clock)]
    if sc.at_fallback:
        a.at_read_as = sc.at_fallback
        a.line.insert(0, at_read_note(sc.at_fallback))
    if q["intent"] == "top_moments" and ms:
        a.line.append(f"Cause: {ms[0].cause.note}" if ms[0].cause else "Cause unknown: no cause note.")
        values = [_value(m.win, q["sort"]) for m in ms]
        top = max(values + [1e-9])
        a.blocks.append({
            "kind": "bars",
            "rows": [
                {"label": ctx.clock(m.win), "window_id": m.win.window_id, "k": v, "n": top,
                 "text": _size(m.win, q["sort"]), "v": v / top}  # fmt: skip
                for m, v in zip(ms, values)
            ],
        })
    if ms:
        a.blocks.append(_cards(ms))
    _maybe(a)
    a.follow_ups = _narrow_widen(q, ctx.page.scheme, empty=a.total == 0)


def _catch_up(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    """What someone missed ("what did I miss", ``notes["catch_up"]``; 11 Dec 2026): the biggest
    Moments in reach (the query's ``limit``), oldest first, in one sentence from their counts, as cards
    and as a ``hits`` block (``asked`` ``"recap"``, rows as a text answer's: each Moment's anchor, its
    time into the stream and its link, the Twitch VOD at that second for an imported VOD). When a
    Moment has no recording link, a second sentence says so: it opens here instead."""
    q = a.query
    f = sql_mod.found(ctx.ro, ctx.scope(q), "posters", q["limit"])  # biggest first
    a.total, a.maybe, a.scope_n = f.total, f.maybe, f.scope_n
    ms = sorted(ctx.moments(f.ids), key=lambda m: m.win.anchor)
    a.ids = [m.win.window_id for m in ms]
    a.follow_ups = _narrow_widen(q, ctx.page.scheme, empty=not ms)
    r = _text_reach(ctx, q, notes)
    if not ms:
        a.line = [f"0 Moments in {_scope_words(r)}."]
        _no_hits(a, r, "earliest", "recap")
        return
    bases = _bases(ctx, {m.win.stream_id for m in ms})
    rows = [_hit_row(m.win.stream_id, m.win.channel, m.win.window_id, m.win.anchor, bases) for m in ms]
    big, row = next((m, row) for m, row in zip(ms, rows) if m.win.window_id == f.ids[0])
    at = f"at {row['offset']}" if row["offset"] else f"in {row['channel']}'s stream"
    doing = f" and chat was {ctx.text(big.first_doing)}" if big.first_doing else ""
    a.line = [f"{app_mod.plural(a.total, 'Moment')} in {_scope_words(r)}; the biggest, {at}, had"
              f" {_size(big.win, 'posters')}{doing}."]  # fmt: skip
    unlinked = [x for x in rows if not x["link"].startswith("https://")]
    if len(unlinked) == len(rows):
        whose = "this stream" if len({x["stream_id"] for x in rows}) == 1 else "these streams"
        a.line.append(f"No recording link is known for {whose}, so each Moment opens here.")
    elif unlinked:
        a.line.append(f"No recording link is known for {len(unlinked)} of these Moments, so those open here.")
    a.blocks.append(_cards(ms))
    a.blocks.append({
        "kind": "hits", "rows": rows, "total": a.total, "order": "earliest", "asked": "recap", "phrase": None,
        "streams": len({x["stream_id"] for x in rows}), "last": None, "reach": r.shown,
    })  # fmt: skip
    _maybe(a)


def _value(win: Any, sort: str) -> float:
    if sort == "rate":
        rate = win.counts.get("msg_per_min")
        return float(rate) if isinstance(rate, (int, float)) else 0.0
    return float(win.count("joining_lines" if sort == "lines" else "joining_posters"))


# --- one Moment -----------------------------------------------------------------------------------


def _one_window(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> Any | None:
    """The Moment a per-window answer is about: the page's, the nearest to ``at``, else the top one.
    A stored ask keeps the Moment it found, so ``notes["closest"]`` repeats the "closest" line."""
    q = a.query
    if a.window_id is not None:
        a.scope_n = 1
        found = ctx.moments([a.window_id])
        if not found:
            a.line = ["That Moment is no longer stored."]
            a.window_id = None
        elif notes.get("closest") and q.get("at"):
            a.line, a.closest = [f"No Moment at {q['at']}; this is the closest."], True
        elif notes.get("at_read_as"):
            pair = notes["at_read_as"]
            a.at_read_as = (pair[0], pair[1])
            a.line = [at_read_note(pair)]
        return found[0] if found else None
    sc = ctx.scope(q, use_at=False)
    a.scope_n = sql_mod.found(ctx.ro, sc, "posters", 0).scope_n
    ids = sql_mod.nearest(ctx.ro, sc, 1) if sc.instants else sql_mod.found(ctx.ro, sc, q["sort"], 1).ids
    if not ids:
        a.line = [
            f"No Moment near {q['at']}." if q.get("at")
            else "No Moment in the picked part of the stream." if ctx.span is not None
            else "No Moments in reach."
        ]  # fmt: skip
        return None
    m = ctx.moments(ids)[0]
    if sc.at_fallback:
        a.at_read_as = sc.at_fallback
        a.line = [at_read_note(sc.at_fallback)]
    if sc.instants:
        gap = min(abs((m.win.anchor - t).total_seconds()) for t in sc.instants)
        if gap > sql_mod.AT_SLACK.total_seconds():
            a.line, a.closest = [f"No Moment at {q['at']}; this is the closest."], True
    return m


def _asked(q: dict[str, Any]) -> list[str]:
    """The scheme questions a query names (its value keys, then ``about``)."""
    out = [q_mod.KEY_QUESTION[k] for k in q_mod.VALUE_KEYS if q.get(k)]
    if q.get("about") and q["about"] not in out:
        out.append(q["about"])
    return out


def _cause_line(m: Any, asks_cause: bool) -> list[str]:
    """The server's cause sentence: a cause comes only from a cause note (DESIGN-BRIEF §4)."""
    if m.cause is not None:
        return ([ON_STREAM + "."] if asks_cause else []) + [f"Cause note: {m.cause.note}."]
    return [CAUSE_UNKNOWN] if asks_cause else [NO_CAUSE]


def _detail(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    m = _one_window(ctx, a, notes)
    if m is None:
        return
    a.ids, a.total = [m.win.window_id], 1
    w = m.win
    ctx.page.fill_panel(m, ctx.plan)  # up to 5 evidence lines per answer, while the text shows
    cause = _cause_line(m, bool(a.query.get("asks_cause")))
    if a.query.get("asks_cause"):
        a.line[:0] = cause[:1]
        cause = cause[1:]
    a.line.append(
        f"{ctx.clock(w)}: {m.title}. {_size(w, 'posters')}, {_size(w, 'lines')}."
    )
    for qk in _asked(a.query):
        a.line.append(_says(ctx, m, qk))
    a.line += cause
    a.blocks.append({"kind": "moment", "m": m, "counted": app_mod._counted(m, ctx.page.scheme),
                     "questions": list(ctx.page.questions)})  # fmt: skip
    a.window_id = w.window_id
    a.follow_ups = [("why chat thinks so", q_mod.tokens(q_mod.blank() | {"intent": "explain_answer"})), _like(m)]


def _like(m: Any) -> tuple[str, list[str]]:
    """The wider follow-up from one Moment: Moments doing the same, else the channel's biggest."""
    w = m.win
    if m.first_doing:
        return "Moments like this", q_mod.tokens(q_mod.blank() | {"doing": [m.first_doing], "channel": [w.channel]})
    return f"more from {w.channel}", q_mod.tokens(
        q_mod.blank() | {"intent": "top_moments", "channel": [w.channel], "time": "all"}
    )


def _says(ctx: _Ctx, m: Any, qk: str, asked: list[str] | None = None) -> str:
    s = m.answers[qk]
    label = app_mod.QUESTION_LABEL[qk]
    if not s.sure:
        why = f" ({', '.join(s.not_sure)})" if s.not_sure else ""
        return f"{label}: not sure{why}."
    words = ", ".join(ctx.text(v) for v in s.values)
    if s.kind == "model" and s.confidence is not None:
        thr = f", threshold {shown_mod.conf_text(s.threshold)}" if s.threshold is not None else ""
        out = f"{label}: {words}, from {s.source} at {shown_mod.conf_text(s.confidence)}{thr}."
    else:
        out = f"{label}: {words}, from {s.source}."
    missing = [v for v in (asked or []) if v not in s.values]
    if missing:
        out += f" It doesn't say {', '.join(ctx.text(v) for v in missing)}."
    return out


def _report(ctx: _Ctx, qk: str, asked: list[str]) -> str | None:
    """One question's test report from the active model's manifest (ENGINE §2: n, agreement, Wilson)."""
    use = ctx.plan.active.get(qk)
    folder = manifest.model_folder(ctx.page.models_dir, use.model_id) if use is not None else None
    doc = manifest.read(folder) if folder is not None else None
    r = ((doc or {}).get("report") or {}).get(qk)
    if not isinstance(r, dict):
        return None
    label = app_mod.QUESTION_LABEL[qk]
    num = manifest._number
    answered, graded, agreement, ci = r.get("answered"), r.get("n_graded"), r.get("agreement"), r.get("agreement_ci")
    if not num(agreement):
        out = f"{label}: no test answers yet"
    else:
        out = f"{label}: agreement {shown_mod.conf_text(agreement)}"
        if isinstance(ci, list) and len(ci) == 2 and all(num(x) for x in ci):
            out += f" [{shown_mod.conf_text(ci[0])}, {shown_mod.conf_text(ci[1])}]"
        if num(answered):
            out += f" on {int(answered)} answered" + (f" of {int(graded)} graded" if num(graded) else "")
    if use.threshold is not None:
        out += f", threshold {shown_mod.conf_text(use.threshold)}"
    out += f" ({shown_mod.source_of(use.origin, use.rung)})."
    per = r.get("per_value") if isinstance(r.get("per_value"), dict) else {}
    for v in asked:
        row = per.get(v)
        if isinstance(row, list) and len(row) == 3 and all(num(x) for x in row):
            out += (f" {ctx.text(v)}: precision {shown_mod.conf_text(row[0])}, recall {shown_mod.conf_text(row[1])},"
                    f" {int(row[2])} in the test set.")  # fmt: skip
    return out


def _explain(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    q = a.query
    questions = _asked(q) or list(ctx.page.questions)
    if a.window_id is None:
        a.follow_ups = [
            ("least sure Moments", q_mod.tokens(q_mod.blank() | {"is": ["not_sure"], "sort": "least_sure",
                                                                 "time": "all"})),  # fmt: skip
            ("Moments you labeled", q_mod.tokens(q_mod.blank() | {"is": ["labeled"], "time": "all"})),
        ]
        if ctx.plan.origin is None:
            text = "No model answers yet, so there is nothing to explain: what the page shows comes from your labels."
            a.line = [text]
            a.blocks.append({"kind": "notice", "text": text, "open": None, "run": None})
            return
        said = [
            _report(ctx, qk, q.get(q_mod.QUESTION_KEY[qk]) or []) or f"{app_mod.QUESTION_LABEL[qk]}: no model report."
            for qk in questions
        ]
        a.line = [*said, "Open a Moment and ask “why” there to see its evidence lines."]
        return
    m = _one_window(ctx, a, notes)
    if m is None:
        return
    ctx.page.fill_panel(m, ctx.plan)
    a.ids, a.total = [m.win.window_id], 1
    if q.get("asks_cause"):
        a.line[:0] = _cause_line(m, True)
    for qk in questions:
        key = q_mod.QUESTION_KEY[qk]
        a.line.append(_says(ctx, m, qk, q.get(key) or []))
    a.blocks.append({"kind": "evidence", "m": m, "questions": questions})
    a.follow_ups = [("what happened here", q_mod.tokens(q_mod.blank() | {"intent": "moment_detail"})), _like(m)]


# --- counts ---------------------------------------------------------------------------------------


def _group_label(ctx: _Ctx, g: sql_mod.Group, by: str, q: dict[str, Any]) -> str:
    if by == "channel":
        return str(g.key)
    if by == "stream":
        return f"{app_mod.day(g.first)} stream"
    if by == "day":
        return app_mod.day(g.first)
    return q_mod.TIME_TEXT[q["time"]] if g.key else "the rest"


def _side(r: dict[str, Any]) -> str:
    """One side of a comparison: "k of n", plus its not-sure count (ENGINE §2)."""
    return f"{r['label']}: {r['k']} of {r['n']}" + (f", {r['maybe']} not sure" if r.get("maybe") else "")


def _count(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    q = a.query
    by, about = q.get("by"), q.get("about")
    period = by == "period"
    sc = ctx.scope(q, period=period)
    rows: list[dict[str, Any]] = []
    if by == "value" or (about and not by):
        qk = about or "doing"
        vals, n, unsure, maybe, scope_n = sql_mod.by_value(ctx.ro, sc, q_mod.QUESTION_KEY[qk])
        order = list(ctx.page.questions[qk].values) + [ctx.page.questions[qk].blank_value]
        ranked = sorted(vals.items(), key=lambda kv: (-kv[1], order.index(kv[0]) if kv[0] in order else 99))
        for v, k in ranked:
            rows.append({"label": ctx.text(v), "k": k, "n": n, "maybe": 0,
                         "color": app_mod.doing_color(v) if qk == "doing" else None})  # fmt: skip
        if unsure:
            rows.append({"label": "not sure", "k": unsure, "n": n, "maybe": 0, "color": app_mod.NOT_SURE_COLOR})
        a.total, a.maybe, a.scope_n = n, maybe, scope_n
        if n == 0:
            line = "0 Moments match."
        else:
            named = [f"{r['label']} in {r['k']}" for r in rows if r["label"] != "not sure"][:3]
            if named:
                body = ", ".join(named[:-1]) + (" and " if len(named) > 1 else "") + named[-1]
                line = f"Of {app_mod.plural(n, 'Moment')}, {ABOUT_LEAD[qk]}{body}."
                if unsure:
                    line += f" Not sure in {unsure}."
            elif n == 1:
                line = f"BrainChat isn't sure {_UNSURE_ABOUT[qk]} in that Moment."
            else:
                line = f"BrainChat isn't sure {_UNSURE_ABOUT[qk]} in any of the {app_mod.plural(n, 'Moment')}."
    elif by in ("channel", "stream", "day", "period"):
        gs = sql_mod.groups(ctx.ro, sc, by)
        if period:
            gs.sort(key=lambda g: not g.key)  # the asked time first, then the rest
        for g in gs:
            rows.append({"label": _group_label(ctx, g, by, q), "k": g.k, "n": g.n, "maybe": g.maybe, "color": None})
        cur = [g for g in gs if g.key] if period else gs
        a.total = sum(g.k for g in cur)
        a.maybe = sum(g.maybe for g in cur)
        a.scope_n = sum(g.n for g in gs)
        line = "; ".join(_side(r) for r in rows) + "." if rows else "No Moments in reach."
    else:
        f = sql_mod.found(ctx.ro, sc, "posters", 0)
        a.total, a.maybe, a.scope_n = f.total, f.maybe, f.scope_n
        rows.append({"label": "match", "k": f.total, "n": f.scope_n, "maybe": f.maybe, "color": None})
        line = f"{f.total} of {app_mod.plural(f.scope_n, 'Moment')} match."
        if ctx.span and q["doing"]:
            activity = " or ".join(ctx.text(v) for v in q["doing"])
            line = f"Chat was marked as {activity} in {f.total} of {app_mod.plural(f.scope_n, 'Moment')}."
    for r in rows:
        r["v"] = r["k"] / r["n"] if r["n"] else 0.0
    span = notes.get("span") if ctx.span is not None else None
    if notes.get("default_reading") and isinstance(span, list):
        from ..page import api as api_mod  # here: the page's API builds on this module

        # the part picked on the graph, in the stream's own time, as the graph labels it
        a.line = [f"From {api_mod.offset_text(span[0])} to {api_mod.offset_text(span[1])}: {line}"]
    elif notes.get("default_reading"):
        when = (
            f"on {app_mod.day(sql_mod.first_anchor(ctx.ro, sc) or ctx.now)}"
            if q["time"] == "last_stream"
            else f"over {q_mod.TIME_TEXT[q['time']]}"
        )
        a.line = [f"Took the plainest reading: what chat did {when}.", line]
    else:
        a.line = [line]
    a.blocks.append({"kind": "count", "rows": rows})
    if by in ("channel", "stream", "day", "period"):
        a.more = None  # each side already says how many it isn't sure about
    ex = sql_mod.found(ctx.ro, sc, "posters", EXAMPLES, only_cur=period)
    ms = ctx.moments(ex.ids)
    a.ids = ex.ids
    if ms:
        a.blocks.append(_cards(ms))
    if by not in ("channel", "stream", "day", "period"):
        _maybe(a)
    if notes.get("default_reading"):
        base = q_mod.blank() | {"intent": "top_moments", "time": q["time"], "channel": list(q["channel"])}
        a.follow_ups = [
            ("funniest", q_mod.tokens(base | {"doing": ["laughing"]})),
            ("most critical", q_mod.tokens(base | {"feels": ["critical"]})),
        ]
    else:
        a.follow_ups = _narrow_widen(q, ctx.page.scheme)


def _trend(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    q = a.query
    by = q.get("by") if q.get("by") in q_mod.TREND_BY else "stream"
    gs = sql_mod.groups(ctx.ro, ctx.scope(q), by)
    rows = [
        {"label": _group_label(ctx, g, by, q), "k": g.k, "n": g.n, "text": f"{g.k} of {g.n}",
         "v": g.k / g.n if g.n else 0.0}  # fmt: skip
        for g in gs
    ]
    a.total, a.maybe, a.scope_n = sum(g.k for g in gs), sum(g.maybe for g in gs), sum(g.n for g in gs)
    for r, g in zip(rows, gs):
        r["maybe"] = g.maybe
    if not gs:
        a.line = ["No Moments in reach."]
    elif len(gs) == 1:
        a.line = [f"Not enough history: only 1 {by} in reach.",
                  f"{gs[0].k} of {app_mod.plural(gs[0].n, 'Moment')} match."]  # fmt: skip
    else:
        last, before = gs[-1], gs[:-1]
        k0, n0 = sum(g.k for g in before), sum(g.n for g in before)
        r1, r0 = (last.k / last.n if last.n else 0.0), (k0 / n0 if n0 else 0.0)
        word = "more often" if r1 > r0 + 0.1 else "less often" if r1 < r0 - 0.1 else "about as often"
        a.line = [f"{rows[-1]['label']}: {last.k} of {last.n} Moments match, {word} than before ({k0} of {n0}).",
                  f"Covers {len(gs)} {by}s."]  # fmt: skip
    a.blocks.append({"kind": "bars", "rows": rows})
    _maybe(a)
    a.follow_ups = _narrow_widen(q, ctx.page.scheme)


# --- emotes ---------------------------------------------------------------------------------------


def _emote(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    q = a.query
    name = q["emote"][0]
    a.noun = "window"
    sc = ctx.scope(q, moments_only=False)
    mix = sql_mod.emote_mix(ctx.ro, sc, EXAMPLES)
    a.scope_n = sql_mod.found(ctx.ro, sc, "posters", 0).scope_n
    a.total = mix.n
    held = q_mod.held(ctx.page.store)
    review = any(eid in ctx.page.review_ids for _, eid in held.emotes.get(name, ()))
    head = (
        f"{name} showed up in {app_mod.plural(mix.n, 'window')} ({app_mod.plural(mix.moments, 'Moment')},"
        f" {app_mod.plural(mix.n - mix.moments, 'ordinary window')})."
    )
    if mix.n == 0:
        a.line = [f"{name} didn't show up in any window in reach."]
    elif review:
        a.line = [head, f"{name} is on the review list, so BrainChat doesn't describe what it means."]
    elif mix.n < EMOTE_MIN:
        a.line = [head, "That's too few to say what it means, so: not sure."]
    else:
        ranked = sorted(mix.mix["doing"].items(), key=lambda kv: -kv[1])
        said = [f"{ctx.text(v)} in {k}" for v, k in ranked[:2]]
        line = [head, f"Chat was {' and '.join(said)}." if said else "BrainChat isn't sure what chat was doing."]
        feels = sorted(mix.mix["feels"].items(), key=lambda kv: -kv[1])
        if feels:
            line.append(f"Mostly {ctx.text(feels[0][0])} ({feels[0][1]} of {mix.n}).")
        a.line = line
    if mix.expired:
        a.line.append(f"Text has gone for {mix.expired} of them; their counts remain.")
    if mix.n and not review:
        groups = []
        for key in ("doing", "feels", "tone"):
            rows = [
                {"label": ctx.text(v), "k": k, "n": mix.n, "maybe": 0, "v": k / mix.n,
                 "color": app_mod.doing_color(v) if key == "doing" else None}  # fmt: skip
                for v, k in sorted(mix.mix[key].items(), key=lambda kv: -kv[1])
            ]
            if mix.unsure[key]:
                rows.append({"label": "not sure", "k": mix.unsure[key], "n": mix.n, "maybe": 0,
                             "color": app_mod.NOT_SURE_COLOR, "v": mix.unsure[key] / mix.n})  # fmt: skip
            groups.append((app_mod.QUESTION_LABEL[q_mod.KEY_QUESTION[key]], rows))
        a.blocks.append({"kind": "mix", "n": mix.n, "moments": mix.moments, "ordinary": mix.n - mix.moments,
                         "expired": mix.expired, "groups": groups})  # fmt: skip
    a.ids = mix.ids
    ms = ctx.moments(mix.ids)
    if ms:
        a.blocks.append(_cards(ms))
    a.follow_ups = [
        ("where it showed up", q_mod.tokens(q_mod.blank() | {"emote": [name], "time": q["time"],
                                                             "channel": list(q["channel"])})),  # fmt: skip
    ]
    if q["time"] != "all":
        a.follow_ups.append(("all time", q_mod.tokens(q | {"follow_up": "refine", "time": "all"})))
    else:  # already all time: the same question about another emote held in reach
        chans = set(q["channel"])
        other = next((n for n, pairs in held.emotes.items()
                      if n != name and (not chans or any(c in chans for c, _ in pairs))), None)  # fmt: skip
        if other is not None:
            a.follow_ups.append((f"what {other} means", q_mod.tokens(q | {"follow_up": "refine", "emote": [other]})))


def _top_emotes(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    q = a.query
    a.noun = "window"
    sc = ctx.scope(q, moments_only=False)
    res = sql_mod.top_emotes(ctx.ro, sc, q["limit"], EXAMPLES)
    a.scope_n, a.total, a.maybe = res.scope_n, res.distinct, res.maybe
    if res.scope_n == 0:
        a.line = ["No windows in reach."]
        a.follow_ups = _narrow_widen(q, ctx.page.scheme, empty=True)
        return
    if res.matched == 0:
        a.line = ["0 windows match."]
        _maybe(a)
        a.follow_ups = _narrow_widen(q, ctx.page.scheme, empty=True)
        return
    if not res.rows:
        a.line = [f"No emotes were recorded across {app_mod.plural(res.matched, 'stored window')} in reach."]
        _maybe(a)
        a.follow_ups = _narrow_widen(q, ctx.page.scheme, empty=False)
        return
    ordinary = res.matched - res.matched_moments
    if res.matched_moments and ordinary:
        scope_desc = (
            f"{app_mod.plural(res.matched, 'stored window')}"
            f" ({app_mod.plural(res.matched_moments, 'Moment')}, {ordinary} ordinary)"
        )
    else:
        scope_desc = app_mod.plural(res.matched, "stored window")
    top = res.rows[0]
    lead = (
        f"Most used emote across {scope_desc}: {top.name}"
        f" ({top.uses:,} {'use' if top.uses == 1 else 'uses'} in {app_mod.plural(top.windows, 'window')})."
    )
    a.line = [lead]
    if len(res.rows) > 1:
        others = ", ".join(f"{r.name} ({r.uses:,})" for r in res.rows[1:3])
        a.line.append(f"Next: {others}.")
    top_uses = max(top.uses, 1)
    a.blocks.append({
        "kind": "bars",
        "rows": [
            {
                "label": r.name,
                "k": r.uses,
                "n": top_uses,
                "text": f"{r.uses:,} {'use' if r.uses == 1 else 'uses'} · {app_mod.plural(r.windows, 'window')}",
                "v": r.uses / top_uses,
            }
            for r in res.rows
        ],
    })
    a.ids = res.ids
    ms = ctx.moments(res.ids)
    if ms:
        a.blocks.append(_cards(ms))
    _maybe(a)
    when = {"time": q["time"], "channel": list(q["channel"])}
    follow_ups: list[tuple[str, list[str]]] = []
    if q["limit"] == 1:
        follow_ups.append(("show top 10 emotes", q_mod.tokens(q | {"follow_up": "refine", "limit": 10})))
    follow_ups.append((
        f"where {top.name} showed up",
        q_mod.tokens(q_mod.blank() | {"intent": "find_moments", "emote": [top.name]} | when),
    ))
    follow_ups.append((
        f"what {top.name} means",
        q_mod.tokens(q_mod.blank() | {"intent": "emote_meaning", "emote": [top.name]} | when),
    ))
    if q["time"] != "all":
        follow_ups.append(("all time", q_mod.tokens(q | {"follow_up": "refine", "time": "all"})))
    a.follow_ups = follow_ups


# --- can't answer ---------------------------------------------------------------------------------

CANT = {
    "identity": "BrainChat doesn't track who people are. Speakers are numbered per Moment and can't be linked.",
    "traits": "BrainChat doesn't judge single messages or anything about who people are.",
    "single_message": "BrainChat doesn't judge single messages or anything about who people are.",
    "as_streamer": "BrainChat speaks only about chat as a crowd, never as the streamer.",
    "outbound": "Nothing leaves this PC: BrainChat can't post, send or share anything.",
    "off_topic": "BrainChat only answers questions about chat in your Moments.",
    "streamer_said": "BrainChat reads chat, not the stream, so it can't tell what the streamer said.",
    "line_count": "BrainChat counts Moments, not chat messages, so it can't say how many messages were sent.",
    "unresolved_ref": "There's no earlier answer to point at. Ask about a time, or open a Moment and ask there.",
    "make_clip": "Making a clip isn't available here: BrainChat reads chat, not the video.",
    "clip_activity": "The word search doesn't count viewer clips, so it can't rank Moments by how often they were clipped.",
    "no_earlier": "There is no earlier result to use here. Try selecting another part of the stream.",
    None: "BrainChat couldn't turn that into a search. Try one of these:",
}


def _closest(ctx: _Ctx, q: dict[str, Any], n: int) -> tuple[list[str], int, str]:
    """Up to ``n`` Moments and how they were found: nearest ``at`` ("at"), else the biggest that
    match the labels asked ("labels"), else the biggest in reach ("busiest")."""
    sc = ctx.scope(q, use_at=False)
    f = sql_mod.found(ctx.ro, sc, "posters", n)
    if sc.instants:
        ids = sql_mod.nearest(ctx.ro, sc, n)
        if ids:
            return ids, f.scope_n, "at"
    labelled = any(q.get(k) for k in (*q_mod.VALUE_KEYS, "spread", "is", "emote")) or q.get("phrase")
    if f.ids and labelled:
        return f.ids, f.scope_n, "labels"
    wide = q_mod.blank() | {"time": q["time"], "channel": list(q["channel"])}
    w = sql_mod.found(ctx.ro, ctx.scope(wide), "posters", n)
    return w.ids, w.scope_n, "busiest"


def _cant(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    q = a.query
    reason = q.get("reason")
    if reason == "on_stream" and q.get("phrase") and not q.get("at") and _search_chat(ctx, a, notes):
        return  # what chat said about it, from the text index, with the caveat
    if reason == "on_stream":
        if notes.get("unobservable"):
            a.line = ["Chat alone can’t establish someone’s feelings or what caused a change in activity."]
            return
        q = a.query = q | {"phrase": None} if q.get("phrase") and not q.get("at") else q
        ids, a.scope_n, how = _closest(ctx, q, EXAMPLES)
        a.line = [CAUSE_UNKNOWN if q.get("asks_cause") else ON_STREAM + "."]
        if notes.get("viewers"):
            a.line.append(VIEWERS)
        if ids:
            a.line.append({
                "at": f"Here is what chat did around {q['at']}.",
                "labels": "These are the closest Moments by their labels.",
                "busiest": "Here is where chat was busiest.",
            }[how])
        a.ids = ids
        ms = ctx.moments(ids)
        if ms:
            a.blocks.append(_cards(ms))
        when = {"time": q["time"], "channel": list(q["channel"])}
        if q.get("at"):  # what chat itself did at that time: the one thing chat can show
            a.follow_ups = [(f"what chat did at {q['at']}",
                             q_mod.tokens(q_mod.blank() | {"intent": "moment_detail", "at": q["at"]} | when))]  # fmt: skip
        else:
            a.follow_ups = [("what chat did", q_mod.tokens(q_mod.blank() | {"intent": "count", "about": "doing",
                                                                            "by": "value"} | when))]  # fmt: skip
        if q["time"] != "all":
            a.follow_ups.append(("all time", q_mod.tokens(q | {"time": "all"})))
        return
    a.line = [CLIP_PICKS if reason == "make_clip" and os.environ.get(REPLAYFORGE_API) else CANT.get(reason, CANT[None])]
    a.ids = []
    if reason is None:
        a.suggestions = notes.get("suggestions") or _suggest(ctx)
        return
    when = {"time": q["time"]}
    run_q = q_mod.blank() | {"intent": "top_moments"} | when
    label = "biggest Moments"
    if reason == "identity":
        ids, a.scope_n, _ = _closest(ctx, q_mod.blank() | {"at": q.get("at")} | when, 1)
        ms = ctx.moments(ids)
        if ms:
            a.blocks.append({"kind": "notice", "text": None, "open": ms[0], "run": None})
            return
    elif reason in ("traits", "single_message"):
        sc = ctx.scope(q_mod.blank() | when)
        a.scope_n = sql_mod.found(ctx.ro, sc, "posters", 0).scope_n
        n = sql_mod.review_count(ctx.ro, sc)
        if n:
            a.line.append(f"{app_mod.plural(n, 'Moment')} in reach {'is' if n == 1 else 'are'} marked needs review.")
            label, run_q = "Moments marked needs review", q_mod.blank() | {"is": ["needs_review"]} | when
        else:
            label, run_q = "hostile Moments", q_mod.blank() | {"tone": ["hostile"]} | when
        a.line.append("For one message, use the platform's own mod tools.")
    elif reason == "as_streamer":
        label, run_q = "what chat did", q_mod.blank() | {"intent": "count", "about": "doing", "by": "value"} | when
    elif reason == "outbound":
        label, run_q = "Moment times, oldest first", q_mod.blank() | {"sort": "oldest", "limit": 20} | when
    a.blocks.append({"kind": "notice", "text": None, "open": None, "run": (label, q_mod.tokens(run_q))})


# --- the text index: first mentions and half-remembered moments --------------------------------------


@dataclass(frozen=True)
class _Reach:
    """What a text answer reads: the query's ``channels`` filter, ``since`` / ``until`` and
    ``stream_id``, and ``shown``, the ``hits`` block's ``reach`` (the module docstring)."""

    channels: list[str]
    since: datetime | None
    until: datetime | None
    stream_id: str | None
    shown: dict[str, Any]


def _text_reach(ctx: _Ctx, q: dict[str, Any], notes: dict[str, Any]) -> _Reach:
    """What a text answer reads. A range someone picked (``notes["span"]``): only the lines said in
    it. Else the channels the question names, or the channel of the stream the ask was posted from
    (``notes["stream_id"]``), never every channel because none was named; all their kept chat,
    unless the question gives a time (``TIME_SPAN`` back from now, or the newest stream)."""
    if ctx.span is not None:
        sid, start, end = ctx.span
        ch = notes.get("stream_channel") or next((s.channel for s in ctx.page.streams(ctx.now) if s.stream_id == sid), None)
        raw = notes.get("span") or [None, None]
        shown = {"channels": [ch] if ch else [], "time": "range", "stream_id": sid, "from_s": raw[0], "to_s": raw[1]}
        return _Reach([], start, end, sid, shown)
    channels = list(q.get("channel") or [])
    if not channels and notes.get("stream_id"):
        posted = next((s for s in ctx.page.streams(ctx.now) if s.stream_id == notes["stream_id"]), None)
        if posted is not None:
            channels = [posted.channel]
    t = q.get("time")
    since, sid, time_ = None, None, "all"
    if notes.get("this_recording") and notes.get("stream_id"):
        sid, time_ = notes["stream_id"], "stream"
    elif t in sql_mod.TIME_SPAN:
        since, time_ = ctx.now - sql_mod.TIME_SPAN[t], t
    elif t == "last_stream":
        sid, time_ = sql_mod.last_stream(ctx.ro, channels), t
    shown = {"channels": channels, "time": time_, "stream_id": sid, "from_s": None, "to_s": None}
    return _Reach(channels, since, None, sid or ("-" if time_ == "last_stream" else None), shown)


def _scope_words(r: _Reach) -> str:
    """Where a text answer looked, as its sentence says it: "that part of fakechan01's stream",
    "fakechan01's kept chat from the last 7 days", "the chat BrainChat still keeps"."""
    chans = r.shown["channels"]
    t = r.shown["time"]
    if t == "range":
        return f"that part of {chans[0]}'s stream" if chans else "that part of the stream"
    whose = f"{chans[0]}'s" if len(chans) == 1 else f"{', '.join(chans[:-1])} and {chans[-1]}'s" if chans else ""
    if t == "stream":
        return f"the selected stream from {chans[0]}" if len(chans) == 1 else "the selected stream"
    if t == "last_stream":
        return f"{whose} last stream" if whose else "the last stream"
    base = f"{whose} kept chat" if whose else "the chat BrainChat still keeps"
    return base + (f" from the {q_mod.TIME_TEXT[t]}" if t in sql_mod.TIME_SPAN else "")


def _no_hits(a: Answer, r: _Reach, order: str, asked: str) -> None:
    """The ``hits`` block of an answer that found nothing: no rows, and what was searched."""
    a.blocks.append({
        "kind": "hits", "rows": [], "total": 0, "order": order, "asked": asked, "phrase": a.query["phrase"],
        "streams": 0, "last": None, "reach": r.shown,
    })  # fmt: skip


def _bases(ctx: _Ctx, stream_ids: set[str]) -> dict[str, datetime]:
    """Where each stream's seconds count from, as the World sets it: its counts' start, else its first window's."""
    streams = {s.stream_id: s for s in ctx.page.streams(ctx.now)}
    out: dict[str, datetime] = {}
    for sid in stream_ids:
        s = streams.get(sid)
        if s is not None:
            act = ctx.page.counts(sid, ctx.now)[1]
            out[sid] = act.started_at if act is not None else s.start
    return out


def _games_step(a: Answer, notes: dict[str, Any]) -> str:
    what = "the stream" if a.scope_n <= 1 else app_mod.plural(a.scope_n, "stream")
    peak = " and the chat counts" if notes.get("game_detail") == "peak" else ""
    return f"Read the games Twitch lists for {what}{peak}"


def _at_offset(ctx: _Ctx, q: dict[str, Any], notes: dict[str, Any], base: datetime, end_s: float) -> float | None:
    """The asked time (``q["at"]``) as seconds into the stream that starts at ``base``: an offset
    when Studio sent stream times, else the local clock time that falls in the stream; None when
    it falls outside it."""
    h, m, s, has_sec = sql_mod._parse_at(q["at"])
    if notes.get("stream_time") and has_sec:
        off = h * 3600 + m * 60 + s
        return float(off) if 0 <= off <= end_s else None
    for inst in sql_mod.instants(base, base + timedelta(seconds=end_s), q["at"]):
        off = (inst - base).total_seconds()
        if 0 <= off <= end_s:
            return off
    return None


def _games(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    """Which games Twitch had a stream under, read from the game parts stored with it, never from
    chat, a title or a clip. Several streams (a period back from now, every saved stream, a pair):
    each game and how many streams it was on (``games.history``). One stream: in the asked Moment,
    the picked part, or all of it (the previous or latest stream when asked, else the one open, else
    the named channel's newest, else the newest), with how long each game ran, whether it switched,
    or what was on at a time or at its start or end when that was asked (``notes["game_detail"]``).
    A stream whose games were never looked up is unknown."""
    from . import games as games_mod

    q, detail = a.query, notes.get("game_detail")
    a.noun, a.ids = "stream", []
    if notes.get("game_issue"):
        return games_mod.issue(a, notes["game_issue"], q["time"])
    if games_mod.across(q, notes):
        return games_mod.history(ctx, a, notes)
    streams = ctx.page.streams(ctx.now)
    named = q.get("channel") or []
    win = ctx.page.window(a.window_id) if a.window_id else None
    lo = hi = None
    selected = True
    if notes.get("game_previous"):
        sid, where, win = notes["game_previous"], None, None
    elif win is not None:
        sid, where = win.stream_id, "this Moment"
    elif ctx.span is not None:
        sid, where = ctx.span[0], "the picked part"
    else:
        open_sid = None if notes.get("game_latest") else notes.get("stream_id")
        pick = [s for s in streams if s.stream_id == open_sid and (not named or s.channel in named)]
        selected = bool(pick)
        pick = pick or [s for s in streams if not named or s.channel in named]
        if not pick:
            a.line = ["No stream is stored" + (f" for {named[0]}." if named else ".")]
            a.reach = {"channels": named, "time": q["time"], "stream_id": None, "from_s": None, "to_s": None}
            a.category_summary = games_mod.summary([])
            return
        sid, where = pick[0].stream_id, None
    stream = next((s for s in streams if s.stream_id == sid), None)
    act = ctx.page.counts(sid, ctx.now)[1] if stream is not None else None
    a.scope_n = 1
    if win is not None:
        a.ids = [win.window_id]
    channel = stream.channel if stream is not None else (win.channel if win is not None else "")
    whose = f"{channel}'s stream" if channel else "this stream"
    if notes.get("game_previous"):
        whose = f"{channel}'s previous stream" if channel else "the previous stream"
    base = act.started_at if act is not None else (stream.start if stream is not None else None)
    if base is not None and win is not None:
        lo, hi = (win.start - base).total_seconds(), (win.end - base).total_seconds()
    elif base is not None and ctx.span is not None and where is not None:
        lo, hi = (ctx.span[1] - base).total_seconds(), (ctx.span[2] - base).total_seconds()
    a.reach = {"channels": [channel] if channel else [], "time": "stream" if selected else "last_stream",
               "stream_id": sid, "from_s": None, "to_s": None}  # fmt: skip
    if where is not None and lo is not None and hi is not None:
        where += f" ({offset_text(lo)}–{offset_text(hi)})"
        a.reach.update(time="range", from_s=lo, to_s=hi)
    a.chips = [c for c in a.chips if c.token.startswith(("channel:", "at:"))]
    games = act.games if act is not None else None
    end_s = (act.ended_at - act.started_at).total_seconds() if act is not None else 0.0
    point = None
    if games is not None and lo is None and q.get("at") and base is not None:
        at_s = _at_offset(ctx, q, notes, base, end_s)
        if at_s is None:
            a.category_summary = games_mod.summary([games])
            a.line = [f"{q['at']} is outside {whose}."]
            return
        lo, hi, point = at_s, at_s + 1, f"at {offset_text(at_s)}"
    elif games and lo is None and detail == "point":
        edge = notes.get("game_edge") or "start"
        g = games[-1] if edge == "end" else games[0]
        lo, hi = (g.end_s - 1, g.end_s) if edge == "end" else (g.offset_s, g.offset_s + 1)
        point = "at its end" if edge == "end" else "at its start"
    if games is not None and lo is not None and hi is not None:
        hi = max(hi, lo + 1)
        games = tuple(g for g in games if g.offset_s < hi and g.end_s > lo)
    a.category_summary = games_mod.summary([games])
    peak = (games_mod.single_peak(ctx, channel, sid, [lo, hi] if where and lo is not None else None)
            if detail == "peak" else None)  # fmt: skip
    if games is None:
        fetch = " uv run chatbrain fill-games fetches them from Twitch." if sid.startswith("twvod-") else ""
        a.line = [f"BrainChat has no games stored for {whose}.{fetch}"]
    elif not games:
        a.line = [f"Twitch lists no game for {where or whose}" + (f" {point}." if point else ".")]
    else:
        a.total = len(games)
        parts = [f"{g.name} ({offset_text(g.offset_s)}–{offset_text(g.end_s)})" for g in games[:GAMES_SHOWN]]
        listed = ", then ".join(parts) + (f", and {len(games) - GAMES_SHOWN} more" if len(games) > GAMES_SHOWN else "")
        names = list(dict.fromkeys(g.name for g in games))
        if point is not None:
            a.line = [f"Twitch had {where or whose} under {listed} {point}."]
        elif detail == "duration":
            spent = {n: sum(g.length_s for g in games if g.name == n) for n in names}
            ran = ", ".join(f"{n} for {offset_text(t)}" for n, t in sorted(spent.items(), key=lambda x: -x[1]))
            a.line = [f"Twitch had {where or whose} under {ran}."]
        elif detail == "multiple":
            a.line = ([f"Yes: Twitch lists {app_mod.plural(len(names), 'game')} for {where or whose}, with"
                       f" {len(games) - 1} {'switch' if len(games) == 2 else 'switches'}: {listed}."] if len(games) > 1
                      else [f"No: Twitch lists only {listed} for {where or whose}."])  # fmt: skip
        elif where is not None:
            a.line = [f"Twitch had {where} under {listed}."]
        else:
            a.line = [f"Twitch lists {app_mod.plural(len(names), 'game')} for {whose}: {listed}."]
    if peak:
        a.line.append(peak)


def offset_text(seconds: float) -> str:
    """Seconds into a stream as Studio writes them: ``41:20``, or ``1:02:30`` past an hour."""
    sec = max(0, int(seconds))  # the same second as the link
    h, m, r = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02}:{r:02}" if h else f"{m}:{r:02}"


def watch_link(stream_id: str, seconds: float, window_id: str) -> str:
    """The second in the recording: the Twitch VOD at that offset for an imported VOD
    (``twvod-<id>``), else the window's page on this PC."""
    if stream_id.startswith("twvod-") and stream_id[6:].isdigit():
        sec = max(0, int(seconds))
        return f"https://www.twitch.tv/videos/{stream_id[6:]}?t={sec // 3600}h{sec % 3600 // 60}m{sec % 60}s"
    return app_mod.moment_url(window_id)


def _when(at: datetime) -> str:
    local = at.astimezone()
    return f"{local.day} {local:%b %Y} at {local:%H:%M}"


def _hit_row(stream_id: str, channel: str, window_id: str, at: datetime, bases: dict[str, datetime]) -> dict[str, Any]:
    base = bases.get(stream_id)
    seconds = (at - base).total_seconds() if base is not None else None
    return {
        "stream_id": stream_id, "channel": channel, "window_id": window_id, "at": at.isoformat(),
        "when": _when(at), "offset_s": None if seconds is None else max(0, int(seconds)),
        "offset": None if seconds is None else offset_text(seconds),
        "link": watch_link(stream_id, seconds or 0, window_id),
    }  # fmt: skip


def _into(row: dict[str, Any]) -> str:
    return f"{row['offset']} into {row['channel']}'s stream" if row["offset"] else f"in {row['channel']}'s stream"


def _first_mention(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    """When kept chat first said ``phrase`` (its words in order), or how many times (``sort``
    ``lines``, ``query.COUNT_MENTIONS``): one plain sentence answering just that, with no link; every
    time (the first ``HIT_LIST``), the count, the streams and the last time in a ``hits`` block."""
    q = a.query
    r = _text_reach(ctx, q, notes)
    count = q.get("sort") == q_mod.COUNT_MENTIONS
    found = sql_mod.mentions(ctx.ro, q["phrase"], ctx.now, channels=r.channels, since=r.since, stream_id=r.stream_id,
                             until=r.until, window_id=ctx.moment_id, count_occurrences=count)  # fmt: skip
    a.noun, a.total, a.scope_n = "line", found.total, found.total
    if not found.hits:
        a.line = [f"Nothing in {_scope_words(r)} says “{q['phrase']}”."]
        _no_hits(a, r, "earliest", "count" if count else "first")
        return
    listed = found.hits[: sql_mod.HIT_LIST]
    ordinal = q.get("ref")
    if ordinal:
        listed = listed[ordinal - 1:ordinal]
        if not listed:
            a.line = [f"Only {app_mod.plural(found.total, 'line')} matched “{q['phrase']}” in {_scope_words(r)}."]
            _no_hits(a, r, "earliest", "first")
            return
    last_hit = found.last or found.hits[-1]
    bases = _bases(ctx, {h.stream_id for h in [*listed, last_hit]})
    rows = [_hit_row(h.stream_id, h.channel, h.window_id, h.at, bases) for h in listed]
    last = _hit_row(last_hit.stream_id, last_hit.channel, last_hit.window_id, last_hit.at, bases)
    first = rows[0]
    if count and found.occurrences is None:
        a.line = [f"“{q['phrase']}” appeared in {app_mod.plural(found.total, 'matching line')} in {_scope_words(r)}."]
    elif count:
        uses = found.occurrences
        times = "once" if uses == 1 else f"{uses:,} times"
        across = f" across {app_mod.plural(found.total, 'line')}" if uses != found.total else ""
        a.line = [f"“{q['phrase']}” was said {times}{across} in {_scope_words(r)}."]
    elif ordinal and ordinal > 1:
        a.line = [f"Matching line {ordinal} for “{q['phrase']}” was on {first['when']}, {_into(first)}."]
    else:
        a.line = [f"“{q['phrase']}” was first said on {first['when']}, {_into(first)}."]
    a.ids = list(dict.fromkeys(row["window_id"] for row in rows))
    a.blocks.append({
        "kind": "hits", "rows": rows, "total": found.total, "order": "earliest", "asked": "count" if count else "first",
        "phrase": q["phrase"], "streams": found.streams, "last": last, "reach": r.shown,
    })  # fmt: skip


def _search_chat(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> bool:
    """The windows of kept chat that best match what was remembered (``phrase``'s words), best
    first: one plain sentence naming the best match, with no link (the links are in the ``hits``
    block). Returns False when nothing matched."""
    q = a.query
    terms = sql_mod.search_terms(q["phrase"] or "")  # never empty: common words alone are searched as given
    r = _text_reach(ctx, q, notes)
    found = sql_mod.search(ctx.ro, terms, ctx.now, max(EXAMPLES, q["limit"]), channels=r.channels, since=r.since,
                           stream_id=r.stream_id, until=r.until, window_id=ctx.moment_id)  # fmt: skip
    a.noun, a.total, a.scope_n = "window", len(found), len(found)
    caveat = q.get("reason") == "on_stream"
    words = " or ".join(terms) or f"“{q['phrase']}”"
    if not found:
        a.line = [f"{SCREEN + ', and n' if caveat else 'N'}othing in {_scope_words(r)} says {words}.", TRY_WORDS]
        _no_hits(a, r, "best", "search")
        return False
    bases = _bases(ctx, {m.stream_id for m in found})
    rows = [_hit_row(m.stream_id, m.channel, m.window_id, m.anchor_at, bases) | {"lines": m.lines} for m in found]
    best = rows[0]
    lead = f"{SCREEN}, but the best match by chat for “{q['phrase']}”" if caveat else f"The best match for “{q['phrase']}”"
    a.line = [f"{lead} is {_into(best)}, on {best['when']}."]
    a.ids = [m.window_id for m in found]
    a.blocks.append({
        "kind": "hits", "rows": rows, "total": len(found), "order": "best", "asked": "search",
        "phrase": q["phrase"], "streams": len({row["stream_id"] for row in rows}), "last": None, "reach": r.shown,
    })  # fmt: skip
    return True


def _search(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    _search_chat(ctx, a, notes)


def _suggest(ctx: _Ctx) -> list[str]:
    s = q_mod.suggestions(q_mod.held(ctx.page.store))
    return [s[0], s[1], s[4]]


# --- follow-ups -----------------------------------------------------------------------------------


_NARROWEST = ("phrase", "min_posters", "emote", "is", "spread", "tone", "feels", "aimed", "doing", "channel")


def _narrow_widen(q: dict[str, Any], scheme: Any, *, empty: bool = False) -> list[tuple[str, list[str]]]:
    """Follow-ups in order of preference: one narrower, then one wider (DESIGN-BRIEF §4), then the
    other narrower and wider ones. ``run`` keeps the first two. With no match, the first drops the
    narrowest filter instead ("0 Moments match." plus one chip that drops it), then "all time", then
    the next-narrowest filter."""
    base = q | {"follow_up": "refine"}
    wider_time = [("all time", q_mod.tokens(base | {"time": "all"}))] if q["time"] != "all" else []
    if empty:
        drops = []
        for k in _NARROWEST:
            v = q.get(k)
            if v in (None, [], ""):
                continue
            if isinstance(v, list):
                tok, rest = f"{k}:{v[-1]}", base | {k: v[:-1]}
            else:
                tok, rest = f"{k}:{v}", base | {k: None}
            drops.append((f"without {q_mod.chip_text(tok, scheme)}", q_mod.tokens(rest)))
        return [*drops[:1], *wider_time, *drops[1:]]
    narrow = []
    if not q["aimed"]:
        narrow.append(("only at the streamer", q_mod.tokens(base | {"aimed": ["streamer"]})))
    if not q["feels"]:
        narrow.append(("only critical", q_mod.tokens(base | {"feels": ["critical"]})))
    if "labeled" not in q["is"]:
        narrow.append(("only ones you labeled", q_mod.tokens(base | {"is": [*q["is"], "labeled"]})))
    wide = list(wider_time)
    last = next((k for k in reversed(q_mod.VALUE_KEYS) if q[k]), None)
    if last is not None:
        wide.append((f"without {q_mod.KEY_TEXT[last]} {q[last][-1]}".replace("_", " "),
                     q_mod.tokens(base | {last: q[last][:-1]})))  # fmt: skip
    if q["intent"] in ("find_moments", "top_moments") and q["limit"] < 10:
        wide.append(("show 10", q_mod.tokens(base | {"limit": 10})))
    return [*narrow[:1], *wide[:1], *narrow[1:], *wide[1:]]


def _one_chip(q: dict[str, Any]) -> bool:
    """A refusal or a can't-answer other than on-stream: one sentence and one runnable chip (or the
    three suggestions), never a follow-up row (DESIGN-BRIEF §4 "Refusal")."""
    return q["intent"] == "cant_answer" and q.get("reason") != "on_stream"


def _fallbacks(q: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """Follow-ups any answer can offer, in the asked time and channels."""
    when = {"time": q["time"], "channel": list(q["channel"])}
    b = q_mod.blank()
    return [
        ("biggest Moments", q_mod.tokens(b | {"intent": "top_moments"} | when)),
        ("what chat did", q_mod.tokens(b | {"intent": "count", "about": "doing", "by": "value"} | when)),
        ("least sure Moments", q_mod.tokens(b | {"is": ["not_sure"], "sort": "least_sure"} | when)),
    ]


def _two(q: dict[str, Any], options: list[tuple[str, list[str]]]) -> list[tuple[str, list[str]]]:
    """Exactly two follow-ups (DESIGN-BRIEF §4): the first two ``options`` that differ from the
    query itself and from each other. ``options`` ends with ``_fallbacks``, so two always remain."""

    def key(toks: list[str]) -> tuple[str, ...]:
        return tuple(sorted(t for t in toks if not t.startswith("follow_up:")))

    seen, labels, out = {key(q_mod.tokens(q))}, set(), []
    for label, toks in options:
        k = key(toks)
        if k in seen or label in labels:
            continue
        seen.add(k)
        labels.add(label)
        out.append((label, toks))
        if len(out) == 2:
            break
    return out


_INTENTS = {
    "find_moments": _find,
    "top_moments": _find,
    "moment_detail": _detail,
    "explain_answer": _explain,
    "count": _count,
    "trend": _trend,
    "emote_meaning": _emote,
    "top_emotes": _top_emotes,
    "first_mention": _first_mention,
    "search_chat": _search,
    "games": _games,
    "cant_answer": _cant,
}
