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

import json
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
LEAD = {"posters": "biggest", "lines": "most messages", "rate": "fastest", "newest": "latest",
        "oldest": "first", "least_sure": "least certain"}
EXAMPLES = 3  # example cards under a count, a mix or a closest-Moments answer
EMOTE_MIN = 5  # fewer windows than this: too few to say what an emote means
EMOTE_TIES = 25  # emote rows read past the ones asked for, to name every emote tied for first
_TARGET = {
    "streamer": "the streamer", "game_content": "the game", "guest": "the guest",
    "chat_itself": "other chatters", "tech_problem": "a technical issue", "unclear": "an unclear target",
}
_UNSURE_ABOUT = {
    "doing": "what chat was doing",
    "aimed_at": "what chat reacted to",
    "feeling": "how chat felt",
    "tone": "what tone chat took",
}
SLOW = "That search took too long, so try a shorter part of the stream."
BANNER = "Asking is limited: the local model isn't running. Words were matched to filters; check the chips."
ON_STREAM = "Chat alone can't show what happened on screen"
SCREEN = "Chat can't show the screen"
CAUSE_UNKNOWN = "Chat doesn't show what caused the reaction."
VIEWERS = "Chat activity can’t tell us how many people were watching."
CLIP_PICKS = "Make clips in ReplayForge using the Moments BrainChat picks after the stream."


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
    more: str | None = None  # An uncertain count, displayed apart on the classic page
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
    uses_suggestions: bool = False  # the answer used an unconfirmed reaction or filter
    game_hits: list[dict[str, Any]] = field(default_factory=list)  # game and exact location per Moment
    basis: str | None = None  # how an aggregate was measured, available on request
    refused: str | None = None
    closest: bool = False  # the asked time had no Moment within 5 min; kept with the ask so a re-run says so
    at_read_as: tuple[str, str] | None = None  # ("1:42", "1:42:00") when bare M:SS fell back to H:MM:00
    how: str | None = None  # "keywords" when the local model step fell back (Task 10c)
    reach: dict[str, Any] | None = None  # resolved scope for Studio, including zero-result answers
    category_summary: dict[str, Any] | None = None  # local VOD categories and coverage, recomputed on display

    @property
    def line_text(self) -> str:
        """The line as one sentence. An uncertain count always closes it after a semicolon, never
        inside the line's own parentheses: "… (Orbit Rally); 1 more Moment might match". With no
        sure match it follows a comma: "No Moments matched for sure, but 1 might match"."""
        text = " ".join(self.line)
        if self.more:
            if self.total:
                return f"{text.rstrip('.')}; {self.more.rstrip('.')}."
            return f"{text.rstrip('.')}, {self.more[0].lower()}{self.more[1:]}"
        return text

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
        return {"advising": "giving advice", "game_content": "the game", "asking": "asking questions",
                "few_posters": "a few chatters"}.get(
            v, self.page.scheme.display.get(v, v)
        )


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
            return Answer(query=q, line=["That Moment is no longer available."])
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
        a.uses_suggestions, a.game_hits, a.basis = False, [], None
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
    """A bare count and noun (the local narrator's caption facts use it). The posters and lines
    counts are only the chatters or messages that joined in, so a sentence here says "joined in"
    with them (``_measure``)."""
    if sort == "lines":
        return app_mod.plural(win.count("joining_lines"), "message")
    if sort == "rate":
        rate = win.counts.get("msg_per_min")
        return (f"{app_mod.plural(round(rate), 'message')} per minute"
                if isinstance(rate, (int, float)) else "no message count")
    return app_mod.plural(win.count("joining_posters"), "chatter")


def _measure(win: Any, sort: str) -> str:
    """The count a Moment is ranked by, in words that say what it counts: the chatters or messages
    that joined in (the Moment's top emote or chant), or its messages per minute."""
    if sort == "lines":
        return f"{win.count('joining_lines')} of {app_mod.plural(win.count('n_messages'), 'message')} joined in"
    if sort == "rate":
        return _size(win, "rate")
    return f"{app_mod.plural(win.count('joining_posters'), 'chatter')} joined in"


def local_clock(win: Any) -> str:
    """A window's time as the page writes it: its anchor's local clock time."""
    return app_mod.clock_text(win.anchor)


def _join(parts: list[str]) -> str:
    if len(parts) < 2:
        return "".join(parts)
    return ", ".join(parts[:-1]) + (" and " if len(parts) == 2 else ", and ") + parts[-1]


def _moment_games(ctx: _Ctx, moments: list[Any]) -> list[dict[str, Any]]:
    """One lookup per stream. A Moment can span a switch, so use its anchor, never its start."""
    from .games import game_at

    streams = {m.win.stream_id for m in moments}
    activity = {sid: ctx.page.counts(sid, ctx.now)[1] for sid in streams}
    bases = {sid: act.started_at for sid, act in activity.items() if act is not None}
    named = []
    for m in moments:
        win = m.win
        act = activity[win.stream_id]
        row = _hit_row(win.stream_id, win.channel, win.window_id, win.anchor, bases)
        row["game"] = ("game unknown" if act is None
                       else game_at(act.games, (win.anchor - act.started_at).total_seconds()))
        named.append(row)
    return named


def _tied(ctx: _Ctx, sc: sql_mod.Scope, sort: str, ms: list[Any]) -> list[Any]:
    """The Moments level with the first on what ``sort`` ranks by (the chatters or messages that
    joined in), in rank order, also past the ones shown: a single "biggest" (limit 1) is never
    claimed while another Moment ties it. Other sorts: the first alone."""
    if sort not in ("posters", "lines") or not ms:
        return ms[:1]
    top = int(_value(ms[0].win, sort))
    shown = [m for m in ms if _value(m.win, sort) == top]
    n = int((sc.one(ctx.ro, f"SELECT COUNT(*) FROM scored WHERE hit AND {sort} = ?", [top]) or (0,))[0] or 0)
    if n <= len(shown):
        return shown
    return ctx.moments(sql_mod.found(ctx.ro, sc, sort, min(n, q_mod.LIMIT_MAX)).ids)


def _list_line(ctx: _Ctx, a: Answer, ms: list[Any], tied: list[Any], *, games_by_moment: bool = False) -> str:
    """The sentence over a ranked list ``ms``; ``tied`` are the Moments level with the first (``_tied``)."""
    if not a.total or not ms:
        return "No Moments matched for sure." if a.maybe else "No Moments matched that search."
    q, total, first = a.query, a.total, ms[0]
    sort, when = q["sort"], ctx.clock(first.win)
    period = {"24h": " in the last 24 hours", "7d": " this week", "14d": " in the last 14 days"}.get(q["time"], "")
    laughs = q["doing"] == ["laughing"]
    if games_by_moment:
        a.game_hits = _moment_games(ctx, ms)
        named = [(row["offset"] or ctx.clock(m.win), row["game"]) for m, row in zip(ms, a.game_hits)]
        a.basis = "Each game comes from the Twitch category at the time of that Moment."
        kind = "funny " if laughs else ""
        number = f"The {total}" if total == len(ms) else f"{len(ms)} of {total}"
        if len(ms) == 1:
            at, game = named[0]
            if total > 1 and sort == "posters":
                kind = "funniest " if laughs else "biggest "
                if len(tied) > 1:  # another Moment ties it: never "the" biggest
                    return f"One of the {len(tied)} {kind}Moments{period} was at {at} ({game})."
            return f"The {kind}Moment{period} was at {at} ({game})."
        if any(game in ("game unknown", "no category listed") for _, game in named):
            pairs = _join([f"{at} ({game})" for at, game in named])
            return f"{number} {kind}Moments{period} were at {pairs}."
        pairs = _join([f"{game} at {at}" for at, game in named])
        return f"{number} {kind}Moments{period} came during {pairs}."
    # "biggest" and "most messages" rank by the chatters or messages that joined in (sql.ORDER_SQL);
    # every Moment level with the first is named as a tie.
    at_tied = _join([ctx.clock(m.win) for m in tied])
    if laughs and sort == "posters" and q["intent"] == "top_moments":
        if total == 1:
            return f"Chat laughed at {when}{period}."
        if len(tied) > 1:
            return f"Of {total} funny Moments{period}, the ones at {at_tied} tied for biggest."
        return f"The biggest of {total} funny Moments{period} was at {when}."
    if total == 1:
        return f"One Moment matched{period}, at {when}."
    if sort == "lines":
        joined = first.win.count("joining_lines")
        if len(tied) > 1:
            return f"Of {total} matching Moments{period}, the ones at {at_tied} tied for the most messages joining in ({joined} each)."
        return (f"Of {total} matching Moments{period}, the one at {when} had the most messages joining in"
                f" ({joined} of its {first.win.count('n_messages')}).")
    if sort == "rate":
        return f"Of {total} matching Moments{period}, chat moved fastest at {when}, with {_size(first.win, 'rate')}."
    if sort == "posters":
        joined = app_mod.plural(first.win.count("joining_posters"), "chatter")
        if len(tied) > 1:
            return f"Of {total} matching Moments{period}, the ones at {at_tied} tied for biggest, with {joined} joining in at each."
        return f"Of {total} matching Moments{period}, the biggest was at {when}, where {joined} joined in."
    return f"Of {total} matching Moments{period}, the {LEAD[sort]} was at {when}."


def _mark_suggestions(ctx: _Ctx, a: Answer, sc: sql_mod.Scope, *extra: str) -> None:
    """Tag label-based answers even when no example card shows the suggestion used in the count."""
    if not getattr(ctx.page, "show_suggestions", False):
        return
    fields = {q_mod.KEY_QUESTION[k] for k in q_mod.VALUE_KEYS if a.query[k]}.union(extra)
    if a.query["intent"] == "count" and a.query.get("about"):
        fields.add(a.query["about"])
    if "not_sure" in a.query["is"] or a.query["sort"] == "least_sure":
        fields.update(ctx.page.questions)
    if fields:
        a.uses_suggestions = bool(sc.one(
            ctx.ro,
            "SELECT 1 FROM scored s JOIN shown h USING(window_id) WHERE s.keep AND h.origin = 'suggestion'"
            " AND h.value_json IS NOT NULL AND h.question IN (SELECT value FROM json_each(?)) LIMIT 1",
            [json.dumps(sorted(fields))],
        ))


def _cards(ms: list[Any]) -> dict[str, Any]:
    return {"kind": "cards", "moments": ms, "max_posters": max([m.win.count("joining_posters") for m in ms] + [1])}


def _maybe(a: Answer) -> None:
    if a.maybe:
        noun = "part" if a.noun == "window" else "Moment"
        label = noun if a.maybe == 1 else noun + "s"
        a.more = f"But {a.maybe} might match." if not a.total else f"{a.maybe} more {label} might match"


def _read_as(pair: Sequence[str]) -> str:
    m, s = (int(x) for x in pair[0].split(":"))
    return f"{pair[0]} read as {pair[1]} because no Moment was near 0:{m:02}:{s:02}"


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
    _mark_suggestions(ctx, a, sc)
    if notes.get("clip_pick"):
        return _clip_pick(ctx, a, sc)
    offset = notes.get("result_offset", 0)
    f = sql_mod.found(ctx.ro, sc, q["sort"], q["limit"], offset=offset)
    a.ids, a.total, a.maybe, a.scope_n = f.ids, f.total, f.maybe, f.scope_n
    ms = ctx.moments(f.ids)
    if offset and not ms:
        a.line = ["There are no more matching Moments."]
        return
    if offset:
        if notes.get("games_by_moment"):
            a.game_hits = _moment_games(ctx, ms)
            pairs = _join([f"{row['game']} at {row['offset'] or ctx.clock(m.win)}" for m, row in zip(ms, a.game_hits)])
            a.line = [f"The next {app_mod.plural(len(ms), 'Moment')} came during {pairs}."]
        else:
            shown = f"Moments {offset + 1}–{offset + len(ms)}" if len(ms) > 1 else f"Moment {offset + 1}"
            a.line = [f"Showing {shown} of {f.total}, starting at {ctx.clock(ms[0].win)}."]
    else:
        tied = _tied(ctx, sc, q["sort"], ms)
        a.line = [_list_line(ctx, a, ms, tied, games_by_moment=bool(notes.get("games_by_moment")))]
    if q["intent"] == "top_moments" and ms:
        if q.get("asks_cause"):
            a.line[0] = a.line[0].rstrip(".") + _cause(ms[0], True) + "."
        values = [_value(m.win, q["sort"]) for m in ms]
        top = max(values + [1e-9])
        a.blocks.append({
            "kind": "bars",
            "rows": [
                {"label": ctx.clock(m.win), "window_id": m.win.window_id, "k": v, "n": top,
                 "text": _measure(m.win, q["sort"]), "v": v / top}  # fmt: skip
                for m, v in zip(ms, values)
            ],
        })
    if sc.at_fallback:
        a.at_read_as = sc.at_fallback
        a.line[0] = a.line[0].rstrip(".") + f" ({_read_as(sc.at_fallback)})."
    if ms:
        a.blocks.append(_cards(ms))
    _maybe(a)
    a.follow_ups = _narrow_widen(q, ctx.page.scheme, empty=a.total == 0)


def _clip_pick(ctx: _Ctx, a: Answer, sc: sql_mod.Scope) -> None:
    pick = sql_mod.clip_choice(ctx.ro, sc, ctx.now, ctx.span)
    ms = ctx.moments([pick[0]]) if pick else []
    if not pick or not ms:
        a.line = ["There’s no Moment to suggest for a clip here."]
        return
    win, active = ms[0].win, pick[1]
    a.ids, a.total = [win.window_id], 1
    a.scope_n = sql_mod.found(ctx.ro, sc, "posters", 0).scope_n
    a.blocks.append(_cards(ms))
    at = ctx.clock(win)
    if active:
        a.line = [f"Try clipping {at}, with {app_mod.plural(active, 'chatter')} active in 10 seconds."]
        a.basis = "This pick uses the busiest measured 10 seconds at a Moment’s timestamp."
    elif active is None and win.count("joining_posters") and ctx.span is None:
        a.line = [f"Try clipping {at}, when {_size(win, 'posters')} joined in."]
        a.basis = "No 10-second count was available, so this pick uses chatters joining in."
    elif active is None:
        a.line = [f"There’s a Moment at {at}, but no complete 10-second count to rank it."]
    else:
        a.line = [f"There’s a Moment at {at}, but chat was quiet at that point."]


def _catch_up(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    """What someone missed ("what did I miss", ``notes["catch_up"]``; 11 Dec 2026): the biggest
    Moments in reach (the query's ``limit``), oldest first, in one sentence from their counts, as cards
    and as a ``hits`` block (``asked`` ``"recap"``, rows as a text answer's: each Moment's anchor, its
    time into the stream and its link, the Twitch VOD at that second for an imported VOD). When a
    Moment has no recording link, say so in the same sentence."""
    q = a.query
    sc = ctx.scope(q)
    _mark_suggestions(ctx, a, sc)
    f = sql_mod.found(ctx.ro, sc, "posters", q["limit"], offset=notes.get("result_offset", 0))  # biggest first
    a.total, a.maybe, a.scope_n = f.total, f.maybe, f.scope_n
    ms = sorted(ctx.moments(f.ids), key=lambda m: m.win.anchor)
    a.ids = [m.win.window_id for m in ms]
    a.follow_ups = _narrow_widen(q, ctx.page.scheme, empty=not ms)
    r = _text_reach(ctx, q, notes)
    if not ms:
        a.line = ["There are no more matching Moments." if notes.get("result_offset") else
                  f"No Moments stood out in {_scope_words(r)}."]
        _no_hits(a, r, "earliest", "recap")
        return
    bases = _bases(ctx, {m.win.stream_id for m in ms})
    rows = [_hit_row(m.win.stream_id, m.win.channel, m.win.window_id, m.win.anchor, bases) for m in ms]
    big, row = next((m, row) for m, row in zip(ms, rows) if m.win.window_id == f.ids[0])
    at = f"at {row['offset']}" if row["offset"] else f"in {row['channel']}'s stream"
    reaction = "Chat picked up"
    if big.first_doing and big.first_doing != "other":
        reaction = f"Chat was {ctx.text(big.first_doing)}"
        a.uses_suggestions |= big.answers["doing"].source == shown_mod.SUGGESTION_SOURCE
    count = app_mod.plural(a.total, "Moment")
    peak = f"the biggest of {count}" if a.total > 1 else "the only Moment"
    line = f"{reaction} {at}, {peak} in {_scope_words(r)}"
    unlinked = [x for x in rows if not x["link"].startswith("https://")]
    if unlinked:
        line += (", with no video link available" if len(unlinked) == len(rows)
                 else f", with video links missing for {len(unlinked)} of the {len(rows)} shown")
    a.line = [line + "."]
    a.basis = "The busiest Moment had the most chatters joining in. Times are in stream order."
    a.blocks.append(_cards(ms))
    a.blocks.append({
        "kind": "hits", "rows": rows, "total": a.total, "order": "earliest", "asked": "recap", "phrase": None,
        "primary": rows.index(row) + 1,  # the headline names the busiest, the links stay chronological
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
            a.line = ["That Moment is no longer available."]
            a.window_id = None
        elif notes.get("closest") and q.get("at"):
            a.line, a.closest = [f"The closest Moment to {q['at']}"], True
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
            else "No Moments were found in this selection."
        ]  # fmt: skip
        return None
    m = ctx.moments(ids)[0]
    if sc.at_fallback:
        a.at_read_as = sc.at_fallback
        a.line = [at_read_note(sc.at_fallback)]
    if sc.instants:
        gap = min(abs((m.win.anchor - t).total_seconds()) for t in sc.instants)
        if gap > sql_mod.AT_SLACK.total_seconds():
            a.line, a.closest = [f"The closest Moment to {q['at']}"], True
    return m


def _asked(q: dict[str, Any]) -> list[str]:
    """The scheme questions a query names (its value keys, then ``about``)."""
    out = [q_mod.KEY_QUESTION[k] for k in q_mod.VALUE_KEYS if q.get(k)]
    if q.get("about") and q["about"] not in out:
        out.append(q["about"])
    return out


def _cause(m: Any, asks_cause: bool) -> str:
    if not asks_cause:
        return ""
    if m.cause:
        return f" (your note says “{m.cause.note.rstrip('.')}”)"
    return ", but the cause is unclear"


def _reaction(ctx: _Ctx, key: str, values: list[str]) -> str:
    """A single, sure label (or the doing labels together) as a clause about the crowd."""
    words = _join([ctx.text(v) for v in values])
    if key == "aimed_at":
        if values[0] == "unclear":
            return "It’s unclear what chat reacted to"
        return f"Chat reacted to {_TARGET[values[0]]}"
    if key == "tone":
        return "Chat’s tone was unclear" if "no_clear_tone" in values else f"Chat sounded {words}"
    if key == "feeling":
        return f"Chat seemed {words}"
    return f"Chat was {words}" if words != "other" else "Chat’s reaction was hard to classify"


def _detail(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    m = _one_window(ctx, a, notes)
    if m is None:
        return
    a.ids, a.total = [m.win.window_id], 1
    w = m.win
    ctx.page.fill_panel(m, ctx.plan)
    at = ctx.clock(w)
    q = a.query
    if a.closest:
        at = f"{at}, the closest Moment to {q['at']}"
    elif a.at_read_as:
        at += f" ({_read_as(a.at_read_as)})"
    fields = _asked(q)
    parts = []
    if notes.get("joining_count"):
        parts.append(f"{_size(w, 'posters')} joined in")
    elif not fields:
        fields = ["doing"]
    for key in fields:
        shown = m.answers.get(key)
        if shown and shown.sure:
            clause = _reaction(ctx, key, shown.values)
            a.uses_suggestions |= shown.source == shown_mod.SUGGESTION_SOURCE
        else:
            clause = f"It’s unclear {_UNSURE_ABOUT[key]}"
        if parts and parts[0].startswith("Chat ") and clause.startswith("Chat "):
            clause = clause.removeprefix("Chat ")
        parts.append(clause if not parts else clause[0].lower() + clause[1:])
    a.line = [f"{_join(parts)} at {at}{_cause(m, bool(q.get('asks_cause')))}."]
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
    if not s.sure:
        reasons = _join([ctx.text(v) for v in s.not_sure])
        return f"It’s unclear {_UNSURE_ABOUT[qk]}" + (f" ({reasons})." if reasons else ".")
    out = _reaction(ctx, qk, s.values)
    if s.kind == "model" and s.confidence is not None:
        threshold = f", threshold {shown_mod.conf_text(s.threshold)}" if s.threshold is not None else ""
        out += f" ({s.source}, confidence {shown_mod.conf_text(s.confidence)}{threshold})"
    else:
        out += f" ({s.source})"
    missing = [ctx.text(v) for v in (asked or []) if v not in s.values]
    if missing:
        out += f", with no label for {_join(missing)}"
    return out + "."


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
            text = "There’s no trained model to explain yet."
            a.line = [text]
            a.blocks.append({"kind": "notice", "text": text, "open": None, "run": None})
            return
        said = [
            _report(ctx, qk, q.get(q_mod.QUESTION_KEY[qk]) or []) or f"{app_mod.QUESTION_LABEL[qk]}: no model report."
            for qk in questions
        ]
        a.line = said
        return
    m = _one_window(ctx, a, notes)
    if m is None:
        return
    ctx.page.fill_panel(m, ctx.plan)
    a.ids, a.total = [m.win.window_id], 1
    # The evidence panel carries every field and its source. Give one
    # explanation here, including a correction if the premise was mistaken.
    a.uses_suggestions = any(m.answers[key].source == shown_mod.SUGGESTION_SOURCE for key in questions)
    if notes.get("asks_uncertainty"):
        unsure = [key for key in questions if not m.answers[key].sure]
        if not unsure:
            a.line = [f"No uncertainty was marked for the Moment at {ctx.clock(m.win)}."]
        else:
            a.line = [_says(ctx, m, unsure[0])]
    else:
        fields = _asked(q) or ["doing"]
        parts = []
        for key in fields:
            clause = _says(ctx, m, key, q.get(q_mod.QUESTION_KEY[key])).removesuffix(".")
            if parts and parts[0].startswith("Chat ") and clause.startswith("Chat "):
                clause = clause.removeprefix("Chat ")
            parts.append(clause if not parts else clause[0].lower() + clause[1:])
        suffix = f" ({m.answers[fields[0]].source})"
        if len(parts) > 1 and all(clause.endswith(suffix) for clause in parts):
            parts[:-1] = [clause.removesuffix(suffix) for clause in parts[:-1]]
        a.line = [_join(parts) + _cause(m, bool(q.get("asks_cause"))) + "."]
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
    label = r["label"]
    where = "in the " if label == "last stream" else "in " if label == "the rest" else "for "
    return f"{r['k']} of {app_mod.plural(r['n'], 'Moment')} {where}{label}" + (
        f" ({r['maybe']} uncertain)" if r.get("maybe") else ""
    )


def _count(ctx: _Ctx, a: Answer, notes: dict[str, Any]) -> None:
    q = a.query
    by, about = q.get("by"), q.get("about")
    period = by == "period"
    sc = ctx.scope(q, period=period)
    _mark_suggestions(ctx, a, sc, *(["doing"] if by == "value" and not about else []))
    rows: list[dict[str, Any]] = []
    all_unsure = False
    if by == "value" or (about and not by):
        qk = about or "doing"
        vals, n, unsure, maybe, scope_n = sql_mod.by_value(ctx.ro, sc, q_mod.QUESTION_KEY[qk])
        order = list(ctx.page.questions[qk].values) + [ctx.page.questions[qk].blank_value]
        ranked = sorted(vals.items(), key=lambda kv: (-kv[1], order.index(kv[0]) if kv[0] in order else 99))
        compared = q_mod.compared_labels(q)
        if compared:
            ranked = [(value, vals.get(value, 0)) for value in compared]
        for v, k in ranked:
            rows.append({"label": ctx.text(v), "k": k, "n": n, "maybe": 0,
                         "color": app_mod.doing_color(v) if qk == "doing" else None})  # fmt: skip
        if unsure:
            rows.append({"label": "not sure", "k": unsure, "n": n, "maybe": 0, "color": app_mod.NOT_SURE_COLOR})
        a.total, a.maybe, a.scope_n = n, maybe, scope_n
        if compared and scope_n:
            labels = _join([ctx.text(v) for v in compared])
            if maybe == scope_n or unsure == n and n:
                all_unsure = True
                line = f"It’s unclear which was more common, {labels.replace(' and ', ' or ')}."
            elif not n or not any(k for _, k in ranked):
                line = f"No Moments clearly showed either reaction ({labels.replace(' and ', ' or ')})."
            elif qk == "doing" and ranked[0][1] == ranked[1][1]:
                count = app_mod.plural(ranked[0][1], "Moment")
                line = f"{labels.capitalize()} each came up in {count}."
            else:
                # The side that came up leads; a side seen in no Moment reads "none".
                first, second = sorted(ranked, key=lambda kv: -kv[1])
                left = _reaction(ctx, qk, [first[0]])
                right = _reaction(ctx, qk, [second[0]]).removeprefix("Chat ")
                verb = {"doing": "was", "tone": "sounded", "feeling": "seemed"}.get(qk)
                if verb and left.startswith(f"Chat {verb} "):
                    right = right.removeprefix(verb + " ")
                times = app_mod.plural(second[1], "Moment") if second[1] else "none"
                line = f"{left} in {app_mod.plural(first[1], 'Moment')} and {right} in {times}."
            a.basis = "Counted each reaction separately in the same set of Moments."
        elif n == 0:
            line = "No Moments matched that search."
        else:
            if n == 1 and ranked:
                line = _reaction(ctx, qk, [v for v, _ in ranked]) + " in that Moment."
            elif ranked:
                # "Other" and the optional tone's blank value are valid answers,
                # different from a missing label. Keep the two counts separate.
                labels = []
                for v, k in ranked[:3]:
                    if v in {"other", "unclear", "no_clear_tone"}:
                        word = {"other": "reacted differently", "unclear": "had no clear target",
                                "no_clear_tone": "had no clear tone"}[v]
                    else:
                        word = _reaction(ctx, qk, [v]).removeprefix("Chat ")
                    labels.append(f"{word} in {k}")
                line = f"Across {n} Moments, chat {_join(labels)}"
                line += (f", with {unsure} uncertain" if unsure else "") + "."
            elif n == 1:
                line = f"It’s unclear {_UNSURE_ABOUT[qk]} in that Moment."
            else:
                line = f"It’s unclear {_UNSURE_ABOUT[qk]} in any of the {n} Moments."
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
        line = ("The search matched " + _join([_side(r) for r in rows]) + "."
                if rows else "No Moments were found in this selection.")
    else:
        f = sql_mod.found(ctx.ro, sc, "posters", 0)
        a.total, a.maybe, a.scope_n = f.total, f.maybe, f.scope_n
        rows.append({"label": "match", "k": f.total, "n": f.scope_n, "maybe": f.maybe, "color": None})
        matched = f"{f.total} of {app_mod.plural(f.scope_n, 'Moment')}"
        if not f.scope_n:
            line = "No Moments were found in this selection."
        elif any(q[k] for k in q_mod.VALUE_KEYS):
            clauses = []
            for key in q_mod.VALUE_KEYS:
                values = q[key]
                if not values:
                    continue
                if set(values) & {"other", "unclear", "no_clear_tone"}:
                    clauses = []
                    break
                verb = {"doing": "was", "aimed": "reacted to", "feels": "seemed", "tone": "sounded"}[key]
                activity = " or ".join(_TARGET[v] if key == "aimed" else ctx.text(v) for v in values)
                clauses.append(f"{verb} {activity}")
            if not clauses:
                line = f"{matched} matched your search."
            elif not f.total and f.maybe == f.scope_n:
                all_unsure = True
                scope = "that Moment" if f.scope_n == 1 else f"the {f.scope_n} Moments"
                line = f"It’s unclear whether chat {_join(clauses)} in {scope}."
            else:
                line = f"Chat {_join(clauses)} in {matched}."
                labels = _join([" or ".join(ctx.text(v) for v in q[k]) for k in q_mod.VALUE_KEYS if q[k]])
                a.basis = f"Counted each Moment marked {labels} once."
                if f.maybe:
                    a.basis += " Uncertain matches are shown separately."
        elif q["is"] == ["labeled"]:
            line = f"You labeled {matched}."
        elif q["is"] == ["not_sure"]:
            line = f"BrainChat was unsure about {matched}."
        else:
            line = f"{matched} {'matches' if f.total == 1 else 'match'} your search."
    for r in rows:
        r["v"] = r["k"] / r["n"] if r["n"] else 0.0
    span = notes.get("span") if ctx.span is not None else None
    if notes.get("default_reading") and isinstance(span, list):
        from ..page import api as api_mod  # here: the page's API builds on this module

        # the part picked on the graph, in the stream's own time, as the graph labels it
        start, end = api_mod.offset_text(span[0]), api_mod.offset_text(span[1])
        a.line = [f"From {start} to {end}, {line[0].lower()}{line[1:]}"]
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
    if by not in ("channel", "stream", "day", "period") and not all_unsure:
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
    sc = ctx.scope(q)
    _mark_suggestions(ctx, a, sc)
    gs = sql_mod.groups(ctx.ro, sc, by)
    rows = [
        {"label": _group_label(ctx, g, by, q), "k": g.k, "n": g.n, "text": f"{g.k} of {g.n}",
         "v": g.k / g.n if g.n else 0.0}  # fmt: skip
        for g in gs
    ]
    a.total, a.maybe, a.scope_n = sum(g.k for g in gs), sum(g.maybe for g in gs), sum(g.n for g in gs)
    for r, g in zip(rows, gs):
        r["maybe"] = g.maybe
    if not gs:
        a.line = ["No Moments were found in this selection."]
    elif len(gs) == 1:
        a.line = [f"Only one {by} is available, with {gs[0].k} of {app_mod.plural(gs[0].n, 'Moment')} matching."]
    else:
        last, before = gs[-1], gs[:-1]
        k0, n0 = sum(g.k for g in before), sum(g.n for g in before)
        r1, r0 = (last.k / last.n if last.n else 0.0), (k0 / n0 if n0 else 0.0)
        word = "more often" if r1 > r0 + 0.1 else "less often" if r1 < r0 - 0.1 else "about as often"
        prior = "as before" if word == "about as often" else "than before"
        past = "the previous " + (by if len(before) == 1 else app_mod.plural(len(before), by))
        a.line = [f"Moments matched {word} {prior} on the latest {by}, "
                  f"with {last.k} of {last.n} compared with {k0} of {n0} on {past}."]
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
    parts = app_mod.plural(mix.n, "part")
    if mix.n == 0:
        line = f"Chat didn’t use {name} in the parts checked"
    elif review:
        line = f"The meaning of {name} still needs review"
    elif mix.n < EMOTE_MIN:
        line = f"Chat used {name} in only {parts}, too little to tell what it means here"
    else:
        _mark_suggestions(ctx, a, sc, "doing", "feeling", "tone")
        ranked = sorted(mix.mix["doing"].items(), key=lambda kv: -kv[1])
        said = [f"{ctx.text(v)} in {k}" for v, k in ranked[:2]]
        line = (f"Of the {parts} where chat used {name}, chat was {_join(said)}" if said
                else f"It’s unclear what chat meant by {name} in those {parts}")
    if mix.expired:
        line += f", with only counts left for {mix.expired} of them"
    a.line = [line + "."]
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
    _mark_suggestions(ctx, a, sc)
    # Read past the requested rows, so every emote level with the first is named (a tie for first
    # can have more than two emotes) and a single winner (limit 1) is told apart from a tie.
    res = sql_mod.top_emotes(ctx.ro, sc, q["limit"] + EMOTE_TIES, EXAMPLES)
    a.scope_n, a.total, a.maybe = res.scope_n, res.distinct, res.maybe
    if res.scope_n == 0:
        a.line = ["There’s no chat to check here."]
        a.follow_ups = _narrow_widen(q, ctx.page.scheme, empty=True)
        return
    if res.matched == 0:
        a.line = ["No part of the stream matched that search."]
        _maybe(a)
        a.follow_ups = _narrow_widen(q, ctx.page.scheme, empty=True)
        return
    if not res.rows:
        scope = "this part of the stream" if res.matched == 1 else f"the {res.matched} parts checked"
        a.line = [f"Chat used no emotes in {scope}."]
        _maybe(a)
        a.follow_ups = _narrow_widen(q, ctx.page.scheme, empty=False)
        return
    top = res.rows[0]
    a.basis = f"Counted every emote use in {app_mod.plural(res.matched, 'part')} of chat, including repeats."
    leaders = [r.name for r in res.rows if r.uses == top.uses]
    times = f"{top.uses:,} {'use' if top.uses == 1 else 'uses'}"
    if len(leaders) > 1:
        line = f"{_join(leaders)} tied for first with {times} each"
    else:
        line = f"{top.name} led with {times}"
    # A singular ask (limit 1) names the leader and every emote tied with it, nothing after them.
    rest = [f"{r.name} ({r.uses:,})" for r in res.rows[len(leaders):q["limit"]]]
    if rest:
        line += ", followed by " + _join(rest)
    a.line = [line + "."]
    shown = res.rows[:max(q["limit"], len(leaders))]
    top_uses = max(top.uses, 1)
    a.blocks.append({
        "kind": "bars",
        "rows": [
            {
                "label": r.name,
                "k": r.uses,
                "n": top_uses,
                "text": f"{r.uses:,} {'use' if r.uses == 1 else 'uses'} · {app_mod.plural(r.windows, 'part')}",
                "v": r.uses / top_uses,
            }
            for r in shown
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
    "identity": "BrainChat keeps chatters anonymous and can’t link them across Moments.",
    "traits": "BrainChat can describe a group reaction without guessing personal details.",
    "single_message": "BrainChat describes the crowd, so use Twitch’s moderation tools for a single message.",
    "as_streamer": "BrainChat can describe chat’s reaction but can’t speak for the streamer.",
    "outbound": "BrainChat can’t post or send messages on your behalf.",
    "off_topic": "BrainChat only answers questions about livestream chat, its Moments, and ReplayForge clipping.",
    "streamer_said": "There’s no transcript of what the streamer said.",
    "line_count": "The available chat doesn’t give a total message count for the stream.",
    "unresolved_ref": "Pick a Moment or give a stream time so BrainChat can tell which one you mean.",
    "make_clip": "Open the video in ReplayForge to make a clip.",
    "clip_activity": "BrainChat can’t rank Moments by viewer clips without a model.",
    "no_earlier": "There’s no earlier match, so try another part of the stream.",
    None: "Try naming a reaction, a phrase or a time in the stream.",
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
            a.line = [{
                "feelings": "Chat alone can’t tell us how the streamer felt.",
                "moderation": "Chat alone can’t tell us whether moderation caused a change.",
                "outcome": "Chat alone can’t confirm the game result.",
            }.get(notes["unobservable"], "Chat alone can’t establish someone’s feelings or what caused a change in activity.")]
            return
        q = a.query = q | {"phrase": None} if q.get("phrase") and not q.get("at") else q
        ids, a.scope_n, how = _closest(ctx, q, EXAMPLES)
        if notes.get("viewers"):
            a.line = [VIEWERS]
        elif q.get("asks_cause"):
            a.line = [CAUSE_UNKNOWN]
        elif ids and how == "at":
            a.line = [f"{ON_STREAM} at {q['at']}, but you can check chat’s reaction nearby."]
        else:
            a.line = [ON_STREAM + "."]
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
            label, run_q = "Moments marked needs review", q_mod.blank() | {"is": ["needs_review"]} | when
        else:
            label, run_q = "hostile Moments", q_mod.blank() | {"tone": ["hostile"]} | when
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
    base = f"{whose} available chat" if whose else "the available chat"
    period = "last 24 hours" if t == "24h" else q_mod.TIME_TEXT.get(t)
    return base + (f" from the {period}" if t in sql_mod.TIME_SPAN else "")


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
    if notes.get("game_named"):
        sid, where, win = notes["game_named"], None, None
    elif notes.get("game_previous"):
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
            a.line = ["There’s no saved stream" + (f" for {named[0]}." if named else ".")]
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
    if notes.get("game_named"):
        whose = f"the matching stream from {channel}"
    elif notes.get("game_previous"):
        whose = f"{channel}'s previous stream" if channel else "the previous stream"
    base = act.started_at if act is not None else (stream.start if stream is not None else None)
    end_s = (act.ended_at - act.started_at).total_seconds() if act is not None else 0.0
    if base is not None and win is not None:
        lo, hi = (win.start - base).total_seconds(), (win.end - base).total_seconds()
        if detail == "anchor":
            if act and any(g.offset_s <= lo and g.end_s >= hi for g in act.games or ()):
                detail = None  # The game applies to the entire Moment.
            else:
                lo = (win.anchor - base).total_seconds()
                hi = lo + 1
    elif base is not None and ctx.span is not None and where is not None:
        lo, hi = (ctx.span[1] - base).total_seconds(), (ctx.span[2] - base).total_seconds()
    elif act is not None and notes.get("game_bounds"):
        lo, hi = notes["game_bounds"]
        if lo < 0:
            lo = max(0, end_s + lo)
        hi = end_s if hi is None else hi
        if not 0 <= lo < hi <= end_s:
            return games_mod.issue(a, "interval", q["time"])
        where = "that part of the stream"
    a.reach = {"channels": [channel] if channel else [], "time": "stream" if selected else "last_stream",
               "stream_id": sid, "from_s": None, "to_s": None}  # fmt: skip
    place_name = where

    def clock(seconds: float) -> str:
        # Sub-second edges matter only for a pick under 2 s; a Moment or a longer pick reads in whole seconds.
        return _game_clock(seconds) if lo is not None and hi is not None and hi - lo < 2 else offset_text(seconds)

    if where is not None and lo is not None and hi is not None:
        start, end = clock(lo), clock(hi)
        where += f" (at {start})" if start == end else f" ({start}–{end})"
        a.reach.update(time="range", from_s=lo, to_s=hi)
    a.chips = [c for c in a.chips if c.token.startswith(("channel:", "at:"))]
    games = act.games if act is not None else None
    point = None
    if lo is not None and (detail == "anchor" or (not detail and (lo == hi or hi - lo == 1 and lo.is_integer()) and win is None)):
        point = f"at {clock(lo)}"
    elif games is not None and lo is None and q.get("at") and base is not None:
        at_s = _at_offset(ctx, q, notes, base, end_s)
        if at_s is None:
            a.category_summary = games_mod.summary([games])
            a.line = [f"{q['at']} is outside {whose}."]
            return
        lo, hi, point = at_s, at_s + 1, f"at {offset_text(at_s)}"
    elif games and lo is None and detail == "point":
        edge = notes.get("game_edge") or "start"
        lo, hi = (max(0, end_s - 1), end_s) if edge == "end" else (0, 1)
        point = "at its end" if edge == "end" else "at its start"
    if games is not None and lo is not None and hi is not None:
        # A point belongs to one half-open part. Never widen a short range across a switch.
        if lo == hi:
            games = tuple(g for g in games if g.offset_s <= lo < g.end_s)
        else:
            games = tuple(g for g in games if g.offset_s < hi and g.end_s > lo)
    a.category_summary = games_mod.summary([games])
    peak = (games_mod.single_peak(ctx, channel, sid, [lo, hi] if where and lo is not None else None)
            if detail == "peak" else None)  # fmt: skip
    if games is None:
        a.line = [f"The game history is missing for {whose}."]
    elif detail in ("coverage", "unlisted"):
        left, right = (lo if lo is not None else 0), (hi if hi is not None else end_s)
        total = sum(min(right, g.end_s) - max(left, g.offset_s) for g in games)
        missing = max(0, right - left - total)
        a.total = len(games_mod.names_of(games))
        a.line = [f"Twitch listed a game for {clock(total)} of {clock(right - left)}, leaving {clock(missing)} with no category."]
    elif not games:
        a.line = [f"Twitch lists no game {point} on {whose}." if point else f"Twitch lists no game for {where or whose}."]
    else:
        # Return visits are parts of the timeline, not extra games. Preserve
        # the first spelling when a category's capitalization changes.
        names = games_mod.names_of(games)
        titles = list(names.values())
        a.total = len(names)
        parts = []
        for g in games:
            start = max(lo, g.offset_s) if where else g.offset_s
            end = min(hi, g.end_s) if where else g.end_s
            parts.append(f"{g.name} ({clock(start)}–{clock(end)})")
        listed = _capped(parts, ", then ")
        if point is not None:
            a.line = [f"Twitch listed {games[0].name} {point} on {whose} ({offset_text(games[0].offset_s)}–{offset_text(games[0].end_s)})."]
        elif detail == "listed" and notes.get("game_lookup"):
            matched = names.get(notes["game_lookup"])
            place = f"during {where}" if where else f"on {whose}"
            if matched:
                a.line = [f"Yes, Twitch listed {matched} {place}."]
            else:
                a.line = [f"No, that title doesn’t appear in the game history {place}."]
        elif name := notes.get("game_name"):
            runs = [min(g.end_s, hi or g.end_s) - max(g.offset_s, lo or 0)
                    for g in games if g.name.casefold() == name.casefold()]
            place = f"during {where}" if where else f"on {whose}"
            if not runs:
                a.line = [f"Twitch didn’t list {name} {place}."]
            elif len(runs) < 2 and (detail == "compare_runs" or (detail == "second_run" and not where)):
                a.line = [f"Twitch listed {name} only once {place}."]
            elif detail == "compare_runs":
                delta = runs[1] - runs[0]
                if delta:
                    direction = "longer" if delta > 0 else "shorter"
                    a.line = [f"The second stretch of {name} was {_length(abs(delta))} {direction} than the first."]
                else:
                    a.line = [f"The first two stretches of {name} both lasted {_length(runs[0])}."]
            else:
                duration = runs[0] if detail == "first_run" else runs[1] if detail == "second_run" and len(runs) > 1 else sum(runs)
                a.line = [f"Twitch listed {name} for {_length(duration)} {place}."]
        elif detail == "duration":
            spent = dict.fromkeys(titles, 0.0)
            for g in games:
                spent[names[g.name.casefold()]] += min(g.end_s, hi or g.end_s) - max(g.offset_s, lo or 0)
            ran = ", ".join(f"{n} for {_length(t)}" for n, t in sorted(spent.items(), key=lambda x: -x[1]))
            place = f"during {where}" if where else f"on {whose}"
            a.line = [f"Twitch listed {ran} {place}."]
        elif detail == "game_count":
            count = "1 game" if a.total == 1 else f"{a.total} different games"
            place = f"during {where}" if where else f"on {whose}"
            listed = _join(titles[:GAMES_SHOWN] + ([f"{a.total - GAMES_SHOWN} more"] if a.total > GAMES_SHOWN else []))
            a.line = [f"Twitch listed {count} {place} ({listed})."]
        elif detail == "switch_count":
            order = [titles[0]]
            gaps = switches = 0
            for previous, current in zip(games, games[1:]):
                if previous.name.casefold() != current.name.casefold():
                    order.append(names[current.name.casefold()])
                    switches += 1
                    gaps += previous.end_s != current.offset_s
            if not switches:
                a.line = [f"Twitch listed only {titles[0]}, with no category changes."]
            else:
                shown = _capped(order, ", ")
                gap =f", but a gap hides the exact time of {app_mod.plural(gaps, 'change')}" if gaps else ""
                a.line = [f"Twitch listed {app_mod.plural(switches, 'change')} across {len(titles)} games ({shown}){gap}."]
        elif detail == "timeline":
            gap = (games[0].offset_s > (lo or 0) or games[-1].end_s < (hi or end_s)
                   or any(old.end_s != new.offset_s for old, new in zip(games, games[1:])))
            ending = ", with a gap in the history" if gap else ""
            a.line = [f"Twitch listed {listed}{ending}."]
        elif detail == "switch_times":
            changes = []
            seen = {games[0].name.casefold()}
            for previous, current in zip(games, games[1:]):
                key = current.name.casefold()
                if key != previous.name.casefold() and current.offset_s == previous.end_s:
                    back = "back " if key in seen else ""
                    changes.append(f"{back}to {names[key]} at {offset_text(current.offset_s)}")
                seen.add(key)
            if changes:
                a.line = [f"The category changed {_join(changes)}."]
            else:
                a.line = [f"Twitch shows no exact switch time for {where or whose} ({listed})."]
        elif detail == "multiple":
            if any(prev.end_s != curr.offset_s for prev, curr in zip(games, games[1:])):
                a.line = [f"Twitch listed {listed}, with a gap in the history."]
            elif len(names) > 1:
                switches = sum(prev.name.casefold() != curr.name.casefold() for prev, curr in zip(games, games[1:]))
                a.line = [f"Yes, there {'was' if switches == 1 else 'were'} {switches} "
                          f"{'switch' if switches == 1 else 'switches'} between {len(names)} games ({listed})."]
            else:
                a.line = [f"No, Twitch listed only {listed} for {where or whose}."]
        elif where is not None:
            if len(games) == 1 and games[0].offset_s <= lo and hi <= games[0].end_s:
                a.line = [f"Twitch listed {games[0].name} during {where}."]
            else:
                a.line = [f"Twitch listed {listed} during {place_name}."]
        else:
            a.line = [f"Twitch listed {listed} for {whose}."]
    if peak:
        a.line[0] = games_mod.with_peak(a.line[0], peak)


def _capped(items: list[str], sep: str) -> str:
    """Every item, up to ``GAMES_SHOWN``. Past that, the first ones, how many more, and the last one,
    so the game a stream closed on is always named (as the agent's ``final_game_parts``)."""
    if len(items) <= GAMES_SHOWN:
        return sep.join(items)
    return f"{sep.join(items[:GAMES_SHOWN - 1])}{sep}{len(items) - GAMES_SHOWN} more, and finally {items[-1]}"


def _game_clock(seconds: float) -> str:
    """Keep selection edges at the store's microsecond precision."""
    whole, micros = divmod(round(max(0, seconds) * 1_000_000), 1_000_000)
    return offset_text(whole) + (f".{micros:06d}".rstrip("0") if micros else "")


def _length(seconds: float) -> str:
    """How long something lasted: ``offset_text``, or "under a second" for a sliver it would write as 0:00."""
    return "under a second" if 0 < seconds < 1 else offset_text(seconds)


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


def _into(row: dict[str, Any], *, dated: bool = False) -> str:
    where = f"{row['channel']}'s stream"
    if not row["offset"]:
        return f"in {where} on {row['when']}"
    day = " on " + row["when"].split(" at ")[0] if dated else ""
    return f"{row['offset']} into {where}{day}"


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
    a.basis = (
        "Counted every use of the phrase in available chat, including repeats in a message."
        if count and found.occurrences is not None else
        "Searched available chat for the words in order, one match per message."
    )
    if not found.hits:
        a.line = [f"No one mentioned “{q['phrase']}” in {_scope_words(r)}."]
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
        times = {1: "once", 2: "twice"}.get(uses, f"{uses:,} times")
        across = f" across {app_mod.plural(found.total, 'message')}" if uses != found.total else ""
        a.line = [f"Chat said “{q['phrase']}” {times}{across} in {_scope_words(r)}."]
    elif ordinal and ordinal > 1:
        a.line = [f"Message {ordinal} mentioning “{q['phrase']}” came {_into(first, dated=found.streams > 1)}."]
    else:
        a.line = [f"Chat first mentioned “{q['phrase']}” {_into(first, dated=found.streams > 1)}."]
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
        a.line = [f"No messages in {_scope_words(r)} mentioned {words}."]
        _no_hits(a, r, "best", "search")
        return False
    bases = _bases(ctx, {m.stream_id for m in found})
    rows = [_hit_row(m.stream_id, m.channel, m.window_id, m.anchor_at, bases) | {"lines": m.lines} for m in found]
    best = rows[0]
    lead = f"{SCREEN}, but the closest chat match" if caveat else "The closest chat match"
    cross_stream = len({row["stream_id"] for row in rows}) > 1
    a.line = [f"{lead} for “{q['phrase']}” was {_into(best, dated=cross_stream)}."]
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
