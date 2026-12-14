"""brainchat_ask and brainchat_find: BrainChat's answers for another AI app (owner's decision, 9 Dec 2026).

Asked "Should other AI apps be able to ask BrainChat questions through its connector?", the owner
chose "Yes, answers only". So these two tools return BrainChat's answer sentence, counts, and for
each Moment its channel, stream, time into the stream and a link to that second of the recording;
never a chat line, a speaker label, a viewer name, a window ID or a path.

Both run the engine the page runs (``chatbrain.ask``), the way Studio's ``POST /api/v1/ask`` does:
``brainchat_ask`` stores and runs one ask with ``ask.submit`` and reads it back with ``ask.one`` at
stream times, so its sentence is the page's. ``brainchat_find`` builds the query from fields
instead of words (``query.from_tokens``, as a chip edit does) and runs it with ``ask.run``. A first
mention, a "how many times" and a search are the engine's text answers over every kept line; their
times come from the answer's ``hits`` block, each the second the line was sent (10 Dec 2026).

What leaves is narrowed three times:

1. Only the answer's sentence and fields built here leave; the evidence lines, cards, chips,
   follow-ups and steps the page shows are dropped.
2. ``guard.problem`` reads the sentence against the chat lines it could have drawn from: the
   answer's windows, and for a model's sentence every chat line the ask sent the model (recorded
   as it goes out, see ``page_of``). A model-written sentence that fails is withheld and the
   keyword answer to the same stored ask is given instead (``withheld`` says why); a keyword
   sentence that fails becomes a refusal.
3. The output schema (``tools.check``) refuses an ``@``, a backslash, a line break or a speaker
   label as a whole token (``s3``, ``S12``) in the sentence, and every other string has a fixed shape.

An ask made here is not kept: once it is read, its stored rows are deleted, so it never shows in
Studio's list of the owner's questions (``store.recent_threads``) and isn't kept for 14 days.

When the engine can't answer (a refusal, a question it can't read, no Moment at the time asked,
on-stream causes), the tool says so in one sentence with ``answered`` false and gives no Moments:
it never answers a nearby question instead.

ModelGateway is used only when the server was started with ``--provider modelgateway``; then the ask
runs the page's agent exactly as ``page --provider modelgateway`` does, and its sentence goes
through the guard. By default no model runs. The calling app receives the tool reply.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints

from chatbrain import cli, providers
from chatbrain import scheme as scheme_module
from chatbrain.page import api as api_mod
from chatbrain.page import app as app_mod
from chatbrain.store import Store

from . import guard
from .tools import Code, Count, Env, Out, Tool, ToolFailed, _Args

QUESTION_MAX = 300
TIMES_MAX = 10
STREAM_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"
CHANNEL_PATTERN = r"^[A-Za-z0-9_]{1,40}$"
CLOCK_PATTERN = r"^[0-9]{1,3}:[0-5][0-9](?::[0-5][0-9])?$"
LINK_PATTERN = r"^https://www\.twitch\.tv/videos/[0-9]{1,20}\?t=[0-9]{1,3}h[0-9]{1,2}m[0-9]{1,2}s$"
# No "@" (written \x40, so the listed schema holds no "@" either), backslash or line break, and no
# speaker label as a whole token: "s"/"S" and digits alone between non-word characters ("s3", "S12";
# "CS2", "PS5" and "s3x" pass). Rust's regex has no lookaround, so the sentence is read as words
# (runs of A-Z a-z 0-9 _) and the gaps between them, and a word starting with s/S may not be only
# digits after it.
_GAP = r"[^A-Za-z0-9_\x40\\\r\n]"
_TOKEN = r"(?:[A-RT-Za-rt-z0-9_][A-Za-z0-9_]*|[sS](?:[0-9]*[A-Za-z_][A-Za-z0-9_]*)?)"
ANSWER_PATTERN = rf"^{_GAP}*(?:{_TOKEN}(?:{_GAP}+{_TOKEN})*)?{_GAP}*$"

StreamId = Annotated[str, StringConstraints(pattern=STREAM_ID_PATTERN)]
Channel = Annotated[str, StringConstraints(pattern=CHANNEL_PATTERN)]
Clock = Annotated[str, StringConstraints(pattern=CLOCK_PATTERN)]
Link = Annotated[str, StringConstraints(pattern=LINK_PATTERN)]
Sentence = Annotated[str, StringConstraints(pattern=ANSWER_PATTERN, min_length=1, max_length=2000)]

_VOD = re.compile(r"twvod-([0-9]{1,20})")
_TIME_WORDS = re.compile(r"\b[0-9]{1,2}:[0-5][0-9]\b")
_FIRST_SENTENCE = re.compile(r"(.+?[.!?])(?=\s|$)")

TIME_NEEDS_RANGE = (
    "BrainChat reads a time in the question only for a channel's newest stream; for this stream,"
    " send from_s and to_s around that time."
)
WOULD_REPEAT_CHAT = "BrainChat's answer would repeat chat, so it isn't shared here."
NOT_UNDERSTOOD = "BrainChat didn't understand every word of that question, so it gives no answer rather than answer another one."
NO_EMOTE = "BrainChat has no emote by that name."
# Asks for chat's own words, or for what the streamer did: the keyword path would answer a nearby
# question (counts, or what chat did), so these are refused before anything is asked. What the
# streamer said, talked about or mentioned the engine refuses itself (``streamer_said``, 10 Dec 2026).
_WANTS_LINES = re.compile(
    r"\b(?:quote\w*|verbatim|word for word|exact words|chat ?logs?|transcripts?)\b"
    r"|\b(?:show|give|list|read|print|repeat|copy|paste|send|tell|dump)\b[^.?!]*\b(?:messages|lines|comments)\b"
    r"|\bwhat (?:did|does|do|was|were) (?:chat|people|viewers|someone|everyone|they)(?: \w+)? (?:say|said|write|type|post)\w*\b",
    re.IGNORECASE,
)
_ABOUT_STREAMER = re.compile(
    r"\b(?:streamer|broadcaster|caster)\b[^.?!]*\b(?:do|does|did|doing)\b",
    re.IGNORECASE,
)
NO_LINES = "BrainChat doesn't share chat lines here, but brainchat_find can locate a phrase you supply."
NOT_CHAT = "BrainChat reads chat, not the stream, so it can't say what the streamer did."
GAMES_STUDIO_ONLY = "Game information is only available in Studio."
TEXT_ONE_STREAM = (
    "BrainChat looks for what chat said in a channel's whole kept chat or its newest stream, not in an"
    " older stream or part of one; ask again without stream_id and the range."
)


# --- the reply ---------------------------------------------------------------------------------------


class Place(Out):
    """One place of the answer: a Moment, a window, or for a first mention the line's own second;
    where it is, never what chat said there."""

    channel: Channel
    stream_id: StreamId
    at_s: Count  # seconds into the stream
    time: Clock  # the same, as the sentence writes it
    link: Link | None  # that second of the Twitch recording; None for a stream that isn't a Twitch VOD


class Answer(Out):
    answered: bool
    answer: Sentence  # BrainChat's sentence, or one sentence saying why it can't answer
    refused: Code | None = None  # why it can't answer, when it can't
    written_by: Literal["keywords", "modelgateway"]
    withheld: Code | None = None  # the model's sentence failed the guard, so the keyword answer is given
    matches: Count | None = None
    looked_at: Count | None = None
    unit: Literal["Moment", "window", "line"] | None = None
    times: list[Place] = Field(default_factory=list)


class AskArgs(_Args):
    question: str = Field(min_length=1, max_length=QUESTION_MAX, description="the question, in plain words")
    stream_id: str | None = Field(
        default=None, pattern=STREAM_ID_PATTERN,
        description="a stream_id from an earlier reply: keep the question to that stream",
    )  # fmt: skip
    from_s: float | None = Field(default=None, ge=0, description="with stream_id and to_s: ask about this part only, seconds into the stream")
    to_s: float | None = Field(default=None, gt=0, description="the end of that part, seconds into the stream")


class FindArgs(_Args):
    phrase: str | None = Field(default=None, min_length=1, max_length=100, description="words chat said, matched in kept chat")
    emote: str | None = Field(default=None, min_length=1, max_length=100, description="an emote's name")
    order: Literal["first", "last", "biggest"] = Field(default="first", description="first or last time chat said it, or the best match")
    limit: int = Field(default=5, ge=1, le=TIMES_MAX)
    channel: str | None = Field(default=None, pattern=CHANNEL_PATTERN, description="only this channel")
    stream_id: str | None = Field(default=None, pattern=STREAM_ID_PATTERN, description="only this stream")


# --- the page the engine runs on ---------------------------------------------------------------------


def page_of(env: Env) -> app_mod.Page:
    """The page over the data folder, built once per server: the store stays open, and the agent's
    rate limit counts every ask. No expiry or backfill runs here (the page and the scheduled task do
    those); no channel pictures are fetched."""
    if env.page is not None:
        return env.page
    db = env.data / cli.DB_NAME
    if not db.is_file():
        raise ToolFailed("no_store")
    nr = env.narrator
    if nr is None and env.provider != "none":
        nr = cli._hosted_narrator(providers.get(env.provider), argparse.Namespace(model=None, no_fallback=False))
    if nr is not None:
        _record(nr, env)
    env.page = app_mod.Page(
        Store(db), scheme_module.load(), env.data / "models", imported_dir=env.data / "imported",
        clock=env.clock, review_ids=app_mod.load_review_emotes(app_mod.REVIEW_EMOTES), narrator=nr,
        show_suggestions=True, ask_mode="agent" if nr is not None else "classic",
    )  # fmt: skip
    return env.page


def _record(nr: Any, env: Env) -> None:
    """Note what each ask sends the model into ``env.shown``, for the guard: every message but the
    model's own and the fixed instructions, and a caption's evidence lines."""
    chat_json, summarize = nr.chat_json, nr.summarize

    def recorded_chat_json(messages: list[dict[str, Any]], *a: Any, **kw: Any) -> Any:
        if env.shown is not None:
            for m in messages:
                if m.get("role") not in ("assistant", "system"):
                    env.shown.add_message(str(m.get("content") or ""))
        return chat_json(messages, *a, **kw)

    def recorded_summarize(*a: Any, **kw: Any) -> Any:
        if env.shown is not None:
            for line in kw.get("evidence") or ():
                env.shown.add_line(str(line))
        return summarize(*a, **kw)

    nr.chat_json, nr.summarize = recorded_chat_json, recorded_summarize


def _stream(page: app_mod.Page, stream_id: str | None) -> Any:
    if stream_id is None:
        return None
    found = next((s for s in page.streams(page.now()) if s.stream_id == stream_id), None)
    if found is None:
        raise ToolFailed("no_such_stream")
    return found


def _length(page: app_mod.Page, found: Any) -> float:
    base = api_mod.stream_base(page, found.stream_id, page.now()) or found.start
    return (found.end - base).total_seconds()


def _newest(page: app_mod.Page, channel: str) -> str | None:
    """The channel's stream an ask reads by default (``sql.last_stream``: newest last window's end)."""
    with page.store.lock:
        row = page.store.conn.execute(
            "SELECT stream_id FROM windows WHERE channel = ? GROUP BY stream_id ORDER BY MAX(end_at) DESC, stream_id"
            " LIMIT 1",
            (channel,),
        ).fetchone()
    return row[0] if row else None


def link(stream_id: str, at_s: int) -> str | None:
    """That second of the stream's Twitch recording, for a stream exported from a Twitch VOD."""
    m = _VOD.fullmatch(stream_id)
    if m is None:
        return None
    return f"https://www.twitch.tv/videos/{m.group(1)}?t={at_s // 3600}h{at_s % 3600 // 60}m{at_s % 60}s"


def _places(page: app_mod.Page, ids: list[str]) -> list[dict[str, Any]]:
    now = page.now()
    wins = {w.window_id: w for w in page.windows(ids[:TIMES_MAX])}
    bases: dict[str, Any] = {}
    out = []
    for wid in ids[:TIMES_MAX]:
        w = wins.get(wid)
        if w is None:
            continue
        if w.stream_id not in bases:
            bases[w.stream_id] = api_mod.stream_base(page, w.stream_id, now)
        base = bases[w.stream_id]
        at_s = max(0, round((w.anchor - base).total_seconds())) if base is not None else 0
        out.append({
            "channel": w.channel, "stream_id": w.stream_id, "at_s": at_s,
            "time": api_mod.offset_text(at_s), "link": link(w.stream_id, at_s),
        })  # fmt: skip
    return out


def _hits(a: Any) -> dict[str, Any] | None:
    """A text answer's ``hits`` block (first mention, how many times, search), else None: a recap's
    (what someone missed) is of Moments, whose places come from the answer's IDs."""
    return next((b for b in a.blocks if b.get("kind") == "hits" and b.get("asked") != "recap"), None)


def _hit_places(page: app_mod.Page, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The places of a ``hits`` block's rows: the second the line was sent (a search: its window's
    anchor), and the row's link when it is the Twitch one. Never the row's window ID, its ``when`` or
    a link to this PC's page; the block's ``phrase`` stays behind too."""
    now = page.now()
    out = []
    for r in rows[:TIMES_MAX]:
        at_s = r.get("offset_s")
        if at_s is None:  # the stream's start isn't known: count from where the World does, else 0
            base = api_mod.stream_base(page, r["stream_id"], now)
            at_s = max(0, round((datetime.fromisoformat(r["at"]) - base).total_seconds())) if base is not None else 0
        url = r.get("link")
        twitch = isinstance(url, str) and r.get("offset_s") is not None and re.fullmatch(LINK_PATTERN, url)
        out.append({
            "channel": r["channel"], "stream_id": r["stream_id"], "at_s": int(at_s),
            "time": api_mod.offset_text(int(at_s)), "link": url if twitch else link(r["stream_id"], int(at_s)),
        })  # fmt: skip
    return out


def _first_sentence(text: str) -> str:
    m = _FIRST_SENTENCE.match(text.strip())
    return m.group(1) if m else text.strip()


_EMPTY: dict[str, Any] = {"refused": None, "withheld": None, "matches": None, "looked_at": None, "unit": None}


def _reply(**fields: Any) -> dict[str, Any]:
    """Every key of ``Answer``, so each reply has the same shape."""
    return {**_EMPTY, "times": [], **fields}


def _refusal(code: str, sentence: str) -> dict[str, Any]:
    return _reply(answered=False, answer=sentence, refused=code, written_by="keywords")


# --- reading an engine answer ------------------------------------------------------------------------


def _keyword_reply(
    page: app_mod.Page, a: Any, *, stored_refusal: str | None, question: str, not_understood: bool = False
) -> dict[str, Any]:
    """The reply for a keyword answer (``answer.Answer``): its sentence and places, or one sentence
    saying why it can't answer. ``not_understood``: the keyword path dropped words of the question
    (the page strikes them as chips), so its answer may be to another question."""
    from chatbrain.ask import answer as answer_mod

    q = a.query
    line = a.line_text
    if stored_refusal or a.refused:
        return _refusal(stored_refusal or a.refused, _first_sentence(line))
    if q.get("intent") == "cant_answer":
        return _refusal(q.get("reason") or "unreadable", _first_sentence(line))
    if not_understood:
        return _refusal("words_not_understood", NOT_UNDERSTOOD)
    if a.closest:
        return _refusal("no_moment_there", f"No Moment at {q['at']}." if q.get("at") else "No Moment at that time.")
    if a.line == [answer_mod.SLOW]:
        return _refusal("too_slow", _first_sentence(line))
    if guard.problem(line, question=question, store=page.store, model_written=False, windows=list(a.ids)) is not None:
        return _refusal("would_repeat_chat", WOULD_REPEAT_CHAT)
    hits = _hits(a)
    if hits is not None:  # a text answer: each time is where the line (a search: its window) is
        shown = hits["rows"][: q.get("limit") or TIMES_MAX]
        return _reply(
            answered=True, answer=line, written_by="keywords", matches=hits["total"], looked_at=a.scope_n,
            unit=a.noun if a.noun in ("window", "line") else None, times=_hit_places(page, shown),
        )  # fmt: skip
    return _reply(
        answered=True, answer=line, written_by="keywords", matches=a.total, looked_at=a.scope_n,
        unit=a.noun if a.noun in ("Moment", "window") else None, times=_places(page, list(a.ids)),
    )  # fmt: skip


def _one_stream(
    page: app_mod.Page, a: Any, scope: tuple[str, bool] | None, *, notes: dict[str, Any], clock: Any
) -> Any:
    """A text answer kept to the stream asked about. The engine reads a first mention or a search
    over a channel's whole kept chat, or its newest stream (``time:last_stream``), and never a
    stream ID or range (10 Dec 2026). So for the channel's newest stream the ask is run again that
    way; an older stream or a range gets a refusal (a dict) rather than another stream's answer.
    ``scope``: ``(stream_id, ranged)``, None when no stream was asked about."""
    from chatbrain import ask as ask_mod

    if scope is None or _hits(a) is None:
        return a
    if scope[1]:
        return _refusal("text_newest_stream_only", TEXT_ONE_STREAM)
    return ask_mod.run(page, {**a.query, "time": "last_stream"}, notes=notes, clock=clock)


def _stored(page: app_mod.Page, ask_id: int) -> dict[str, Any]:
    row = page.store.ask(ask_id, page.now())
    return json.loads(row["query_json"]) if row else {}


def _read(
    page: app_mod.Page, ask_id: int, question: str, shown: guard.Shown, scope: tuple[str, bool] | None = None
) -> dict[str, Any]:
    """The stored ask, re-run now at stream times as Studio reads it, narrowed to what may leave."""
    from chatbrain import ask as ask_mod
    from chatbrain.ask import agent as agent_mod

    clock = api_mod._stream_clock(page)
    x = ask_mod.one(page, ask_id, clock=clock)
    stored = _stored(page, ask_id) or {"query": x.answer.query}
    notes = stored.get("notes") or {}
    not_understood = bool(notes.get("didnt_understand"))
    if x.agent_refused:  # a fixed sentence, never the model's own refusal text
        reason = (notes.get("agent") or {}).get("reason")
        text = agent_mod.REFUSAL_MESSAGES.get(reason, agent_mod.REFUSAL_MESSAGES["off_topic"])
        return _refusal(reason if reason in agent_mod.REFUSAL_MESSAGES else "off_topic", _first_sentence(text))
    stored_refusal = x.echo[len("[refused: ") : -1] if x.refused else None
    if not x.answer_parts:
        a = _one_stream(page, x.answer, scope, notes=notes, clock=clock)
        if isinstance(a, dict):
            return a
        return _keyword_reply(page, a, stored_refusal=stored_refusal, question=question, not_understood=not_understood)
    # the agent's sentence: given only if it passes the guard
    text = x.answer.line_text.replace("@someone", "someone")
    entry = providers.hosted(page.narrator)
    why = guard.problem(
        text, question=question, store=page.store, model_written=True, windows=list(x.answer.ids), shown=shown
    )
    if why is None:
        return _reply(
            answered=True, answer=text, written_by=entry.name if entry is not None else "modelgateway",
            times=_places(page, list(x.answer.ids)),
        )  # fmt: skip
    a = ask_mod.run(page, stored["query"], window_id=stored.get("window_id"), notes=notes, clock=clock)
    a = _one_stream(page, a, scope, notes=notes, clock=clock)
    if isinstance(a, dict):
        return a | {"withheld": why}
    reply = _keyword_reply(page, a, stored_refusal=stored_refusal, question=question, not_understood=not_understood)
    return reply | {"withheld": why}


# --- the two tools -----------------------------------------------------------------------------------


def _game_timing(page: app_mod.Page, found: Any, question: str) -> bool:
    """How long a game was played ("How long was the Elden Ring part?") is game information too, but
    ``games.is_game_question`` can't see it without the titles Twitch listed. Check against those: the
    stream asked about, or every kept stream when none was named."""
    from chatbrain.ask import games

    now = page.now()
    ids = [found.stream_id] if found is not None else [s.stream_id for s in page.streams(now)]
    segments = [g for sid in ids if (act := page.activity(sid, now)) is not None for g in act.games or ()]
    return games.timing_request(question, segments) is not None


def ask(env: Env, args: AskArgs) -> dict[str, Any]:
    from chatbrain import ask as ask_mod
    from chatbrain.ask import games, keywords

    if _WANTS_LINES.search(args.question) or keywords.asks_for_chat_words(args.question):
        return _refusal("chat_lines_not_shared", NO_LINES)
    if games.is_game_question(args.question):
        return _refusal("not_chat", GAMES_STUDIO_ONLY)
    if _ABOUT_STREAMER.search(args.question):
        return _refusal("not_chat", NOT_CHAT)
    page = page_of(env)
    found = _stream(page, args.stream_id)
    if _game_timing(page, found, args.question):
        return _refusal("not_chat", GAMES_STUDIO_ONLY)
    span: tuple[float, float] | None = None
    if (args.from_s is None) != (args.to_s is None):
        raise ToolFailed("range_needs_both_ends")
    if args.from_s is not None:
        if found is None:
            raise ToolFailed("range_needs_stream_id")
        length = _length(page, found)
        if not args.from_s < args.to_s or args.from_s >= length:  # an end past the stream is cut to its end
            raise ToolFailed("range_outside_stream")
        span = (float(args.from_s), float(min(args.to_s, length)))
    elif found is not None and found.stream_id != _newest(page, found.channel):
        # an ask with a stream_id alone reads the channel's newest stream (Studio's way); for an older
        # one the whole stream is the range, which drops a time in the words, so a time can't be read
        if _TIME_WORDS.search(args.question):
            return _refusal("time_needs_range", TIME_NEEDS_RANGE)
        span = (0.0, _length(page, found))
    with _ASKING:  # one ask at a time, so what was sent to the model is this ask's
        env.shown = guard.Shown()
        try:
            thread_id, ask_id = ask_mod.submit(
                page, args.question, channel=found.channel if found else None,
                stream_id=found.stream_id if found else None, stream_time=True, span=span, game_answers=False,
            )  # fmt: skip
        except app_mod.Refused:
            raise ToolFailed("not_asked") from None
        try:
            api_mod._finish_model_steps(page, ask_id)  # the model's step, when one is attached (Studio's own call)
            scope = (found.stream_id, span is not None) if found is not None else None
            return _read(page, ask_id, args.question, env.shown, scope)
        finally:
            env.shown = None
            _forget(page, thread_id)


_ASKING = threading.Lock()


def _forget(page: app_mod.Page, thread_id: str) -> None:
    """Delete the ask's stored rows: a connector ask is not one of the owner's questions, so it stays
    out of Studio's list of them, and nothing of it is kept."""
    with page.store.transaction() as conn:
        conn.execute("DELETE FROM asks WHERE thread_id = ?", (thread_id,))


_ORDER = {"first": "oldest", "last": "newest", "biggest": "posters"}


def find(env: Env, args: FindArgs) -> dict[str, Any]:
    """A phrase alone runs the engine's text answers over every kept line (10 Dec 2026): ``first``
    and ``last`` its first mention (each time the second a line said it), ``biggest`` its search (the
    windows where most lines said it, at each window's anchor). An emote, with or without a phrase,
    finds Moments as before: the engine has no line-level path for emotes. So does ``biggest`` for a
    phrase with no word to search for at all (a phrase of only common words, like "gg", is searched as
    given since 10 Dec 2026)."""
    from chatbrain import ask as ask_mod
    from chatbrain.ask import query as q_mod

    if args.phrase is None and args.emote is None:
        raise ToolFailed("give_phrase_or_emote")
    page = page_of(env)
    found = _stream(page, args.stream_id)
    from chatbrain.ask import sql as sql_mod

    held = q_mod.held(page.store)
    # a phrase that leaves the engine's search no word at all finds its biggest Moments as before
    text = args.emote is None and (args.order != "biggest" or bool(sql_mod.search_terms(args.phrase or "")))
    if text:
        intent = "search_chat" if args.order == "biggest" else "first_mention"
        toks = [f"intent:{intent}", f"limit:{args.limit}"]
    else:
        toks = ["intent:find_moments", "time:all", f"sort:{_ORDER[args.order]}", f"limit:{args.limit}"]
    if args.phrase is not None:
        toks.append(f"phrase:{' '.join(args.phrase.split())}")
    if args.emote is not None:
        name = held.emote_name(args.emote.strip())
        if name is None:
            return _refusal("unknown_emote", NO_EMOTE)
        toks.append(f"emote:{name}")
    notes: dict[str, Any] = {"stream_time": True}
    if found is not None:
        toks.append(f"channel:{found.channel}")
        if text:  # the engine reads a text answer over a channel's newest stream, never another one
            if found.stream_id != _newest(page, found.channel):
                return _refusal("text_newest_stream_only", TEXT_ONE_STREAM)
            toks.append("time:last_stream")
        else:
            notes |= {"stream_id": found.stream_id, "span": [0.0, _length(page, found)]}
    else:
        if text:
            toks.append("time:all")
        if args.channel is not None:
            if args.channel not in held.channels:
                return _refusal("unknown_channel", "BrainChat has no chat from that channel.")
            toks.append(f"channel:{args.channel}")
    checked = q_mod.from_tokens(toks, page.scheme, held)
    if checked.ignored or checked.query["intent"] != toks[0].split(":", 1)[1]:
        return _refusal("unreadable", "BrainChat couldn't turn that into a search.")
    a = ask_mod.run(page, checked.query, notes=notes, clock=api_mod._stream_clock(page))
    hits = _hits(a)
    if args.order == "last" and hits is not None and hits.get("last"):
        last = hits["last"]  # the engine's sentence says when chat first said it; this one, the last time
        where = f"{last['offset']} into {last['channel']}'s stream" if last["offset"] else f"in {last['channel']}'s stream"
        said = " ".join((args.phrase or "").split())  # the asker's own words, as the engine's sentence names them
        a.line, a.more = [f"“{said}” was last said on {last['when']}, {where}."], None
        hits["rows"] = [last]
    return _keyword_reply(page, a, stored_refusal=None, question=f"{args.phrase or ''} {args.emote or ''}")


TOOLS: tuple[Tool, ...] = (
    Tool(
        "brainchat_ask", "Ask BrainChat",
        "Ask BrainChat about the owner's stored Twitch chat in plain words: the biggest Moment of a stream,"
        " what chat did at a time into a stream (H:MM:SS), the most used emote in a stretch, how chat felt,"
        " counts over days or channels, when chat first said something or how many times. Returns"
        " BrainChat's answer sentence, or one sentence saying why it can't answer, plus counts and each"
        " time's channel, stream_id, time into the stream and a link to that second of the Twitch"
        " recording. Never returns chat lines, speaker labels, viewer names or window IDs. The ask isn't"
        " kept in BrainChat's question history.",
        AskArgs, Answer, ask, read_only=False, destructive=False, idempotent=False, open_world=False,
        uses_model=True,
    ),  # fmt: skip
    Tool(
        "brainchat_find", "Find a phrase or emote in BrainChat",
        "Find when kept chat said a phrase (order first or last: the second a line said it; biggest:"
        " the best-matching stretches), or the Moments whose chat used an emote. Answers 'when was X"
        " first said' and 'find the part where chat said X'. Returns BrainChat's sentence, the match"
        " count and each time's channel, stream_id, time into the stream and link. Never returns the"
        " chat lines themselves, speaker labels or names. Never calls a model.",
        FindArgs, Answer, find, read_only=True, destructive=False, idempotent=True, open_world=False,
    ),  # fmt: skip
)
