"""Asking about chat on the page: the keyword path (Task 10b) and the local model steps (10c).

A typed question goes through ``keywords.parse`` (the refusal pre-check first), then
``query.check``, then ``answer.run`` over the read-only connection in ``sql``. The page stores
one ``asks`` row per question: the typed text (or ``[refused: <reason>]``, never the text of
a refused question), the checked query, its follow-up kind and the result window IDs. Numbers
are never stored: a thread re-runs every stored query when it is shown.

An ask expires at the earlier of 14 days after it was asked and the earliest text expiry among
its result windows whose text still shows (``expiry.run`` deletes due rows; the thread hides
them before that). A query with a quoted ``phrase`` stores chat text in its question, so its
ask also expires by the earliest text expiry of every window whose kept text holds that phrase,
whatever the query's scope or result cap. Threads are named by a random 16-hex ID; the URL
holds only that.

The keyword path answers and stores every ask at once. With a local model (``page.narrator``),
``model.start`` marks a typed ask as waiting on step 1 and ``model.after_edit`` a chip edit on its
caption; the page script then runs the steps (``model.advance``), which may rewrite the stored ask.
``asks.summary`` holds a checked caption, under the same expiry as its ask.

The log line for an ask names its intent, the validator's fixed codes, the result count and the
time taken, never the question.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Callable

from ..export_format import iso, parse_dt
from ..page.app import Refused
from . import keywords, model
from . import query as q_mod
from . import sql as sql_mod
from .answer import BANNER, PER_WINDOW, REFUSALS, Answer, Step, moment_scope, ms_of, run

__all__ = ["BANNER", "Answer", "Asked", "Step", "edit", "history", "model", "one", "run", "submit", "thread"]

# The keyword steps' stored times (F3): ``notes["ms"]`` names each step that ran when the ask was
# asked ("words": matching words or taking the edited chips, "run": reading the shown answers) and,
# once a model step ran, "read" and "caption". A thread shows these; it never times a re-run.
_KEYWORD_MS = ("words", "run")


def _ms_since(t: float) -> int:
    return round((time.monotonic() - t) * 1000)

QUESTION_MAX = 300
TOKENS_MAX = 60
TOKEN_MAX = 160
WINDOW_ID_MAX = 200
ASK_DAYS = 14
THREAD_ID = re.compile(r"[0-9a-f]{16}")
_NOT_A_CHIP = ("intent:", "follow_up:", "reason:")

log = logging.getLogger("chatbrain.ask")


@dataclass
class Asked:
    """One ask in a thread, re-run now."""

    id: int
    thread_id: str
    echo: str  # the stored question, "[refused: …]", or what a chip edit changed
    answer: Answer
    refused: bool = False
    tokens: list[str] = field(default_factory=list)  # the query as tokens (the chip row posts them)
    addable: list[tuple[str, list[tuple[str, str]]]] = field(default_factory=list)  # chip menu: group -> (token, text)
    # the local model's parts (``model.view``)
    pending: str | None = None  # the step the page script still posts: "read" or "caption"
    waiting: str | None = None  # the waiting line, e.g. "Reading question · waking the local model…"
    stopped_text: str | None = None  # the waiting line after Stop
    slow: str | None = None  # the CPU line while a step waits
    skeleton: bool = False  # a caption slot waits for step 2
    refined: bool = False  # step 1 swapped the chips
    caption: list[Any] = field(default_factory=list)  # text and (n, window_id) citations
    no_caption: str | None = None  # why there is no caption, when one was wanted
    provider: str = "ollama"  # "none", "ollama", or a hosted provider's name (``providers``)
    provider_label: str | None = None  # the hosted provider's label, e.g. "ModelGateway"; None for local
    answer_parts: list[Any] = field(default_factory=list)  # agent answer text & (n, window_id) citations
    answer_model: str | None = None  # the model recorded on this answer, independent of later routing
    agent_refused: bool = False  # True when the agent refused off-topic / abuse / rate-limit
    agent_follow_ups: list[str] = field(default_factory=list)  # natural-language follow-up questions


def valid_thread(thread_id: str | None) -> bool:
    return thread_id is not None and THREAD_ID.fullmatch(thread_id) is not None


def ask_expires(page: Any, ids: list[str], created: Any, now: Any | None = None,
                query: dict[str, Any] | None = None) -> Any:  # fmt: skip
    """When an ask expires (B26): 14 days after it was asked, or the earliest text expiry among its
    result windows whose text still shows (at ``now``, default ``created``), if that is sooner.

    With a ``phrase`` in ``query``, also the earliest text expiry of every window whose kept text
    holds the phrase (the result IDs are capped; the phrase is chat text of each of them)."""
    now = created if now is None else now
    out = created + timedelta(days=ASK_DAYS)
    for w in page.windows(ids):
        if w.visible(now):
            out = min(out, w.expires)
    phrase = (query or {}).get("phrase")
    if phrase:
        out = min(out, _phrase_expires(page, phrase, now, out, (query or {}).get("intent")))
    return out


_PHRASE_EXPIRES = (
    "SELECT MIN(w.text_expires_at) FROM windows w WHERE w.text_state = 'present' AND w.text_expires_at > ?"
    " AND EXISTS (SELECT 1 FROM messages m WHERE m.window_id = w.window_id AND lower(m.text) LIKE ? ESCAPE '!')"
)
_TEXT_EXPIRES = "SELECT MIN(text_expires_at) FROM windows WHERE text_state = 'present' AND text_expires_at > ?"


def _phrase_expires(page: Any, phrase: str, now: Any, default: Any, intent: str | None = None) -> Any:
    """The earliest text expiry among windows whose kept text holds ``phrase`` (``default`` if none).

    A text answer (``first_mention``, ``search_chat``) finds its lines through the text index, so the
    same index finds the windows here; any other phrase is read as a substring. Read like an answer (B14). If that read is too slow or refused, the earliest text expiry of any
    window with text is used instead: sooner, never later, than the phrase's own."""
    now_s = iso(now)
    with sql_mod.readonly(page.store.path) as ro:
        try:
            match = sql_mod.text_match(intent, phrase) if intent in q_mod.TEXT_INTENTS else None
            if match is not None:
                found = sql_mod.matched_text_expires(ro, match, now)
                row = (found,)
            else:
                row = ro.one(_PHRASE_EXPIRES, [now_s, sql_mod.like_pattern(phrase)])
        except (sql_mod.TooSlow, sql_mod.Denied):
            try:
                row = ro.one(_TEXT_EXPIRES, [now_s])
            except (sql_mod.TooSlow, sql_mod.Denied):
                return now  # can't tell: expire at once rather than outlive the text
    return parse_dt(row[0], "text_expires_at") if row and row[0] else default


def _store(page: Any, *, thread_id: str, now: Any, question: str | None, query: dict[str, Any],
           window_id: str | None, notes: dict[str, Any], ids: list[str]) -> int:  # fmt: skip
    stored = {"query": query, "window_id": window_id, "notes": notes}
    return page.store.add_ask(
        thread_id=thread_id,
        created_at=now,
        expires_at=ask_expires(page, ids, now, query=query),
        question=question,
        query_json=json.dumps(stored, ensure_ascii=False, sort_keys=True),
        follow_up=query["follow_up"],
        result_window_ids=ids,
    )


def _resolve_scope(
    page: Any, now: Any, q: dict[str, Any], refinement: str | None,
    *, channel: str | None, stream_id: str | None, window_id: str | None, span: tuple[float, float] | None,
    last_notes: dict[str, Any], previous_ids: list[str],
) -> dict[str, Any]:
    """Choose the channel before resolving stream-relative times. A new screen selection
    supersedes the thread, but a scope-only follow-up may name a different channel."""
    notes: dict[str, Any] = {}
    moment = page.window(window_id) if window_id is not None else None
    if moment:
        channel, stream_id = moment.channel, moment.stream_id
    if len(q["channel"]) > 1:
        return notes  # an explicit comparison has no single stream
    if stream_id and not channel:
        channel = next((s.channel for s in page.streams(now) if s.stream_id == stream_id), None)
    named = q["channel"][0] if q["channel"] else None
    if named and channel and named != channel:
        stream_id, span, moment = None, None, None
    channel = named or channel
    if channel:
        notes["stream_channel"] = channel

    if refinement in ("subject", "ordinal", "biggest", "next") and not span and last_notes.get("span"):
        if last_notes.get("stream_channel") == channel and stream_id in (None, last_notes.get("stream_id")):
            stream_id, span = last_notes.get("stream_id"), tuple(last_notes["span"])
    last_hour = refinement == "last_hour" or (
        refinement in ("channel", "subject", "ordinal", "biggest", "next") and last_notes.get("last_hour")
    )
    if moment and refinement != "before" and not last_hour:
        return moment_scope(page, moment, now)
    first = page.window(previous_ids[0]) if refinement == "before" and previous_ids and not span else None
    if first and (not channel or first.channel == channel):
        stream_id = first.stream_id
    if last_hour or refinement == "before" or (channel and not stream_id):
        stream = next((s for s in page.streams(now) if (s.stream_id == stream_id if stream_id
                                                       else not channel or s.channel == channel)), None)
        if stream:
            stream_id = stream.stream_id
            notes["stream_channel"] = stream.channel
            if last_hour or refinement == "before":
                act = page.counts(stream_id, now)[1]
                base = act.started_at if act else stream.start
                if last_hour:
                    end = (stream.end - base).total_seconds()
                    span = (max(0.0, end - 3600), end)
                    notes["last_hour"] = True
                else:
                    # Earlier than a selection, or earlier than the first result shown.
                    edge = span[0] if span else (
                        (first.start - base).total_seconds() if first and first.stream_id == stream_id else 0
                    )
                    if edge <= 0:
                        notes["no_earlier"] = True
                    else:
                        span = (0.0, edge)
        elif refinement == "before" or last_hour:
            notes["no_earlier"] = True
    if stream_id and len(stream_id) <= 128:
        notes["stream_id"] = stream_id
        if span is not None:
            notes["span"] = list(span)
    return notes


def submit(
    page: Any,
    question: Any,
    *,
    thread_id: str | None = None,
    window_id: str | None = None,
    channel: str | None = None,
    stream_id: str | None = None,
    stream_time: bool = False,
    tagged_emotes: Sequence[str] | None = None,
    span: tuple[float, float] | None = None,
    show_moment_games: bool = False,
    game_answers: bool = True,
) -> tuple[str, int]:
    """Parse, check, run and store one typed question; returns ``(thread_id, ask_id)``.

    ``channel`` (the stream a caller has on screen; the JSON route sets it) keeps a question that
    names no channel to that one, as if it had named it. A question that names one keeps its own.

    ``span`` (seconds into ``stream_id``, which the caller checked) asks about that part of the
    stream alone, over any time in the question; a follow-up that sends the thread alone keeps it.

    ``game_answers`` False: the caller may not give game information (answers-only MCP, whose own
    gate refuses game questions), so "how long was the <game> part" is not read as one."""
    started = time.monotonic()
    if not isinstance(question, str) or len(question) > QUESTION_MAX:
        raise Refused(400, f"Not asked: a question is at most {QUESTION_MAX} characters.")
    text = " ".join(question.split())
    if not text:
        raise Refused(400, "Not asked: type a question first.")
    if thread_id is not None and not valid_thread(thread_id):
        raise Refused(400, "Not asked: that thread link is broken.")
    if window_id is not None and (len(window_id) > WINDOW_ID_MAX or not page.exists(window_id)):
        raise Refused(404, "No such window.")
    now = page.now()
    held = q_mod.held(page.store)
    earlier = page.store.asks_in_thread(thread_id, now) if thread_id else []
    last = earlier[-1] if earlier else None
    prior = json.loads(last["query_json"]) if last else {}
    previous = prior.get("query")
    last_notes = prior.get("notes") or {}
    previous_ids = json.loads(last["result_window_ids_json"]) if last else []
    if last is not None and stream_id is None and window_id is None:
        # a follow-up stays on the stream its thread was asked from (a suggestion button sends the
        # thread alone)
        if isinstance(last_notes.get("stream_id"), str):
            stream_id = last_notes["stream_id"]
        if channel is None and isinstance(last_notes.get("stream_channel"), str):
            channel = last_notes["stream_channel"]
        if span is None and isinstance(last_notes.get("span"), list):
            span = (last_notes["span"][0], last_notes["span"][1])
        if last_notes.get("moment_id"):
            window_id = last_notes["moment_id"]

    agent_mode = getattr(page, "ask_mode", "classic") == "agent" and page.narrator is not None
    if agent_mode:
        from . import agent as agent_mod

        hard_ref = keywords.refusal(text)
        if hard_ref in ("identity", "outbound", "as_streamer"):
            ref_q = q_mod.blank() | {"intent": "cant_answer", "reason": hard_ref}
            thread = thread_id or secrets.token_hex(8)
            ask_id = _store(
                page, thread_id=thread, now=now, question=f"[refused: {hard_ref}]", query=ref_q,
                window_id=None, notes={}, ids=[],
            )
            log.info("ask intent=refused:%s codes=- results=0 ms=%d", hard_ref, round((time.monotonic() - started) * 1000))
            return thread, ask_id

        pre = agent_mod.precheck_abuse(text)
        if pre is not None:
            pre_reason, pre_msg = pre
            ref_q = q_mod.blank() | {"intent": "cant_answer", "reason": "off_topic"}
            notes_ref: dict[str, Any] = {
                "model": {"stage": "done", "read": "agent_refused"},
                "agent": {
                    "status": "refused",
                    "reason": pre_reason,
                    "steps": [{"text": "Blocked off-topic or unsafe request", "state": "done", "ms": 0}],
                    "cited": [],
                    "touched": [],
                    "follow_ups": [],
                },
            }
            thread = thread_id or secrets.token_hex(8)
            ask_id = page.store.add_ask(
                thread_id=thread,
                created_at=now,
                expires_at=ask_expires(page, [], now, query=ref_q),
                question=text,
                query_json=json.dumps({"query": ref_q, "window_id": None, "notes": notes_ref}, ensure_ascii=False, sort_keys=True),
                follow_up="new",
                result_window_ids=[],
                summary=pre_msg,
            )
            log.info("ask intent=agent_refused:%s codes=- results=0 ms=%d", pre_reason, round((time.monotonic() - started) * 1000))
            return thread, ask_id

    words = time.monotonic()
    parsed = keywords.parse(
        text, page.scheme, held, previous=previous, window_id=window_id, stream_time=stream_time,
        previous_game=bool(last_notes.get("game_question")),
    )
    game_name = None
    # Game timing ("How long was the <game> part?") is game information: a caller that may not
    # give it (answers-only MCP, ``game_answers=False``) never has a question read that way.
    if (game_answers and stream_id and not window_id and not parsed.refused and not tagged_emotes
            and re.search(r"\bhow (?:long|much|many (?:minutes|hours|seconds))\b", text, re.I)):
        from . import games

        activity = page.counts(stream_id, now)[1]
        timing = games.timing_request(text, activity.games or ()) if activity else None
        if timing and timing[1] and not games.named_channels(text, held):
            detail, game_name = timing
            parsed = keywords.Parsed(q_mod.blank() | {"intent": "games", "time": "last_stream"},
                                     game_question=True, game_detail=detail)
    # a phrase carried from the earlier ask was checked against that ask's question; a new one must
    # appear in this question word for word
    carried = previous.get("phrase") if previous else None
    checked = q_mod.check(parsed.query, page.scheme, held, question=text, carried_phrase=carried)
    words_ms = _ms_since(words)
    q = checked.query
    refused = None if agent_mode else parsed.refused
    if not agent_mode and refused is None and q["intent"] == "cant_answer" and q["reason"] in REFUSALS:
        refused = q["reason"]
    scope = {} if refused else _resolve_scope(
        page, now, q, parsed.refinement, channel=channel, stream_id=stream_id,
        window_id=window_id, span=span, last_notes=last_notes, previous_ids=previous_ids,
    )
    if parsed.game_question:
        from . import games

        games.resolve_scope(text, held, q["time"], scope, stream_time=stream_time)
        if scope.get("game_bounds"):
            q = q | {"at": None}
        day = games.RECORDING_DAY.search(text)
        if day and not scope.get("game_issue") and not (scope.get("moment_id") or scope.get("span")):
            target = games.recording_on_day(page.streams(now), scope.get("stream_id", ""), day, now)
            if target:
                scope["game_named"] = target
            else:
                scope["game_issue"] = "day"
        elif games.PREVIOUS.search(text) and not scope.get("game_issue"):
            older = games.previous_id(page.streams(now), scope.get("stream_id"))
            if older and len(q["channel"]) <= 1:
                scope["game_previous"] = older
                for key in ("span", "moment_id", "last_hour"):
                    scope.pop(key, None)
            else:
                scope["game_issue"] = "previous"
        elif (scope.get("stream_id") and q["time"] == "last_stream" and games.NAMED_OTHER.search(text)
              and not any(scope.get(k) for k in ("game_issue", "moment_id", "span"))):
            on_channel = [s for s in page.streams(now) if s.channel == scope.get("stream_channel")]
            target = games.named_stream(page, text, scope["stream_id"], on_channel)
            if target:
                scope["game_named"] = target
            elif target == "":
                scope["game_issue"] = "named"
    if scope.get("stream_channel") in held.channels and not q["channel"]:
        q = q | {"channel": [scope["stream_channel"]]}
    wid = scope.get("moment_id")
    if not refused and q.get("ref") is not None and wid is None and q["intent"] in PER_WINDOW:
        if 0 < q["ref"] <= len(previous_ids):
            wid = previous_ids[q["ref"] - 1]
        else:
            q = q_mod.blank() | {"intent": "cant_answer", "reason": "unresolved_ref", "follow_up": q["follow_up"]}
    if q["intent"] not in PER_WINDOW:
        wid = None

    clean_emotes: list[str] = []
    if tagged_emotes:
        for raw_em in tagged_emotes:
            if not isinstance(raw_em, str):
                continue
            canon = held.emote_name(raw_em.strip())
            if canon and canon not in clean_emotes:
                clean_emotes.append(canon)
                if len(clean_emotes) >= 10:
                    break
    if clean_emotes and not refused and not agent_mode and q["intent"] != "cant_answer":
        merged_em = list(q["emote"])
        for em in clean_emotes:
            if em not in merged_em:
                merged_em.append(em)
        q = q | {"emote": merged_em}

    if refused:
        notes: dict[str, Any] = {}  # nothing from the text is kept
    else:
        final = set(q_mod.tokens(q))  # "kept" only for what survived the check
        notes = {"kept": [t for t in parsed.kept if t in final], "ignored": checked.ignored,
                 "didnt_understand": parsed.leftover}  # fmt: skip
        if parsed.default:
            notes["default_reading"] = True
        if parsed.viewers:
            notes["viewers"] = True
        if q["intent"] == "moment_detail" and re.search(
            r"\b(?:how many|number of) (?:different |distinct |unique )?(?:people|ppl|chatters)\b", text, re.I
        ):
            notes["joining_count"] = True
        notes.update(scope)
        if q["intent"] == "explain_answer" and re.search(
            r"\b(?:how sure|how confident|uncertain|not sure|unsure|low confidence|least confident)\b", text, re.I
        ):
            notes["asks_uncertainty"] = True
        if parsed.unobservable:
            notes["unobservable"] = parsed.unobservable
        if parsed.clip_pick:
            notes["clip_pick"] = True
        if q["intent"] in q_mod.TEXT_INTENTS and (
            parsed.this_recording or (parsed.refinement in ("subject", "ordinal") and last_notes.get("this_recording"))
        ):
            notes["this_recording"] = True
        kept_list = q["follow_up"] == "refine" and q["intent"] == "find_moments"
        # Carry a list cursor only within its original selection. A filter
        # change, new stream or picked part must start at the first match.
        if (parsed.refinement == "next" and not agent_mode and q["intent"] in ("find_moments", "top_moments")
                and all(notes.get(k) == last_notes.get(k) for k in ("stream_id", "span", "moment_id"))):
            notes["result_offset"] = last_notes.get("result_offset", 0) + len(previous_ids)
        if parsed.catch_up or (kept_list and last_notes.get("catch_up")):
            notes["catch_up"] = True
        # Only the page opts into showing game titles beside Moments. Other consumers,
        # including answers-only MCP, keep their existing response contract.
        if show_moment_games and q["intent"] in ("find_moments", "top_moments") and (
            parsed.games_by_moment or (q["follow_up"] == "refine" and last_notes.get("games_by_moment"))
        ):
            notes["games_by_moment"] = True
        if parsed.game_question:
            notes["game_question"] = True
            if game_name:
                notes["game_name"] = game_name
            detail = last_notes.get("game_detail") if parsed.refinement else parsed.game_detail
            if detail == "anchor" and not notes.get("moment_id"):
                detail = None
            if (not detail and notes.get("moment_id") and re.search(r"\b(?:game|category|title)\b", text, re.I)
                    and not re.search(r"\b(?:games|categories|titles)\b", text, re.I)):
                detail = "anchor"
            if detail:
                notes["game_detail"] = detail
            if detail == "listed":
                notes["game_lookup"] = last_notes.get("game_lookup") if parsed.refinement else games.listed_name(text)
            if detail == "point":
                notes["game_edge"] = last_notes.get("game_edge") if parsed.refinement else games.edge(text)
        if clean_emotes:
            notes["tagged_emotes"] = clean_emotes
        if stream_time:
            notes["stream_time"] = True
        if parsed.at_bare_two_part:
            notes["at_bare_two_part"] = True
        if "span" in notes:
            notes.pop("at_bare_two_part", None)
            q = q | {"at": None}  # the picked part wins over a time in the words
    answer = run(page, q, window_id=wid, notes=notes)
    if answer.closest:
        notes["closest"] = True  # the stored ask keeps its Moment; a re-run still says it wasn't at that time
    if answer.at_read_as:
        notes["at_read_as"] = list(answer.at_read_as)
    if not refused:
        notes["ms"] = {"words": words_ms, "run": round(answer.seconds * 1000)}  # a refusal keeps nothing
        # A games question is answered from the games stored with the streams. The agent reads one
        # stream (with its games), so it may answer about the one open; never across streams.
        local_games = q["intent"] == "games" and (
            not agent_mode or q["time"] != "last_stream"
            or any(notes.get(k) for k in ("game_issue", "game_named", "game_previous", "game_latest", "game_pair", "game_bounds"))
            or notes.get("game_name") or notes.get("game_detail") in (
                "coverage", "unlisted", "duration", "switch_times", "switch_count", "game_count", "timeline", "anchor", "listed",
            )
        )
        deterministic = (
            local_games or q_mod.compared_labels(q) or notes.get("games_by_moment") or notes.get("no_earlier") or notes.get("unobservable")
            or (q["intent"] == "first_mention" and q.get("sort") == q_mod.COUNT_MENTIONS)
            or q["reason"] == "make_clip"
            or (not agent_mode and (parsed.clip_pick or "result_offset" in notes))
            # the agent reads the viewer clips stored with a stream; the word search doesn't
            or (q["reason"] == "clip_activity" and not agent_mode)
            or (notes.get("moment_id") and q["intent"] in (*q_mod.TEXT_INTENTS, "top_emotes"))
        )
        if not deterministic:
            model.start(page, notes, answer, scope.get("moment_id"))
    ids = [] if refused else answer.ids
    thread = thread_id or secrets.token_hex(8)
    ask_id = _store(
        page, thread_id=thread, now=now, question=f"[refused: {refused}]" if refused else text, query=q,
        window_id=answer.window_id if not refused else None, notes=notes, ids=ids,
    )  # fmt: skip
    log.info(
        "ask intent=%s codes=%s results=%d ms=%d",
        q["intent"] if not refused else f"refused:{refused}",
        ",".join(checked.codes) or "-",
        len(ids),
        round((time.monotonic() - started) * 1000),
    )
    return thread, ask_id


def edit(page: Any, ask_id: int, toks: list[str], *, drop: str | None = None, add: str | None = None) -> tuple[str, int]:
    """A chip edit or a follow-up: the ask's tokens (or ``toks``), less ``drop``, plus ``add``,
    stored as a ``refine`` ask in the same thread with no question."""
    started = time.monotonic()
    if len(toks) > TOKENS_MAX or any(len(t) > TOKEN_MAX for t in [*toks, drop or "", add or ""]):
        raise Refused(400, "Not asked: too many chips.")
    now = page.now()
    row = page.store.ask(ask_id, now)
    if row is None:
        raise Refused(404, "No such ask: it may have expired.")
    stored = json.loads(row["query_json"])
    old = q_mod.tokens(stored["query"])
    new = [t for t in (toks or old) if t != drop]
    if add and add not in new:
        new.append(add)
    took = time.monotonic()
    checked = q_mod.from_tokens(new, page.scheme, q_mod.held(page.store))
    words_ms = _ms_since(took)
    q = checked.query | {"follow_up": "refine"}
    now_toks = q_mod.tokens(q)
    chip = [t for t in now_toks if not t.startswith(_NOT_A_CHIP)]
    was = [t for t in old if not t.startswith(_NOT_A_CHIP)]
    notes = {
        "kept": [t for t in was if t in chip],
        "ignored": checked.ignored,
        "edited": {"added": [t for t in chip if t not in was], "dropped": [t for t in was if t not in chip]},
    }
    before = stored.get("notes") or {}
    if before.get("stream_time"):
        notes["stream_time"] = True
    if q["channel"] == stored["query"]["channel"] and q["time"] == stored["query"]["time"]:
        for key in ("stream_id", "stream_channel", "span", "moment_id", "last_hour"):
            if key in before:
                notes[key] = before[key]
    keep = ("catch_up",) if q["intent"] == "find_moments" else ()
    if q["intent"] in ("find_moments", "top_moments"):
        keep += ("games_by_moment",)
    if q["intent"] == "games":
        keep = ("game_question", "game_detail", "game_edge", "game_lookup", "game_name")
        if q["channel"] == stored["query"]["channel"] and q["time"] == stored["query"]["time"]:
            keep += ("game_named", "game_previous", "game_latest", "game_pair", "game_issue", "game_bounds")
    for key in keep:
        if before.get(key):
            notes[key] = before[key]
    if (stored.get("notes") or {}).get("at_bare_two_part"):
        notes["at_bare_two_part"] = True
    wid = stored.get("window_id") if q["intent"] in PER_WINDOW else None
    answer = run(page, q, window_id=wid, notes=notes)
    if answer.closest:
        notes["closest"] = True
    refused = q["intent"] == "cant_answer" and q["reason"] in REFUSALS
    if not refused:
        notes["ms"] = {"words": words_ms, "run": round(answer.seconds * 1000)}
        if q["intent"] != "games" and not notes.get("games_by_moment") and not q_mod.compared_labels(q):
            model.after_edit(page, notes, answer)  # edited chips skip step 1
    ids = [] if refused else answer.ids
    new_id = _store(
        page, thread_id=row["thread_id"], now=now, question=None, query=q, window_id=answer.window_id, notes=notes,
        ids=ids,
    )  # fmt: skip
    log.info(
        "ask intent=%s codes=%s results=%d ms=%d", q["intent"], ",".join(["edit", *checked.codes]), len(ids),
        round((time.monotonic() - started) * 1000),
    )  # fmt: skip
    return row["thread_id"], new_id


def _echo(page: Any, row: dict[str, Any], notes: dict[str, Any]) -> str:
    if row["question"] is not None:
        return row["question"]
    e = notes.get("edited") or {}
    parts = [f"+ {q_mod.chip_text(t, page.scheme)}" for t in e.get("added", [])]
    parts += [f"− {q_mod.chip_text(t, page.scheme)}" for t in e.get("dropped", [])]
    return "Edited the chips" + (": " + "; ".join(parts) if parts else "")


def _addable(page: Any, q: dict[str, Any]) -> list[tuple[str, list[tuple[str, str]]]]:
    """The chip menu: value, ``is`` and time tokens the query doesn't hold yet."""
    have = set(q_mod.tokens(q))
    groups: list[tuple[str, list[tuple[str, str]]]] = []
    for key in q_mod.VALUE_KEYS:
        opts = [(f"{key}:{v}", page.scheme.display.get(v, v)) for v in q_mod.allowed(page.scheme, key)]
        groups.append((q_mod.KEY_TEXT[key], [o for o in opts if o[0] not in have]))
    groups.append(("is", [(f"is:{v}", t) for v, t in q_mod.IS_TEXT.items() if f"is:{v}" not in have]))
    groups.append(("time", [(f"time:{v}", t) for v, t in q_mod.TIME_TEXT.items() if f"time:{v}" not in have]))
    return [(g, opts) for g, opts in groups if opts]


def _asked(page: Any, row: dict[str, Any], clock: Callable[[Any], str] | None = None) -> Asked:
    """One stored ask, re-run now, with its model parts (``clock``: see ``answer.run``)."""
    stored = json.loads(row["query_json"])
    notes = stored.get("notes") or {}
    q = stored["query"]
    a = run(page, q, window_id=stored.get("window_id"), notes=notes, clock=clock)
    refused = bool(row["question"] and row["question"].startswith("[refused: "))
    ms = notes.get("ms") or {}
    for key, s in zip(_KEYWORD_MS, a.steps):  # the times stored when it was asked; a re-run is never timed
        s.ms = ms_of(ms.get(key))
    x = Asked(
        id=row["id"], thread_id=row["thread_id"], echo=_echo(page, row, notes), answer=a, refused=refused,
        tokens=q_mod.tokens(q), addable=_addable(page, q),
    )  # fmt: skip
    model.view(page, x, row, notes)
    if refused or a.refused:
        a.steps = []  # a refusal shows no steps (F3): nothing from its words ran
    return x


def thread(page: Any, thread_id: str) -> list[Asked]:
    """The thread's live asks, oldest first, each re-run now."""
    return [_asked(page, row) for row in page.store.asks_in_thread(thread_id, page.now())]


def thread_stream(page: Any, thread_id: str) -> str | None:
    """The stream the thread's newest ask was asked from, or None (a Moment's or a stream-less ask)."""
    for row in reversed(page.store.asks_in_thread(thread_id, page.now())):
        sid = (json.loads(row["query_json"]).get("notes") or {}).get("stream_id")
        if isinstance(sid, str):
            return sid
    return None


def one(page: Any, ask_id: int, *, clock: Callable[[Any], str] | None = None) -> Asked:
    """One live ask, re-run now (the page script swaps it in after a model step). ``clock`` writes
    the line's times (``answer.run``); the page leaves it at local clock times."""
    row = page.store.ask(ask_id, page.now())
    if row is None:
        raise Refused(404, "No such ask: it may have expired.")
    return _asked(page, row, clock=clock)


def history(page: Any) -> list[tuple[str, str]]:
    """Recent threads, newest first, by their first question (``[refused: …]`` for a refused one)."""
    return [(t, first or "Edited the chips") for t, first in page.store.recent_threads(page.now())]
