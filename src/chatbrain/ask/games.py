"""Questions about the games Twitch had a stream under: which ones, for how long, whether it switched,
what was on at a point, and across which streams. Read from the game parts stored with each stream
(export format /5, ``stream_activity.games_json``; ``chatbrain fill-games``), never from chat, a title
or a clip. A stream whose games were never looked up (``games_json`` NULL) is unknown, not empty."""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from ..export_format import GameSegment, iso
from ..page.app import plural
from . import query, sql

_CATEGORY = r"(?:games?|categor(?:y|ies))"
_PLAYER = r"(?:(?:the|this) (?:streamer|broadcaster|channel)|@?[a-z0-9_]+)"
_PLAY = r"(?:play|stream)(?:ed|ing)?"
_AUX = r"(?:did|does|do|have|has|had|were|was|is|are)"
_RECORDING = r"(?:stream|vod|broadcast|recording)"
_RECORDINGS = rf"{_RECORDING}s"
_LATEST = re.compile(rf"\b(?:(?:last|latest|most recent|newest) (?:saved )?{_RECORDING}|most recently)\b")
_PAIR = re.compile(rf"\b(?:these|those|the) (?:2|two) (?:saved )?{_RECORDINGS}\b", re.I)
_HISTORY = re.compile(
    rf"\b(?:game history|(?:streams and {_CATEGORY}|{_CATEGORY} and streams)"
    rf"|{_CATEGORY} (?:are |were )?(?:stored|saved|imported)"
    rf"|(?:(?:all|both)(?: of)?(?: their| his| her| the| my| our)?(?: (?:saved|recorded|stored|imported))?|saved|recorded|stored|imported) {_RECORDINGS}"
    rf"|every (?:saved )?{_RECORDING})\b"
)
_QUESTION = re.compile(
    rf"\b(?:what|which|how many|name|list|show|tell)(?: me)?(?: all| every)?(?: the)?"
    rf"(?: different| distinct| video| unique)? {_CATEGORY}"
    rf"(?: (?:{_AUX} )?{_PLAYER} (?:been )?{_PLAY}\b"
    rf"| did (?:this|that|the) {_RECORDING} have\b"
    rf"| did {_PLAYER} (?:start|finish|end|open|close) (?:with|on)\b"
    r"| (?:(?:were|was|are|is) )?(?:being )?(?:played|streamed|listed|recorded|shown)\b"
    rf"| (?:is|was|were|are) (?:this|that|it|the game|(?:{_PLAYER} )?on)\b"
    r"|(?= (?:in|on|from|for|during|across|over|last|this|today|yesterday|at)\b|\W*$))"
    rf"|\bwhat (?:did|does|do) {_PLAYER} (?:play|stream)\b"
    rf"|\bwhat (?:were|was|is|are) (?:{_PLAYER} (?:playing|streaming)|(?:being )?(?:played|streamed))\b"
    rf"|\bwhat (?:has|have|had) {_PLAYER} (?:been )?{_PLAY}\b"
    rf"|\b(?:what|which) (?:were|was|is|are) (?:the name of )?(?:(?:all )?the|that|this|our|their|his|her) {_CATEGORY}\b(?! plan\b)"
    rf"|\b(?:what|which) titles? (?:{_AUX} )?{_PLAYER} (?:spent (?:this|the) (?:stream|broadcast) )?play(?:ed|ing)?\b"
    rf"|\beverything {_PLAYER} (?:played|streamed)\b"
    rf"|\b(?:was|is|were|are) (?:this|that|the) {_CATEGORY} (?:being )?(?:played|streamed)\b"
    rf"|^(?:{_CATEGORY} (?:played|streamed)|game history|game name)\b"
    rf"|\b(?:what|which|list|show)(?: me)?(?: the)? (?:(?:streams and )?{_CATEGORY}(?: and streams)?)"
    r" (?:are |were )?(?:stored|saved|imported)\b"
)
# Short category requests and indirect questions ("tell me what they played").
# Require recording words or a complete question so "game plan" and other
# unrelated requests do not become recording lookups.
_LABEL_REQUEST = re.compile(
    rf"^(?:(?:just|please|list|all|every|the|full|a|quick|of|name|title|what is|give me|twitch) )*{_CATEGORY}"
    rf"(?: (?:for|across|in|from|on|during|over) (?:[^?!]*\b{_RECORDING}s?\b|@?[\w]+(?= (?:in|over|for)\b))"
    rf"| (?:they|he|she|we) {_PLAY}\b| (?:played|streamed)\b|[?.!]*$)"
    rf"|\b(?:what|which) {_PLAYER} (?:{_AUX} )?(?:been )?(?:playing|played|streamed|streaming)\b"
    rf"|\b(?:what|which|name|show|list)(?: me)?(?: the)? {_CATEGORY} {_PLAYER} (?:{_AUX} )?(?:been )?{_PLAY}\b"
    rf"|\b(?:what|which) {_CATEGORY} (?:(?:did|does|has) )?(?:twitch|the vod) (?:list|show|record)(?:ed|s|n)?\b"
    rf"|\b(?:what|which) {_CATEGORY} (?:it|that|this) (?:is|was)\b"
    rf"|\b(?:list|summary|history) of {_CATEGORY} (?:played|streamed|recorded)\b"
    rf"|\b(?:what|which) {_CATEGORY} did {_PLAYER} (?:start|finish|open|close|end) "
    rf"(?:this|that|the)(?: {_RECORDING}| one) (?:with|on)\b"
    rf"|\b(?:what|which|name|list|show)(?: me)?(?: the)? {_CATEGORY} and\s+"
    rf"(?:tell me )?(?:when|what time)\s*(?:(?:in|on|during) (?:the|that|this) {_RECORDING})?[?.!]*$"
)
_DURATION = re.compile(
    rf"\bhow (?:long|many (?:minutes|hours)|much time) {_AUX} {_PLAYER} (?:spend )?play(?:ing)?\b"
    r"|\bhow long (?:was|were) (?:[\w'-]+ ){1,6}(?:played|streamed)\b"
    rf"|\b{_CATEGORY}\b.*\b(?:played|play|streamed) (?:the )?longest\b"
)
_MULTIPLE = re.compile(
    rf"\b{_PLAYER} (?:play(?:ed)? (?:more than (?:one|1)|multiple|several|different)"
    rf"|(?:switch(?:ed)?|changed?)(?: between| to (?:a different|another|a new))?) {_CATEGORY}\b"
)
_PEAK = re.compile(
    r"\b(?:chat (?:peak(?:ed)?|hit (?:its )?peak|(?:(?:was|is|got) )?(?:the )?(?:busiest|most active))"
    r"|(?:peak|highest|maximum) chat activity)\b"
)
_OTHER = re.compile(
    r'\b(?:chat|viewers?|audience|messages?|emotes?|clips?|music|songs?|piano|guitar|mentions?|mentioned|'
    r'drums?|violin|spotify|playlist|instruments?|reactions?|react(?:ed|ing)?|say|said|talk|discuss|'
    r'game plan|suggest(?:ed)?|recommend(?:ed)?|want|like|feel|asked|quotes?|'
    # a ranking or a label of chat's reaction makes it a question about Moments, not a game lookup
    # ("this moment" only names where to look; "played the most" is about the games)
    r'funniest|funny|moments|laugh(?:s|ed|ing)?|hype|hyped|biggest|best|worst'
    r'|(?<!play )(?<!played )(?<!streamed )(?<!play the )(?<!played the )(?<!streamed the )most(?! recent(?:ly)?\b))\b'
    r'|["“”‘]|(?<!\w)\x27'
)


@functools.lru_cache(maxsize=1)
def _label_words() -> re.Pattern[str]:
    """Every phrase ``config/ask_words.json`` maps to what chat was doing, felt, its tone or spread."""
    from . import keywords  # imported late: keywords imports this module lazily too

    words = keywords.load()
    phrases = {p for section in ("doing", "feels", "tone", "spread")
               for ps in words.values.get(section, {}).values() for p in ps}
    return re.compile(r"\b(?:" + "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True)) + r")\b")


def other_subject(text: str) -> bool:
    """True when ``text`` (lower case) is about chat, a ranking of Moments, a label or something
    other than the game Twitch listed, so it isn't a game lookup."""
    return bool(_OTHER.search(text) or _label_words().search(text))


def game_intent(text: str) -> str | None:
    """Recognize requests for recording labels. Leave chat reactions and quotes to their own handlers."""
    words = " ".join(text.casefold().split()).replace("’", "'")
    words = words.replace("what's ", "what is ").replace("what'd ", "what did ")
    # A peak can be answered alongside the category. Any other chat question stays separate.
    rest = _PEAK.sub(" ", words)
    if other_subject(rest):
        return None
    # A short field request can omit the verb. The match must consume the
    # entire noun phrase, so a category mentioned in another question is not enough.
    field = re.fullmatch(
        rf"(?:please )?(?:the )?(?:twitch )?(?:{_RECORDING} )?(?:game|category|game title)"
        r"(?:[, ]+please)?[?.!]*", rest
    )
    if field:
        return "category"
    if _DURATION.search(rest):
        return "duration"
    if _MULTIPLE.search(rest) or re.search(r"\b(?:did|does|has) the game (?:change|switch)(?:d)?\b", rest):
        return "multiple"
    if _QUESTION.search(rest) or _LABEL_REQUEST.search(rest) or (
        rest != words and re.match(r"^game and\s+(?:for|in|on|[?!])", rest)
    ):
        if rest != words:
            return "peak"
        if re.search(rf"\b(?:start|finish|end|open|close)(?: (?:the|this|that) (?:{_RECORDING}|one))? (?:with|on)"
                     r"|\b(?:at|near) (?:the )?(?:start|end|beginning)\b", words):
            return "point"
        return "category"
    return None


def is_game_question(text: str) -> bool:
    """MCP excludes the same Studio-only questions as the keyword router."""
    return game_intent(text) is not None


_PERIODS = {"24h": "24h", "7d": "7d", "14d": "14d", "fourteen days": "14d"}


def time_scope(question: str, time: str | None) -> str:
    """A library inventory spans all saved streams unless the question gives a period."""
    if re.search(r"\bmost recently\b", question, re.I):
        return "last_stream"  # "recently" alone can also denote the last week
    if _PAIR.search(question):
        return "all"
    if time in sql.TIME_SPAN:
        return time
    words = " ".join(question.casefold().split())
    if short := re.search(r"\b(24h|7d|14d|fourteen days)\b", words):
        return _PERIODS[short[1]]
    if re.search(r"\bfortnight\b", words):
        return "14d"
    if _LATEST.search(words):
        return "last_stream"
    if _HISTORY.search(words):
        return "all"
    if time == "all" and "everything" in words.split():
        return "last_stream"  # "everything they played" describes the games, not the period
    return time or "last_stream"


_SCOPE_LEAD = re.compile(
    r"^(?:(?:and|what about|how about|same for|only|just|over|across|for|in|on|during|the)(?: |$))*"
)


def scope_followup(rest: str, at: str | None, periods: dict[str, tuple[str, ...]]) -> str | None:
    """Accept only scope words after a category question. A new subject ends the lookup."""
    scope = _SCOPE_LEAD.sub("", " ".join(rest.split()).rstrip(" ?!."))
    if (at and not scope) or _LATEST.fullmatch(scope) or re.fullmatch(rf"(?:this|that|selected) {_RECORDING}", scope):
        return "last_stream"
    if _HISTORY.fullmatch(scope):
        return "all"
    if (short := scope.removeprefix("last ").removeprefix("past ")) in _PERIODS:
        return _PERIODS[short]
    for key, phrases in periods.items():
        if scope in phrases or scope.removeprefix("last ") in phrases or scope.removeprefix("past ") in phrases:
            return key
    return None


def named_channels(question: str, held: query.Held) -> list[str]:
    """Possessive forms and names that also happen to be emotes still identify channels."""
    names = re.findall(r"[a-z0-9_]+", question.casefold())
    return list(dict.fromkeys(n for n in names if n in held.channels))


PREVIOUS = re.compile(
    rf"\b(?:(?:previous|prior|preceding|go back one) {_RECORDING}|{_RECORDING} before this one)\b", re.I
)


def previous_id(streams: Sequence[Any], selected: str | None) -> str | None:
    """The next older recording on this channel, using Page.streams' newest-first order."""
    for i, s in enumerate(streams):
        if selected is None or s.stream_id == selected:
            return next((v.stream_id for v in streams[i+1:] if v.channel.lower() == s.channel.lower()), None)
    return None


def resolve_scope(question: str, held: query.Held, period: str, scope: dict[str, Any]) -> None:
    """Keep the screen's recording for a later 'this stream', even after a wider lookup."""
    words = " ".join(question.casefold().split()).replace("’", "'")
    tagged = re.findall(r"@(\w+)", words)
    owners = re.findall(rf"\b(\w+)'s (?:last |latest )?{_RECORDING}\b", words)
    players = re.findall(rf"\b{_AUX} (\w+) (?:been )?{_PLAY}\b", words)
    generic = {"they", "we", "i", "you", "she", "he", "it", "being", "everyone", "someone",
               "the", "this", "that", "their", "his", "her", "our", "my", "your", "which", "what"}
    if (set(tagged) | set(owners) | (set(players) - generic)).difference(held.channels):
        scope["game_issue"] = "channel"
    elif re.search(r"\b(?:last|past|previous) (?:\d+|two|three|four|five|ten) (?:streams|vods|broadcasts)\b", words):
        scope["game_issue"] = "period"
    elif any(unit not in {"7 days", "14 days", "24 hours", "2 weeks", *_PERIODS}
             for unit in re.findall(r"\b\d+(?: hours| days| weeks|d|h)\b", words)):
        scope["game_issue"] = "period"
    if _PAIR.search(words):
        scope["game_pair"] = True
    if period == "last_stream" and _LATEST.search(words):
        scope["game_latest"] = True
    if period != "last_stream" or scope.get("game_latest") or scope.get("game_issue"):
        for key in ("moment_id", "span", "last_hour"):
            scope.pop(key, None)




_EDGE_END = re.compile(r"\b(?:finish|end|close)(?:ed|s)?\b(?: (?:the|this|that) (?:\w+|one))? (?:with|on)\b"
                       r"|\b(?:at|near|toward|towards) (?:the )?end\b")


def edge(question: str) -> str:
    """Which end of a stream a ``point`` question asks about: ``end`` or ``start``."""
    return "end" if _EDGE_END.search(" ".join(question.casefold().split())) else "start"


SHOWN = 5  # games named in a summary; the rest are counted


def parts(raw: Any) -> tuple[GameSegment, ...] | None:
    """A stored ``games_json`` as game parts; None when the games were never looked up."""
    if raw is None:
        return None
    try:
        return tuple(GameSegment(int(o), int(n), str(name)) for o, n, name in json.loads(raw))
    except (TypeError, ValueError):
        return None


def summary(per_stream: Sequence[tuple[GameSegment, ...] | None]) -> dict[str, Any]:
    """``category_summary`` for some streams' game parts (``Answer.category_summary``)."""
    names: dict[str, list[Any]] = {}  # casefolded name -> [shown name, streams]
    known = 0
    for games in per_stream:
        seen = {g.name.casefold(): g.name for g in games or ()}
        known += bool(seen)
        for key, name in seen.items():
            names.setdefault(key, [name, 0])[1] += 1
    ranked = sorted(names.values(), key=lambda x: (-x[1], x[0].casefold()))
    return {
        "streams": len(per_stream), "known": known,
        "games": [{"name": n, "streams": k} for n, k in ranked[:SHOWN]],
        "partial": known < len(per_stream) or len(ranked) > SHOWN,
    }


def _recordings(
    ro: sql.ReadOnly, now: datetime, channels: Sequence[str], time: str, stream_id: str | None,
) -> tuple[str, list[Any]]:
    """The streams in reach and their live activity row, for the game parts and a chat peak alike."""
    where, args = [], []
    if channels:
        where.append("channel IN (SELECT value FROM json_each(?))")
        args.append(json.dumps(list(channels)))
    if time == "last_stream" and stream_id is None:
        stream_id = sql.last_stream(ro, channels) or "-"
    if stream_id is not None:
        where.append("stream_id = ?")
        args.append(stream_id)
    if time in sql.TIME_SPAN:
        where.append("anchor_at >= ?")
        args.append(iso(now - sql.TIME_SPAN[time]))
    elif time not in ("last_stream", "all"):
        raise ValueError("Unknown game history period")
    # Count each stream once even if it has hundreds of windows or no Moments.
    source = (
        " FROM (SELECT DISTINCT stream_id, channel FROM windows WHERE "
        + " AND ".join(where or ["1"])
        + ") s LEFT JOIN stream_activity a"
        " ON s.stream_id = a.stream_id AND s.channel = a.channel AND a.expires_at > ?"
        " AND NOT EXISTS (SELECT 1 FROM stream_activity_expired x WHERE x.stream_id = a.stream_id)"
    )
    return source, [*args, iso(now)]


def _stream_games(ro: sql.ReadOnly, source: str, args: list[Any]) -> list[tuple[GameSegment, ...] | None]:
    # newest first, so a name spelled two ways shows as the newest stream spells it
    rows = ro.rows("SELECT s.stream_id, a.games_json" + source + " ORDER BY a.start_at IS NULL, a.start_at DESC,"
                   " s.stream_id", args)  # fmt: skip
    if ro.capped:
        raise sql.TooSlow("Too many streams to read the games of")
    return [parts(raw) for _, raw in rows]


def game_counts(
    page: Any, now: datetime, *, channels: Sequence[str] = (), time: str = "all", stream_id: str | None = None,
) -> dict[str, Any]:
    """``summary`` of the streams in reach, read on its own connection (Studio, tests)."""
    with sql.readonly(page.store.path) as ro:
        return summary(_stream_games(ro, *_recordings(ro, now, channels, time, stream_id)))


def peak(
    ro: sql.ReadOnly, source: str, args: list[Any], *, span: Sequence[float] | None,
    since: datetime | None, several: bool,
) -> str:
    """Pick one measured interval under the read deadline. A null count is a gap, not zero."""
    from .answer import offset_text

    where = " WHERE b.value IS NOT NULL"
    if span:
        # Counts cannot be split at a range edge. Exclude intervals crossing it.
        where += " AND b.key * a.bin_s >= ? AND (b.key + 1) * a.bin_s <= ?"
        args = [*args, *span]
    if since:
        where += " AND b.key * a.bin_s >= round((julianday(?) - julianday(a.start_at)) * 86400, 3)"
        args = [*args, iso(since)]
    try:
        row = ro.one(
            "SELECT s.channel, a.start_at, b.key * a.bin_s, b.value, a.bin_s" + source
            + " CROSS JOIN json_each(a.counts_json) b" + where
            + " ORDER BY b.value DESC, a.start_at, s.stream_id, b.key LIMIT 1",
            args,
        )
    except sql.TooSlow:
        return "The chat peak lookup timed out. Try a shorter period."
    if not row:
        return "I can't measure a chat peak without any complete 10-second counts in that selection."
    channel, started, offset, count, seconds = row
    if count == 0:
        return "Every recorded interval had 0 chatters, so there was no chat peak."
    at = offset_text(offset)
    if several:
        date = datetime.fromisoformat(started)
        at += f" in {channel}'s stream starting {date:%Y-%m-%d %H:%M} UTC"
    elif span:
        at += " in the selected range"
    return f"The recorded chat peak came at {at} with {plural(count, 'chatter')} in {seconds} seconds."


def single_peak(ctx: Any, channel: str, stream_id: str, span: Sequence[float] | None) -> str:
    """The chat peak of one stream, or of the part of it ``span`` picks."""
    source, args = _recordings(ctx.ro, ctx.now, [channel] if channel else [], "all", stream_id)
    return peak(ctx.ro, source, args, span=span, since=None, several=False)


def across(q: dict[str, Any], notes: dict[str, Any]) -> bool:
    """True when a games question reads several streams: a period back from now, every saved
    stream, or a pair, rather than one stream (open, named, latest or previous) or a part of one."""
    if notes.get("game_previous") or notes.get("game_latest"):
        return False
    return bool(notes.get("game_pair")) or q["time"] in sql.TIME_SPAN or q["time"] == "all"


def issue(a: Any, kind: str, time: str) -> None:
    """An answer that names nothing: a channel no stream is stored for, a period BrainChat can't
    select, or no earlier stream. It never falls back to another stream's games."""
    a.chips = []
    a.reach = {"channels": [], "time": time, "stream_id": None, "from_s": None, "to_s": None}
    if kind == "previous":
        a.line = ["I couldn't find an earlier saved stream for this channel."]
    elif kind == "channel":
        a.line = ["I couldn't find that channel in the saved streams."]
    else:
        a.line = ["I can't select that period. Try the last stream, 24 hours, 7 days, 14 days or all saved streams."]


def history(ctx: Any, a: Any, notes: dict[str, Any]) -> None:
    """The games across several streams: how many streams each game was on, from their game parts."""
    q = a.query
    channels, time = list(q["channel"]), q["time"]
    source, args = _recordings(ctx.ro, ctx.now, channels, time, None)
    per_stream = _stream_games(ctx.ro, source, args)
    counts = summary(per_stream)
    a.noun = "stream"
    a.total, a.scope_n = counts["known"], counts["streams"]
    a.reach = {"channels": channels, "time": time, "stream_id": None, "from_s": None, "to_s": None}
    a.category_summary = counts
    a.chips = [c for c in a.chips if c.token.startswith(("channel:", "time:"))]
    if notes.get("game_pair") and a.scope_n != 2:
        a.chips, a.category_summary = [], None
        a.line = ["I can't identify those two recordings. Choose a stream or ask about a specific period."]
        return
    scope = "the one saved stream" if a.scope_n == 1 else "saved streams"
    if channels:
        scope += " from " + ", ".join(channels)
    if time in sql.TIME_SPAN:
        scope += " over the " + query.TIME_TEXT[time]
    if not a.scope_n:
        a.line = [f"I couldn't find {scope}."]
        return
    every: dict[str, list[Any]] = {}
    for games in per_stream:
        for key, name in {g.name.casefold(): g.name for g in games or ()}.items():
            every.setdefault(key, [name, 0])[1] += 1
    ranked = sorted(every.values(), key=lambda x: (-x[1], x[0].casefold()))
    if not a.total:
        a.line = [f"BrainChat has no games stored for {scope}."]
        if a.scope_n > 1:
            a.line.append(f"None of the {a.scope_n} streams has its games stored.")
    else:
        named = [f"{n} ({plural(k, 'stream')})" for n, k in ranked[:SHOWN]]
        if len(ranked) > SHOWN:
            named.append(f"{len(ranked) - SHOWN} more")
        a.line = [f"Twitch lists {plural(len(ranked), 'game')} across {scope}: {', '.join(named)}."]
        if a.scope_n > 1:
            a.line.append(f"{a.total} of {a.scope_n} streams have their games stored.")
    if notes.get("game_detail") == "peak":
        since = ctx.now - sql.TIME_SPAN[time] if time in sql.TIME_SPAN else None
        a.line.append(peak(ctx.ro, source, args, span=None, since=since, several=a.scope_n > 1))
