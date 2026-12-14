"""Questions about the games Twitch had a stream under: which ones, for how long, whether it switched,
what was on at a point, and across which streams. Read from the game parts stored with each stream
(export format /5, ``stream_activity.games_json``; ``chatbrain fill-games``), never from chat, a title
or a clip. A stream whose games were never looked up (``games_json`` NULL) is unknown, not empty."""

from __future__ import annotations

import functools
import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timedelta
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
_SWITCH_COUNT = re.compile(
    rf"\bhow (?:often|many times) {_AUX} {_PLAYER} (?:switch|change|switched|changed) (?:between )?{_CATEGORY}\b"
    rf"|\b(?:how many|count(?: the)?|number of) (?=[^?.!]*\b(?:{_CATEGORY}|game[- ]title)\b)"
    rf"(?:{_CATEGORY} )?(?:changes|switches|transitions)\b"
)
_TIMELINE = re.compile(
    rf"\b(?:{_CATEGORY}|game[- ]title) (?:timeline|chronology)\b"
    rf"|\b(?:list|show|give|tell)(?: me)? (?:the |each |every |all )?(?:{_CATEGORY}|game titles?)\b"
    r".*\bin (?:the |chronological )?order\b"
    rf"|\b(?:titles?|chapters?) in (?:chronological )?order\b.*\b{_CATEGORY}\b"
)
_LISTED = re.compile(
    r"^(?:was|is) (?P<name>[\w&.+’' -]{1,80}?) (?:ever )?(?:listed|recorded|shown) "
    rf"as (?:a |the )?{_CATEGORY}(?: here| (?:in|during|on|for) (?:this|the|my) (?:current )?{_RECORDING})?[?.!]*$",
    re.I,
)


def listed_name(text: str) -> str | None:
    """Literal comparison against the category list. The input never supplies a game to display."""
    match = _LISTED.fullmatch(text)
    return match["name"].casefold() if match else None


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
    # The category list cannot establish an outcome or a game that was never played.
    r'|(?:did|do|does) (?:the )?\w+ (?:win|lose|beat|skip)|(?:is|are) missing|not (?:play|stream)|didn(?:\x27)?t'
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


def timing_request(text: str, segments: Sequence[GameSegment]) -> tuple[str, str | None] | None:
    """Recognize arithmetic about one recording. Resolve a title only from its categories."""
    words = text.casefold()
    if not re.search(r"\b(?:how long(?:er)?|how much|how many (?:minutes|hours|seconds)|longest|most (?:total )?(?:category )?time)\b", words):
        return None
    if other_subject(re.sub(r"\bmost (?=(?:total )?(?:category )?time\b)", "", words)):
        return None
    if re.search(r"\b(?:yesterday|weeks?|months?|days?|earlier|previous|other|last stream|streams|recordings|tonight|fortnight)\b", words):
        return None
    if re.search(r"\b(?:no categor(?:y|ies)|(?:category|game) (?:data|history) (?:missing|gaps?)|uncategorized|unlisted|untracked)\b", words):
        return "unlisted", None
    if re.search(r"\b(?:categories|category|games?) (?:recorded|covered|known)\b", words):
        return "coverage", None
    if re.search(r"\b(?:game|category) (?:has|had|got|gets|took) (?:the )?most (?:total )?(?:category )?time\b", words):
        return "duration", None
    titles = [n for k, n in names_of(segments).items() if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", words)]
    if len(titles) != 1:
        return None
    name = titles[0]
    if re.search(r"\b(?:longer|shorter|difference)\b", words):
        if re.search(r"\bfirst\b", words) and re.search(r"\bsecond\b", words):
            return "compare_runs", name
        return None
    if re.search(r"\bfirst\b", words):
        return "first_run", name
    if re.search(r"\b(?:second|return)\b", words):
        return "second_run", name
    return "duration", name


def game_intent(text: str) -> str | None:
    """Recognize requests for recording labels. Leave chat reactions and quotes to their own handlers."""
    words = " ".join(text.casefold().split()).replace("’", "'")
    words = words.replace("what's ", "what is ").replace("what'd ", "what did ")
    # "Twitch category" names the same field. Keep Twitch as a subject
    # ("what does Twitch list?") or part of a channel name.
    words = re.sub(rf"(?<![\w@])twitch (?={_CATEGORY}\b)", "", words)
    if re.search(r"\bgame[- ]wise\b", words):
        words = re.sub(r"\b(what|which) did\b", r"\1 game did", words)
    # A peak can be answered alongside the category. Any other chat question stays separate.
    rest = _PEAK.sub(" ", words)
    if timing := timing_request(rest, ()):
        return timing[0]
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
    if listed_name(rest):
        return "listed"
    if _SWITCH_COUNT.search(rest):
        return "switch_count"
    if _TIMELINE.search(rest):
        return "timeline"
    if _DURATION.search(rest) or re.search(
        rf"\b(?:how (?:long|much time|many (?:hours|minutes)) (?:was |in |on |for |did {_PLAYER} spend (?:in |on ))?(?:each|every) {_CATEGORY}"
        rf"|{_CATEGORY} .*\b(?:for how long|time (?:spent|played))|time (?:spent )?per {_CATEGORY})\b", rest
    ):
        return "duration"
    if re.search(
        rf"\b(?:when|what times?) (?:did|does) "
        rf"(?:{_PLAYER} (?:switch|change) {_CATEGORY}|the {_CATEGORY} (?:switch|change))\b", rest
    ):
        return "switch_times"
    if re.search(rf"\bhow many (?:different |distinct |unique )?{_CATEGORY}\b", rest) and _QUESTION.search(rest):
        return "game_count"
    if _MULTIPLE.search(rest) or re.search(r"\b(?:did|does|has) the game (?:change|switch)(?:d)?\b", rest):
        return "multiple"
    if _QUESTION.search(rest) or _LABEL_REQUEST.search(rest) or (
        rest != words and re.match(r"^game and\s+(?:for|in|on|[?!])", rest)
    ):
        if rest != words:
            return "peak"
        if re.search(rf"\b(?:start|finish|end|open|close)(?: (?:the|this|that) (?:{_RECORDING}|one))? (?:with|on)"
                     r"|\b(?:at|near|towards?) (?:the )?(?:start|end|beginning)\b", words):
            return "point"
        return "category"
    return None


def is_game_question(text: str) -> bool:
    """MCP excludes the same Studio-only questions as the keyword router."""
    return game_intent(text) is not None


_PERIODS = {"24h": "24h", "7d": "7d", "14d": "14d", "fourteen days": "14d"}


def time_scope(question: str, time: str | None) -> str:
    """A library inventory spans all saved streams unless the question gives a period."""
    if RECORDING_DAY.search(question):
        return "last_stream"
    if listed_name(question) and re.search(r"\b(?:here|this (?:current )?\w+)\b", question, re.I):
        return "last_stream"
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


# "the earlier Elden Ring broadcast", "my other speedrun stream": another stream, named by its title or game
NAMED_OTHER = re.compile(
    r"\b(?:earlier|previous|prior|older|other)\s+(?P<topic>(?:[\w'’:.-]+\s+){1,5}?)(?:stream|broadcast|vod|recording)s?\b",
    re.I,
)
# words that make "earlier ... stream" a part of this stream ("the earlier part of the stream"), not another one
_NOT_A_NAME = frozenset(("of", "in", "on", "at", "during", "from", "this", "that", "part", "half", "bit", "section",
                         "portion", "segment", "today", "tonight", "same"))  # fmt: skip


def topic_stream(page: Any, channel: list[Any], groups: list[list[str]], *, exact: bool = False) -> str | None:
    """Find a unique recording with chat evidence for each topic, within this channel only."""
    if len(channel) < 2 or any(not group or len(group) > 6 for group in groups):
        return None
    candidates = {s.stream_id for s in channel}
    try:
        with sql.readonly(page.store.path) as ro:
            for group in groups:
                hits = sql.search(ro, group, page.now(), 32, channels=[channel[0].channel])
                if len(hits) == 32 or ro.capped:
                    return None  # Additional matches could make this ambiguous.
                candidates &= {hit.stream_id for hit in hits if not exact or hit.all_words}
    except (sql.Denied, sql.TooSlow, sqlite3.DatabaseError):
        return None
    return next(iter(candidates)) if len(candidates) == 1 else None


def named_stream(page: Any, question: str, selected: str, channel: list[Any]) -> str | None:
    """The newest other stream on the channel whose stored title or games hold every word of the one the
    question names ("the earlier Elden Ring broadcast"); "" when it names one and none matches; None
    when it names none."""
    m = NAMED_OTHER.search(question)
    words = [w for w in re.findall(r"[a-z0-9]+", m["topic"].casefold()) if w not in ("the", "a", "an", "my", "our",
             "their", "his", "her", "one")] if m else []  # fmt: skip
    if not words or _NOT_A_NAME.intersection(words):
        return None
    now = page.now()
    # An earlier recording cannot be newer than the one on screen.
    if m and not m[0].lower().startswith("other "):
        pos = next((i for i, s in enumerate(channel) if s.stream_id == selected), None)
        if pos is None:
            return ""
        channel = channel[pos:]
    for s in channel:
        if s.stream_id == selected:
            continue
        act = page.counts(s.stream_id, now)[1]
        names = [act.title or ""] + [g.name for g in (act.games or ())] if act else []
        said = set(re.findall(r"[a-z0-9]+", " ".join(names).casefold()))
        if said and all(w in said for w in words):
            return s.stream_id
    # A viewer may remember an event mentioned in chat, even when the title
    # and category describe something else. Chat locates the recording only.
    match = topic_stream(page, channel, [words], exact=True)
    return match if match and match != selected else ""


def previous_id(streams: Sequence[Any], selected: str | None) -> str | None:
    """The next older recording on this channel, using Page.streams' newest-first order."""
    for i, s in enumerate(streams):
        if selected is None or s.stream_id == selected:
            return next((v.stream_id for v in streams[i+1:] if v.channel.lower() == s.channel.lower()), None)
    return None


_CALENDAR = re.compile(
    r"\b(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|months?|years?|\d{4}-\d\d?-\d\d?"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d{1,2}(?:st|nd|rd|th)?)\b"
)
_OFFSET = re.compile(r"(?<![\d:])(?:\d{1,2}:)?[0-5]?\d:[0-5]\d(?![\d:]|\s*(?:am|pm)\b)")


# A relative range is resolved only after choosing the recording (it might be
# the previous one). A negative start counts back from its actual end.
_SMALL_NUMBERS = {"one": 1, "two": 2, "three": 3, "five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30}
_QUANTITY = r"(\d{1,4}|" + "|".join(_SMALL_NUMBERS) + ")"
_UNIT = r"(seconds?|secs?|minutes?|mins?|hours?)"
_ELAPSED = re.compile(
    rf"\b(?:(?:at (?:about |around )?|around |near |about ){_QUANTITY}\s*{_UNIT}\b"
    rf"|{_QUANTITY}\s*{_UNIT} (?:in|into)\b)"
)
RECORDING_DAY = re.compile(
    rf"\b{_RECORDING} (?:from )?{_QUANTITY} days? (earlier|before|ago)\b", re.I,
)


def recording_on_day(streams: Sequence[Any], selected: str, day: re.Match[str], now: datetime) -> str | None:
    """Use the same calendar dates the viewer sees in Studio. Never guess between two streams."""
    reference = next((s for s in streams if s.stream_id == selected), None)
    if reference is None:
        return None
    base = now if day[2].casefold() == "ago" else reference.start
    amount = day[1].casefold()
    days = int(amount) if amount.isdigit() else _SMALL_NUMBERS[amount]
    date = base.astimezone().date() - timedelta(days=days)
    matches = [s.stream_id for s in streams if s.channel == reference.channel and s.start.astimezone().date() == date]
    return matches[0] if len(matches) == 1 else None


_EDGE_SPAN = re.compile(rf"\b(first|opening|last|final)\s+(?:{_QUANTITY}\s*)?{_UNIT}\b")
_DISTANCE = re.compile(rf"\b((?:in|for|during|over) (?:the )?)?{_QUANTITY}\s*{_UNIT} (before|after)$")


def _seconds(quantity: str, unit: str) -> int:
    count = int(quantity) if quantity.isdigit() else _SMALL_NUMBERS.get(quantity, 1)
    return count * {"s": 1, "m": 60, "h": 3600}[unit[0]]


def _period_words(words: str) -> str:
    """The words a period is read from. A span or point inside one recording ("the first 2 hours",
    "2 hours in") is left to ``_stream_interval``; a day or more ("the last 48 hours") is a period."""
    def drop(m: re.Match[str], length: int) -> str:
        return " " if length < 86400 else m[0]

    words = RECORDING_DAY.sub("", words)
    words = _EDGE_SPAN.sub(lambda m: drop(m, _seconds(m[2] or "1", m[3])), words)
    return _ELAPSED.sub(lambda m: drop(m, _seconds(m[1] or m[3], m[2] or m[4])), words)


def _stream_interval(words: str, scope: dict[str, Any]) -> None:
    """Keep a typed interval distinct from a point. A picked part takes priority."""
    if scope.get("moment_id") or scope.get("span"):
        return
    hits = list(_OFFSET.finditer(words))
    if not hits:
        elapsed = list(_ELAPSED.finditer(words))
        if elapsed:
            if len(elapsed) != 1:
                scope["game_issue"] = "interval"
                return
            m = elapsed[0]
            offset = _seconds(m[1] or m[3], m[2] or m[4])
            scope["game_bounds"] = [offset, offset + 1]
            return
        spans = _EDGE_SPAN.findall(words)
        if len(spans) == 1:
            edge, quantity, unit = spans[0]
            length = _seconds(quantity, unit)
            if length:
                scope["game_bounds"] = [0, length] if edge in ("first", "opening") else [-length, None]
            else:
                scope["game_issue"] = "interval"
        elif spans:
            scope["game_issue"] = "interval"
        return
    offsets = []
    for hit in hits:
        seconds = 0
        for part in hit[0].split(":"):
            seconds = 60 * seconds + int(part)
        offsets.append(seconds)
    if len(hits) == 1:
        before = words[:hits[0].start()].rstrip()
        if distance := _DISTANCE.search(before):
            # “Five minutes before” is a point. “In the five minutes before” is a range.
            interval, quantity, unit, direction = distance.groups()
            delta = _seconds(quantity, unit)
            at = offsets[0]
            other = at - delta if direction == "before" else at + delta
            if other < 0 or not delta:
                scope["game_issue"] = "interval"
            else:
                scope["game_bounds"] = sorted([at, other]) if interval else [other, other + 1]
            return
        lead = before.split()
        if lead and lead[-1] in ("before", "until"):
            scope["game_bounds"] = [0, offsets[0]]
        elif lead and lead[-1] in ("from", "after", "since"):
            scope["game_bounds"] = [offsets[0], None]
    elif len(hits) == 2 and offsets[0] < offsets[1]:
        link = words[hits[0].end():hits[1].start()].strip()
        if link in ("to", "through", "until", "-", "–", "—") or (
            link == "and" and words[:hits[0].start()].rstrip().endswith("between")
        ):
            scope["game_bounds"] = offsets
            return
        scope["game_issue"] = "interval"
    else:
        scope["game_issue"] = "interval"


def resolve_scope(
    question: str, held: query.Held, period: str, scope: dict[str, Any], *, stream_time: bool = False,
) -> None:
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
             for unit in re.findall(r"\b\d+(?: hours| days| weeks|d|h)\b", _period_words(words))):
        scope["game_issue"] = "period"
    elif _CALENDAR.search(words):
        scope["game_issue"] = "period"
    elif re.search(r"\b(?:after|before|during) (?:the |a |our )?(?:break|intermission)\b", words):
        scope["game_issue"] = "interval"
    elif stream_time and period == "last_stream":
        _stream_interval(words, scope)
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


def game_at(games: Sequence[GameSegment] | None, offset: float) -> str:
    """A Moment belongs to the category at its anchor, including a switch at that exact second."""
    if games is None:
        return "game unknown"
    return next((g.name for g in games if g.offset_s <= offset < g.end_s), "no category listed")


def names_of(games: Sequence[GameSegment]) -> dict[str, str]:
    """One name per category, preserving the first spelling and order of play."""
    names: dict[str, str] = {}
    for g in games:
        names.setdefault(g.name.casefold(), g.name)
    return names


def _summary(per_stream: Sequence[tuple[GameSegment, ...] | None]) -> tuple[dict[str, Any], int]:
    """Keep the full game count even if the preview is capped."""
    names: dict[str, list[Any]] = {}  # casefolded name -> [shown name, streams]
    known = 0
    for games in per_stream:
        seen = names_of(games or ())
        known += bool(seen)
        for key, name in seen.items():
            names.setdefault(key, [name, 0])[1] += 1
    ranked = sorted(names.values(), key=lambda x: (-x[1], x[0].casefold()))
    return {
        "streams": len(per_stream), "known": known,
        "games": [{"name": n, "streams": k} for n, k in ranked[:SHOWN]],
        "partial": known < len(per_stream) or len(ranked) > SHOWN,
    }, len(ranked)


def summary(per_stream: Sequence[tuple[GameSegment, ...] | None]) -> dict[str, Any]:
    """The top games and coverage for the Studio preview."""
    return _summary(per_stream)[0]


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
        return "The chat peak lookup timed out."
    if not row:
        return "There’s no complete 10-second count to measure the chat peak."
    channel, started, offset, count, seconds = row
    if count == 0:
        return "Every recorded interval had 0 chatters, so there was no chat peak."
    at = offset_text(offset)
    if several:
        date = datetime.fromisoformat(started)
        at += f" in {channel}'s stream starting {date:%Y-%m-%d %H:%M} UTC"
    elif span:
        at += " in the selected range"
    return f"Chat peaked at {at} with {plural(count, 'chatter')} in {seconds} seconds."


def with_peak(line: str, peak_line: str) -> str:
    """A games-and-peak question has two independent facts. Preserve both, even when one is missing."""
    return f"{line.rstrip('.')}, and {peak_line[0].lower()}{peak_line[1:]}"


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
    if kind == "day":
        a.line = ["I couldn’t identify a single recording on that date for this channel."]
    elif kind == "named":
        a.line = ["I couldn’t match that description to another stream on this channel."]
    elif kind == "previous":
        a.line = ["I couldn't find an earlier saved stream for this channel."]
    elif kind == "interval":
        a.line = ["Choose a part of the stream or give a time range like 2:00–8:00."]
    elif kind == "channel":
        a.line = ["I couldn't find that channel in the saved streams."]
    else:
        a.line = ["Choose the last stream, 24 hours, 7 days, 14 days or all saved streams."]


def history(ctx: Any, a: Any, notes: dict[str, Any]) -> None:
    """The games across several streams: how many streams each game was on, from their game parts."""
    q = a.query
    channels, time = list(q["channel"]), q["time"]
    source, args = _recordings(ctx.ro, ctx.now, channels, time, None)
    per_stream = _stream_games(ctx.ro, source, args)
    counts, game_total = _summary(per_stream)
    a.noun = "stream"
    a.total, a.scope_n = counts["known"], counts["streams"]
    a.reach = {"channels": channels, "time": time, "stream_id": None, "from_s": None, "to_s": None}
    a.category_summary = counts
    a.chips = [c for c in a.chips if c.token.startswith(("channel:", "time:"))]
    if notes.get("game_pair") and a.scope_n != 2:
        a.chips, a.category_summary = [], None
        a.line = ["Choose a stream or a time period to narrow this down to two streams."]
        return
    scope = plural(a.scope_n, "saved stream") if a.scope_n else "any saved streams"
    if channels:
        scope += " from " + ", ".join(channels)
    if time in sql.TIME_SPAN:
        scope += " over the " + ("last 24 hours" if time == "24h" else query.TIME_TEXT[time])
    if not a.scope_n:
        a.line = [f"There aren’t {scope}."]
        return
    if not game_total:
        if all(parts is not None for parts in per_stream):
            a.line = [f"Twitch listed no games for the {scope}."]
        else:
            a.line = [f"The game history is missing for the {scope}."]
    else:
        from .answer import _join

        named = [f"{row['name']} ({plural(row['streams'], 'stream')})" for row in counts["games"]]
        if game_total > SHOWN:
            named.append(f"{game_total - SHOWN} more")
        count = plural(game_total, "game")
        coverage = f"{a.total} of {scope}" if a.total < a.scope_n else scope
        a.line = [f"Twitch listed {count} across {coverage} — {_join(named)}."]
    if notes.get("game_detail") == "peak":
        since = ctx.now - sql.TIME_SPAN[time] if time in sql.TIME_SPAN else None
        activity = peak(ctx.ro, source, args, span=None, since=since, several=a.scope_n > 1)
        a.line[0] = with_peak(a.line[0], activity)
