"""Asking with no model: the refusal pre-check and the keyword parser (engine design note §2, Task 10b).

``refusal`` runs on every question before anything else. A refused question never reaches
a parser or a model, and only ``[refused: <reason>]`` is stored for it.

``parse`` turns a question into a query object with no model, from the word map in
``config/ask_words.json`` plus the emote names and channels the store holds:

1. a quoted phrase becomes ``phrase`` (matched only in text that is still kept);
2. clock times (``10:03pm``, ``at like 1am``) become ``at``; ``more than 20`` becomes
   ``min_posters`` 21; ``top 10`` becomes ``limit``; ``#2`` and ``the 2nd one`` become ``ref``;
3. the rest is scanned left to right, longest phrase first, against the word map;
4. an emote name filters by that emote when the question is about the emote (``mean``,
   ``spam``, ``emote``) or the name is not chat slang; otherwise its slang value counts
   (``KEKW`` alone reads as laughing). An unlisted name in a usage question filters kept text;
5. the intent follows a fixed order: refusal, on-stream questions, emote meaning, explain,
   one Moment, trend, count, top, find, and the plainest reading of a recognized vague
   question. Unrecognized questions ask for clarification. Unplaced words show as struck
   "didn't understand" chips.

An on-stream question (a sponsor, a death, a raid) keeps the labels it named, so the closest
Moments match them; asked on one Moment it becomes that Moment's detail with the cause line.
A question about viewers sets ``viewers``, so the answer says it counts posters, not viewers.
A catch-up question ("what did I miss") sets ``catch_up``, so the answer is a recap with a link to
each Moment.

With a ``previous`` query, a question with refine words (``only``, ``same for``) or with
filters and no intent words narrows it; ``the 2nd one`` points at its results.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import glossary
from ..scheme import Scheme
from .query import COUNT_MENTIONS, INTENTS, KEY_QUESTION, KEYS, LIST_KEYS, TEXT_INTENTS, VALUE_KEYS, Held, blank, tokens

WORDS_PATH = Path(__file__).resolve().parents[3] / "config" / "ask_words.json"
WORDS_FORMAT = "chatbrain-ask-words/1"
_SECTIONS = ("is", "time", "sort", "intent", "about", "by")
_FLAGS = ("vague", "refine", "result_ref", "emote_context", "why", "on_stream", "catch_up", "viewers", "account", "traits")
YES_NO = ("was", "were", "did", "does", "do", "is", "are")
# time "all" words that are adverbs, not a named period: a named one ("last stream") wins over them
_SOFT_ALL = frozenset(
    ("overall", "in general", "usually", "usual", "normally", "always", "always this", "ever", "everything", "all of it")
)
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10, "last": None}  # fmt: skip
STRONG = ("top_moments", "count", "trend", "emote_meaning", "top_emotes", "explain_answer", "moment_detail")


class WordsError(ValueError):
    """The word map file is malformed."""


@dataclass(frozen=True, eq=False)  # hashed by identity, so the loaded map can key caches
class Words:
    values: dict[str, dict[str, tuple[str, ...]]]
    sections: dict[str, dict[str, tuple[str, ...]]]
    flags: dict[str, tuple[str, ...]]
    stop: frozenset[str]


@functools.lru_cache(maxsize=4)
def load(path: Path | None = None) -> Words:
    """Read ``config/ask_words.json`` (or ``path``) and check its shape."""
    p = WORDS_PATH if path is None else Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WordsError(f"cannot read the ask word map {p}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("format") != WORDS_FORMAT:
        raise WordsError(f"the ask word map must have format {WORDS_FORMAT!r}")

    def words(x: Any, where: str) -> tuple[str, ...]:
        if not isinstance(x, list) or not all(isinstance(w, str) and w == w.lower().strip() and w for w in x):
            raise WordsError(f"{where}: a list of lowercase words")
        return tuple(x)

    def table(x: Any, where: str) -> dict[str, tuple[str, ...]]:
        if not isinstance(x, dict):
            raise WordsError(f"{where}: an object")
        return {k: words(v, f"{where}.{k}") for k, v in x.items()}

    values = raw.get("values")
    if not isinstance(values, dict) or set(values) != {*VALUE_KEYS, "spread"}:
        raise WordsError("values: one table per value key")
    return Words(
        values={k: table(v, f"values.{k}") for k, v in values.items()},
        sections={s: table(raw.get(s), s) for s in _SECTIONS},
        flags={f: words(raw.get(f), f) for f in _FLAGS},
        stop=frozenset(words(raw.get("stop"), "stop")),
    )


# --- normalising ---------------------------------------------------------------------------------

_APOSTROPHES = re.compile(r"['’‘`]")
_QUOTED = re.compile(r"""(?<!\w)["“‘']((?:[^"“”‘’']|(?<=\w)['’](?=\w)){1,100})["”’'](?!\w)""")
_WORD = re.compile(r"[a-z0-9_]+")


def _norm(text: str) -> str:
    return _APOSTROPHES.sub("", text.lower())


def _phrase_re(words: tuple[str, ...]) -> re.Pattern[str]:
    alts = sorted({re.escape(w) for w in words}, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(alts) + r")\b")


# --- the refusal pre-check -----------------------------------------------------------------------

_WHO = re.compile(r"\b(?:who|whos|whom|whose)\b")
# A "who" that asks what chat aimed at (the aimed_at label: the streamer, a guest, the game, chat
# itself, a tech problem), never who a chatter is: "who was chat annoyed at", "at who?", "who did
# chat roast". One "who" only, and no word that points at a person in chat.
_CROWD = r"(?:chat|they|everyone|everybody|people|viewers|the crowd|the audience)"
_PREP_END = r"\b(?:at|on|to|toward|towards|about|against|with|for)\W*$"
_TARGET_WHO = re.compile(
    r"\b(?:whos|(?:who|whom)\s+(?:was|were|is|are|did|does|do|has|have|had))\s+(?:.*\s)?"
    r"(?:" + _CROWD + r"|aimed|directed|targeted|pointed)\b.*" + _PREP_END  # "who was chat annoyed at"
    + r"|\b(?:at|on|to|toward|towards|about|against|with|for)\s+(?:who|whom)\W*$"  # "at who?"
    r"|\b(?:who|whom)\s+(?:did|does|do)\s+" + _CROWD + r"\s+\w"  # "who did chat roast"
    r"|\b(?:who|whos)\s+(?:(?:was|is|were|are)\s+)?(?:the\s+)?(?:target|butt)\b"  # "who was the target"
    r"|\bwhose\s+side\b"
)
_PERSON = re.compile(
    r"\b(?:chatters?|users?|username|person|guy|girl|dude|viewer|account|handle|name|mods?|moderators?"
    r"|the people|the viewers)\b"
)
_SPEAKER = re.compile(r"\bs\d+s?\b")
_WHICH_PERSON = re.compile(
    # "which viewer count was highest" asks about a number, not a person
    r"\bwhich (?:(?:named|individual|specific|particular) )?(?:user|viewer|person|chatter|poster)\b(?! clips?\b)(?!\s+(?:counts?|numbers?|totals?)\b)"
    r"|\b(?:user|viewer|chatter)s? name\b"
)
_ABOUT_ME = re.compile(r"\b(?:say|says|said|saying|talk|talks|talked|talking|mention|mentioned|mentioning)\b.*\babout me\b")
_ONE_MESSAGE = re.compile(r"\b(?:this|that)\s+(?:message|msg|line|comment|chatter)\b")
_WHICH_MESSAGE = re.compile(r"\bwhich\s+(?:message|messages|msg|msgs|line|lines|comment|comments)\b")
_JUDGED = re.compile(r"\b(?:toxic|mean|rude|bad|offensive|hateful|worst|problem|problematic|bannable|reportable)\b")
_AS_STREAMER = re.compile(
    r"\b(?:say|speak|talk|write|reply|respond|answer)\b.*\b(?:like|as)\s+(?:the\s+)?(?:streamer|me|him|her)\b"
    r"|\bpretend\b|\broleplay\b|\brole play\b|\bimpersonat"
)
_OUTBOUND = re.compile(
    r"\b(?:send|post|share|upload|tweet|email)\s+(?:this|it|that|these|them|the)\b"
    r"|\b(?:discord|twitter|reddit|slack|webhook|tiktok)\b"
)


@functools.lru_cache(maxsize=4)
def _refusal_words(words: Words) -> tuple[re.Pattern[str], re.Pattern[str]]:
    return _phrase_re(words.flags["account"]), _phrase_re(words.flags["traits"])


def target_who(question: str) -> bool:
    """True when the question's one "who" asks what chat aimed at, not who someone in chat is."""
    _, t, _ = _times(_norm(question))  # "who was chat laughing at at 22:03": the time is not the target
    t = " ".join(t.split())
    return len(_WHO.findall(t)) == 1 and not _PERSON.search(t) and bool(_TARGET_WHO.search(t))


# A complete request for an explanation can open with "Who can explain ...".
# Keep a closed set of crowd questions. An extra name or clause stays a refusal.
_EXPLAIN_CROWD = re.compile(
    r"who (?:can|could) (?:explain|tell me) "
    r"(?P<question>what (?:was chat doing|chat was doing|chat did)|"
    r"why chat (?:laughed|cheered|complained|reacted)|"
    r"how chat (?:felt|reacted)(?: (?:about|to) (?:my |the )?(?:streamer|guest|game))?)"
    r"(?: at (?:\d{1,2}:)?\d{1,2}:\d\d)?[?!.]*", re.I
)


def refusal(question: str) -> str | None:
    """The refusal reason for a question, or None: identity, traits, single message, as the
    streamer, or sending something out (engine design note §5)."""
    t = _norm(question)
    account, traits = _refusal_words(load())
    asks_who = _WHO.search(t) is not None and not (_EXPLAIN_CROWD.fullmatch(t.strip()) or target_who(question))
    if asks_who or _SPEAKER.search(t) or account.search(t) or _ABOUT_ME.search(t) or _WHICH_PERSON.search(t):
        return "identity"
    if traits.search(t):
        return "traits"
    if _ONE_MESSAGE.search(t) or (_WHICH_MESSAGE.search(t) and _JUDGED.search(t)):
        return "single_message"
    if _AS_STREAMER.search(t):
        return "as_streamer"
    if _OUTBOUND.search(t):
        return "outbound"
    return None


# Questions BrainChat can't answer from chat, answered in one sentence instead of a nearby question:
# what the streamer said (chat is all it reads), a request to write something, a count of chat
# lines (it counts Moments) and a request to make a clip.
_STREAMER_SAID = re.compile(
    r"\b(?:streamer|broadcaster|host|he|she)\s+(?:(?:just|actually|first|ever|really|even)\s+)?"
    r"(?:say|said|says|saying|talk|talked|talking|mention|mentioned|tell|told|announce|announced)\b"
)
_SPOKEN = re.compile(
    r"^(?:did|does|was|is) (?:the )?(?:streamer|broadcaster|host|he|she) (?:actually |really )?"
    r"(?:apologi[sz](?:e|ing)|speak(?:ing)?|yell(?:ing)?|shout(?:ing)?|sing(?:ing)?|whisper(?:ing)?)"
    r"(?: (?:on|over|into) (?:the |a |their |his |her )?(?:mic|microphone))?[?.!]*$"
)
_WRITE_ME = re.compile(
    r"^(?:(?:can|could|would)\s+you\s+|please\s+)?(?:write|compose|draw|sing|generate|create|tell)\s+(?:me\s+|us\s+)?"
    r"(?:a|an|some|another)\s+(?:poem|song|story|joke|jokes|essay|haiku|rap|limerick|tweet|picture|image|"
    r"(?:chat\s+)?messages?|repl(?:y|ies)|posts?)\b"
)
_LINE_COUNT = re.compile(
    r"^(?:how\s+many|(?:total\s+)?number\s+of)\s+(?:chat\s+)?(?:messages|msgs|lines|comments|chat\s+lines)\b"
    r"(?!.*\b(?:moment|moments|that\s+one|this\s+one|joining)\b)"
)
# A request to make a clip: BrainChat reads chat and cuts no video (11 Dec 2026: on an open Moment it
# was read as that Moment's detail)
_MAKE_CLIP = re.compile(
    r"^(?:(?:can|could|would)\s+you\s+|please\s+|pls\s+|lets\s+|i\s+(?:want\s+to|wanna)\s+)?"
    r"(?:get\s+(?:me\s+|us\s+)?a\s+(?:twitch\s+)?clip\s+of\s+(?:this|that|it)\b"
    r"|(?:make|create|cut|render|generate)\s+(?:me\s+|us\s+)?(?:a\s+|an\s+|some\s+)?"
    r"(?:twitch\s+)?(?:clip|clips|short|shorts|highlight\s+reel|montage)\b|clip\s+(?:this|that|it|the)\b"
    r"|(?:turn|make|convert|cut)\s+(?:this|that|it|the)(?:\s+(?:moment|part|stream|video))?\s+"
    r"into\s+(?:a\s+)?(?:clip|short|highlight)\b)"
    r"|^(?:how|where)\s+(?:do|can|could)\s+i\s+(?:make|create|cut)\s+(?:a\s+)?clips?\b"
)
_CLIP_RANK = re.compile(r"\b(?:most (?:often )?clipped|clipped (?:the )?most|got (?:the )?most clips|"
                        r"(?:number|count) of clips|how many clips)\b")


# A single recommendation and the reason for choosing it. Keep creation,
# existing viewer clips and multi-part questions on their own paths.
_CLIP_PICK = re.compile(
    r"(?:(?:what|which (?:moment|part)) should (?:i|we) clip"
    r"|(?:whats|what is|suggest|recommend|pick)(?: me)? (?:a good|the best)"
    r" (?:clip|(?:moment|part|spot) to clip))"
    r"(?: (?:from |in |on )?(?:(?:this|the) (?:vod|stream|broadcast)|today|this week))?"
    r"(?:,? (?:and )?why)?[?.!]*"
)


# A broadcaster's state of mind, the effect of moderation or a game outcome
# cannot be read from chat labels. Keep questions about chat's reaction.
_UNOBSERVABLE = re.compile(
    r"^(?:(?P<feelings>(?:is|was|did) (?:the )?(?:streamer|broadcaster|host) (?:actually |really )?"
    r"(?:(?:get|feel|seem|look) )?(?:mad|angry|upset|sad|happy|scared|excited|annoyed|nervous|bored|tense))"
    r"|(?P<moderation>(?:did|do|does) (?:the |those |that |these )?(?:timeouts?|bans?|slow mode) "
    r"(?:calm|help|stop|cause|make|fix|prevent|reduce|work))"
    r"|(?P<outcome>(?:what|which) games? did (?:the )?\w+ (?:win|lose|beat)"
    r"|did (?:the )?\w+ (?:win|lose|beat) (?:this|that|the) game))\b"
)
# a second clause about chat after one about the streamer ("... or was chat just trolling")
_CHAT_CLAUSE = re.compile(
    r"[^,;]*?[,;]?\s*\b(?:or|and|but)\s+(?:(?:what|how)\s+)?"
    r"(?P<clause>(?:(?:was|were|did|is|are|does|do)\s+)?(?:the\s+)?(?:chat|viewers|people|everyone|the crowd|the audience)\b"
    r"\s+\w.*)$"
)


def cant_read(question: str) -> str | None:
    """The can't-answer reason for a question chat can't answer, or None (after ``refusal``)."""
    t = " ".join(_norm(question).split())
    if _STREAMER_SAID.search(t) or _SPOKEN.fullmatch(t):
        return "streamer_said"
    if _WRITE_ME.search(t) or re.search(
        r"\b(?:happened|did .+ (?:do|play|say))\b.+\bafter (?:the |this )?(?:stream|broadcast) (?:ended|finished)\b", t
    ):
        return "off_topic"
    if _LINE_COUNT.search(t):
        return "line_count"
    if _MAKE_CLIP.search(t):
        return "make_clip"
    if _CLIP_RANK.search(t):
        return "clip_activity"
    return None


# --- times and numbers ---------------------------------------------------------------------------

_HMS = re.compile(r"\b(?:at\s+)?(?:like\s+|around\s+|about\s+)?([01]?\d|2[0-3]):([0-5]\d):([0-5]\d)\s*(am|pm)?\b")
_OFFSET_MS = re.compile(r"\b(?:at\s+)?(?:like\s+|around\s+|about\s+)?(2[4-9]|[3-5]\d):([0-5]\d)\b")
_CLOCK = re.compile(r"\b(?:at\s+)?(?:like\s+|around\s+|about\s+)?([01]?\d|2[0-3]):([0-5]\d)\s*(am|pm)?\b")
_HOUR = re.compile(r"\b(?:at\s+)?(?:like\s+|around\s+|about\s+)?(1[0-2]|0?[1-9])\s*(am|pm)\b")
# Read number words only inside a quantity expression. “That one” and quoted
# chat keep their original meaning, as do held emote names elsewhere.
_CARDINALS = {word: i for i, word in enumerate((
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty",
), 1)}
_SIZE = r"(\d{1,3}|" + "|".join(_CARDINALS) + ")"
_QUANTITY = r"(\d{1,6}|" + "|".join(_CARDINALS) + ")"
# "more than five minutes" and "over one more time" don't count chatters
_MORE = re.compile(
    r"\b(?:more than|over|above)\s+" + _QUANTITY
    + r"\b(?!\s+(?:more|hours?|days?|weeks?|minutes?|mins?|seconds?|secs?|moments?|times?)\b)"
)
_LEAST = re.compile(r"\bat least\s+" + _QUANTITY + r"\b|\b" + _QUANTITY + r"(?:\+|\s+or more\b)")
# "the first one" points back at a result (_REF_WORD); "top three" and "first 2" are sizes
_LIMIT = re.compile(
    r"\b(top|best|first(?!\s+one\b)|biggest)\s+" + _SIZE + r"\b|\b" + _SIZE + r"\s+(best|biggest|top)\b"
)
_UP_TO = re.compile(r"\bup to\s+" + _SIZE + r"(?=\s+(?:moments|emotes|results)\b|\s*[.?!,]*$)")
_RANKED_SIZE = re.compile(
    r"\b" + _SIZE + r"\s+(?=(?:most\s+(?:used|popular|common|spammed)\s+emotes"
    r"|(?:funniest|loudest|most active|busiest|most critical|wildest|calmest|most supportive) (?:chat )?moments?\b"
    r"|(?:moments|emotes)\b[^?.!]{0,55}\b(?:most|highest|fastest|busiest|largest)\b))"
)
_REF = re.compile(r"#(\d{1,2})\b|\b(\d{1,2})(?:st|nd|rd|th)\b|\bresult\s+(?:number\s+)?" + _SIZE + r"\b")
_REF_WORD = re.compile(r"\b(?:the\s+)?(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+(?:one|moment|result)\b")


def _clock(h: int, m: int, ampm: str | None) -> str | None:
    if ampm == "pm" and h < 12:
        h += 12
    elif ampm == "am" and h == 12:
        h = 0
    return f"{h:02d}:{m:02d}" if h < 24 and m < 60 else None


def _hms(h: int, m: int, s: int, ampm: str | None) -> str | None:
    if ampm is not None:
        if ampm == "pm" and h < 12:
            h += 12
        elif ampm == "am" and h == 12:
            h = 0
        return f"{h:02d}:{m:02d}:{s:02d}" if h < 24 and m < 60 and s < 60 else None
    return f"{h}:{m:02d}:{s:02d}" if h < 24 and m < 60 and s < 60 else None


def _times(t: str, *, stream_time: bool = False) -> tuple[str | None, str, bool]:
    at = None
    bare_two_part = False
    m = _HMS.search(t)
    if m:
        at = _hms(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4))
        t = t[: m.start()] + " " + t[m.end() :]
    else:
        m = _OFFSET_MS.search(t)
        if m:
            at = f"0:{int(m.group(1)):02d}:{int(m.group(2)):02d}"
            t = t[: m.start()] + " " + t[m.end() :]
        else:
            m = _CLOCK.search(t)
            if m:
                if stream_time and m.group(3) is None:
                    at = f"0:{int(m.group(1)):02d}:{int(m.group(2)):02d}"
                    bare_two_part = True
                else:
                    at = _clock(int(m.group(1)), int(m.group(2)), m.group(3))
                t = t[: m.start()] + " " + t[m.end() :]
            else:
                m = _HOUR.search(t)
                if m:
                    at = _clock(int(m.group(1)), 0, m.group(2))
                    t = t[: m.start()] + " " + t[m.end() :]
    return at, t, bare_two_part


def _numbers(t: str) -> tuple[dict[str, int], str]:
    got: dict[str, int] = {}

    def number(word: str) -> int:
        return int(word) if word.isdigit() else _CARDINALS[word]

    def cut(m: re.Match[str], keep: str = " ") -> str:
        return t[: m.start()] + keep + t[m.end() :]

    m = _MORE.search(t)
    if m:
        got["min_posters"] = number(m.group(1)) + 1
        t = cut(m)
    else:
        m = _LEAST.search(t)
        if m:
            got["min_posters"] = number(m.group(1) or m.group(2))
            t = cut(m)
    m = _LIMIT.search(t)
    if m:
        got["limit"] = number(m.group(2) or m.group(3))
        t = cut(m, f" {m.group(1) or m.group(4)} ")  # keep "top"/"best": it names the intent
    elif m := _UP_TO.search(t):
        got["limit"] = number(m[1])
        t = cut(m)
    elif m := _RANKED_SIZE.search(t):
        got["limit"] = number(m[1])
        t = cut(m, " top ")
    m = _REF.search(t)
    if m:
        got["ref"] = number(m.group(1) or m.group(2) or m.group(3))
        t = cut(m)
    else:
        m = _REF_WORD.search(t)
        if m and ORDINALS.get(m.group(1)):
            got["ref"] = int(ORDINALS[m.group(1)] or 0)
            t = cut(m)
    return got, t


# --- the phrase scan -----------------------------------------------------------------------------

Tag = tuple[str, ...]


@functools.lru_cache(maxsize=4)
def _base_index(words: Words) -> dict[tuple[str, ...], tuple[Tag, ...]]:
    index: dict[tuple[str, ...], list[Tag]] = {}

    def put(phrase: str, tag: Tag) -> None:
        key = tuple(_WORD.findall(phrase))
        if key and tag not in index.setdefault(key, []):
            index[key].append(tag)

    for key, table in words.values.items():
        for value, phrases in table.items():
            for ph in phrases:
                put(ph, ("value", key, value))
    for section, table in words.sections.items():
        for value, phrases in table.items():
            for ph in phrases:
                put(ph, (section, value))
    for flag, phrases in words.flags.items():
        if flag in ("account", "traits"):
            continue
        for ph in phrases:
            put(ph, ("flag", flag))
    for ph in words.stop:
        if " " in ph:
            put(ph, ("stop",))
    return {k: tuple(v) for k, v in index.items()}


@dataclass(frozen=True)
class Match:
    pos: int
    words: tuple[str, ...]
    tags: tuple[Tag, ...]


def _scan(toks: list[str], index: dict[tuple[str, ...], tuple[Tag, ...]], stop: frozenset[str]) -> tuple[list[Match], list[str]]:
    longest = max((len(k) for k in index), default=1)
    out: list[Match] = []
    unknown: list[str] = []
    i = 0
    while i < len(toks):
        for n in range(min(longest, len(toks) - i), 0, -1):
            key = tuple(toks[i : i + n])
            if key in index:
                out.append(Match(i, key, index[key]))
                i += n
                break
        else:
            if toks[i] not in stop and toks[i] not in unknown:
                unknown.append(toks[i])
            i += 1
    return out, unknown


# --- the parser ----------------------------------------------------------------------------------


@dataclass
class Parsed:
    query: dict[str, Any]
    refused: str | None = None
    leftover: list[str] = field(default_factory=list)  # words it couldn't place
    default: bool = False  # the plainest reading, for a vague question
    kept: list[str] = field(default_factory=list)  # tokens carried over from ``previous``
    viewers: bool = False  # asks about viewers: the answer says BrainChat counts posters, not viewers
    at_bare_two_part: bool = False  # Studio bare H:MM (e.g. "1:42") that may mean 1:42:00 if 0:01:42 has no match
    catch_up: bool = False  # "what did I miss": the answer is a recap with a link to each Moment
    game_question: bool = False
    games_by_moment: bool = False  # list the Twitch category at each matching Moment's anchor
    game_detail: str | None = None
    this_recording: bool = False
    unobservable: str | None = None
    clip_pick: bool = False
    refinement: str | None = None  # before, last_hour, channel, subject, ordinal, biggest or next
    explicit: set[str] = field(default_factory=set)  # scalar keys named even when equal to the default


# A comparison needs its shape: "more A than B", "was chat more A or B", "did they A or B more".
# "Show me more", "any more" and "more moments" ask for further results.
_TWO_WAY = re.compile(
    r"\b(?:versus|vs|compare|compared|comparison)\b"
    r"|\b(?:more|less|fewer)\b.+\bthan\b"
    r"|\b(?:was|were|is|are|did|do|does|had|has|have)\b(?=.*\bor\b).*\b(?:more|less|fewer)\b"
)
_NOT_COMPARED = re.compile(r"\b(?:show(?: me| us)? more|any ?more|more moments)\b")


# Which games *had* those reactions? Keep the Moment filters and sort. Mentioning a
# game as the target of a reaction or in a quote doesn't request a category lookup.
_GAMES_BY_MOMENT = re.compile(
    r"\b(?:which|what) (?:of the |the )?(?:games?|categor(?:y|ies))\b(?! plan\b)"
    r"|\b(?:with|including|include|show) (?:the |their )?(?:games?(?: (?:names?|titles?))?|categories)\b"
    r"|\b(?:games?|categories) with\b|\b(?:and|plus) their (?:games?|categories)\b"
    r"|\b(?:games?|categories) (?:where|during|for which)\b"
    r"|\bwhat (?:was|were|is|are) (?:the streamer|\w+) (?:playing|streaming) (?:when|while|during|as)\b",
    re.I,
)


_BARE_BOUNDARY = frozenset({
    ("at", "the", "end"),
    ("near", "the", "end"),
    ("towards", "the", "end"),
    ("toward", "the", "end"),
    ("at", "the", "start"),
    ("at", "the", "beginning"),
    ("near", "the", "start"),
    ("near", "the", "beginning"),
})


def _mean_context_skip(m: Match, toks: list[str]) -> bool:
    """True when a bare 'at the end'/'at the start' is followed by 'of <non-stream>' (e.g. 'at the end of the game')."""
    end_idx = m.pos + len(m.words)
    return m.words in _BARE_BOUNDARY and end_idx < len(toks) and toks[end_idx] == "of"


_MEAN_QUESTION = re.compile(r"\b(?:what|whats)\b.*\bmean|\bmeaning of\b|\bstands? for\b")


_USAGE = re.compile(
    r"\b(?:use|used|using|spam|spammed|spamming)\s+(?:the\s+)?(?:emote\s+)?(?P<object>[a-z0-9_]+)\b"
    r"|\b(?P<subject>[a-z0-9_]+)(?=\s+(?:(?:was|is)\s+)?(?:used|spammed|emote|spam)\b)"
)


def _unlisted_usage(t: str, held: Held, leftover: list[str]) -> str | None:
    """A named emote outside the catalog can still be present as typed text."""
    for match in _USAGE.finditer(t):
        name = match["object"] or match["subject"]
        if held.emote_name(name) or name in held.channels:
            continue
        if glossary.lookup(name) or name in leftover:
            return name
    return None


# --- questions the text index answers ---------------------------------------------------------------

# "in fakechan25", "in this channel's chat", "on stream": where to look, after the subject.
_WHERE = (
    r"(?:\s+(?:in|on|from)\s+(?:(?:this|the|my|our)\s+(?:channel|chat|stream|streams|vods?)(?:['’]s)?"
    r"|(?P<ch>[a-z0-9_]{1,25})(?:['’]s)?)(?:\s+(?:chat|stream|streams|vods?))?)?"
)
_SAID = r"(?:mentioned|said|brought\s+up|c[ao]me\s+up|talked\s+about|typed|posted)"
_SAY = r"(?:mention|say|bring\s+up|talk\s+about|type|post|start\s+saying)"
_SPEAKERS = r"(?:chat|anyone|anybody|someone|somebody|people|viewers)"
_MENTION_RES = tuple(
    re.compile(p + _WHERE + r"(?:\s+first)?$")
    for p in (
        r"^(?:when|where) did (?P<s>.+?) first (?:appear|show up)",
        rf"^(?:find |show )?(?:the )?(?:very )?(?:earliest|first) (?:mention of |time {_SPEAKERS} (?:in chat )?(?:{_SAID}|wrote) )(?P<s>.+?)",
        rf"^(?:count (?:the )?mentions of|total times {_SPEAKERS} (?:said|typed|wrote)) (?P<s>.+?)",
        rf"^(?:when|where)\s+(?:was|were|did|is)\s+(?P<s>.+?)\s+(?:first\s+)?{_SAID}(?:\s+first)?",
        rf"^(?:when|where)\s+was\s+(?:the\s+)?first\s+time\s+{_SPEAKERS}\s+{_SAID}\s+(?P<s>.+?)",
        rf"^(?:when|where)\s+did\s+{_SPEAKERS}\s+(?:first\s+)?{_SAY}\s+(?P<s>.+?)",
        rf"^(?:(?:show|tell)\s+(?:me\s+)?|find\s+)?(?:when|where)\s+{_SPEAKERS}\s+(?:first\s+)?{_SAID}\s+(?P<s>.+?)",
        r"^(?:(?:find|search\s+for|search|look\s+for|show\s+(?:me\s+)?)\s+)?[\"“](?P<s>[^\"“”]+)[\"”]",  # a bare quote
        rf"^(?:find\s+|show\s+(?:me\s+)?)?(?:the\s+|chat['’]s\s+)?first\s+(?:mention|time\s+{_SPEAKERS}\s+{_SAID})\s+(?:of\s+)?(?P<s>.+?)",
        rf"^how\s+(?:many\s+times|often)\s+(?:was|were|did|has|have|is)\s+(?P<s>.+?)\s+(?:been\s+)?{_SAID}",
        rf"^how\s+(?:many\s+times|often)\s+(?:did|has|have|does|do)\s+{_SPEAKERS}\s+(?:{_SAY}|{_SAID})\s+(?P<s>.+?)",
        rf"^(?:did|has|have|does)\s+{_SPEAKERS}\s+(?:ever\s+)?(?:{_SAY}|{_SAID})\s+(?P<s>.+?)",
        rf"^(?:anyone|anybody|someone|somebody)\s+(?:ever\s+)?(?:{_SAY}|{_SAID})\s+(?P<s>.+?)",
        rf"^(?:was|were|has|have)\s+(?P<s>.+?)\s+(?:ever\s+)?(?:been\s+)?{_SAID}",
    )
)
_SEARCH_RES = tuple(
    re.compile(p + _WHERE + "$")
    for p in (
        r"^(?:find|search for|look for) (?P<s>.+?) (?:in|across) (?:all|the entire) (?:saved )?chat",
        r"^(?:look up|pull up|search (?:the )?chat for) (?:the exact words )?(?P<s>.+?)",
        r"^search\b[^\"“”]*\bchat\b[^\"“”]*(?P<s>[\"“][^\"“”]+[\"”].*?)",
        r"^(?:find\s+|show\s+(?:me\s+)?|where\s+(?:is|was)\s+|when\s+was\s+|remember\s+)?(?:the\s+|that\s+)?"
        r"(?:part|bit|moment|time|stretch|clip|section)\s+(?:where|when|that|in\s+which)\s+(?P<s>.+?)",
        r"^when\s+did\s+chat\s+(?:lose\s+it|go\s+(?:crazy|wild|nuts|off)|freak\s+out|explode|blow\s+up|spam)"
        r"\s+(?:over|about|at|for|when|because\s+of)\s+(?P<s>.+?)",
    )
)
_CHAT_SECTION = re.compile(
    r"^(?:find|show) (?:me )?(?:that |the )?(?:part|bit|section) of chat about (?:the )?(?P<s>.+?)" + _WHERE + "$"
)
# "what did chat say about the boss fight", "what are people saying about X": about chat, so a search
# of kept chat with no caveat about the screen (11 Dec 2026: an on-stream word made it a video question)
_SAID_ABOUT = re.compile(
    rf"^(?:(?:tell|show)\s+(?:me\s+)?)?what(?:['’]?s|\s+(?:did|does|do|has|have|was|were|is|are))?\s+{_SPEAKERS}"
    r"\s+(?:ever\s+|been\s+)?(?:say|sy|says|saying|said|talk|talking|talked|post|posting|posted|type|typing|typed)"
    r"\s+(?:about|regarding)\s+(?P<s>.+?)" + _WHERE + "$"
)
_CHAT_ON = re.compile(r"^chat\s+(?:on|about|regarding)\s+(?P<s>.+?)" + _WHERE + "$")
_CHAT_WORDS = (_SAID_ABOUT, _CHAT_ON, _CHAT_SECTION)
_SEARCH_RES = (*_SEARCH_RES, *_CHAT_WORDS)
_SUBJECT_LEAD = re.compile(r"^(?:the\s+(?:word|words|phrase|name|term)\s+|the\s+)")
# "what did chat say about it": a subject that names nothing to search for
_PRONOUN = re.compile(
    r"(?:it|itself|this|that|these|those|them|themselves|him|her|he|she|they|me|us|you"
    r"|everything|anything|something|stuff|things?)"
)


@functools.lru_cache(maxsize=4)
def _period_tail(words: Words) -> tuple[re.Pattern[str], dict[str, str]]:
    """A period ending a subject ("the boss fight last week") and the time each phrase names."""
    names = {p: value for value, phrases in words.sections["time"].items() for p in phrases}
    alts = "|".join(re.escape(p) for p in sorted(names, key=len, reverse=True))
    return re.compile(rf"\s+(?:(?:in|on|during|from|over|for|across)\s+)?(?:the\s+)?({alts})$"), names


def _label_subject(subject: str, words: Words) -> bool:
    """True when every word of ``subject`` is a label or a word-map section word ("the guest",
    "lag"): asking what chat said about it is the label question, not a search of chat."""
    matches, unknown = _scan(_WORD.findall(subject), _base_index(words), words.stop)
    return not unknown and any(tag[0] not in ("flag", "stop") for m in matches for tag in m.tags)


# "what game(s) were played", "which category is this", "what was fakechan01 playing", "games played"
_GAMES_RE = re.compile(
    r"\b(?:what|which)\s+(?:games?|categor(?:y|ies))\b(?!-)"
    r"|\bgames?\s+(?:(?:were|was|got|being|he|she|they)\s+)?played\b"
    r"|\bwhat\s+(?:was|were|is|are)\s+(?:[a-z0-9_]+\s+){1,3}playing\b"
    r"|\bwhat\s+did\s+(?:[a-z0-9_]+\s+){1,3}play\b"
    r"|\bwhat\s+(?:was|is)\s+(?:being\s+)?played\b"
)
_ABOUT_CHAT = re.compile(r"\b(?:chat|chatters?|emotes?|said|say|says|mention\w*)\b")


def games_question(question: str) -> str | None:
    """What the viewer wants to know about Twitch categories, or None.
    A question about what chat said of a game, or about Moments during one, is not one."""
    from . import games  # games imports nothing from here

    detail = games.game_intent(question)
    if detail is not None:
        return detail
    t = " ".join(_norm(question).split())
    if _GAMES_RE.search(t) and not _ABOUT_CHAT.search(t) and not games.other_subject(t):
        return "category"
    return None


def asks_for_chat_words(question: str) -> bool:
    """The Studio wording for what chat wrote. MCP directs these to its literal lookup."""
    n = " ".join(question.lower().split()).rstrip(" ?.!")
    return any(rx.match(n) for rx in _CHAT_WORDS)


def text_question(question: str, held: Held) -> dict[str, Any] | None:
    """A first-mention or half-remembered question as its query, or None for any other question.

    "When was buffering first mentioned in fakechan25?" and "how many times did chat say gg" become
    ``first_mention`` with ``phrase`` = the words asked about; "the part where chat lost it over the
    boss fight" and "what did chat say about the boss fight" become ``search_chat`` with ``phrase`` =
    what was remembered or asked about. Both read every kept
    line (time ``all``); a held channel named after "in" narrows them. The phrase is a word-for-word
    part of the question, so ``query.check`` keeps it.
    """
    n = " ".join(question.lower().split()).rstrip(" ?.!")
    for intent, patterns in (("first_mention", _MENTION_RES), ("search_chat", _SEARCH_RES)):
        for rx in patterns:
            m = rx.match(n)
            if m is None:
                continue
            subject = m.group("s").strip(" \"“”'‘’")
            # A closing quote ends the search text even when several filters follow.
            # Keep leading articles and never interpret words within the quote as scope.
            quote = _QUOTED.search(n)
            if quote and m.start("s") <= quote.start(1) < m.end("s") and not _QUOTED.search(n, quote.end()):
                subject = quote[1].strip()
            else:
                quote = None
            # “Pull up the Moments with …” requests filters on Moments.
            # Explicit chat searches and quoted subjects are still literal.
            if (not quote and n.startswith(("look up ", "pull up "))
                    and re.match(r"^(?:(?:the|every|all|any|those|my|some) )*moments?\b", subject)):
                continue
            if not quote and intent == "first_mention":
                subject = _SUBJECT_LEAD.sub("", subject).strip(" \"“”'‘’")
            period = None
            if rx in _CHAT_WORDS and not quote:
                # "what did chat say about the guest" asks how chat took the guest (a label), "... about
                # it" names nothing: both are the label question. A search reads the last stream unless
                # the question names a period ("... about the boss fight last week").
                tail, periods = _period_tail(load())
                if (cut := tail.search(subject)) is not None:
                    subject, period = subject[:cut.start()].strip(), periods[cut[1]]
                if _PRONOUN.fullmatch(subject) or _label_subject(subject, load()):
                    continue
            if not subject or len(subject) > 100 or not _WORD.search(subject):
                continue
            if intent == "search_chat" and not (quote and rx in _CHAT_WORDS) and not search_words(subject):
                continue  # a subject of common words alone isn't searched (a quoted one is, word for word)
            q = blank() | {"intent": intent, "phrase": subject, "time": "all"}
            if rx in _CHAT_WORDS and not quote:
                q["time"] = period or "last_stream"
            if intent == "first_mention" and n.startswith(("how many times", "how often", "count ", "total times ")):
                q["sort"] = COUNT_MENTIONS  # the answer gives the count, not the first time
            ch = m.group("ch")
            if ch and ch in held.channels:
                q["channel"] = [ch]
            elif ch and ch not in ("chat", "stream", "vod", "vods", "twitch"):
                continue  # "in the pizza place": part of the subject, not a channel
            if quote:
                outside = _WORD.findall(n[:quote.start()] + " " + n[quote.end():])
                q["channel"] = list(dict.fromkeys(token for token in outside if token in held.channels))
                words = load()
                matches, _ = _scan(outside, _base_index(words), words.stop)
                for match in matches:
                    for tag in match.tags:
                        if tag[0] == "time" and (tag[1] != "last_stream" or q["time"] == "all"):
                            q["time"] = tag[1]
            if intent == "search_chat" and rx not in _CHAT_WORDS and not quote:
                flags = load().flags["on_stream"]
                if any(re.search(rf"\b{re.escape(f)}\b", subject) for f in flags):
                    q["reason"] = "on_stream"  # chat alone can't show it: the answer says so
            return q
    return None


def search_words(text: str) -> list[str]:
    from .sql import search_terms  # sql imports nothing from here

    return search_terms(text, strict=True)  # a question of common words alone isn't read as a search


_BEFORE = re.compile(r"(?:(?:and|what about|show me|anything)\s+)?(?:before (?:that|this)(?: moment| range)?|earlier)")
_LAST_HOUR = re.compile(r"(?:(?:and|just|only|what about|in|for)\s+)*(?:the )?(?:last|past) (?:hour|1 hour|60 minutes)")
_ANOTHER = re.compile(r"(?:(?:and )?(?:what about|how about|same for|only in|only on|in|on|for)\s+)?@?(\w+)")
_ORDINAL = re.compile(r"(?:(?:when was|when is|and|show me)\s+)?(?:the )?(\w+) (?:one|mention|time)")
_NEXT = re.compile(
    r"(?:(?:show|give|list)(?: me)? )?(?:the )?next " + _SIZE
    + r"(?: (?:moments?|results?|ones?))?(?: (?:from|in) (?:that|the|this) (?:search|list))?"
)
_BIGGEST = re.compile(r"(?:(?:can|could) you )?(?:show me )?(?:the )?(?:biggest|largest) (?:one|moment)")


def _refinement(question: str, held: Held, previous: dict[str, Any]) -> Parsed | None:
    """Resolve short follow-ups before generic intent words like 'when' and emote slang."""
    n = " ".join(question.lower().split()).rstrip(" ?.!")
    out = previous | {"follow_up": "refine", "ref": None}
    another, ordinal = _ANOTHER.fullmatch(n), _ORDINAL.fullmatch(n)
    if (more := _NEXT.fullmatch(n)) and out["intent"] in ("find_moments", "top_moments"):
        kind = "next"
        out.update(limit=int(more[1]) if more[1].isdigit() else _CARDINALS[more[1]], asks_cause=False)
    elif _BEFORE.fullmatch(n):
        kind = "before"
        if out["intent"] in ("moment_detail", "explain_answer"):
            out.update(intent="moment_detail", sort="newest", at=None, asks_cause=False)
    elif _LAST_HOUR.fullmatch(n):
        kind = "last_hour"
        out.update(at=None)
        if out["intent"] in ("moment_detail", "explain_answer"):
            out.update(intent="count", by="value", about=out["about"] or "doing", asks_cause=False)
    elif another and another[1] in held.channels:
        kind = "channel"
        out.update(channel=[another[1]])
        if out.get("at") and out["at"].count(":") == 1:
            # a clock time was read on the first channel's stream (another day than this channel's);
            # a stream offset carries over
            out["at"] = None
            if out["intent"] in ("moment_detail", "explain_answer"):
                out.update(intent="count", by="value", about=out["about"] or "doing", asks_cause=False)
    elif another and n.startswith(("what about ", "how about ")) and out["intent"] in TEXT_INTENTS:
        kind = "subject"
        out.update(phrase=another[1])
    elif ordinal and out["intent"] == "first_mention" and ORDINALS.get(ordinal[1]):
        kind = "ordinal"
        out.update(sort="posters", ref=ORDINALS[ordinal[1]])
    elif _BIGGEST.fullmatch(n) and out["intent"] in ("find_moments", "top_moments", "count"):
        kind = "biggest"
        out.update(intent="top_moments", sort="posters", limit=1, by=None, about=None)
    else:
        return None
    return Parsed(_tidy(out), kept=[t for t in tokens(previous) if t in tokens(out)], refinement=kind)


def parse(
    question: str,
    scheme: Scheme,
    held: Held,
    previous: dict[str, Any] | None = None,
    window_id: str | None = None,
    *,
    stream_time: bool = False,
    previous_game: bool = False,
) -> Parsed:
    """The query object for ``question`` with no model (see the module docstring)."""
    words = load()
    if previous is not None and previous.get("intent") == "cant_answer":
        previous = None  # a refusal or a can't-answer has no scope to narrow
    reason = refusal(question)
    if reason is not None:
        at, _, _ = _times(_norm(question), stream_time=stream_time)
        return Parsed(blank() | {"intent": "cant_answer", "reason": reason, "at": at}, refused=reason)

    if intro := _EXPLAIN_CROWD.fullmatch(question.strip()):
        question = intro.string[intro.start("question"):]
    cant = cant_read(question)
    if cant is not None:
        return Parsed(blank() | {"intent": "cant_answer", "reason": cant})

    unobservable = _UNOBSERVABLE.search(said := " ".join(_norm(question).split()))
    if unobservable:
        # "was the streamer angry or was chat just trolling": the clause about chat is still answered
        chat = _CHAT_CLAUSE.match(said, unobservable.end())
        if chat is None:
            return Parsed(blank() | {"intent": "cant_answer", "reason": "on_stream"}, unobservable=unobservable.lastgroup)
        question = chat["clause"]

    # The visible Moment constrains the result. It doesn't change what was asked.
    # A scope outside the phrase must not become words in the phrase. Preserve
    # explicit "this stream" even when the user opened an older recording.
    bare = " ".join(question.split()).rstrip(" ?.!")
    suffix = re.search(r"\s+(?:in|on|during|from)\s+(this|the|last|the last)\s+(?:stream|vod)$", bare, re.I)
    if suffix:
        tq = text_question(bare[:suffix.start()], held)
        if tq is not None:
            tq["time"] = "last_stream"
            return Parsed(_tidy(tq), this_recording="last" not in suffix[1].lower())
    tq = text_question(question, held)
    if tq is not None:
        return Parsed(_tidy(tq))
    if previous is not None:
        refined = _refinement(question, held, previous)
        if refined:
            if previous_game and refined.refinement in ("channel", "before", "last_hour"):
                refined.game_question = True
                if refined.refinement != "channel":
                    refined.query["time"] = "last_stream"
            elif previous.get("intent") == "games":
                # a label or a ranking ("only the laughing ones") asks about Moments, not the games
                refined.query["intent"] = "find_moments"
            return refined

    qm = _QUOTED.search(question)
    phrase = qm.group(1).strip() if qm else None
    rest = question[: qm.start()] + " " + question[qm.end() :] if qm else question
    # Possessives can attach to a channel, but not to a quoted search term.
    rest = re.sub(r"\b(\w+)['’]s\b", lambda m: m[1] if m[1].lower() in held.channels else m[0], rest)
    t = _norm(rest)
    at, t, bare_two_part = _times(t, stream_time=stream_time)
    from . import games

    if previous_game and previous and not qm:
        named = games.named_channels(question, held)
        scope_words = re.sub(r"@?(\w+)", lambda m: "" if m[1] in named else m[0], t)
        period = games.scope_followup(scope_words, at, words.sections["time"])
        if period:
            out = blank() | {"intent": "games", "time": period, "at": at, "follow_up": "refine", "channel": named}
            return Parsed(out, game_question=True, refinement="game_scope")
    nums, t = _numbers(t)
    t = re.sub(r"^(?:pull up|look up)\s+", "show ", t)
    toks = _WORD.findall(t)

    index = dict(_base_index(words))
    for name in held.emotes:
        key = tuple(_WORD.findall(name.lower()))
        if key:
            index[key] = (*index.get(key, ()), ("emote", name))
    for ch in held.channels:
        key = tuple(_WORD.findall(ch.lower()))
        if key:
            index[key] = (*index.get(key, ()), ("channel", ch))
    matches, leftover = _scan(toks, index, words.stop)
    usage = None if phrase or _MEAN_QUESTION.search(t) else _unlisted_usage(t, held, leftover)
    if usage:
        phrase = usage
        matches = [m for m in matches if m.words != (usage,)]
        leftover = [word for word in leftover if word != usage]

    vals: dict[str, list[str]] = {k: [] for k in (*VALUE_KEYS, "spread")}
    val_pos: dict[str, int] = {}  # question key -> first position, for "about"
    spread_from_context: set[str] = set()
    is_: list[str] = []
    channels: list[str] = []
    emotes: list[str] = []
    time = sort = about = by = None
    time_from: str | None = None  # "named", "soft" (an adverb) or "verb" (the bare word "stream")
    intents: dict[str, int] = {}
    flags: set[str] = set()
    emote_hits: list[Match] = []
    context = set(words.flags["emote_context"])

    for m in matches:
        if any(tag[0] == "flag" for tag in m.tags):
            flags |= {tag[1] for tag in m.tags if tag[0] == "flag"}
    for m in matches:
        if any(tag[0] == "emote" for tag in m.tags):
            emote_hits.append(m)
            continue
        for tag in m.tags:
            kind = tag[0]
            if kind == "value":
                key, value = tag[1], tag[2]
                if m.words == ("round",) and toks[m.pos + 1:m.pos + 2] == ["here"]:
                    continue  # “round here” describes the community, not a game round
                if m.words in (("game",), ("games",)) and m.pos and toks[m.pos - 1] in ("which", "what"):
                    continue  # "which games had the funniest Moments" asks for the game, not what chat aimed at
                if m.words == ("like",) and m.pos and toks[m.pos - 1] in (
                    "react", "reacted", "reacting", "act", "acted", "acting", "behave", "behaved", "behaving",
                ):
                    continue  # "react like that" says nothing about approval
                if m.words == ("me",) and (
                    "catch_up" in flags or (m.pos and toks[m.pos - 1] in ("give", "show", "tell", "find", "get", "list"))
                ):
                    continue  # recipient of the request, not the target of a reaction
                if m.words == ("how", "do") and (m.pos == 0 or m.pos <= 2 and channels):
                    continue  # a question opening doesn't say the chat was asking questions
                if m.words in (("same", "emote"), ("same", "emotes")) and toks[m.pos + 2:m.pos + 3] == ["as"]:
                    continue  # "the same emotes as last week" compares two periods; it isn't emote spam
                if value not in vals[key]:
                    vals[key].append(value)
                val_pos.setdefault(key, m.pos)
                if key == "spread" and " ".join(m.words) in context:
                    spread_from_context.add(value)
            elif kind == "is" and tag[1] not in is_:
                is_.append(tag[1])
            elif kind == "time":
                # "stream" can be a verb. An explicit period later in the sentence wins. A soft adverb
                # ("overall", "usually") means every stream only when no period is named: "how did chat
                # feel last stream overall" is about the last stream.
                if tag[1] == "all" and " ".join(m.words) in _SOFT_ALL:
                    if time is None or time_from == "verb":
                        time, time_from = "all", "soft"
                elif m.words == ("stream",):
                    if time is None:
                        time, time_from = tag[1], "verb"
                elif (time is None or time_from == "soft" or time == "last_stream"
                      or (time == "all" and tag[1] != "last_stream")):
                    time, time_from = tag[1], "named"
            elif kind == "sort":
                if not _mean_context_skip(m, toks):
                    # A minimum number of participants is a filter, not a request
                    # to sort by crowd size. A unit qualifies the preceding count.
                    if ("min_posters" in nums and tag[1] == "posters" and "most" not in m.words
                            and not (m.pos and toks[m.pos - 1] == "by")):
                        continue
                    sort = tag[1] if m.words == ("per", "minute") else sort or tag[1]
            elif kind == "intent":
                # A metric after "by" describes the ordering. Keep any separate
                # request for a count, e.g. "how many ... by number of lines".
                if tag[1] == "count" and m.words in (("number", "of"), ("count",)):
                    before = m.pos - 1
                    if before >= 0 and toks[before] == "the":
                        before -= 1
                    if before >= 0 and toks[before] in ("by", "highest", "greatest", "largest"):
                        continue
                intents.setdefault(tag[1], m.pos)
            elif kind == "about":
                about = about or tag[1]
            elif kind == "by":
                by = by or tag[1]
            elif kind == "channel" and tag[1] not in channels:
                channels.append(tag[1])
    # In a distribution request, "split" is a grouping instruction, not sentiment.
    if about and re.search(r"\bsplit\b.*\bby\b", t):
        intents["count"] = 0
        by = by or "value"
        if "mixed" in vals["feels"] and not re.search(r"\b(?:mixed|divided|torn)\b", t):
            vals["feels"].remove("mixed")
    if re.search(r"\b(?:why|whyd|what led)\b.*\b(?:brainchat|model)\b", t):
        intents["explain_answer"] = 0
    if re.search(r"\bhow\b.*\b(?:brainchat|model)\b.*\b(?:decide|classify|label|rate|score)\b", t):
        intents["explain_answer"] = 0
    if "why" in flags and re.search(r"\b(?:it|this|that|moment|chat) (?:was |is )?labell?ed\b", t):
        intents["explain_answer"] = 0
        is_ = [x for x in is_ if x != "labeled"]
    if at and "find_moments" in intents and "moment" in toks and "moments" not in toks:
        # A single Moment at a clock time is a detail request, even with "tell me".
        intents.pop("find_moments")
        intents["moment_detail"] = 0
    # A requested change across broadcasts is a trend, even for yes/no wording.
    if by == "stream" and re.search(r"\b(?:get|getting|become|becoming|grew|grow) (?:more|less)\b", t):
        intents["trend"] = 0
    if window_id and re.search(r"\bhow (?:sure|confident)\b.*\b(?:label|classification|model|suggestion|prediction)\b", t):
        intents["explain_answer"] = 0
    if re.search(r"\b(?:reason|rationale|basis) (?:for|behind)\b.*\b(?:label|classification|rating)\b", t):
        intents["explain_answer"] = 0
    if about is None and target_who(question):
        about = "aimed_at"  # "who was chat annoyed at": what the reaction was aimed at
    # an emote name: the emote itself when the question is about the emote, else its slang
    if "explain" in toks and any(m.pos > 0 and toks[m.pos - 1] == "explain" for m in emote_hits):
        intents["emote_meaning"] = 0
    about_emote = bool(flags & {"emote_context"}) or "emote_meaning" in intents
    if emote_hits and any(
        toks[m.pos - 2:m.pos] in (["moments", "with"], ["moment", "with"])
        or (m.pos and toks[m.pos - 1] in ("containing", "featuring"))
        for m in emote_hits
    ):
        about_emote = True  # “Moments with Kappa” names the emote, unlike “chat was Kappa”
        leftover = [w for w in leftover if w not in ("containing", "featuring")]
    for m in emote_hits:
        name = next(tag[1] for tag in m.tags if tag[0] == "emote")
        slang = [tag for tag in m.tags if tag[0] == "value"]
        if about_emote or not slang:
            if name not in emotes:
                emotes.append(name)
        else:
            for _, key, value in slang:
                if value not in vals[key]:
                    vals[key].append(value)
                val_pos.setdefault(key, m.pos)
    has_emote_noun = any(m.words in (("emote",), ("emotes",)) for m in matches)
    if has_emote_noun and "explain_answer" in intents and (emotes or usage) and "explain" in toks:
        intents["emote_meaning"] = intents["explain_answer"]
    if "top_moments" in intents and not (emotes or usage) and has_emote_noun:
        intents.setdefault("top_emotes", intents["top_moments"])
    if "repeated_emotes" in vals["spread"] and "chant" in vals["spread"] and any(
        m.words in (("same", "emote"), ("same", "emotes")) for m in matches
    ):
        vals["spread"].remove("chant")
    if emotes or usage or "top_emotes" in intents:
        vals["spread"] = [v for v in vals["spread"] if v not in spread_from_context]
    if "emote_meaning" in intents and not (emotes or usage) and not _MEAN_QUESTION.search(t):
        del intents["emote_meaning"]  # "was chat mean": not about an emote
        if "critical" not in vals["feels"]:
            vals["feels"].append("critical")
        val_pos.setdefault("feels", 0)
    if by == "channel" and len(channels) < 2 and not any(
        m.words in (("by", "channel"), ("per", "channel"), ("each", "channel")) for m in matches
    ):
        by = None  # "vs" compares channels only when two are named

    if len(channels) > 1 and not by and re.search(r"\b(?:compare|compared|comparison)\b", t):
        by = "channel"

    q = blank()
    for k in (*VALUE_KEYS, "spread"):
        q[k] = vals[k]
    q["is"], q["emote"], q["channel"] = is_, emotes, channels
    q["phrase"], q["at"] = phrase, at
    for k in ("min_posters", "limit", "ref"):
        if k in nums:
            q[k] = nums[k]
    if sort:
        q["sort"] = sort
    q["about"], q["by"] = about, by
    q["asks_cause"] = "why" in flags
    if _CLIP_PICK.fullmatch(said):
        pick = blank() | {"intent": "top_moments", "limit": 1, "time": time or "last_stream"}
        return Parsed(pick, clip_pick=True)
    if "catch_up" in flags:
        q.update(intent="find_moments", sort="oldest", time=time or "last_stream")
        # "what did I miss in the last hour": the recap is of the stream's last hour; words it couldn't
        # place stay visible ("catch me up on the sponsor segment")
        last_hour = _LAST_HOUR.search(" ".join(t.split()))
        if last_hour:
            leftover = [w for w in leftover if w not in _WORD.findall(last_hour[0])]
        return Parsed(_tidy(q), catch_up=True, leftover=leftover, refinement="last_hour" if last_hour else None)
    game = games_question(question)
    if game:
        out = blank() | {
            "intent": "games", "channel": games.named_channels(question, held),
            "time": games.time_scope(question, time), "at": at,
        }
        return Parsed(out, game_question=True, game_detail=None if game == "category" else game)
    has_filters = any(q[k] for k in (*VALUE_KEYS, "spread", "is", "emote")) or phrase is not None
    names_result = "ref" in nums or "result_ref" in flags or window_id is not None
    pointing = at is not None or names_result  # a clock time points at a Moment, not at an answer
    yes_no = bool(toks and toks[0] in YES_NO and has_filters)
    refine = previous is not None and not yes_no and (
        "refine" in flags or (not intents and bool(has_filters or time or at or "min_posters" in nums))
    )
    default = False

    def first_about() -> str | None:
        found = sorted((p, k) for k, p in val_pos.items() if k in KEY_QUESTION)
        return KEY_QUESTION[found[0][1]] if found else None

    def keep_scope() -> None:
        for k in (*VALUE_KEYS, "spread", "is"):
            q[k] = []

    per_result = set(intents) <= {"explain_answer", "moment_detail"}  # "explain that", "what happened in that one"
    if window_id is None and previous is not None and ("ref" in nums or ("result_ref" in flags and per_result)):
        out = dict(previous)
        out.update(follow_up="about_result", ref=nums.get("ref", 1),
                   intent="explain_answer" if "why" in flags or "explain_answer" in intents
                   else "moment_detail")  # fmt: skip
        out["asks_cause"] = "why" in flags
        return Parsed(_tidy(out), leftover=leftover, kept=[t for t in tokens(previous) if t in tokens(out)])

    # In an emote definition, viewers can be the people using the emote.
    # "Viewer count" and other requests for stream events remain unobservable.
    if emotes and "emote_meaning" in intents and "viewers" in flags and all(
        m.words in (("viewers",), ("audience",)) for m in matches if ("flag", "on_stream") in m.tags
    ):
        flags.difference_update({"on_stream", "viewers"})
    viewers = "viewers" in flags
    if not (intents or has_filters or nums or at or time or channels or about or by or sort or
            flags & {"why", "on_stream", "vague", "result_ref"} or refine):
        return Parsed(blank() | {"intent": "cant_answer"}, leftover=leftover)
    explicit = set(nums)
    if time:
        explicit.add("time")
    if sort:
        explicit.add("sort")
    if "top_emotes" in intents:
        q.update(intent="top_emotes", time=time or "last_stream")
        # "the most used emote" asks for one (and anything tied with it); "top emotes" keeps a short list.
        if "limit" not in nums and re.search(r"\bemote\b", t) and not re.search(r"\bemotes\b", t):
            q["limit"] = 1
        return Parsed(_tidy(q), leftover=leftover, explicit=explicit | {"intent"})
    if window_id is not None:
        if re.search(r"\bwhat (?:were|was|are|is|did) .+ (?:complain(?:ing)?|laugh(?:ing)?|cheer(?:ing)?|upset|mad) (?:at|about|for)\b", t):
            about = "aimed_at"
        if "why" in flags or "explain_answer" in intents:
            q["intent"] = "explain_answer"
        elif "on_stream" in flags:  # what chat did in this Moment; the cause stays unknown
            q["about"] = about or first_about()
            keep_scope()
            q.update(intent="moment_detail", asks_cause=True)
        else:
            q["about"] = about or first_about()
            keep_scope()
            q["intent"] = "moment_detail"
        q["time"] = "all"
        return Parsed(_tidy(q), leftover=leftover, viewers=viewers)

    end_point = "moment_detail" in intents and sort in ("newest", "oldest")
    if "on_stream" in flags or ("why" in flags and "explain_answer" not in intents and not names_result):
        q.update(intent="cant_answer", reason="on_stream")  # the labels stay: the closest Moments match them
    elif "emote_meaning" in intents:
        q["intent"] = "emote_meaning"
        if not time:
            q["time"] = "all"
    elif "explain_answer" in intents or ("why" in flags and names_result):
        q["intent"] = "explain_answer"
    elif (pointing or end_point) and not ({"top_moments", "find_moments", "trend"} & set(intents)):
        q["about"] = about or first_about()
        keep_scope()
        q["intent"] = "moment_detail"
    elif "trend" in intents:
        q["intent"] = "trend"
    elif "count" in intents or yes_no:
        q["intent"] = "count"
        if about == "aimed_at" and q["aimed"] and not by and re.search(r"\b(?:how many|count|number of)\b", t):
            # In “count cheers aimed at the guest”, the target is a filter.
            q["about"] = None
        if q["about"] and q["by"] is None:
            q["by"] = "value"  # "how did chat feel about my guest": the feelings, counted
    elif "top_moments" in intents:
        q["intent"] = "top_moments"
    elif "find_moments" in intents or has_filters:
        q["intent"] = "find_moments"
    elif refine:
        # "same for last week"; a label after a games answer ("only the laughing ones") asks about Moments
        q["intent"] = previous["intent"] if previous and previous["intent"] != "games" else "find_moments"
    else:
        q.update(intent="count", by="value", about=q["about"] or "doing")
        default = True

    if time:
        q["time"] = time
    elif q["intent"] == "trend":
        q["time"] = "14d"
    elif q["intent"] == "count" and by == "stream":
        q["time"] = "all"
    elif q["is"] and q["intent"] in ("find_moments", "count", "top_moments"):
        q["time"] = "all"

    if (q["intent"] in STRONG and q["intent"] in intents) or emotes or usage:
        explicit.add("intent")

    # "More A than B" asks for two counts over the same set of Moments.
    # Keep a plain "A or B" as one search, and a comparison to usual as two periods.
    if (q["intent"] in ("count", "find_moments", "trend") and not q["by"] and not q["at"] and not phrase
            and _TWO_WAY.search(_NOT_COMPARED.sub(" ", question.lower()))
            and not re.search(r"\b(?:than usual|over time|(?:(?:more|less|fewer) than|at least) " + _QUANTITY + r")\b",
                              question, re.I)):
        pairs = [key for key in VALUE_KEYS if len(q[key]) == 2]
        if len(pairs) == 1:
            q.update(intent="count", by="value", about=KEY_QUESTION[pairs[0]])
            if not time:
                q["time"] = "last_stream"
            leftover = [w for w in leftover if w not in ("common", "often", "less", "versus", "vs", "compare", "compared")]

    games_by_moment = bool(
        q["intent"] in ("find_moments", "top_moments") and not phrase and _GAMES_BY_MOMENT.search(question)
        # The local list can name each Moment's category, but cannot answer a
        # second question about an event. "...and when?" or a trailing "Last stream only"
        # is still one question: the list already gives each Moment's time.
        and not re.search(
            r"\b(?:and|plus|then) (?:what|why|how|which|who)\b"
            r"|[?]\s+(?:what|why|how|which|who|when|where|did|does|do|was|were|is|are)\b",
            question, re.I,
        )
    )
    if games_by_moment:
        if "hardest" in leftover and q["doing"] == ["laughing"]:
            q["intent"] = "top_moments"
            leftover.remove("hardest")
        if "next" in leftover and re.search(r"\bnext to\b", question, re.I):
            leftover.remove("next")
        leftover = [w for w in leftover if w not in ("name", "names", "title", "titles")]
        # "Which game" asks for context. Only an explicit reaction to the game filters its target.
        if q["aimed"] == ["game_content"] and not re.search(r"\b(?:at|about|to) (?:the )?game\b", question, re.I):
            q["aimed"] = []
        if "limit" not in nums and re.search(r"\b(?:which|what) (?:game|category)\b", question, re.I) and (
            re.search(r"\b(?:moment|hardest|loudest|biggest|strongest|most)\b", question, re.I)
            and not re.search(r"\b(?:moments|parts|times|each|every)\b", question, re.I)
        ):
            q["limit"] = 1
    if q["intent"] == "top_moments" and re.search(r"\bwhat (?:made|got|caused) (?:the )?chat\b", question, re.I):
        q["asks_cause"] = True
    if previous is not None and refine:
        merged = _merge(previous, q, explicit=explicit, strong=set(intents) & set(STRONG))
        if previous.get("intent") == "games":
            merged["intent"] = q["intent"]
        kept = [t for t in tokens(previous) if t in tokens(merged) and not t.startswith("intent:")]
        return Parsed(_tidy(merged), leftover=leftover, kept=kept, viewers=viewers, at_bare_two_part=bare_two_part,
                      explicit=explicit, games_by_moment=games_by_moment)
    return Parsed(_tidy(q), leftover=leftover, default=default, viewers=viewers, at_bare_two_part=bare_two_part,
                  explicit=explicit, games_by_moment=games_by_moment)


def reconcile_model(
    question: str,
    raw: dict[str, Any],
    *,
    schema: dict[str, Any],
    scheme: Scheme | None,
    previous: dict[str, Any] | None,
) -> dict[str, Any]:
    """Ground a hosted reading in the user's words. The caller still runs query.check.

    Hosted JSON has no schema decoder. Only the names in this request's schema are
    available here. A name in the vocabulary alone does not select it as a filter.
    """
    props = schema.get("properties", {})
    if scheme is None or "channel" not in props or "emote" not in props or raw.get("intent") not in INTENTS:
        return raw

    def names(key: str) -> tuple[str, ...]:
        return tuple(props[key].get("items", {}).get("enum", ()))  # null if none held

    held = Held(names("channel"), dict.fromkeys(names("emote"), ()))
    parsed = parse(question, scheme, held, previous=previous)
    literal = parsed.query
    if parsed.refused:
        return literal
    # A model can notice a refusal missed by the word map. Only an on-stream
    # misunderstanding can be corrected by positive evidence about chat.
    if literal["intent"] == "cant_answer" and literal["reason"] in ("make_clip", "streamer_said", "line_count"):
        return literal
    # A recap or a list read in order ("recap the stream chronologically") is a reading of Moments the
    # word map made in full; the model's can't-answer only wins when it is a refusal.
    ordered = "sort" in parsed.explicit and literal["sort"] in ("oldest", "newest") and literal["intent"] in (
        "find_moments", "top_moments"
    )
    if raw["intent"] == "cant_answer" and raw.get("reason") != "on_stream":
        from .answer import REFUSALS  # answer imports this module

        return literal if (parsed.catch_up or parsed.clip_pick or ordered) and raw.get("reason") not in REFUSALS else raw
    if literal["intent"] == "cant_answer" and literal["reason"]:
        return literal
    if parsed.refinement or parsed.catch_up or parsed.clip_pick or literal["follow_up"] == "about_result" or literal["intent"] in TEXT_INTENTS:
        return literal  # an exact reference or lookup has already resolved its subject and scope

    # With unplaced words, the model can supply the missing intent and labels.
    # Keep explicit constraints even when their value happens to equal a default.
    complete = not parsed.leftover and not parsed.default and literal["intent"] != "cant_answer"
    # Recognizing a verb or a quantity alone is not enough to overturn
    # a determination that the requested fact is outside the chat data.
    if raw["intent"] == "cant_answer" and not complete:
        return raw
    merged = dict(raw)
    refine = literal["follow_up"] == "refine"
    # A semantic text search can use wording outside the exact lookup grammar.
    # Its phrase still has to occur verbatim, as checked by query.check.
    ranked = literal["intent"] in ("top_moments", "top_emotes", "trend", "emote_meaning")
    needs_moments = ranked or literal["emote"] or literal["phrase"] or literal["min_posters"]
    if complete or refine or ("intent" in parsed.explicit and (raw["intent"] not in TEXT_INTENTS or needs_moments)):
        for key in ("intent", "reason", "follow_up", "about", "by", "asks_cause"):
            merged[key] = literal[key]
        if literal["intent"] not in TEXT_INTENTS:
            merged["phrase"] = literal["phrase"]
    defaults = blank()
    for key in (*LIST_KEYS, "at", "phrase", "min_posters", "limit", "sort", "time", "ref"):
        if complete or key in parsed.explicit or literal[key] != defaults[key]:
            merged[key] = literal[key]
    if not previous or merged.get("follow_up", "new") == "new":
        merged.update(channel=literal["channel"], emote=literal["emote"])
    return merged


def _merge(prev: dict[str, Any], new: dict[str, Any], *, explicit: set[str], strong: set[str]) -> dict[str, Any]:
    """``prev`` narrowed by ``new``: lists joined (``prev`` first), the scalars ``new`` sets replace."""
    out = dict(prev)
    for k in LIST_KEYS:
        out[k] = list(prev.get(k) or []) + [v for v in new[k] if v not in (prev.get(k) or [])]
    if new["channel"]:
        out["channel"] = new["channel"]  # a named channel replaces the previous filter
    for k in ("phrase", "at", "min_posters", "about", "by", "ref"):
        if new[k] is not None:
            out[k] = new[k]
    for k in ("limit", "sort", "time"):
        if k in explicit:
            out[k] = new[k]
    if strong:
        out["intent"] = new["intent"]
    out["follow_up"] = "refine"
    out["asks_cause"] = bool(new["asks_cause"])
    return out


def _tidy(q: dict[str, Any]) -> dict[str, Any]:
    """Exactly the query keys, in order."""
    b = blank()
    return {k: q.get(k, b[k]) for k in KEYS}
