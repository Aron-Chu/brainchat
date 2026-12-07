"""One ``brainchat.pick/1`` body: its reading, its ``why`` line, its ``pick_id``, and the check.

Everything here is built from label codes, counts and VOD times. No chat text reaches a
body: ``why`` comes from the fixed words in ``VERBS``, ``TARGETS`` and ``SPREADS`` plus one
number, and ``check`` refuses any body ReplayForge's allowlist would refuse, so a bug here
fails on this PC, before anything is sent.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..page.shown import LABEL_SOURCE, MADE_UP_SOURCE, SUGGESTION_SOURCE, Shown
from ..scheme import Scheme

SCHEMA = "brainchat.pick/1"
PLATFORM = "twitch"
# Our scheme version -> the name the contract knows it by. A version missing here is never sent.
CONTRACT_SCHEMES = {"cb_labels_2026_11_06_v1": "labels_v1"}
ANSWER_SOURCES = ("owner_label", "model", "teacher")
BANDS = ("high", "medium", "low")
READING_QUESTIONS = ("doing", "aimed_at", "feeling", "tone")
WHY_MAX = 160
MAX_DOING = 4
MAX_NOT_SURE = 3
MAX_SPAN_S = 90.0
PACE_MAX = 100.0
NO_CLEAR_TONE = "no_clear_tone"  # the tone question's blank answer: sent as null, never as a code

PICK_ID = re.compile(r"bp_[0-9a-f]{12,64}")
_CHANNEL = re.compile(r"[a-z0-9_]{1,25}")
_VOD_ID = re.compile(r"[0-9]{1,20}")
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_PLAIN_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")

# The why line's only words. Each doing code -> (verb phrase, preposition before a target).
VERBS: dict[str, tuple[str, str | None]] = {
    "laughing": ("laughed", "at"),
    "cheering": ("cheered", "for"),
    "shocked": ("was shocked", "by"),
    "tense": ("got tense", "over"),
    "sad": ("turned sad", "about"),
    "asking": ("asked questions", "about"),
    "advising": ("gave advice", "to"),
    "complaining": ("complained", "about"),
    "chatting_as_usual": ("chatted as usual", None),
    "other": ("reacted", "to"),
}
NO_DOING = ("reacted", "to")  # no sure doing, but a target
TARGETS: dict[str, str | None] = {
    "streamer": "the streamer",
    "game_content": "the game",
    "guest": "a guest",
    "chat_itself": "among itself",  # no preposition: "Chat laughed among itself"
    "tech_problem": "a tech problem",
    "unclear": None,
}
SPREADS: dict[str, str | None] = {
    "chant": "in a chant",
    "repeated_emotes": "with repeated emotes",
    "back_and_forth": "back and forth",
    "separate_messages": None,
    "few_posters": None,
}
QUIET_DOINGS = ("chatting_as_usual", "other")  # not a reaction on their own


class PickError(ValueError):
    """A body ReplayForge would refuse. ``code`` is the contract's per-pick error code."""

    def __init__(self, code: str, where: str) -> None:
        super().__init__(f"{code}: {where}")
        self.code = code
        self.where = where


def contract_scheme(version: str) -> str:
    try:
        return CONTRACT_SCHEMES[version]
    except KeyError:
        raise PickError("unknown_scheme", "the label scheme has no name in brainchat.pick/1") from None


def published_codes(scheme: Scheme) -> dict[str, tuple[str, ...]]:
    """The codes each reading field may hold: the lists ReplayForge keeps a reviewed copy of."""
    qs = {q.key: q for q in scheme.questions}
    return {
        "doing": qs["doing"].values,
        "aimed_at": qs["aimed_at"].values,
        "feeling": qs["feeling"].values,
        "tone": qs["tone"].values,  # its blank answer (no_clear_tone) is sent as null
        "spread": scheme.spread_values,
        "not_sure.why": scheme.not_sure_reasons,
    }


# --- reading ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reading:
    doing: tuple[str, ...]
    aimed_at: str | None
    feeling: str | None
    tone: str | None
    spread: str | None
    pace_x: float
    not_sure: tuple[tuple[str, str], ...]  # (question, reason code)
    answer_source: str

    def to_json(self) -> dict[str, Any]:
        return {
            "doing": list(self.doing),
            "aimed_at": self.aimed_at,
            "feeling": self.feeling,
            "tone": self.tone,
            "spread": self.spread,
            "pace_x": self.pace_x,
            "not_sure": [{"q": q, "why": w} for q, w in self.not_sure],
        }

    @property
    def reacted(self) -> bool:
        """True when chat did something other than chat as usual."""
        return any(d not in QUIET_DOINGS for d in self.doing)


def pace(value: float | None) -> float:
    """Pace against chat's usual, 0-100 with one decimal (0 when unknown)."""
    if value is None or not math.isfinite(value) or value < 0:
        return 0.0
    return round(min(value, PACE_MAX), 1)


def reading(
    scheme: Scheme,
    shown: Mapping[str, Shown],
    *,
    spread: str | None,
    pace_x: float | None,
    made_up_ok: bool,
) -> Reading:
    """The pick's reading from one window's shown answers (``page.shown``).

    A model trained on made-up labels answers only for made-up channels (``made_up_ok``);
    for any other channel its answers count as no answer. Not-sure reasons go out only
    when they are scheme codes (the label's own reasons, or "needs review"); a model under
    its threshold is simply no answer.
    """
    codes = published_codes(scheme)
    values: dict[str, Any] = {"doing": (), "aimed_at": None, "feeling": None, "tone": None}
    doubts: list[tuple[str, str]] = []
    sources: set[str] = set()
    for q in READING_QUESTIONS:
        s = shown.get(q)
        if s is None:
            continue
        if s.source == MADE_UP_SOURCE and not made_up_ok:
            continue
        source = _answer_source(s)
        if s.sure:
            allowed = codes[q]
            vals = tuple(v for v in s.values if v in allowed)
            if q == "doing":
                values[q] = vals[:MAX_DOING]
            elif vals:
                values[q] = vals[0]
            if vals:
                sources.add(source)
            continue
        reason = next((r for r in s.reasons if r in scheme.not_sure_reasons), None)
        if reason is not None:
            doubts.append((q, reason))
            sources.add(source)
    if spread not in codes["spread"]:
        spread = None
    for source in ("teacher", "model", "owner_label"):  # the weakest source a reading leans on
        if source in sources:
            answer = source
            break
    else:
        answer = "model"  # no answer at all: the pick rests on BrainChat's counts
    return Reading(
        doing=values["doing"],
        aimed_at=values["aimed_at"],
        feeling=values["feeling"],
        tone=values["tone"],
        spread=spread,
        pace_x=pace(pace_x),
        not_sure=tuple(doubts[:MAX_NOT_SURE]),
        answer_source=answer,
    )


def _answer_source(s: Shown) -> str:
    if s.source == LABEL_SOURCE:
        return "owner_label"
    if s.source == SUGGESTION_SOURCE:
        return "teacher"
    return "model"


# --- why ----------------------------------------------------------------------------------------


def pace_text(x: float) -> str:
    return f"{x:.1f}".removesuffix(".0")


def why(r: Reading) -> str:
    """One line from the fixed templates: "Chat laughed at the streamer in a chant, about 6.1x its usual pace"."""
    doing = [d for d in r.doing if d in VERBS]
    if len(doing) > 1:
        doing = [d for d in doing if d != "chatting_as_usual"] or doing
    doing = doing[:2]
    target = TARGETS.get(r.aimed_at) if r.aimed_at else None
    if doing:
        verbs = [VERBS[d][0] for d in doing]
        prep = VERBS[doing[-1]][1]
        verb = " and ".join(verbs)
    elif target:
        verb, prep = NO_DOING
    else:
        verb, prep = "moved", None
    words = ["Chat", verb]
    if target:
        if r.aimed_at == "chat_itself" or prep is None:
            words.append(target if r.aimed_at == "chat_itself" else "")
        else:
            words += [prep, target]
    spread = SPREADS.get(r.spread) if r.spread else None
    if spread:
        words.append(spread)
    line = " ".join(w for w in words if w)
    if r.pace_x > 0:
        line += f", about {pace_text(r.pace_x)}x its usual pace"
    return line


def why_vocabulary() -> frozenset[str]:
    """Every word ``why`` may use, lowercased (numbers aside)."""
    phrases = ["Chat", "and", "moved", "about", "x", "its", "usual", "pace", *NO_DOING]
    phrases += [v for v, p in VERBS.values()] + [p for v, p in VERBS.values() if p]
    phrases += [t for t in TARGETS.values() if t] + [s for s in SPREADS.values() if s]
    return frozenset(w.lower() for p in phrases for w in p.split())


WHY_TOKEN = re.compile(r"[0-9]+(?:\.[0-9])?x|[A-Za-z]+")


def why_words(line: str) -> list[str]:
    """``why``'s words, lowercased, with "6.1x" split into a number and "x"."""
    out: list[str] = []
    for t in WHY_TOKEN.findall(line):
        out += ["<n>", "x"] if t[0].isdigit() else [t.lower()]
    return out


# --- ids, ranks, bodies -------------------------------------------------------------------------


Ranges = tuple[tuple[float, float] | None, tuple[float, float]]  # (setup or None, moment), VOD seconds


def secs(ms: int) -> float:
    """Milliseconds as seconds with one decimal."""
    return round(ms / 1000, 1)


def pick_id(vod_id: str, ranges: Ranges, scheme_version: str) -> str:
    """``bp_`` + 24 hex: the VOD, the ranges and the scheme version (never the rank)."""
    setup, moment = ranges
    parts = [
        SCHEMA,
        PLATFORM,
        vod_id,
        f"{setup[0]:.1f}-{setup[1]:.1f}" if setup else "-",
        f"{moment[0]:.1f}-{moment[1]:.1f}",
        scheme_version,
    ]
    return "bp_" + hashlib.sha256("|".join(parts).encode()).hexdigest()[:24]


def band(position: int, of: int) -> str:
    """Thirds of the stream's ranked picks: high, medium, low."""
    if position <= math.ceil(of / 3):
        return "high"
    if position <= math.ceil(2 * of / 3):
        return "medium"
    return "low"


def build(
    *,
    channel: str,
    vod_id: str,
    vod_start: str,
    ranges: Ranges,
    r: Reading,
    position: int,
    of: int,
    scheme_version: str,
    brainchat_version: str,
) -> dict[str, Any]:
    setup, moment = ranges
    body = {
        "schema": SCHEMA,
        "pick_id": pick_id(vod_id, ranges, scheme_version),
        "source": {
            "platform": PLATFORM,
            "channel": channel,
            "vod_id": vod_id,
            "started_at": vod_start,
            "candidate_id": None,  # matching a StreamPulse Moment is not built: never claim one
        },
        "ranges": ([{"role": "setup", "start_s": setup[0], "end_s": setup[1]}] if setup else [])
        + [{"role": "moment", "start_s": moment[0], "end_s": moment[1]}],
        "reading": r.to_json(),
        "why": why(r),
        "rank": {"position": position, "of": of, "band": band(position, of)},
        "provenance": {
            "brainchat": brainchat_version,
            "scheme": contract_scheme(scheme_version),
            "answer_source": r.answer_source,
        },
    }
    return body


def canonical(body: Mapping[str, Any]) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical(body).encode()).hexdigest()


# --- the check: ReplayForge's allowlist, mirrored ------------------------------------------------

_KEYS = {
    "": {"schema", "pick_id", "source", "ranges", "reading", "why", "rank", "provenance"},
    "source": {"platform", "channel", "vod_id", "started_at", "candidate_id"},
    "range": {"role", "start_s", "end_s"},
    "reading": {"doing", "aimed_at", "feeling", "tone", "spread", "pace_x", "not_sure"},
    "not_sure": {"q", "why"},
    "rank": {"position", "of", "band"},
    "provenance": {"brainchat", "scheme", "answer_source"},
}


def _obj(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PickError("invalid_pick", f"{where or 'pick'} must be an object")
    extra = value.keys() - _KEYS[where.split(".")[-1] if where else ""]
    if extra:
        raise PickError("unknown_field", f"{where or 'pick'} has {len(extra)} unknown key(s)")
    missing = _KEYS[where.split(".")[-1] if where else ""] - value.keys()
    if missing and not (where == "source" and missing == {"candidate_id"}):
        raise PickError("invalid_pick", f"{where or 'pick'} misses {sorted(missing)}")
    return value


def _num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check(body: Any, scheme: Scheme) -> None:
    """Raise ``PickError`` for any body ReplayForge's allowlist would refuse."""
    b = _obj(body, "")
    if b["schema"] != SCHEMA:
        raise PickError("invalid_pick", "schema")
    if not isinstance(b["pick_id"], str) or not PICK_ID.fullmatch(b["pick_id"]):
        raise PickError("invalid_pick", "pick_id")
    s = _obj(b["source"], "source")
    if s["platform"] != PLATFORM:
        raise PickError("invalid_pick", "source.platform")
    if not isinstance(s["channel"], str) or not _CHANNEL.fullmatch(s["channel"]):
        raise PickError("invalid_pick", "source.channel")
    if not isinstance(s["vod_id"], str) or not _VOD_ID.fullmatch(s["vod_id"]):
        raise PickError("invalid_pick", "source.vod_id")
    if not isinstance(s["started_at"], str) or not _UTC.fullmatch(s["started_at"]):
        raise PickError("invalid_pick", "source.started_at")
    if s.get("candidate_id") is not None:
        raise PickError("invalid_pick", "source.candidate_id")  # BrainChat never claims a Moment yet
    _check_ranges(b["ranges"])
    _check_reading(b["reading"], scheme)
    w = b["why"]
    if not isinstance(w, str) or not w or len(w) > WHY_MAX or not w.isprintable():
        raise PickError("invalid_pick", "why")
    vocab = why_vocabulary()
    if any(t != "<n>" and t not in vocab for t in why_words(w)) or re.search(r"[^A-Za-z0-9., ]", w):
        raise PickError("invalid_pick", "why holds a word outside the fixed templates")
    r = _obj(b["rank"], "rank")
    pos, of = r["position"], r["of"]
    if type(pos) is not int or type(of) is not int or not 1 <= pos <= of:
        raise PickError("invalid_pick", "rank")
    if r["band"] not in BANDS:
        raise PickError("invalid_pick", "rank.band")
    p = _obj(b["provenance"], "provenance")
    if not isinstance(p["brainchat"], str) or not _PLAIN_VERSION.fullmatch(p["brainchat"]):
        raise PickError("invalid_pick", "provenance.brainchat")
    if p["scheme"] != contract_scheme(scheme.version):
        raise PickError("unknown_scheme", "provenance.scheme")
    if p["answer_source"] not in ANSWER_SOURCES:
        raise PickError("unknown_code", "provenance.answer_source")


def _check_ranges(ranges: Any) -> None:
    if not isinstance(ranges, list) or not 1 <= len(ranges) <= 2:
        raise PickError("invalid_pick", "ranges")
    items = [_obj(x, "range") for x in ranges]
    for x in items:
        if x["role"] not in ("setup", "moment") or not _num(x["start_s"]) or not _num(x["end_s"]):
            raise PickError("invalid_pick", "ranges")
        if not 0 <= x["start_s"] < x["end_s"]:
            raise PickError("invalid_pick", "ranges: 0 <= start_s < end_s")
    roles = [x["role"] for x in items]
    if roles not in (["moment"], ["setup", "moment"]):
        raise PickError("invalid_pick", "ranges: one moment, at most one setup before it")
    if len(items) == 2 and items[0]["end_s"] > items[1]["start_s"]:
        raise PickError("invalid_pick", "ranges: the setup ends after the moment starts")
    if items[-1]["end_s"] - items[0]["start_s"] > MAX_SPAN_S:
        raise PickError("invalid_pick", "ranges: the whole span is over 90 s")


def _check_reading(value: Any, scheme: Scheme) -> None:
    r = _obj(value, "reading")
    codes = published_codes(scheme)
    doing = r["doing"]
    if not isinstance(doing, list) or len(doing) > MAX_DOING or len(set(map(str, doing))) != len(doing):
        raise PickError("invalid_pick", "reading.doing")
    if any(d not in codes["doing"] for d in doing):
        raise PickError("unknown_code", "reading.doing")
    for q in ("aimed_at", "feeling", "tone", "spread"):
        if r[q] is not None and r[q] not in codes[q]:
            raise PickError("unknown_code", f"reading.{q}")
    x = r["pace_x"]
    if not _num(x) or not 0 <= x <= PACE_MAX or round(x, 1) != x:
        raise PickError("invalid_pick", "reading.pace_x")
    doubts = r["not_sure"]
    if not isinstance(doubts, list) or len(doubts) > MAX_NOT_SURE:
        raise PickError("invalid_pick", "reading.not_sure")
    for d in doubts:
        d = _obj(d, "not_sure")
        if d["q"] not in READING_QUESTIONS:
            raise PickError("invalid_pick", "reading.not_sure.q")
        if d["why"] not in codes["not_sure.why"]:
            raise PickError("unknown_code", "reading.not_sure.why")


def without_start(body: Mapping[str, Any]) -> str:
    """The body as stored: canonical JSON without ``source.started_at`` (the VOD row keeps it).

    The store never holds the word that key carries (``store.py``: P0 checks the database bytes)."""
    b = json.loads(canonical(body))
    b["source"].pop("started_at")
    return canonical(b)


def with_start(stored: str, vod_start: str) -> dict[str, Any]:
    """``without_start`` undone: the body exactly as it was built."""
    b = json.loads(stored)
    src = b["source"]
    b["source"] = {**{k: src[k] for k in ("platform", "channel", "vod_id")}, "started_at": vod_start,
                   "candidate_id": src.get("candidate_id")}  # fmt: skip
    return b


def ranges_of(body: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    return body["ranges"]
