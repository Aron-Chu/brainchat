"""One VOD's picks: a span per Moment, a reading, a rank, and the bodies to send.

Ranked once, after the whole stream is scored: chat reacting (any doing besides chatting
as usual) first, then chat's pace against its usual, then posters, then messages, then the
earlier Moment. A Moment whose span overlaps a better one's is dropped, and so are
Moments in a muted part of the VOD, outside it, or matching a skip rule (``SKIP``), and
raided or bot-heavy Moments (``crowd``) unless the channel lets them in (``keep_flagged``).
``of`` is the number of Moments left; the best ``SEND_PER_VOD`` go out.

Reads message times (``rel_ms``) and counts only, never message text: ``crowd.count`` reads
a window's lines and gives back numbers.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import crowd, paths
from ..export_format import WINDOW_MS
from ..page import activity
from ..page.shown import shown as shown_answers
from ..scheme import Scheme
from ..store import Store
from . import body as pb
from .span import Span, pick_span
from .vods import Muted, overlaps_muted

SEND_PER_VOD = 5  # D1: drafts per stream; ReplayForge drafts in rank order
# Moments never sent (IDEAS.md's example rule): a tech problem is not a clip, and a hostile
# moment risks pointing a clip at someone.
SKIP = {"aimed_at": frozenset({"tech_problem"}), "tone": frozenset({"hostile"})}
NOT_SCORED = frozenset({"no_model", "no_prediction"})
MADE_UP_CHANNEL = re.compile(r"fakechan[0-9]+")
REVIEW_EMOTES = paths.REPO_ROOT / "config" / "review_emotes.json"


@dataclass(frozen=True)
class Vod:
    vod_id: str
    stream_id: str
    channel: str
    start_at: datetime
    length_s: int | None
    appeared_at: datetime
    muted: Muted | None


@dataclass(frozen=True)
class Candidate:
    window_id: str
    ranges: pb.Ranges
    reading: pb.Reading
    posters: int
    messages: int
    anchor_s: float

    def key(self) -> tuple[Any, ...]:
        return (not self.reading.reacted, -self.reading.pace_x, -self.posters, -self.messages, self.anchor_s,
                self.window_id)  # fmt: skip


@dataclass(frozen=True)
class Planned:
    scored: bool
    picks: tuple[tuple[str, dict[str, Any]], ...]  # (window_id, body), best first; window IDs stay local
    of: int
    skipped: Counter[str]


def review_ids(path: Path = REVIEW_EMOTES) -> frozenset[str]:
    """The emote IDs on the review list; none when the file is missing or malformed."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return frozenset()
    ids = doc.get("ids") if isinstance(doc, dict) else None
    return frozenset(x for x in ids if isinstance(x, str) and x) if isinstance(ids, list) else frozenset()


def utc_text(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def plan(
    store: Store,
    scheme: Scheme,
    models_dir: Path,
    vod: Vod,
    now: datetime,
    *,
    brainchat_version: str,
    send: int = SEND_PER_VOD,
    keep_flagged: bool = False,
) -> Planned:
    """The VOD's best picks as bodies, or ``scored=False`` while a Moment still waits for a model.

    Raided and bot-heavy Moments are left out (``raid``, ``bot_heavy``) unless ``keep_flagged``."""
    skipped: Counter[str] = Counter()
    with store.lock:
        rows = store.conn.execute(
            "SELECT window_id FROM windows WHERE stream_id = ? AND anchor_kind = 'moment' AND text_state = 'present'"
            " ORDER BY anchor_at, window_id",
            (vod.stream_id,),
        ).fetchall()
    ids = [r[0] for r in rows]
    answers = shown_answers(store, scheme, models_dir, ids, review_ids=review_ids(), use_suggestions=True)
    if not ids or any(_waiting(answers.get(w, {})) for w in ids):
        return Planned(scored=False, picks=(), of=0, skipped=skipped)
    pace_of = _pace(store, vod, now)
    made_up_ok = bool(MADE_UP_CHANNEL.fullmatch(vod.channel))
    found: list[Candidate] = []
    for w in ids:
        c, why_not = _candidate(store, scheme, vod, w, answers.get(w, {}), pace_of, made_up_ok, keep_flagged)
        if c is None:
            skipped[why_not] += 1
        else:
            found.append(c)
    found.sort(key=Candidate.key)
    kept: list[Candidate] = []
    for c in found:
        if any(_overlap(c.ranges, k.ranges) for k in kept):
            skipped["overlap"] += 1
        else:
            kept.append(c)
    of = len(kept)
    bodies = tuple(
        (
            c.window_id,
            pb.build(
                channel=vod.channel,
                vod_id=vod.vod_id,
                vod_start=utc_text(vod.start_at),
                ranges=c.ranges,
                r=c.reading,
                position=i,
                of=of,
                scheme_version=scheme.version,
                brainchat_version=brainchat_version,
            ),
        )
        for i, c in enumerate(kept[:send], start=1)
    )
    for _, b in bodies:
        pb.check(b, scheme)  # fail closed: a body ReplayForge would refuse never leaves this function
    return Planned(scored=True, picks=bodies, of=of, skipped=skipped)


def _waiting(answers: dict[str, Any]) -> bool:
    s = answers.get("doing")
    return s is None or (not s.sure and s.kind == "none" and any(r in NOT_SCORED for r in s.reasons))


def _candidate(
    store: Store,
    scheme: Scheme,
    vod: Vod,
    window_id: str,
    answers: dict[str, Any],
    pace_of: Any,
    made_up_ok: bool,
    keep_flagged: bool,
) -> tuple[Candidate | None, str]:
    w = store.window(window_id)
    with store.lock:
        times = [r[0] for r in store.conn.execute("SELECT rel_ms FROM messages WHERE window_id = ? ORDER BY rel_ms",
                                                   (window_id,))]  # fmt: skip
        frow = store.conn.execute("SELECT json FROM features WHERE window_id = ?", (window_id,)).fetchone()
    span = pick_span(times, WINDOW_MS)
    if span is None:
        return None, "no_chat"
    offset_ms = round((w.start_at - vod.start_at).total_seconds() * 1000)
    ranges = _vod_ranges(span, offset_ms)
    start, end = (ranges[0] or ranges[1])[0], ranges[1][1]
    if start < 0 or (vod.length_s is not None and end > vod.length_s):
        return None, "outside_vod"
    if vod.muted and overlaps_muted(start, end, vod.muted):
        return None, "muted"
    flag = None if keep_flagged else crowd.count(store.messages(window_id)).flag
    if flag is not None:
        return None, flag
    feats = json.loads(frow[0]) if frow else {}
    r = pb.reading(
        scheme,
        answers,
        spread=feats.get("spread"),
        pace_x=pace_of(w, span, times),
        made_up_ok=made_up_ok,
    )
    if r.aimed_at in SKIP["aimed_at"] or r.tone in SKIP["tone"]:
        return None, "skip_rule"
    return (
        Candidate(
            window_id=window_id,
            ranges=ranges,
            reading=r,
            posters=int(feats.get("distinct_posters", 0)),
            messages=int(feats.get("n_messages", len(times))),
            anchor_s=(w.anchor_at - vod.start_at).total_seconds(),
        ),
        "",
    )


def _vod_ranges(span: Span, offset_ms: int) -> pb.Ranges:
    def conv(r: tuple[int, int]) -> tuple[float, float]:
        return pb.secs(offset_ms + r[0]), pb.secs(offset_ms + r[1])

    return (conv(span.setup) if span.setup else None, conv(span.moment))


def _overlap(a: pb.Ranges, b: pb.Ranges) -> bool:
    a0, a1 = (a[0] or a[1])[0], a[1][1]
    b0, b1 = (b[0] or b[1])[0], b[1][1]
    return a0 < b1 and b0 < a1


def _pace(store: Store, vod: Vod, now: datetime) -> Any:
    """Chat's pace at a Moment against its usual: people chatting per 10 s from the stream's
    counts where they exist, else messages per second in the moment range against the stream's
    usual window."""
    a = store.stream_activity(vod.stream_id, now=now)
    if a is not None:
        usual = activity.usual_pace(store.channel_activity(vod.channel, now=now))
        if usual:

            def from_counts(w: Any, span: Span, times: list[int]) -> float | None:
                peak = activity.peak_near(a, w.anchor_at)
                return None if peak is None else peak / usual

            return from_counts
    usual_rate = _usual_rate(store, vod.stream_id)

    def from_messages(w: Any, span: Span, times: list[int]) -> float | None:
        lo, hi = span.moment
        if usual_rate is None or hi <= lo:
            return None
        rate = sum(1 for t in times if lo <= t < hi) / ((hi - lo) / 1000)
        return rate / usual_rate

    return from_messages


def _usual_rate(store: Store, stream_id: str) -> float | None:
    """Median messages per second over the stream's ordinary windows (all windows under 3)."""
    with store.lock:
        rows = store.conn.execute(
            "SELECT w.anchor_kind, COUNT(m.message_id) FROM windows w LEFT JOIN messages m ON m.window_id = w.window_id"
            " WHERE w.stream_id = ? AND w.text_state = 'present' GROUP BY w.window_id",
            (stream_id,),
        ).fetchall()
    ordinary = [n for kind, n in rows if kind == "ordinary"]
    counts: Iterable[int] = ordinary if len(ordinary) >= 3 else [n for _, n in rows]
    rates = [n / (WINDOW_MS / 1000) for n in counts]
    if not rates or statistics.median(rates) <= 0:
        return None
    return float(statistics.median(rates))
