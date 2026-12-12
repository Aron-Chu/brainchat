"""The pick outbox: which VODs are due, the frozen bodies, sending, retries, caps and results.

Tables (created here, on first use, so a store without picks holds none of them):

- ``pick_vods``: one row per VOD (a restarted stream is two VODs, so two rows). ``appeared_at``
  is when the VOD was complete (the stream's end); picks are planned from 1 h after it and
  given up 14 days after it (``GIVE_UP_AFTER``). That was when BrainChat's own copy of the chat
  went too; since 9 Dec 2026 chat text lives 60 days, so the 14 days are the picks' own limit.
- ``pick_channels``: the owner's per-channel switch (D3). Off unless marked; nothing is
  planned or sent for a channel that isn't marked. ``rf_check`` is ReplayForge's word on the
  channel (below), reset whenever the channel is marked or BrainChat links again.
- ``pick_flagged``: channels whose raided and bot-heavy Moments may be picks (decision 5:
  they're left out unless the owner lets them in); a row is the switch on.
- ``pick_outbox``: one row per pick, its body frozen when the VOD is planned (ranked once).
  The body is stored without ``source.started_at`` (see ``body.without_start``).
- ``pick_feedback``: what the person did with each pick, from ReplayForge's results feed,
  stored as origin ``review``. Nothing here labels a window: the one-tap label is the page's.
- ``pick_link``: the link's dates, its state and the feed cursor (the token itself is in
  Credential Manager).

Sending: one request per VOD, best rank first. Timeouts, 429 and 5xx retry with backoff
(2 min doubling, at most 6 h, Retry-After respected); 401 or 403 stops the run and asks to
link again, counting no attempt. A refused pick is sent again only when its cause changes:
``daily_cap_reached`` on the next UTC day, a gate refusal (invite list, source
authorization, a hold) once the owner marks the channel again, a whole-request refusal
(413, 422) after BrainChat's version changes. Any other refusal is final. At most
``DAILY_PICKS`` picks are accepted per UTC day, as ReplayForge counts them.

The channel check: only ReplayForge knows whether a channel belongs to the linked workspace
(its source authorization), and the link's scopes can't ask. So a channel's picks go only once
ReplayForge has accepted one: until then each run sends that channel's best due pick alone
and holds the rest (``channel_unconfirmed``). A gate refusal (``GATE_CODES``) marks the channel
refused, and every pick of it is held (``channel_refused``) until the owner marks it again.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from ..export_format import iso, parse_dt
from ..scheme import Scheme
from ..store import Store
from . import body as pb
from . import plan as planner
from . import vods as vodcheck
from .replayforge import MAX_PICKS, SKIP_REASONS, FeedItem, ReplayForge, SendReply

DUE_AFTER = timedelta(hours=1)
GIVE_UP_AFTER = timedelta(days=14)
DAILY_PICKS = 100  # D1: picks kept per day
BACKOFF_FIRST = timedelta(minutes=2)
BACKOFF_MAX = timedelta(hours=6)
LINK_UNUSED = timedelta(days=30)
LINK_TOTAL = timedelta(days=90)
LINK_WARN = timedelta(days=7)
FEED_PAGES = 50  # per run
GATE_CODES = ("invite_gate_rejected", "source_not_authorized", "source_admission_held")
REQUEST_CODES = ("too_many_picks", "invalid_envelope")
ACCEPTED = ("drafted", "idea")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS pick_vods (
    vod_id       TEXT PRIMARY KEY,
    stream_id    TEXT NOT NULL UNIQUE,
    channel      TEXT NOT NULL,
    vod_start_at TEXT,
    length_s     INTEGER,
    appeared_at  TEXT,
    state        TEXT NOT NULL DEFAULT 'waiting'
                 CHECK (state IN ('waiting', 'planned', 'gone', 'other_channel', 'expired')),
    muted_json   TEXT,
    checked_at   TEXT,
    origin       TEXT NOT NULL CHECK (origin IN ('export', 'demo')),
    planned_of   INTEGER
);
CREATE TABLE IF NOT EXISTS pick_channels (
    channel    TEXT PRIMARY KEY,
    marked     INTEGER NOT NULL CHECK (marked IN (0, 1)),
    changed_at TEXT NOT NULL,
    rf_check   TEXT NOT NULL DEFAULT 'unconfirmed' CHECK (rf_check IN ('unconfirmed', 'confirmed', 'refused'))
);
CREATE TABLE IF NOT EXISTS pick_flagged (
    channel    TEXT PRIMARY KEY,
    changed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pick_outbox (
    pick_id         TEXT PRIMARY KEY,
    vod_id          TEXT NOT NULL REFERENCES pick_vods (vod_id),
    window_id       TEXT NOT NULL,
    channel         TEXT NOT NULL,
    position        INTEGER NOT NULL,
    body_json       TEXT NOT NULL,
    body_digest     TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('planned', 'drafted', 'idea', 'refused', 'expired')),
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TEXT,
    last_error      TEXT,
    refused_code    TEXT,
    refused_cause   TEXT,
    support_id      TEXT,
    warning         TEXT,
    duplicate       INTEGER NOT NULL DEFAULT 0 CHECK (duplicate IN (0, 1)),
    planned_at      TEXT NOT NULL,
    sent_at         TEXT,
    accepted_day    TEXT
);
CREATE INDEX IF NOT EXISTS pick_outbox_vod ON pick_outbox (vod_id, position);
CREATE TABLE IF NOT EXISTS pick_feedback (
    pick_id     TEXT PRIMARY KEY REFERENCES pick_outbox (pick_id),
    origin      TEXT NOT NULL CHECK (origin = 'review'),
    result      TEXT NOT NULL CHECK (result IN ('kept', 'fixed', 'skipped')),
    reason      TEXT CHECK (reason IS NULL OR reason IN ({", ".join(f"'{r}'" for r in SKIP_REASONS)})),
    fix         TEXT NOT NULL CHECK (fix IN ('trim', 'caption', 'layout', 'none')),
    picked      TEXT CHECK (picked IS NULL OR picked IN ('A', 'B')),
    decided_at  TEXT NOT NULL,
    received_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pick_link (
    id           INTEGER PRIMARY KEY CHECK (id = 1),
    api          TEXT NOT NULL,
    linked_at    TEXT NOT NULL,
    last_used_at TEXT NOT NULL,
    state        TEXT NOT NULL CHECK (state IN ('linked', 'relink')),
    feed_cursor  TEXT
);
"""


def ensure(store: Store) -> None:
    with store.lock:
        if store.conn.in_transaction:
            raise RuntimeError("picks.outbox.ensure runs outside a transaction")
        store.conn.executescript(SCHEMA)


def _day(now: datetime) -> str:
    return now.astimezone(timezone.utc).strftime("%Y-%m-%d")


def _dt(value: str | None) -> datetime | None:
    return parse_dt(value) if value else None


# --- channels (D3) -----------------------------------------------------------------------------


def set_channel(store: Store, channel: str, on: bool, now: datetime) -> None:
    """Mark or unmark a channel. Marking it again lets its gate-refused picks go again, and
    ReplayForge checks the channel again (its first pick goes alone)."""
    with store.transaction() as c:
        c.execute(
            "INSERT INTO pick_channels (channel, marked, changed_at, rf_check) VALUES (?, ?, ?, 'unconfirmed')"
            " ON CONFLICT (channel) DO UPDATE SET marked = excluded.marked, changed_at = excluded.changed_at,"
            " rf_check = 'unconfirmed'",
            (channel, int(on), iso(now)),
        )


def set_flagged(store: Store, channel: str, on: bool, now: datetime) -> None:
    """Let a channel's raided and bot-heavy Moments be picks, or leave them out again (the
    default). Applies to VODs planned from now on: a planned VOD is ranked once."""
    with store.transaction() as c:
        if on:
            c.execute("INSERT OR REPLACE INTO pick_flagged (channel, changed_at) VALUES (?, ?)", (channel, iso(now)))
        else:
            c.execute("DELETE FROM pick_flagged WHERE channel = ?", (channel,))


def flagged_in(store: Store) -> frozenset[str]:
    """The channels whose raided and bot-heavy Moments may be picks."""
    with store.lock:
        return frozenset(r[0] for r in store.conn.execute("SELECT channel FROM pick_flagged"))


@dataclass(frozen=True)
class Channel:
    name: str
    on: bool
    changed_at: datetime
    rf_check: str  # unconfirmed | confirmed | refused


def channels(store: Store) -> list[Channel]:
    with store.lock:
        rows = store.conn.execute(
            "SELECT channel, marked, changed_at, rf_check FROM pick_channels ORDER BY channel"
        ).fetchall()
    return [Channel(ch, bool(m), parse_dt(at), chk) for ch, m, at, chk in rows]


def _set_check(store: Store, channel: str, verdict: str) -> None:
    with store.transaction() as c:
        c.execute("UPDATE pick_channels SET rf_check = ? WHERE channel = ?", (verdict, channel))


def _marked(c: Any, channel: str) -> str | None:
    row = c.execute("SELECT marked, changed_at FROM pick_channels WHERE channel = ?", (channel,)).fetchone()
    return row[1] if row and row[0] else None


# --- VODs ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VodRow:
    vod: planner.Vod | None  # None until its start is known
    vod_id: str
    stream_id: str
    channel: str
    appeared_at: datetime | None
    state: str
    origin: str
    planned_of: int | None
    checked_at: datetime | None = None


def put_vod(
    store: Store,
    *,
    vod_id: str,
    stream_id: str,
    channel: str,
    origin: str,
    start_at: datetime | None = None,
    length_s: int | None = None,
    appeared_at: datetime | None = None,
    muted: vodcheck.Muted | None = None,
) -> bool:
    """Record a VOD once. Returns False when it was already there."""
    with store.transaction() as c:
        cur = c.execute(
            "INSERT OR IGNORE INTO pick_vods (vod_id, stream_id, channel, vod_start_at, length_s, appeared_at,"
            " muted_json, origin) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (vod_id, stream_id, channel, iso(start_at) if start_at else None, length_s,
             iso(appeared_at) if appeared_at else None, None if muted is None else json.dumps(muted), origin),
        )  # fmt: skip
        return cur.rowcount == 1


def find_vods(store: Store, now: datetime) -> int:
    """Record the VOD behind every ``twvod-<id>`` stream not yet recorded. Returns how many."""
    with store.lock:
        rows = store.conn.execute(
            "SELECT w.stream_id, MIN(w.channel) FROM windows w"
            " WHERE w.stream_id LIKE 'twvod-%' AND w.stream_id NOT IN (SELECT stream_id FROM pick_vods)"
            " GROUP BY w.stream_id ORDER BY w.stream_id"
        ).fetchall()
    n = 0
    for stream_id, channel in rows:
        vod_id = stream_id.removeprefix("twvod-")
        if not vod_id.isdigit():
            continue
        a = store.stream_activity(stream_id, now=now)
        n += put_vod(
            store,
            vod_id=vod_id,
            stream_id=stream_id,
            channel=channel,
            origin="export",
            start_at=a.started_at if a else None,
            appeared_at=a.ended_at if a else None,
        )
    return n


def vod_rows(store: Store) -> list[VodRow]:
    with store.lock:
        rows = store.conn.execute(
            "SELECT vod_id, stream_id, channel, vod_start_at, length_s, appeared_at, state, muted_json, origin,"
            " planned_of, checked_at FROM pick_vods ORDER BY appeared_at, vod_id"
        ).fetchall()
    out = []
    for vod_id, stream_id, channel, start, length, appeared, state, muted, origin, of, checked in rows:
        appeared_at = _dt(appeared)
        vod = None
        if start and appeared_at:
            vod = planner.Vod(
                vod_id=vod_id,
                stream_id=stream_id,
                channel=channel,
                start_at=parse_dt(start),
                length_s=length,
                appeared_at=appeared_at,
                muted=None if muted is None else tuple(tuple(x) for x in json.loads(muted)),
            )
        out.append(VodRow(vod, vod_id, stream_id, channel, appeared_at, state, origin, of, _dt(checked)))
    return out


def _apply_check(store: Store, row: VodRow, chk: vodcheck.VodCheck, now: datetime) -> None:
    with store.transaction() as c:
        if chk.state in ("gone", "other_channel"):
            c.execute("UPDATE pick_vods SET state = ?, checked_at = ? WHERE vod_id = ?", (chk.state, iso(now), row.vod_id))
            return
        if chk.start_at is None or chk.length_s is None:
            return
        appeared = chk.start_at + timedelta(seconds=chk.length_s)
        c.execute(
            "UPDATE pick_vods SET vod_start_at = ?, length_s = ?, appeared_at = ?, muted_json = ?, checked_at = ?"
            " WHERE vod_id = ?",
            (iso(chk.start_at), chk.length_s, iso(appeared),
             None if chk.muted is None else json.dumps(chk.muted), iso(now), row.vod_id),
        )  # fmt: skip


# --- planning (the after-stream trigger) ---------------------------------------------------------


@dataclass
class PlanReport:
    planned_vods: int = 0
    planned_picks: int = 0
    waiting: Counter[str] = field(default_factory=Counter)  # why a VOD isn't planned yet
    skipped: Counter[str] = field(default_factory=Counter)  # why a Moment isn't a pick
    previews: list[dict[str, Any]] = field(default_factory=list)  # bodies, for preview


def plan_due(
    store: Store,
    scheme: Scheme,
    models_dir: Path,
    now: datetime,
    *,
    version: str,
    gql: httpx.Client | None,
    dry_run: bool = False,
    only_vod: str | None = None,
) -> PlanReport:
    """Plan every due VOD once: wait 1 h after it appeared, give up 14 days after."""
    rep = PlanReport()
    keep_flagged = flagged_in(store)
    for row in vod_rows(store):
        if only_vod is not None and row.vod_id != only_vod:
            continue
        if row.state != "waiting":
            continue
        with store.lock:
            if _marked(store.conn, row.channel) is None:
                rep.waiting["channel_not_marked"] += 1
                continue
        if row.appeared_at is not None and now >= row.appeared_at + GIVE_UP_AFTER:
            if not dry_run:
                with store.transaction() as c:
                    c.execute("UPDATE pick_vods SET state = 'expired' WHERE vod_id = ?", (row.vod_id,))
            rep.waiting["past_day_14"] += 1
            continue
        if row.origin == "export" and row.checked_at is None and (
            row.appeared_at is None or now >= row.appeared_at + DUE_AFTER
        ):
            if gql is None:
                rep.waiting["vod_not_checked"] += 1
                continue
            chk = vodcheck.check(gql, row.vod_id, row.channel)
            if chk.state == "unknown":
                rep.waiting["vod_check_failed"] += 1
                continue
            if chk.state == "recording":
                rep.waiting["vod_still_recording"] += 1
                continue
            if chk.state in ("gone", "other_channel"):
                rep.waiting[f"vod_{chk.state}"] += 1
                if not dry_run:
                    _apply_check(store, row, chk, now)
                continue
            if dry_run:
                row = _checked(row, chk)
            else:
                _apply_check(store, row, chk, now)
                row = next(r for r in vod_rows(store) if r.vod_id == row.vod_id)
        if row.vod is None or row.appeared_at is None:
            rep.waiting["vod_start_unknown"] += 1
            continue
        if now < row.appeared_at + DUE_AFTER:
            rep.waiting["under_1_hour"] += 1
            continue
        p = planner.plan(store, scheme, models_dir, row.vod, now, brainchat_version=version,
                         keep_flagged=row.channel in keep_flagged)  # fmt: skip
        if not p.scored:
            rep.waiting["not_scored"] += 1
            continue
        rep.skipped.update(p.skipped)
        rep.planned_vods += 1
        rep.planned_picks += len(p.picks)
        if dry_run:
            rep.previews += [b for _, b in p.picks]
            continue
        with store.transaction() as c:
            for window_id, b in p.picks:
                c.execute(
                    "INSERT OR IGNORE INTO pick_outbox (pick_id, vod_id, window_id, channel, position, body_json,"
                    " body_digest, status, planned_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'planned', ?)",
                    (b["pick_id"], row.vod_id, window_id, row.channel, b["rank"]["position"],
                     pb.without_start(b), pb.digest(b), iso(now)),
                )  # fmt: skip
            c.execute("UPDATE pick_vods SET state = 'planned', planned_of = ? WHERE vod_id = ?", (p.of, row.vod_id))
    return rep


def _checked(row: VodRow, chk: vodcheck.VodCheck) -> VodRow:
    assert chk.start_at is not None and chk.length_s is not None
    appeared = chk.start_at + timedelta(seconds=chk.length_s)
    vod = planner.Vod(row.vod_id, row.stream_id, row.channel, chk.start_at, chk.length_s, appeared, chk.muted)
    return VodRow(vod, row.vod_id, row.stream_id, row.channel, appeared, row.state, row.origin, row.planned_of)


def unsent_bodies(store: Store) -> list[dict[str, Any]]:
    """The planned picks' bodies, as they would be sent (preview)."""
    with store.lock:
        rows = store.conn.execute(
            "SELECT o.body_json, v.vod_start_at FROM pick_outbox o JOIN pick_vods v ON v.vod_id = o.vod_id"
            " WHERE o.status = 'planned' ORDER BY v.appeared_at, o.vod_id, o.position"
        ).fetchall()
    return [pb.with_start(b, planner.utc_text(parse_dt(start))) for b, start in rows]


# --- sending ------------------------------------------------------------------------------------


def cause(code: str, marked_at: str | None, now: datetime, version: str) -> str | None:
    """What must change before a refused pick goes again; None = never."""
    if code == "daily_cap_reached":
        return f"day:{_day(now)}"
    if code in GATE_CODES:
        return f"marked:{marked_at}"
    if code in REQUEST_CODES:
        return f"version:{version}"
    return None


def backoff(attempts: int, retry_after_s: float | None = None) -> timedelta:
    wait = BACKOFF_FIRST * (2 ** max(0, attempts - 1))
    if retry_after_s is not None:
        wait = max(wait, timedelta(seconds=retry_after_s))
    return min(wait, BACKOFF_MAX)


@dataclass
class SendReport:
    requests: int = 0
    accepted: Counter[str] = field(default_factory=Counter)  # drafted / idea
    duplicates: int = 0
    refused: Counter[str] = field(default_factory=Counter)  # by error code
    retrying: int = 0
    retried_refusals: int = 0
    expired: int = 0
    held: Counter[str] = field(default_factory=Counter)  # channel_not_marked, channel_unconfirmed, ...
    channels: Counter[str] = field(default_factory=Counter)  # ReplayForge's word this run: confirmed / refused
    warnings: Counter[str] = field(default_factory=Counter)
    relink: bool = False
    support_ids: list[str] = field(default_factory=list)


def _reopen_and_expire(store: Store, now: datetime, version: str, rep: SendReport) -> None:
    with store.transaction() as c:
        rows = c.execute(
            "SELECT pick_id, channel, refused_code, refused_cause FROM pick_outbox"
            " WHERE status = 'refused' AND refused_cause IS NOT NULL"
        ).fetchall()
        for pick_id, channel, code, old in rows:
            if cause(code, _changed_at(c, channel), now, version) != old:
                c.execute(
                    "UPDATE pick_outbox SET status = 'planned', refused_code = NULL, refused_cause = NULL,"
                    " support_id = NULL, next_attempt_at = NULL WHERE pick_id = ?",
                    (pick_id,),
                )
                rep.retried_refusals += 1
        cut = iso(now - GIVE_UP_AFTER)
        cur = c.execute(
            "UPDATE pick_outbox SET status = 'expired', next_attempt_at = NULL"
            " WHERE (status = 'planned' OR (status = 'refused' AND refused_cause IS NOT NULL))"
            " AND vod_id IN (SELECT vod_id FROM pick_vods WHERE appeared_at <= ?)",
            (cut,),
        )
        rep.expired += cur.rowcount


def _changed_at(c: Any, channel: str) -> str | None:
    row = c.execute("SELECT changed_at FROM pick_channels WHERE channel = ?", (channel,)).fetchone()
    return row[0] if row else None


def send_due(store: Store, rf: ReplayForge, now: datetime, *, version: str) -> SendReport:
    """Send every planned pick that is due, one request per VOD; an unconfirmed channel's first
    pick goes alone (see the module's channel check)."""
    rep = SendReport()
    _reopen_and_expire(store, now, version, rep)
    link = link_row(store)
    if link is not None and link["state"] == "relink":
        rep.relink = True
        return rep
    today = _day(now)
    with store.lock:
        rows = store.conn.execute(
            "SELECT o.pick_id, o.vod_id, o.channel, o.body_json, o.body_digest, o.attempts, o.next_attempt_at,"
            " v.vod_start_at FROM pick_outbox o JOIN pick_vods v ON v.vod_id = o.vod_id"
            " WHERE o.status = 'planned' ORDER BY v.appeared_at, o.vod_id, o.position"
        ).fetchall()
        accepted_today = store.conn.execute(
            "SELECT COUNT(*) FROM pick_outbox WHERE accepted_day = ?", (today,)
        ).fetchone()[0]
    checks = {ch.name: ch.rf_check for ch in channels(store) if ch.on}
    tried: set[str] = set()  # unconfirmed channels whose one pick this run is spent (or waiting to retry)
    by_vod: dict[str, list[tuple[Any, ...]]] = {}
    for r in rows:
        _, vod_id, channel, _, _, _, next_at, _ = r
        if channel not in checks:
            rep.held["channel_not_marked"] += 1
            continue
        if next_at is not None and next_at > iso(now):
            rep.held["waiting_to_retry"] += 1
            tried.add(channel)
            continue
        by_vod.setdefault(vod_id, []).append(r)
    for batch in by_vod.values():
        channel = batch[0][2]
        if checks[channel] == "refused":
            _hold(rep, "channel_refused", len(batch))
            continue
        if checks[channel] == "unconfirmed":
            if channel in tried:
                _hold(rep, "channel_unconfirmed", len(batch))
                continue
            tried.add(channel)
            first, batch = batch[:1], batch[1:]
            sent = _post(store, rf, first, now, version, rep, DAILY_PICKS - accepted_today)
            if sent is None:
                _hold(rep, "channel_unconfirmed", len(batch))
                continue
            accepted_today += sent[1]
            if rep.relink:
                break
            _settle(store, channel, sent[0], checks, rep)
            if checks[channel] != "confirmed":
                _hold(rep, "channel_refused" if checks[channel] == "refused" else "channel_unconfirmed", len(batch))
                continue
            if not batch:
                continue
        sent = _post(store, rf, batch, now, version, rep, DAILY_PICKS - accepted_today)
        if sent is None:
            continue
        accepted_today += sent[1]
        if rep.relink:
            break
        _settle(store, channel, sent[0], checks, rep)
    return rep


def _hold(rep: SendReport, why: str, n: int) -> None:
    if n:
        rep.held[why] += n


def _post(
    store: Store, rf: ReplayForge, batch: list[tuple[Any, ...]], now: datetime, version: str, rep: SendReport,
    room: int,
) -> tuple[SendReply, int] | None:  # fmt: skip
    """One request for up to ``room`` picks of one VOD, and how many newly count against today's
    cap. None when the daily cap holds them all."""
    if room <= 0:
        _hold(rep, "daily_cap", len(batch))
        return None
    batch, rest = batch[: min(MAX_PICKS, room)], batch[min(MAX_PICKS, room) :]
    _hold(rep, "daily_cap", len(rest))
    bodies = []
    for _, _, _, stored, dig, _, _, start in batch:
        b = pb.with_start(stored, planner.utc_text(parse_dt(start)))
        if pb.digest(b) != dig:
            raise RuntimeError("a stored pick no longer matches its digest")  # never send a changed body
        bodies.append(b)
    reply = rf.send(bodies)
    rep.requests += 1
    newly = _apply(store, batch, reply, now, version, rep)
    if reply.kind == "relink":
        mark_relink(store)
        rep.relink = True
    elif reply.kind == "ok":
        touch_link(store, now)
    return reply, newly


def _settle(store: Store, channel: str, reply: SendReply, checks: dict[str, str], rep: SendReport) -> None:
    """ReplayForge's word on a channel from one reply: a gate refusal wins over an accepted pick."""
    if reply.kind != "ok":
        return
    results = list(reply.results.values())
    if any(r.status not in ACCEPTED and r.error in GATE_CODES for r in results):
        verdict = "refused"
    elif any(r.status in ACCEPTED for r in results):
        verdict = "confirmed"
    else:
        return
    if checks[channel] != verdict:
        checks[channel] = verdict
        _set_check(store, channel, verdict)
        rep.channels[verdict] += 1


def _apply(
    store: Store, batch: list[tuple[Any, ...]], reply: SendReply, now: datetime, version: str, rep: SendReport
) -> int:
    """Store one reply. Returns how many picks newly count against today's cap."""
    if reply.kind == "relink":
        return 0
    newly = 0
    today = _day(now)
    with store.transaction() as c:
        for pick_id, _, channel, _, _, attempts, _, _ in batch:
            if reply.kind == "retry":
                _retry_later(c, pick_id, attempts, now, reply.code or f"http_{reply.http}", reply.retry_after_s)
                rep.retrying += 1
                continue
            if reply.kind == "refused":
                code = reply.code or "invalid_envelope"
                _refuse(c, pick_id, code, cause(code, _changed_at(c, channel), now, version), None, now)
                rep.refused[code] += 1
                continue
            res = reply.results.get(pick_id)
            if res is None:
                _retry_later(c, pick_id, attempts, now, "no_result", None)
                rep.retrying += 1
            elif res.status in ACCEPTED:
                was = c.execute("SELECT accepted_day FROM pick_outbox WHERE pick_id = ?", (pick_id,)).fetchone()[0]
                c.execute(
                    "UPDATE pick_outbox SET status = ?, duplicate = ?, warning = ?, sent_at = ?,"
                    " accepted_day = COALESCE(accepted_day, ?), next_attempt_at = NULL, last_error = NULL"
                    " WHERE pick_id = ?",
                    (res.status, int(res.duplicate), res.warning, iso(now), today, pick_id),
                )
                rep.accepted[res.status] += 1
                rep.duplicates += res.duplicate
                if res.warning:
                    rep.warnings[res.warning] += 1
                if was is None:  # a duplicate of a timed-out send was counted when it first landed
                    newly += 1
            else:
                code = res.error or "invalid_pick"
                _refuse(c, pick_id, code, cause(code, _changed_at(c, channel), now, version), res.support_id, now)
                rep.refused[code] += 1
                if res.support_id:
                    rep.support_ids.append(res.support_id)
    return newly


def _retry_later(c: Any, pick_id: str, attempts: int, now: datetime, why: str, retry_after_s: float | None) -> None:
    n = attempts + 1
    c.execute(
        "UPDATE pick_outbox SET attempts = ?, next_attempt_at = ?, last_error = ? WHERE pick_id = ?",
        (n, iso(now + backoff(n, retry_after_s)), why[:40], pick_id),
    )


def _refuse(c: Any, pick_id: str, code: str, why: str | None, support_id: str | None, now: datetime) -> None:
    c.execute(
        "UPDATE pick_outbox SET status = 'refused', refused_code = ?, refused_cause = ?, support_id = ?,"
        " sent_at = ?, next_attempt_at = NULL WHERE pick_id = ?",
        (code, why, support_id, iso(now), pick_id),
    )


# --- the link's dates ---------------------------------------------------------------------------


def link_row(store: Store) -> dict[str, Any] | None:
    with store.lock:
        row = store.conn.execute(
            "SELECT api, linked_at, last_used_at, state, feed_cursor FROM pick_link WHERE id = 1"
        ).fetchone()
    if row is None:
        return None
    api, linked, used, state, cursor = row
    return {"api": api, "linked_at": parse_dt(linked), "last_used_at": parse_dt(used), "state": state,
            "feed_cursor": cursor}  # fmt: skip


def record_link(store: Store, api: str, now: datetime) -> None:
    with store.transaction() as c:
        c.execute(
            "INSERT INTO pick_link (id, api, linked_at, last_used_at, state, feed_cursor)"
            " VALUES (1, ?, ?, ?, 'linked', NULL) ON CONFLICT (id) DO UPDATE SET api = excluded.api,"
            " linked_at = excluded.linked_at, last_used_at = excluded.last_used_at, state = 'linked', feed_cursor = NULL",
            (api, iso(now), iso(now)),
        )
        c.execute("UPDATE pick_channels SET rf_check = 'unconfirmed'")  # a new link may be another workspace


def forget_link(store: Store) -> None:
    with store.transaction() as c:
        c.execute("DELETE FROM pick_link")


def mark_relink(store: Store) -> None:
    with store.transaction() as c:
        c.execute("UPDATE pick_link SET state = 'relink' WHERE id = 1")


def touch_link(store: Store, now: datetime) -> None:
    with store.transaction() as c:
        c.execute("UPDATE pick_link SET last_used_at = ? WHERE id = 1", (iso(now),))


def link_ends(row: dict[str, Any]) -> datetime:
    """When the token stops by ReplayForge's proposed lifetime: 30 days unused or 90 in all."""
    return min(row["last_used_at"] + LINK_UNUSED, row["linked_at"] + LINK_TOTAL)


def link_warning(row: dict[str, Any] | None, now: datetime) -> str | None:
    if row is None:
        return None
    if row["state"] == "relink":
        return "ReplayForge refused the link: run `chatbrain picks link` again"
    ends = link_ends(row)
    if ends <= now:
        return "the ReplayForge link has likely ended: run `chatbrain picks link` again"
    if ends - now <= LINK_WARN:
        return f"the ReplayForge link ends by {ends:%Y-%m-%d} (UTC): run `chatbrain picks link` before then"
    return None


# --- the results feed ---------------------------------------------------------------------------


@dataclass
class FeedReport:
    kind: str = "ok"  # ok, relink, retry, missing
    pages: int = 0
    stored: Counter[str] = field(default_factory=Counter)  # by result
    unknown: int = 0  # items for picks this store never sent
    dropped: int = 0  # items that failed the check


def pull_feedback(store: Store, rf: ReplayForge, now: datetime, *, max_pages: int = FEED_PAGES) -> FeedReport:
    """Read the results feed from the stored cursor and keep each result as origin ``review``."""
    rep = FeedReport()
    row = link_row(store)
    cursor = row["feed_cursor"] if row else None
    for _ in range(max_pages):
        page = rf.feedback(cursor)
        if page.kind != "ok":
            rep.kind = page.kind
            if page.kind == "relink":
                mark_relink(store)
            break
        rep.pages += 1
        rep.dropped += page.dropped
        with store.transaction() as c:
            for it in page.items:
                if not _store_item(c, it, now):
                    rep.unknown += 1
                else:
                    rep.stored[it.result] += 1
            if page.next is not None:
                c.execute("UPDATE pick_link SET feed_cursor = ? WHERE id = 1", (page.next,))
        touch_link(store, now)
        if not page.items or page.next is None or page.next == cursor:
            break
        cursor = page.next
    return rep


def _store_item(c: Any, it: FeedItem, now: datetime) -> bool:
    if c.execute("SELECT 1 FROM pick_outbox WHERE pick_id = ?", (it.pick_id,)).fetchone() is None:
        return False
    c.execute(
        "INSERT INTO pick_feedback (pick_id, origin, result, reason, fix, picked, decided_at, received_at)"
        " VALUES (?, 'review', ?, ?, ?, ?, ?, ?) ON CONFLICT (pick_id) DO UPDATE SET result = excluded.result,"
        " reason = excluded.reason, fix = excluded.fix, picked = excluded.picked, decided_at = excluded.decided_at,"
        " received_at = excluded.received_at WHERE excluded.decided_at >= pick_feedback.decided_at",
        (it.pick_id, it.result, it.reason, it.fix, it.picked, iso(parse_dt(it.at)), iso(now)),
    )
    return True


# --- status -------------------------------------------------------------------------------------


def status_counts(store: Store) -> dict[str, Counter[str]]:
    with store.lock:
        c = store.conn
        return {
            "vods": Counter(dict(c.execute("SELECT state, COUNT(*) FROM pick_vods GROUP BY state").fetchall())),
            "picks": Counter(dict(c.execute("SELECT status, COUNT(*) FROM pick_outbox GROUP BY status").fetchall())),
            "refused": Counter(dict(c.execute(
                "SELECT refused_code, COUNT(*) FROM pick_outbox WHERE status = 'refused' GROUP BY refused_code"
            ).fetchall())),
            "results": Counter(dict(c.execute("SELECT result, COUNT(*) FROM pick_feedback GROUP BY result").fetchall())),
        }  # fmt: skip
