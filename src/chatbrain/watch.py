"""The channels BrainChat follows on its own (``chatbrain watch``), and what each run did.

``watch run`` (hourly, from ``scripts/schedule-watch.ps1``) looks up each watched channel's
newest past broadcasts, imports the ones that ended at least an hour ago and less than
``LOOK_BACK`` (14 days) ago, or ``MAX_TEXT_LIFETIME`` (60 days) for a channel with history on,
asks the hosted model about their Moments, and sends picks where the owner switched a
channel on. These tables hold what that needs to skip finished work, to cap calls per day, and
to show the owner what ran. Channel names, VOD IDs, times, counts and short status notes only:
never a chat line, a chatter or a title.

- ``watch_channels``: the channels to follow. Their streams are imported with every line
  (``export-vod --full-chat``, the default since 9 Dec 2026); ``windows_only`` marks one switched
  back to only the text around Moments (``watch add --no-full-chat``). ``full_chat`` is the older
  opt-in column, kept in step and no longer read. ``history`` marks a channel whose runs look
  back the whole text lifetime (``watch add --history``, owner, 9 Dec 2026) instead of
  ``LOOK_BACK``. A history load can span several runs.
- ``watch_vods``: one row per VOD a run took up: ``imported`` (Moments still to ask),
  ``done``, ``failed`` (eligible for another import while listed) or ``gave_up`` (after
  ``MAX_TRIES`` runs). Rows go ``KEEP`` after the stream ended: longer than chat text lives, so a
  run never takes a VOD it already read for a new one (owner, 9 Dec 2026: streams are read once).
- ``watch_runs``: one row per run, with its calls to the hosted model (the daily cap sums them),
  its exit code and, for a run that failed, a short reason (``note``: counts and BrainChat's own
  status words, never chat). ``watch list`` prints the last run, the last clean run and the last
  failure first (``run_status``), because the hourly task can't always show a run's result.
- ``watch_refetched``: a row once every stream imported before 8 Dec's chat fetch fix was
  fetched again (that fetch could stop early: a burst of chat each hour, nothing between). A
  store that had no ``export-vod`` stream when the table came is marked at once. A second row,
  ``NO_CHAT``, marks the one-time step that sent every ``done`` VOD with no stored window and
  no chat counted in its activity back to ``failed`` (a stream in another language keeps chat
  counts, so it stays ``done``): until 8 Dec's fix, Twitch's push-back on a burst read as a stream with no chat.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO

from .export_format import MAX_TEXT_LIFETIME, iso
from .store import Store

NOTE_MAX = 300  # characters of a failed run's reason
MAX_TRIES = 6  # runs that end with a VOD still failing or unanswered before it is given up
LOOK_BACK = timedelta(days=14)  # how far back a run looks for broadcasts it hasn't read (history off)
KEEP = MAX_TEXT_LIFETIME + timedelta(days=1)  # watch_vods and watch_runs rows, after the stream ended / the run started
STATES = ("imported", "done", "failed", "gave_up")

# Only these keys and positive counts go in a run note. Show guidance at read time.
REASONS = {
    "interrupted": "interrupted, final totals unknown. Check the recorded counts before retrying with watch run",
    "lookup": "{n} channel lookup(s) failed. Check Twitch and the watched channels",
    "refetch": "{n} stream(s) could not be checked again. Check Twitch availability",
    "import_retry": "{n} stream(s) failed to import, eligible for retry while listed and in range",
    "import_gave_up": f"{{n}} import(s) given up after {MAX_TRIES} tries. Check availability and use export-vod VOD --import",
    "gateway": "hosted model check failed. Check provider access",
    "ask": "{n} stream(s) had model errors. Check provider availability",
    "ask_gave_up": f"{{n}} stream(s) given up after {MAX_TRIES} tries. Review unanswered Moments",
    "freshness": "deletion check stale. Review pending deletion checks",
    "picks": "picks send failed. Check the ReplayForge link",
}


def _safe_counts(counts: Mapping[str, int]) -> dict[str, int]:
    return {key: n for key in REASONS if type(n := counts.get(key)) is int and 0 < n < 10**9}


def reason_counts(note: str | None) -> dict[str, int]:
    """Ignore older free-text notes, including when reading a previously upgraded store."""
    if not note or len(note) > NOTE_MAX:
        return {}
    try:
        counts = json.loads(note)
    except ValueError:
        return {}
    return _safe_counts(counts) if isinstance(counts, dict) else {}


def describe_failure(note: str | None) -> str:
    counts = reason_counts(note)
    return ". ".join(REASONS[key].format(n=n) for key, n in counts.items()) or "no reason recorded"


SCHEMA = """
CREATE TABLE IF NOT EXISTS watch_channels (
    channel   TEXT PRIMARY KEY,
    added_at  TEXT NOT NULL,
    full_chat INTEGER NOT NULL DEFAULT 0 CHECK (full_chat IN (0, 1)),
    windows_only INTEGER NOT NULL DEFAULT 0 CHECK (windows_only IN (0, 1)),
    history   INTEGER NOT NULL DEFAULT 0 CHECK (history IN (0, 1))
);
CREATE TABLE IF NOT EXISTS watch_vods (
    vod_id     TEXT PRIMARY KEY,
    channel    TEXT NOT NULL,
    ended_at   TEXT NOT NULL,
    state      TEXT NOT NULL CHECK (state IN ('imported', 'done', 'failed', 'gave_up')),
    tries      INTEGER NOT NULL DEFAULT 0,
    note       TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS watch_runs (
    id          INTEGER PRIMARY KEY,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    imported    INTEGER NOT NULL DEFAULT 0,
    done        INTEGER NOT NULL DEFAULT 0,
    failed      INTEGER NOT NULL DEFAULT 0,
    calls       INTEGER NOT NULL DEFAULT 0,
    code        INTEGER,
    note        TEXT
);
CREATE TABLE IF NOT EXISTS watch_refetched (
    reason TEXT PRIMARY KEY
);
"""
REFETCH = "chat-stops-20261208"
NO_CHAT = "no-chat-20261208"  # done VODs with nothing stored went back to failed, once


def ensure(store: Store) -> None:
    with store.lock:
        if store.conn.in_transaction:
            raise RuntimeError("watch.ensure runs outside a transaction")
        new = store.conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'watch_refetched'").fetchone() is None
        store.conn.executescript(SCHEMA)
        cols = {r[1] for r in store.conn.execute("PRAGMA table_info(watch_channels)")}
        if "full_chat" not in cols:  # a store from before 8 Dec's --full-chat
            store.conn.execute(
                "ALTER TABLE watch_channels ADD COLUMN full_chat INTEGER NOT NULL DEFAULT 0 CHECK (full_chat IN (0, 1))"
            )
        if "windows_only" not in cols:  # a store from before 9 Dec's every-line default: all channels go full chat
            store.conn.execute(
                "ALTER TABLE watch_channels ADD COLUMN windows_only INTEGER NOT NULL DEFAULT 0"
                " CHECK (windows_only IN (0, 1))"
            )
        if "history" not in cols:  # a store from before 9 Dec's per-channel history
            store.conn.execute(
                "ALTER TABLE watch_channels ADD COLUMN history INTEGER NOT NULL DEFAULT 0 CHECK (history IN (0, 1))"
            )
        if "note" not in {r[1] for r in store.conn.execute("PRAGMA table_info(watch_runs)")}:  # before 11 Dec
            store.conn.execute("ALTER TABLE watch_runs ADD COLUMN note TEXT")
        if new and store.conn.execute("SELECT 1 FROM windows WHERE stream_id LIKE 'twvod-%' LIMIT 1").fetchone() is None:
            mark_refetched(store)
        with store.transaction() as c:  # once: VODs marked done while Twitch's push-back read as no chat
            if c.execute("INSERT OR IGNORE INTO watch_refetched (reason) VALUES (?)", (NO_CHAT,)).rowcount:
                c.execute(
                    "UPDATE watch_vods SET state = 'failed', tries = 0, note = ? WHERE state = 'done'"
                    " AND NOT EXISTS (SELECT 1 FROM windows w WHERE w.stream_id = 'twvod-' || watch_vods.vod_id)"
                    " AND NOT EXISTS (SELECT 1 FROM stream_activity a, json_each(a.counts_json) b"  # chat, no English
                    " WHERE a.stream_id = 'twvod-' || watch_vods.vod_id AND b.value > 0)",
                    ("no_chat",),
                )


def refetched(store: Store) -> bool:
    """True once the streams imported before 8 Dec's chat fetch fix were fetched again."""
    with store.lock:
        return store.conn.execute("SELECT 1 FROM watch_refetched WHERE reason = ?", (REFETCH,)).fetchone() is not None


def mark_refetched(store: Store) -> None:
    with store.transaction() as c:
        c.execute("INSERT OR IGNORE INTO watch_refetched (reason) VALUES (?)", (REFETCH,))


# --- channels ---------------------------------------------------------------------------------


def add_channel(store: Store, channel: str, now: datetime) -> bool:
    """True when the channel is new to the list."""
    with store.transaction() as c:
        cur = c.execute("INSERT OR IGNORE INTO watch_channels (channel, added_at) VALUES (?, ?)", (channel, iso(now)))
        return cur.rowcount == 1


def remove_channel(store: Store, channel: str) -> bool:
    """True when the channel was on the list. Its imported chat stays until it expires."""
    with store.transaction() as c:
        return c.execute("DELETE FROM watch_channels WHERE channel = ?", (channel,)).rowcount == 1


def channels(store: Store) -> list[str]:
    with store.lock:
        return [r[0] for r in store.conn.execute("SELECT channel FROM watch_channels ORDER BY channel")]


def set_full_chat(store: Store, channel: str, on: bool) -> bool:
    """Import this followed channel's streams with every line (the default), or only the text around
    Moments. True when it changed."""
    with store.transaction() as c:
        cur = c.execute("UPDATE watch_channels SET windows_only = ?, full_chat = ? WHERE channel = ?"
                        " AND windows_only <> ?", (int(not on), int(on), channel, int(not on)))  # fmt: skip
        return cur.rowcount == 1


def full_chat_channels(store: Store) -> set[str]:
    """The followed channels whose streams are imported with every line: all but those switched off."""
    with store.lock:
        return {r[0] for r in store.conn.execute("SELECT channel FROM watch_channels WHERE windows_only = 0")}


def set_history(store: Store, channel: str, on: bool) -> bool:
    """Look back the whole text lifetime for this followed channel's broadcasts (on), or only
    ``LOOK_BACK`` (off, the default). True when it changed."""
    with store.transaction() as c:
        cur = c.execute("UPDATE watch_channels SET history = ? WHERE channel = ? AND history <> ?",
                        (int(on), channel, int(on)))  # fmt: skip
        return cur.rowcount == 1


def history_channels(store: Store) -> set[str]:
    """The followed channels whose runs look back the whole text lifetime."""
    with store.lock:
        return {r[0] for r in store.conn.execute("SELECT channel FROM watch_channels WHERE history = 1")}


def look_back(channel: str, history: set[str]) -> timedelta:
    """How far back a run looks for ``channel``'s broadcasts it hasn't read."""
    return MAX_TEXT_LIFETIME if channel in history else LOOK_BACK


# --- VODs -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VodRow:
    vod_id: str
    channel: str
    ended_at: str
    state: str
    tries: int
    note: str | None


def vods(store: Store) -> dict[str, VodRow]:
    with store.lock:
        rows = store.conn.execute("SELECT vod_id, channel, ended_at, state, tries, note FROM watch_vods").fetchall()
    return {r[0]: VodRow(*r) for r in rows}


def put_vod(
    store: Store, vod_id: str, channel: str, ended_at: datetime, state: str, now: datetime, *,
    tried: bool = False, remaining: int = 0, no_chat: bool = False,
) -> str:  # fmt: skip
    """Record a VOD's state; ``tried`` counts a run that left it failing or unanswered. A VOD
    tried ``MAX_TRIES`` times without finishing is ``gave_up``. Returns the state stored."""
    if state not in STATES:
        raise ValueError(f"unknown watch state {state!r}")
    note = None
    if state == "failed":
        note = "no_chat" if no_chat else "import_failed"
    elif remaining:
        note = f"remaining={remaining:d}"
    with store.transaction() as c:
        row = c.execute("SELECT tries FROM watch_vods WHERE vod_id = ?", (vod_id,)).fetchone()
        tries = (row[0] if row else 0) + (1 if tried else 0)
        if state != "done" and tries >= MAX_TRIES:
            state = "gave_up"
        c.execute(
            "INSERT INTO watch_vods (vod_id, channel, ended_at, state, tries, note, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (vod_id) DO UPDATE SET state = excluded.state,"
            " tries = excluded.tries, note = excluded.note, updated_at = excluded.updated_at",
            (vod_id, channel, iso(ended_at), state, tries, note, iso(now)),
        )
    return state


def prune(store: Store, now: datetime) -> None:
    cutoff = iso(now - KEEP)
    with store.transaction() as c:
        c.execute("DELETE FROM watch_vods WHERE ended_at < ?", (cutoff,))
        c.execute("DELETE FROM watch_runs WHERE started_at < ?", (cutoff,))


# --- runs -------------------------------------------------------------------------------------


def calls_since(store: Store, since: datetime) -> int:
    with store.lock:
        return store.conn.execute(
            "SELECT COALESCE(SUM(calls), 0) FROM watch_runs WHERE started_at > ?", (iso(since),)
        ).fetchone()[0]


def start_run(store: Store, now: datetime) -> int:
    with store.transaction() as c:
        return int(c.execute("INSERT INTO watch_runs (started_at) VALUES (?)", (iso(now),)).lastrowid or 0)


@dataclass
class RunProgress:
    run_id: int
    imported: int = 0
    done: int = 0
    failed: int = 0
    calls: int = 0
    reasons: Counter[str] = field(default_factory=Counter)

    def checkpoint(self, store: Store) -> None:
        """Leave measured work on the unfinished row even if the process is killed."""
        with store.transaction() as c:
            c.execute(
                "UPDATE watch_runs SET imported = ?, done = ?, failed = ?, calls = ? WHERE id = ?",
                (self.imported, self.done, self.failed, self.calls, self.run_id),
            )


def finish_run(
    store: Store, run_id: int, finished: datetime, *, imported: int, done: int, failed: int, calls: int, code: int,
    reasons: Mapping[str, int] | None = None,
) -> None:  # fmt: skip
    """Store counts and known failure codes only. Never persist console diagnostics."""
    counts = _safe_counts(reasons or {}) if code else {}
    kept = json.dumps(counts, separators=(",", ":")) if counts else None
    with store.transaction() as c:
        c.execute(
            "UPDATE watch_runs SET finished_at = ?, imported = ?, done = ?, failed = ?, calls = ?, code = ?, note = ?"
            " WHERE id = ?",
            (iso(finished), imported, done, failed, calls, code, kept, run_id),
        )


def recent_runs(store: Store, n: int = 5) -> list[tuple[str, str | None, int, int, int, int, int | None, str | None]]:
    with store.lock:
        return store.conn.execute(
            "SELECT started_at, finished_at, imported, done, failed, calls, code, note FROM watch_runs"
            " ORDER BY started_at DESC, id DESC LIMIT ?",
            (n,),
        ).fetchall()


@dataclass(frozen=True)
class RunRow:
    started_at: str
    finished_at: str | None  # None: still going, or stopped before it could record how it went
    code: int | None
    note: str | None


def run_status(store: Store) -> tuple[RunRow | None, RunRow | None, RunRow | None]:
    """The last run, the last that finished clean (exit 0), and the last failure: a run that finished
    with another code, or one that never finished while a later run started. None where there is none."""
    with store.lock:
        rows = [
            RunRow(*r)
            for r in store.conn.execute(
                "SELECT started_at, finished_at, code, note FROM watch_runs ORDER BY started_at DESC, id DESC"
            )
        ]
    last = rows[0] if rows else None
    clean = next((r for r in rows if r.finished_at is not None and r.code == 0), None)
    failure = next(
        (r for i, r in enumerate(rows) if (r.finished_at is not None and r.code != 0) or (r.finished_at is None and i)),
        None,
    )
    return last, clean, failure


# --- one run at a time ------------------------------------------------------------------------


@contextlib.contextmanager
def run_lock(path: Path) -> Iterator[bool]:
    """Hold ``path``'s lock for the run; yields False (and holds nothing) when another run has it.

    An OS file lock, so it goes when the process ends, even when it crashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f: IO[bytes] = open(path, "a+b")  # noqa: SIM115 (held for the whole run)
    try:
        try:
            _lock(f)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            _unlock(f)
    finally:
        f.close()


def _lock(f: IO[bytes]) -> None:
    if os.name == "nt":
        import msvcrt

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(f: IO[bytes]) -> None:
    if os.name == "nt":
        import msvcrt

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def streams_to_recheck(store: Store, now: datetime, older_than: timedelta) -> list[str]:
    """``export-vod`` streams with a window whose text was last checked before ``now - older_than``
    (or never). ``watch run`` uses it only for the one-time fetch again of streams read before 8 Dec's
    fix (``older_than`` 0); since 9 Dec 2026 it never re-reads a stream on a schedule."""
    with store.lock:
        return [
            r[0]
            for r in store.conn.execute(
                "SELECT DISTINCT w.stream_id FROM windows w LEFT JOIN checked_windows c ON c.window_id = w.window_id"
                " WHERE w.stream_id LIKE 'twvod-%' AND w.text_state = 'present' AND w.text_expires_at > ?"
                " AND (c.checked_at IS NULL OR c.checked_at < ?) ORDER BY w.stream_id",
                (iso(now), iso(now - older_than)),
            )
        ]
