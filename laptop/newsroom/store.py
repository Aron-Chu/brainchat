"""The sqlite store, time helpers, source state and the 30-day purge.

No per-person data: no clip creators, commenters, display names, viewer IDs or view counts.
A streamer's channel login is the channel key.
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 2  # 2 adds moments.score, the hub's score
DAY_MS = 86_400_000
KEEP_MS = 30 * DAY_MS  # hosted StreamPulse purges Moments at 30 days; YouTube data must go by then too

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS moments (
    id TEXT PRIMARY KEY, login TEXT NOT NULL, stream_id TEXT NOT NULL,
    offset_seconds REAL NOT NULL, minute_start INTEGER NOT NULL,
    stream_live INTEGER NOT NULL DEFAULT 0, reaction_key TEXT, reaction_label TEXT, score REAL,
    clock TEXT NOT NULL DEFAULT 'pending',  -- pending | verified | no_clock
    first_seen INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS hub_buckets (start INTEGER PRIMARY KEY, read_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS checks (
    moment_id TEXT NOT NULL, due_at INTEGER NOT NULL, done_at INTEGER,
    PRIMARY KEY (moment_id, due_at));
CREATE TABLE IF NOT EXISTS stream_clock (
    stream_id TEXT PRIMARY KEY, vod_id TEXT, align_s REAL, duration_s REAL, state TEXT,
    trusted INTEGER NOT NULL DEFAULT 0, checked_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY, login TEXT NOT NULL, title TEXT, url TEXT, video_id TEXT,
    vod_offset_s REAL, duration_s REAL, created_ms INTEGER, fetched_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS yt_channels (
    entry TEXT PRIMARY KEY, channel_id TEXT, uploads TEXT, resolved_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS yt_videos (
    id TEXT PRIMARY KEY, channel_id TEXT NOT NULL, channel_title TEXT, title TEXT,
    links TEXT NOT NULL DEFAULT '{}',  -- Twitch links parsed from the description, not the text
    published_ms INTEGER NOT NULL, fetched_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT, moment_id TEXT NOT NULL,
    kind TEXT NOT NULL,   -- twitch_clip | twitch_vod | youtube
    source_id TEXT NOT NULL, url TEXT NOT NULL,
    label TEXT NOT NULL,  -- exact | needs_look | checked | rejected
    reason TEXT, role TEXT, created_at INTEGER NOT NULL, reviewed_at INTEGER,
    UNIQUE (moment_id, kind, source_id));
CREATE TABLE IF NOT EXISTS quota (
    day TEXT PRIMARY KEY, units INTEGER NOT NULL DEFAULT 0, exhausted INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS source_state (
    source TEXT PRIMARY KEY, not_before INTEGER, last_error TEXT, last_ok INTEGER);
"""


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(text) -> int | None:
    if not isinstance(text, str) or not text:
        return None
    try:
        when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return int(when.timestamp() * 1000)


def open_store(path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    row = db.execute("SELECT version FROM schema_version").fetchone()
    if row is None:
        db.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
        db.commit()
    elif row["version"] == 1:
        db.execute("BEGIN")  # the column and the version land together or not at all
        with db:
            db.execute("ALTER TABLE moments ADD COLUMN score REAL")
            db.execute("UPDATE schema_version SET version = 2")
    elif row["version"] != SCHEMA_VERSION:
        raise RuntimeError(f"store schema {row['version']} is not {SCHEMA_VERSION}; move the old store aside")
    return db


def get_meta(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))
    db.commit()


def not_before(db, source) -> int | None:
    row = db.execute("SELECT not_before FROM source_state WHERE source = ?", (source,)).fetchone()
    return row["not_before"] if row else None


def source_ok(db, source, now_ms):
    db.execute(
        "INSERT INTO source_state (source, not_before, last_error, last_ok) VALUES (?, NULL, NULL, ?) "
        "ON CONFLICT(source) DO UPDATE SET not_before = NULL, last_error = NULL, last_ok = excluded.last_ok",
        (source, now_ms),
    )
    db.commit()


def source_failed(db, source, error: str, until=None):
    db.execute(
        "INSERT INTO source_state (source, not_before, last_error) VALUES (?, ?, ?) "
        "ON CONFLICT(source) DO UPDATE SET not_before = excluded.not_before, last_error = excluded.last_error",
        (source, until, error),
    )
    db.commit()


def delete_matches(db, kind, source_ids):
    db.executemany("DELETE FROM matches WHERE kind = ? AND source_id = ?", [(kind, s) for s in source_ids])


def purge(db, now_ms) -> dict:
    """Delete Moments, clips, YouTube rows and their matches older than 30 days."""
    cutoff = now_ms - KEEP_MS
    old = [r["id"] for r in db.execute("SELECT id FROM moments WHERE minute_start < ?", (cutoff,))]
    db.executemany("DELETE FROM matches WHERE moment_id = ?", [(m,) for m in old])
    db.executemany("DELETE FROM checks WHERE moment_id = ?", [(m,) for m in old])
    db.executemany("DELETE FROM moments WHERE id = ?", [(m,) for m in old])
    db.execute("DELETE FROM stream_clock WHERE stream_id NOT IN (SELECT stream_id FROM moments)")
    clips = [r["id"] for r in db.execute(
        "SELECT id FROM clips WHERE COALESCE(created_ms, fetched_at) < ?", (cutoff,))]
    delete_matches(db, "twitch_clip", clips)
    db.executemany("DELETE FROM clips WHERE id = ?", [(c,) for c in clips])
    videos = [r["id"] for r in db.execute("SELECT id FROM yt_videos WHERE fetched_at < ?", (cutoff,))]
    delete_matches(db, "youtube", videos)
    db.executemany("DELETE FROM yt_videos WHERE id = ?", [(v,) for v in videos])
    channels = db.execute("DELETE FROM yt_channels WHERE resolved_at < ?", (cutoff,)).rowcount
    db.execute("DELETE FROM quota WHERE day < date(?, 'unixepoch', '-40 days')", (now_ms // 1000,))
    db.commit()
    return {"moments": len(old), "clips": len(clips), "videos": len(videos), "channels": channels}
