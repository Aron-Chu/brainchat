"""YouTube Data API v3: channels.list, playlistItems.list and videos.list only (never search.list).

Every call costs 1 unit, counted per YouTube day (midnight America/Los_Angeles) before it is made.
The key comes from the env only and never reaches a log line or an error message.
"""

import json
import logging
from datetime import datetime, timedelta, timezone

from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from newsroom import match, store
from newsroom.net import SourceStop

log = logging.getLogger("newsroom.youtube")

SOURCE = "youtube"
API = "https://www.googleapis.com/youtube/v3"
QUOTA_REASONS = (b"quotaExceeded", b"dailyLimitExceeded")
RECENT_MS = 7 * store.DAY_MS          # older uploads can't be 0-36 h after a Moment we still poll for
REFRESH_AFTER_MS = 24 * store.DAY_MS  # refresh linked videos before they are 25 days old
FIXED_LA = timezone(timedelta(hours=-8), "UTC-8")


def _la():
    try:
        return ZoneInfo("America/Los_Angeles")
    except (ZoneInfoNotFoundError, ValueError):
        return FIXED_LA  # no tzdata on this machine: YouTube's day in standard time


LA = _la()


def yt_day(now_ms: int, zone=None) -> str:
    return datetime.fromtimestamp(now_ms / 1000, zone or LA).date().isoformat()


def usage(db, now_ms) -> tuple[str, int, bool]:
    day = yt_day(now_ms)
    row = db.execute("SELECT units, exhausted FROM quota WHERE day = ?", (day,)).fetchone()
    return day, (row["units"] if row else 0), bool(row and row["exhausted"])


class YouTube:
    """One run's YouTube access. Once it stops (cap, quota, HTTP error), it stays stopped."""

    def __init__(self, client, db, key: str, cap: int, now_ms: int):
        self.client, self.db, self.key, self.cap, self.now_ms = client, db, key, cap, now_ms
        client.secrets = (*client.secrets, key)
        self.stopped = None
        until = store.not_before(db, SOURCE)
        if until and until > now_ms:
            self.stopped = f"waiting until {store.iso(until)} (Retry-After)"

    def call(self, endpoint: str, params: dict):
        if self.stopped:
            raise SourceStop(SOURCE, self.stopped)
        day, units, exhausted = usage(self.db, self.now_ms)
        if exhausted:
            self.stopped = f"quota exhausted for YouTube day {day}"
            raise SourceStop(SOURCE, self.stopped)
        if units + 1 > self.cap:
            self.stopped = f"daily cap reached ({units}/{self.cap} units on YouTube day {day})"
            raise SourceStop(SOURCE, self.stopped)
        self.db.execute("INSERT INTO quota (day, units) VALUES (?, 1) "
                        "ON CONFLICT(day) DO UPDATE SET units = units + 1", (day,))
        self.db.commit()
        try:
            return self.client.get_json(SOURCE, f"{API}/{endpoint}", {**params, "key": self.key})
        except SourceStop as err:
            reason, until = self.client.clean(err.reason), err.not_before
            if err.status == 403 and any(r in (err.body or b"") for r in QUOTA_REASONS):
                self.db.execute("UPDATE quota SET exhausted = 1 WHERE day = ?", (day,))
                reason = f"quota exhausted for YouTube day {day} (HTTP 403)"
            self.stopped = reason
            store.source_failed(self.db, SOURCE, reason, until)
            raise SourceStop(SOURCE, reason, status=err.status, not_before=until) from None


def channel_roles(db, cfg) -> dict:
    """YouTube channel ID -> [(streamer, role), ...] from the config and the resolved entries."""
    resolved = {r["entry"]: r["channel_id"] for r in db.execute("SELECT entry, channel_id FROM yt_channels")}
    roles = {}
    for ch in cfg.channels:
        for entry in ch.youtube:
            if resolved.get(entry):
                roles.setdefault(resolved[entry], []).append((ch.streamer, ch.role))
    return roles


def resolve_channels(yt, db, cfg, now_ms) -> int:
    """Look each configured entry up once (1 unit), again only before the cached row is 25 days old."""
    done = 0
    for entry in sorted({e for ch in cfg.channels for e in ch.youtube}):
        row = db.execute("SELECT resolved_at FROM yt_channels WHERE entry = ?", (entry,)).fetchone()
        if row and row["resolved_at"] > now_ms - REFRESH_AFTER_MS:
            continue
        key = "forHandle" if entry.startswith("@") else "id"
        data = yt.call("channels", {"part": "contentDetails", key: entry}) or {}
        item = (data.get("items") or [{}])[0]
        uploads = ((item.get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads")
        if not item.get("id"):
            log.warning("youtube: %s was not found", entry)
        db.execute("INSERT OR REPLACE INTO yt_channels (entry, channel_id, uploads, resolved_at) VALUES (?, ?, ?, ?)",
                   (entry, item.get("id"), uploads, now_ms))
        db.commit()
        done += 1
    return done


def _save_videos(db, items, now_ms) -> set[str]:
    saved = set()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        snippet = item.get("snippet") or {}
        published = store.parse_iso(snippet.get("publishedAt"))
        if not item.get("id") or not snippet.get("channelId") or published is None:
            continue
        links = match.parse_twitch_links(snippet.get("description"))
        db.execute(
            "INSERT OR REPLACE INTO yt_videos (id, channel_id, channel_title, title, links, published_ms, fetched_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (str(item["id"]), snippet["channelId"], snippet.get("channelTitle"), snippet.get("title"),
             json.dumps(links), published, now_ms))
        saved.add(str(item["id"]))
    db.commit()
    return saved


def fetch_videos(yt, db, ids, now_ms) -> set[str]:
    """videos.list in calls of up to 50 IDs; returns the IDs YouTube still returns."""
    saved = set()
    for i in range(0, len(ids), 50):
        batch = ids[i:i + 50]
        data = yt.call("videos", {"part": "snippet", "id": ",".join(batch)}) or {}
        saved |= _save_videos(db, data.get("items"), now_ms)
    return saved


def poll_uploads(yt, db, cfg, now_ms) -> int:
    """Newest 10 uploads per channel (1 unit each), stopping at the first video already stored."""
    entries = {e for ch in cfg.channels for e in ch.youtube}
    playlists = sorted({r["uploads"] for r in db.execute("SELECT entry, uploads FROM yt_channels")
                        if r["uploads"] and r["entry"] in entries})
    new_ids = []
    for uploads in playlists:
        data = yt.call("playlistItems", {"part": "contentDetails,snippet", "playlistId": uploads,
                                         "maxResults": 10}) or {}
        for item in data.get("items") or []:
            details = item.get("contentDetails") or {}
            video_id = details.get("videoId")
            if not video_id:
                continue
            if db.execute("SELECT 1 FROM yt_videos WHERE id = ?", (video_id,)).fetchone():
                break
            published = store.parse_iso(details.get("videoPublishedAt"))
            if published is None:
                continue  # private or not yet published
            if published < now_ms - RECENT_MS:
                break
            new_ids.append(video_id)
    return len(fetch_videos(yt, db, list(dict.fromkeys(new_ids)), now_ms))


def refresh_linked(yt, db, now_ms) -> tuple[int, int]:
    """Refresh linked videos before they are 25 days old; delete the ones YouTube no longer returns."""
    ids = [r["id"] for r in db.execute(
        "SELECT v.id FROM yt_videos v WHERE v.fetched_at <= ? AND EXISTS (SELECT 1 FROM matches m "
        "WHERE m.kind = 'youtube' AND m.source_id = v.id AND m.label IN ('exact', 'checked'))",
        (now_ms - REFRESH_AFTER_MS,))]
    refreshed = gone = 0
    for i in range(0, len(ids), 50):
        batch = ids[i:i + 50]
        kept = fetch_videos(yt, db, batch, now_ms)
        missing = [v for v in batch if v not in kept]
        store.delete_matches(db, "youtube", missing)
        db.executemany("DELETE FROM yt_videos WHERE id = ?", [(v,) for v in missing])
        db.commit()
        refreshed, gone = refreshed + len(kept), gone + len(missing)
    return refreshed, gone
