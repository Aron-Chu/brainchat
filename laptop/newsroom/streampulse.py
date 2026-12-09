"""StreamPulse sources: the hub's Moments, stream detail (the VOD clock) and nearby clips."""

import logging
import re
import urllib.parse

from newsroom import match, store

log = logging.getLogger("newsroom.streampulse")

SOURCE = "streampulse"
# The hub's top Moments for one bucket of its 24 h activity chart, the list the portal shows.
WINDOW = "24h"
BUCKET_MS = 6 * 60_000  # the 24 h chart's bucket
HUB_LIMIT = 10  # the route's cap
# A copy built while the bucket was open can be served for up to 11 min (max-age 60 s plus
# stale-while-revalidate 600 s), so a bucket is read once, 12 min after it ends.
SETTLE_MS = 12 * 60_000
LOOKBACK_MS = 12 * 3_600_000
MAX_BUCKETS = 8  # a run: the newest bucket first, then older ones a stopped laptop missed
OLD_SLOTS = 2  # of those, kept for the oldest unread, so a long catch-up lets none age out
MAX_CHECKS = 30  # Moments checked in a run, oldest first; the rest wait for the next run
EMPTY = "no_corpus_peaks_in_bucket"  # a real empty bucket; any other empty answer is read again
CHECK_AFTER_MS = (15 * 60_000, 2 * 3_600_000, 8 * 3_600_000, 24 * 3_600_000)  # the S1 check schedule


def _moment(item):
    """A hub Moment has no id, so its key is the stream and the minute."""
    if not isinstance(item, dict):
        return None
    offset, at = match.num(item.get("offsetSeconds")), match.num(item.get("at"))
    login, stream_id = item.get("login"), item.get("streamId")
    if not isinstance(login, str) or not login or not stream_id or offset is None or not at:
        return None
    minute = int(at) // 60_000 * 60_000
    text = lambda key: item[key] if isinstance(item.get(key), str) and item[key] else None  # noqa: E731
    return {
        "id": f"{stream_id}:{minute}", "login": login.lower(), "stream_id": str(stream_id),
        "offset_seconds": float(offset), "minute_start": minute,
        "reaction_key": text("kind"), "reaction_label": text("label"), "score": match.num(item.get("score")),
    }


def buckets_to_read(db, now_ms) -> list[int]:
    """Bucket starts not read yet, none older than LOOKBACK_MS, at most MAX_BUCKETS: newest first,
    plus the OLD_SLOTS oldest. The lookback moves 5 min a run and those slots read 12 min of the
    oldest, so after a long stop every bucket still in the lookback gets read."""
    newest = (now_ms - SETTLE_MS - BUCKET_MS) // BUCKET_MS * BUCKET_MS
    oldest = now_ms - LOOKBACK_MS
    done = {r[0] for r in db.execute("SELECT start FROM hub_buckets WHERE start >= ?", (oldest,))}
    todo = [start for start in range(newest, oldest - 1, -BUCKET_MS) if start not in done]
    if len(todo) <= MAX_BUCKETS:
        return todo
    return todo[:MAX_BUCKETS - OLD_SLOTS] + todo[-OLD_SLOTS:]


def poll_moments(client, db, cfg, now_ms) -> str:
    """Read the hub's top Moments for closed buckets not read yet; keep only configured streamers."""
    db.execute("DELETE FROM hub_buckets WHERE start < ?", (now_ms - LOOKBACK_MS,))
    read = kept = new = 0
    note = ""
    for start in buckets_to_read(db, now_ms):
        data = client.get_json(SOURCE, f"{cfg.api_base}/v1/public/hub/moments",
                               {"bucketT": start, "activityWindow": WINDOW, "limit": HUB_LIMIT}) or {}
        read += 1
        status, reason = data.get("status"), data.get("reason")
        if status != "ready" and reason != EMPTY:
            said = "; ".join(re.sub(r"[^a-z0-9_]", "", str(x).lower())[:40] for x in (status, reason) if x)
            note = f" (bucket {store.iso(start)} answered {said or 'nothing'}; read again next run)"
            break
        for item in data.get("moments") or []:
            m = _moment(item)
            if m is None or m["login"] not in cfg.streamers:
                continue
            kept += 1
            inserted = db.execute(
                "INSERT OR IGNORE INTO moments (id, login, stream_id, offset_seconds, minute_start, "
                "reaction_key, reaction_label, score, first_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (m["id"], m["login"], m["stream_id"], m["offset_seconds"], m["minute_start"],
                 m["reaction_key"], m["reaction_label"], m["score"], now_ms),
            ).rowcount
            if inserted:
                new += 1
                db.executemany("INSERT OR IGNORE INTO checks (moment_id, due_at) VALUES (?, ?)",
                               [(m["id"], m["minute_start"] + after) for after in CHECK_AFTER_MS])
        db.execute("INSERT OR REPLACE INTO hub_buckets (start, read_at) VALUES (?, ?)", (start, now_ms))
        db.commit()
    return f"moments: {read} hub bucket(s), {kept} for configured streamers, {new} new{note}"


def _save_clock(db, stream_id, detail, trusted, now_ms):
    # A verified clock is kept even if a later answer is not verified.
    detail = detail if isinstance(detail, dict) else {}
    timing = detail.get("vodTiming") if isinstance(detail.get("vodTiming"), dict) else {}
    vod_id, align = trusted if trusted else (detail.get("vodId"), match.num(detail.get("vodAlignSeconds")))
    db.execute(
        "INSERT INTO stream_clock (stream_id, vod_id, align_s, duration_s, state, trusted, checked_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(stream_id) DO UPDATE SET vod_id = excluded.vod_id, "
        "align_s = excluded.align_s, duration_s = excluded.duration_s, state = excluded.state, "
        "trusted = excluded.trusted, checked_at = excluded.checked_at "
        "WHERE stream_clock.trusted = 0 OR excluded.trusted = 1",
        (stream_id, str(vod_id) if vod_id else None, align, match.num(detail.get("vodDurationSeconds")),
         timing.get("state"), 1 if trusted else 0, now_ms),
    )
    return db.execute("SELECT * FROM stream_clock WHERE stream_id = ?", (stream_id,)).fetchone()


def _clip(item):
    if not isinstance(item, dict) or not item.get("id"):
        return None
    url = item.get("url") if isinstance(item.get("url"), str) and item["url"].startswith("https://") else None
    return {
        "id": str(item["id"]), "title": item.get("title") if isinstance(item.get("title"), str) else None,
        "url": url, "video_id": str(item["videoId"]) if item.get("videoId") else None,
        "vod_offset_s": match.num(item.get("vodOffsetSeconds")),
        "duration_s": match.num(item.get("durationSeconds")),
        "created_ms": store.parse_iso(item.get("createdAt")),
    }


def run_checks(client, db, cfg, now_ms) -> str:
    """The S1 check for Moments with a check due: one stream detail call a stream, one clips call a Moment."""
    rows = db.execute(
        "SELECT * FROM moments m WHERE EXISTS (SELECT 1 FROM checks c WHERE c.moment_id = m.id "
        "AND c.done_at IS NULL AND c.due_at <= ?) ORDER BY m.minute_start LIMIT ?", (now_ms, MAX_CHECKS)).fetchall()
    details = {}
    seen = {"exact": 0, "no_vod_data": 0, "other_video": 0, "no_overlap": 0, "no_clock_yet": 0}
    finals = {"verified": 0, "no_clock": 0}
    for m in rows:
        if m["stream_id"] not in details:
            stream = urllib.parse.quote(m["stream_id"], safe="")
            details[m["stream_id"]] = client.get_json(SOURCE, f"{cfg.api_base}/v1/portal/analytics/streams/{stream}")
        detail = details[m["stream_id"]]
        clock = _save_clock(db, m["stream_id"], detail, match.trusted_clock(detail), now_ms)
        login = urllib.parse.quote(m["login"], safe="")
        data = client.get_json(SOURCE, f"{cfg.api_base}/v1/channels/{login}/clips", {
            "startedAt": store.iso(m["minute_start"] - 120_000),
            "endedAt": store.iso(m["minute_start"] + 24 * 3_600_000),
        }) or {}
        for clip in filter(None, map(_clip, data.get("items") or [])):
            db.execute(
                "INSERT OR REPLACE INTO clips (id, login, title, url, video_id, vod_offset_s, duration_s, "
                "created_ms, fetched_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (clip["id"], m["login"], clip["title"], clip["url"], clip["video_id"], clip["vod_offset_s"],
                 clip["duration_s"], clip["created_ms"], now_ms))
            if clock["trusted"]:
                a = match.archive_second(clock["align_s"], m["offset_seconds"])
                seen[match.clip_verdict(clip["video_id"], clip["vod_offset_s"], clip["duration_s"],
                                        clock["vod_id"], a)] += 1
            else:
                seen["no_clock_yet"] += 1
        db.execute("UPDATE checks SET done_at = ? WHERE moment_id = ? AND done_at IS NULL AND due_at <= ?",
                   (now_ms, m["id"], now_ms))
        left = db.execute("SELECT COUNT(*) FROM checks WHERE moment_id = ? AND done_at IS NULL",
                          (m["id"],)).fetchone()[0]
        state = "verified" if clock["trusted"] else ("no_clock" if left == 0 else "pending")
        if state != m["clock"] and state in finals:
            finals[state] += 1
        db.execute("UPDATE moments SET clock = ? WHERE id = ?", (state, m["id"]))
        db.commit()
    return (f"checks: {len(rows)} Moment(s), clips exact {seen['exact']}, not linked "
            f"(no VOD data {seen['no_vod_data']}, other video {seen['other_video']}, "
            f"no overlap {seen['no_overlap']}, no clock yet {seen['no_clock_yet']}), "
            f"newly verified {finals['verified']}, final no_clock {finals['no_clock']}")
