"""StreamPulse sources: the public Moments feed, stream detail (the VOD clock) and nearby clips."""

import logging
import urllib.parse

from newsroom import match, store

log = logging.getLogger("newsroom.streampulse")

SOURCE = "streampulse"
LOOKBACK_MS = 12 * 3_600_000
MAX_PAGES = 5
CHECK_AFTER_MS = (15 * 60_000, 2 * 3_600_000, 8 * 3_600_000, 24 * 3_600_000)  # the S1 check schedule


def _moment(item):
    if not isinstance(item, dict):
        return None
    offset, minute = match.num(item.get("offsetSeconds")), match.num(item.get("minuteStart"))
    mid, login, stream_id = item.get("id"), item.get("login"), item.get("streamId")
    if not mid or not isinstance(login, str) or not stream_id or offset is None or minute is None:
        return None
    reaction = item.get("reaction") if isinstance(item.get("reaction"), dict) else {}
    return {
        "id": str(mid), "login": login.lower(), "stream_id": str(stream_id),
        "offset_seconds": float(offset), "minute_start": int(minute),
        "stream_live": 1 if item.get("streamLive") is True else 0,
        "reaction_key": reaction.get("key"), "reaction_label": reaction.get("label"),
    }


def poll_moments(client, db, cfg, now_ms) -> str:
    """Read up to 5 pages of new Moments from the last 12 h; keep only configured streamers."""
    since = (now_ms - LOOKBACK_MS) // 600_000 * 600_000
    params = {"sort": "new", "from": since, "limit": 50}
    kept = new = pages = 0
    stale = False
    while pages < MAX_PAGES:
        data = client.get_json(SOURCE, f"{cfg.api_base}/v1/public/moments", params) or {}
        pages += 1
        stale = stale or data.get("stale") is True
        for item in data.get("items") or []:
            m = _moment(item)
            if m is None or m["login"] not in cfg.streamers:
                continue
            kept += 1
            inserted = db.execute(
                "INSERT OR IGNORE INTO moments (id, login, stream_id, offset_seconds, minute_start, stream_live, "
                "reaction_key, reaction_label, first_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (m["id"], m["login"], m["stream_id"], m["offset_seconds"], m["minute_start"], m["stream_live"],
                 m["reaction_key"], m["reaction_label"], now_ms),
            ).rowcount
            if inserted:
                new += 1
                db.executemany("INSERT OR IGNORE INTO checks (moment_id, due_at) VALUES (?, ?)",
                               [(m["id"], m["minute_start"] + after) for after in CHECK_AFTER_MS])
            else:
                db.execute("UPDATE moments SET stream_live = ?, reaction_key = ?, reaction_label = ? WHERE id = ?",
                           (m["stream_live"], m["reaction_key"], m["reaction_label"], m["id"]))
        db.commit()
        cursor = data.get("nextCursor")
        if not cursor:
            break
        params = {**params, "cursor": cursor}
    return f"moments: {pages} page(s), {kept} for configured streamers, {new} new" + (" (feed says stale)" if stale else "")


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
    """The S1 check for every Moment with a check due: one stream detail call, one clips call."""
    rows = db.execute(
        "SELECT * FROM moments m WHERE EXISTS (SELECT 1 FROM checks c WHERE c.moment_id = m.id "
        "AND c.done_at IS NULL AND c.due_at <= ?) ORDER BY m.minute_start", (now_ms,)).fetchall()
    seen = {"exact": 0, "no_vod_data": 0, "other_video": 0, "no_overlap": 0, "no_clock_yet": 0}
    finals = {"verified": 0, "no_clock": 0}
    for m in rows:
        stream = urllib.parse.quote(m["stream_id"], safe="")
        detail = client.get_json(SOURCE, f"{cfg.api_base}/v1/portal/analytics/streams/{stream}")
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
