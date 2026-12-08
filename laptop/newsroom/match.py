"""Matching rules. Names never link on their own: only a trusted VOD clock or a Twitch link that
proves the minute makes a match ``exact``. Everything else waits for the owner in the review queue.
"""

import json
import re
import urllib.parse

MAX_ALIGN_S = 21600               # a VOD clock more than 6 h off is not trusted
YT_WINDOW_MS = 36 * 3_600_000     # a YouTube video counts if published 0-36 h after the Moment
VOD_LINK_BEFORE_S, VOD_LINK_AFTER_S = 30, 90
LINKED = ("exact", "checked")
REVIEW_TOP = 3  # with no proof, a video waits for the owner against its 3 strongest Moments

_HOST = r"(?<![\w.-])(?:www\.|m\.)?twitch\.tv/"
_CLIP_RES = (
    re.compile(r"(?<![\w.-])clips\.twitch\.tv/([A-Za-z0-9_-]+)"),
    re.compile(_HOST + r"[A-Za-z0-9_]{1,25}/clip/([A-Za-z0-9_-]+)"),
)
_VOD_RE = re.compile(_HOST + r"videos/(\d+)([^\s<>\"']*)")
_T_RE = re.compile(r"^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?$", re.I)


def num(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def trusted_clock(detail) -> tuple[str, float] | None:
    """(vodId, vodAlignSeconds) when the portal verified the VOD clock, else None."""
    if not isinstance(detail, dict):
        return None
    timing = detail.get("vodTiming") or {}
    vod_id, align = detail.get("vodId"), num(detail.get("vodAlignSeconds"))
    if not isinstance(timing, dict) or timing.get("state") != "verified" or not vod_id or align is None:
        return None
    if abs(align) > MAX_ALIGN_S:
        return None
    return str(vod_id), float(align)


def archive_second(align_s: float, offset_s: float) -> float:
    """The Moment's second on the VOD; its minute is [archive_s, archive_s + 60)."""
    return align_s + offset_s


def clip_verdict(video_id, vod_offset_s, duration_s, vod_id, archive_s) -> str:
    """``exact`` when the clip's span on the same VOD overlaps the Moment minute (ends exclusive)."""
    start, length = num(vod_offset_s), num(duration_s)
    if start is None or length is None or not video_id:
        return "no_vod_data"
    if str(video_id) != str(vod_id):
        return "other_video"
    if length > 0 and start < archive_s + 60 and start + length > archive_s:
        return "exact"
    return "no_overlap"


def hms(seconds: float) -> tuple[int, int, int]:
    total = max(0, int(seconds))
    return total // 3600, total % 3600 // 60, total % 60


def vod_url(vod_id: str, archive_s: float) -> str:
    h, m, s = hms(archive_s)
    return f"https://www.twitch.tv/videos/{vod_id}?t={h}h{m}m{s}s"


def in_youtube_window(minute_start_ms: int, published_ms: int) -> bool:
    return 0 <= published_ms - minute_start_ms <= YT_WINDOW_MS


def t_seconds(value: str):
    value = value.strip()
    if value.isdigit():
        return int(value)
    found = _T_RE.match(value)
    if not value or not found:
        return None
    h, m, s = (int(g) if g else 0 for g in found.groups())
    return h * 3600 + m * 60 + s


def parse_twitch_links(text) -> dict:
    """Clip IDs and (vodId, t seconds) pairs found in free text, e.g. a video description."""
    text = text if isinstance(text, str) else ""
    clips = sorted({m.group(1) for rx in _CLIP_RES for m in rx.finditer(text)})
    vods = []
    for found in _VOD_RE.finditer(text):
        rest = found.group(2).rstrip(".,;:!?)]}")  # a link at the end of a sentence
        query = urllib.parse.urlsplit("x://h/" + rest).query
        t_values = urllib.parse.parse_qs(query).get("t") or []
        t = t_seconds(t_values[0]) if t_values else None
        if t is not None:
            vods.append([found.group(1), t])
    return {"clips": clips, "vods": vods}


def clip_ids(clip_id, url) -> set[str]:
    """A clip's ID plus the slug in its URL, so either form in a description finds it."""
    return {str(clip_id), *parse_twitch_links(url or "")["clips"]}


def _upsert(db, moment_id, kind, source_id, url, label, reason, role, now_ms):
    # The owner's verdict (reviewed_at set) is never overwritten.
    db.execute(
        "INSERT INTO matches (moment_id, kind, source_id, url, label, reason, role, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(moment_id, kind, source_id) DO UPDATE SET "
        "url = excluded.url, label = excluded.label, reason = excluded.reason, role = excluded.role "
        "WHERE matches.reviewed_at IS NULL",
        (moment_id, kind, source_id, url, label, reason, role, now_ms),
    )


def _proof(links, moment_id, exact_clips, archive) -> str | None:
    if set(links.get("clips", [])) & exact_clips.get(moment_id, set()):
        return "clip_link"
    if moment_id in archive:
        vod_id, a = archive[moment_id]
        for vod, t in links.get("vods", []):
            if vod == vod_id and a - VOD_LINK_BEFORE_S <= t < a + VOD_LINK_AFTER_S:
                return "vod_link"
    return None


def rematch(db, roles: dict, now_ms: int) -> dict:
    """Recompute every match from the store. ``roles`` maps a YouTube channel ID to its
    configured ``[(streamer, role), ...]``. Idempotent; reviewed rows stay as the owner set them."""
    counts = {"twitch_vod": 0, "twitch_clip": 0, "youtube_exact": 0, "needs_look": 0}
    clocks = {r["stream_id"]: r for r in db.execute("SELECT * FROM stream_clock WHERE trusted = 1")}
    moments = db.execute("SELECT * FROM moments ORDER BY minute_start").fetchall()
    archive, exact_clips = {}, {}
    for m in moments:
        clock = clocks.get(m["stream_id"])
        if clock is None:
            continue
        a = archive_second(clock["align_s"], m["offset_seconds"])
        archive[m["id"]] = (clock["vod_id"], a)
        if a >= 0 and (clock["duration_s"] is None or a < clock["duration_s"]):
            _upsert(db, m["id"], "twitch_vod", clock["vod_id"], vod_url(clock["vod_id"], a),
                    "exact", "clock", None, now_ms)
            counts["twitch_vod"] += 1
        for c in db.execute("SELECT * FROM clips WHERE login = ? AND video_id = ?", (m["login"], clock["vod_id"])):
            if clip_verdict(c["video_id"], c["vod_offset_s"], c["duration_s"], clock["vod_id"], a) == "exact":
                url = c["url"] or f"https://clips.twitch.tv/{c['id']}"
                _upsert(db, m["id"], "twitch_clip", c["id"], url, "exact", "vod_overlap", None, now_ms)
                exact_clips.setdefault(m["id"], set()).update(clip_ids(c["id"], c["url"]))
                counts["twitch_clip"] += 1

    by_login = {}
    for m in moments:
        by_login.setdefault(m["login"], []).append(m)
    for v in db.execute("SELECT * FROM yt_videos").fetchall():
        role_of = {}
        for streamer, role in roles.get(v["channel_id"], []):
            role_of.setdefault(streamer, role)
        candidates = {m["id"]: m for login in role_of for m in by_login.get(login, [])
                      if in_youtube_window(m["minute_start"], v["published_ms"])}
        links = json.loads(v["links"] or "{}")
        desired = {}
        for mid in candidates:
            reason = _proof(links, mid, exact_clips, archive)
            if reason:
                desired[mid] = ("exact", reason)
        if not desired:  # no link decides: the owner looks at the strongest few
            reason = "two_moments" if len(candidates) >= 2 else "time_window"
            strongest = sorted(candidates.values(), key=lambda m: (-(m["score"] or 0), m["minute_start"]))
            desired = {m["id"]: ("needs_look", reason) for m in strongest[:REVIEW_TOP]}
        for row in db.execute("SELECT id, moment_id FROM matches WHERE kind = 'youtube' AND source_id = ? "
                              "AND reviewed_at IS NULL", (v["id"],)).fetchall():
            if row["moment_id"] not in desired:
                db.execute("DELETE FROM matches WHERE id = ?", (row["id"],))
        for mid, (label, reason) in desired.items():
            _upsert(db, mid, "youtube", v["id"], f"https://www.youtube.com/watch?v={v['id']}",
                    label, reason, role_of[candidates[mid]["login"]], now_ms)
            counts["youtube_exact" if label == "exact" else "needs_look"] += 1
    db.commit()
    return counts
