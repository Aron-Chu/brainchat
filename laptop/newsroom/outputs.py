"""Run outputs: the BrainChat import file and a self-contained preview page.

Neither holds authors, commenters or view counts. The page loads nothing remote: no images,
fonts or scripts, so opening it makes no requests.
"""

import json
import os
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from newsroom import match, store

ROLE_LABEL = {"creator": "Creator upload", "clips": "Related video"}
REASON_TEXT = {"two_moments": "fits two or more Moments", "time_window": "in the time window, no proving link"}


def _clock(seconds) -> str:
    h, m, s = match.hms(seconds)
    return f"{h}:{m:02d}:{s:02d}"


def _date(ms) -> str:
    when = datetime.fromtimestamp(ms / 1000, timezone.utc)
    return f"{when.day} {when:%b %Y, %H:%M} UTC"


def _hours_after(published_ms, minute_start) -> str:
    hours = round((published_ms - minute_start) / 3_600_000)
    return "under 1 h after" if hours < 1 else f"{hours} h after"


def linked(db) -> list[dict]:
    """Moments with at least one exact or checked match, newest first, with their items."""
    rows = db.execute(
        "SELECT ma.*, c.title AS clip_title, c.created_ms, v.title AS video_title, v.channel_title, v.published_ms "
        "FROM matches ma LEFT JOIN clips c ON ma.kind = 'twitch_clip' AND c.id = ma.source_id "
        "LEFT JOIN yt_videos v ON ma.kind = 'youtube' AND v.id = ma.source_id "
        "WHERE ma.label IN ('exact', 'checked') ORDER BY ma.kind, ma.id").fetchall()
    by_moment = {}
    for r in rows:
        by_moment.setdefault(r["moment_id"], []).append(r)
    out = []
    for m in db.execute("SELECT * FROM moments ORDER BY minute_start DESC, id").fetchall():
        items = []
        for r in by_moment.get(m["id"], []):
            if r["kind"] == "twitch_clip":
                title, at = r["clip_title"] or "Twitch clip", r["created_ms"] or m["minute_start"]
            elif r["kind"] == "twitch_vod":
                title = f"Twitch VOD at {_clock(match.t_seconds(r['url'].rsplit('t=', 1)[-1]) or 0)}"
                at = m["minute_start"]
            else:
                title, at = r["video_title"] or "YouTube video", r["published_ms"] or m["minute_start"]
            items.append({
                "kind": r["kind"], "source": "youtube" if r["kind"] == "youtube" else "twitch",
                "title": title, "url": r["url"], "at": store.iso(at), "label": r["label"],
                # page only, never exported:
                "_role": r["role"], "_channel": r["channel_title"] or "",
                "_after": _hours_after(at, m["minute_start"]) if r["kind"] == "youtube" else "",
            })
        if items:
            out.append({"moment": m, "items": items})
    return out


def _atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def export_lines(stories) -> list[str]:
    lines = []
    for story in stories:
        m = story["moment"]
        lines.append(json.dumps({
            "moment": {"id": m["id"], "login": m["login"], "streamId": m["stream_id"],
                       "offsetSeconds": m["offset_seconds"], "minuteStart": m["minute_start"]},
            "items": [{k: v for k, v in item.items() if not k.startswith("_")} for item in story["items"]],
        }, ensure_ascii=False, separators=(",", ":")))
    return lines


def review_queue(db) -> list:
    return db.execute(
        "SELECT ma.id, ma.kind, ma.url, ma.reason, mo.login, mo.offset_seconds, mo.minute_start, "
        "v.title, v.channel_title FROM matches ma JOIN moments mo ON mo.id = ma.moment_id "
        "LEFT JOIN yt_videos v ON ma.kind = 'youtube' AND v.id = ma.source_id "
        "WHERE ma.label = 'needs_look' ORDER BY mo.minute_start DESC, ma.id").fetchall()


CSS = """
:root{color-scheme:dark}
body{margin:0;background:#09090b;color:#e4e4e7;font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main,header,footer{max-width:760px;margin:0 auto;padding:0 20px}
header{padding-top:28px}h1{font-size:22px;margin:0 0 4px}header p{color:#a1a1aa;margin:0 0 20px}
.card{background:#18181b;border:1px solid #27272a;border-radius:12px;padding:16px 18px;margin:0 0 14px}
.head{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline}
.streamer{font-weight:650}.moment{color:#2dd4bf;font-variant-numeric:tabular-nums}
.date{color:#a1a1aa;font-size:13px}.reaction{background:#134e4a;color:#99f6e4;border-radius:999px;padding:0 9px;font-size:13px}
h2{font-size:13px;color:#a1a1aa;font-weight:600;margin:14px 0 6px}
ul,ol{margin:0;padding-left:18px}li{margin:4px 0}
a{color:#5eead4}a:hover{color:#99f6e4}
.tag{color:#2dd4bf;font-size:12px;margin-left:6px}.meta{color:#a1a1aa;font-size:13px}
.label{color:#e4e4e7}.queue{border-color:#3f3f46}.empty{color:#a1a1aa}
footer{color:#71717a;font-size:13px;padding-bottom:28px}
"""


def _a(url, text) -> str:
    return f'<a href="{escape(url)}" rel="noreferrer">{escape(text)}</a>'


def render_html(stories, queue, now_ms, units_line) -> str:
    cards = []
    twitch_only = 0
    for story in stories:
        m = story["moment"]
        twitch = [i for i in story["items"] if i["source"] == "twitch"]
        beyond = [i for i in story["items"] if i["source"] == "youtube"]
        if not beyond:  # Newsroom lists Moments seen beyond Twitch; the rest still go to the import file
            twitch_only += 1
            continue
        parts = [
            '<article class="card"><div class="head">',
            f'<span class="streamer">{escape(m["login"])}</span>',
            f'<span class="moment">Moment {escape(_clock(m["offset_seconds"]))}</span>',
            f'<span class="date">{escape(_date(m["minute_start"]))}</span>',
        ]
        if m["reaction_label"]:
            parts.append(f'<span class="reaction">{escape(m["reaction_label"])}</span>')
        parts.append("</div>")
        if twitch:
            parts.append("<h2>Watch it on Twitch</h2><ul>")
            parts += [f'<li>{_a(i["url"], i["title"])}<span class="tag">at the minute</span></li>' for i in twitch]
            parts.append("</ul>")
        if beyond:
            parts.append(f"<h2>Beyond Twitch · {len(beyond)}</h2><ul>")
            for i in beyond:
                meta = " · ".join(x for x in ("YouTube", i["_channel"], i["_after"]) if x)
                parts.append(f'<li>{_a(i["url"], i["title"])}<div class="meta"><span class="label">'
                             f'{escape(ROLE_LABEL.get(i["_role"], "Related video"))}</span> · {escape(meta)}</div></li>')
            parts.append("</ul>")
        parts.append("</article>")
        cards.append("".join(parts))
    rows = []
    for q in queue:
        what = f"{q['title'] or 'video'}" + (f" (YouTube · {q['channel_title']})" if q["channel_title"] else " (YouTube)")
        rows.append(f'<li>#{q["id"]} · {escape(q["login"])} Moment {escape(_clock(q["offset_seconds"]))} · '
                    f'{_a(q["url"], what)} · <span class="meta">{escape(REASON_TEXT.get(q["reason"], q["reason"] or ""))}'
                    "</span></li>")
    body = "".join(cards) or '<p class="empty">No Moments seen beyond Twitch yet.</p>'
    if twitch_only:
        body += (f'<p class="meta">{twitch_only} more Moment(s) have only Twitch links. '
                 'They are in brainchat-import.jsonl, not listed here.</p>')
    queue_html = (f'<section class="card queue"><h2>Review queue · {len(queue)}</h2>'
                  + (f"<ol>{''.join(rows)}</ol>" if rows else '<p class="empty">Nothing to look at.</p>')
                  + '<p class="meta">Decide with: python -m newsroom --config PATH review set ID checked|rejected</p>'
                  "</section>")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>Newsroom preview</title><style>{CSS}</style></head><body>"
            "<header><h1>Newsroom preview</h1><p>Moments seen beyond Twitch, with Twitch's own clip and VOD at the minute.</p></header>"
            f"<main>{body}{queue_html}</main>"
            f"<footer>Last run {escape(store.iso(now_ms))} · {escape(units_line)}</footer></body></html>\n")


def write_all(db, out_dir, now_ms, units_line) -> str:
    stories = linked(db)
    queue = review_queue(db)
    out_dir = Path(out_dir)
    lines = export_lines(stories)
    _atomic_write(out_dir / "brainchat-import.jsonl", "".join(line + "\n" for line in lines))
    _atomic_write(out_dir / "newsroom-preview.html", render_html(stories, queue, now_ms, units_line))
    return f"{len(lines)} linked Moment(s), review queue {len(queue)}"
