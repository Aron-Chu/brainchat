"""``python -m newsroom --config PATH run | review list | review set ID checked|rejected | status | purge``"""

import argparse
import logging
import os
import sys
import time

from newsroom import config, match, net, outputs, store, streampulse, youtube
from newsroom.net import SourceStop

log = logging.getLogger("newsroom")
KEY_ENV = "YOUTUBE_API_KEY"
GRACE_MS = 30_000  # the timer fires every 5 min plus jitter; don't skip a poll by a few seconds


def due(last, minutes, now_ms) -> bool:
    return last is None or now_ms - int(last) >= minutes * 60_000 - GRACE_MS


def units_line(db, cfg, now_ms) -> str:
    day, units, exhausted = youtube.usage(db, now_ms)
    return (f"YouTube units today {units:,} / {cfg.youtube_daily_unit_cap:,} "
            f"(YouTube day {day}{', exhausted' if exhausted else ''})")


def _stopped(err) -> str:
    tail = f", not before {store.iso(err.not_before)}" if err.not_before else ""
    return f"stopped for this run: {err.reason}{tail}"


def step_streampulse(client, db, cfg, now_ms) -> str:
    if not cfg.channels:
        return "skipped: no [[channel]] in the config"
    until = store.not_before(db, streampulse.SOURCE)
    if until and until > now_ms:
        return f"skipped: waiting until {store.iso(until)} (Retry-After)"
    parts = []
    try:
        if due(store.get_meta(db, "moments_polled_at"), cfg.moments_poll_minutes, now_ms):
            parts.append(streampulse.poll_moments(client, db, cfg, now_ms))
            store.set_meta(db, "moments_polled_at", now_ms)
        else:
            parts.append("moments: poll not due")
        parts.append(streampulse.run_checks(client, db, cfg, now_ms))
    except SourceStop as err:
        store.source_failed(db, streampulse.SOURCE, err.reason, err.not_before)
        return "; ".join([_stopped(err), *parts])
    store.source_ok(db, streampulse.SOURCE, now_ms)
    return "ok; " + "; ".join(parts)


def step_youtube(yt, db, cfg, now_ms) -> str:
    if yt is None:
        return f"skipped: {KEY_ENV} is not set (the StreamPulse side still runs)"
    if yt.stopped:
        return f"skipped: {yt.stopped}"
    if not due(store.get_meta(db, "youtube_polled_at"), cfg.youtube_poll_minutes, now_ms):
        return "poll not due"
    try:
        resolved = youtube.resolve_channels(yt, db, cfg, now_ms)
        new = youtube.poll_uploads(yt, db, cfg, now_ms)
    except SourceStop as err:
        return _stopped(err)
    store.set_meta(db, "youtube_polled_at", now_ms)
    store.source_ok(db, youtube.SOURCE, now_ms)
    return f"ok; resolved {resolved} channel(s), {new} new video(s)"


def step_retention(yt, db, now_ms) -> str:
    if yt is None:
        parts = ["refresh skipped (no key)"]
    elif yt.stopped:
        parts = [f"refresh skipped: {yt.stopped}"]
    else:
        try:
            refreshed, gone = youtube.refresh_linked(yt, db, now_ms)
            parts = [f"refreshed {refreshed} video(s), {gone} gone from YouTube"]
        except SourceStop as err:
            parts = [f"refresh {_stopped(err)}"]
    purged = store.purge(db, now_ms)
    return "; ".join(parts + ["deleted " + ", ".join(f"{n} {what}" for what, n in purged.items())])


def _yt(client, db, cfg, now_ms, api_key):
    return youtube.YouTube(client, db, api_key, cfg.youtube_daily_unit_cap, now_ms) if api_key else None


def run_once(cfg, db, fetch, now_ms, api_key=None, sleep=time.sleep) -> dict:
    """One pass: Moments, due S1 checks, YouTube, matching, retention, outputs."""
    client = net.Client(fetch, cfg.user_agent, lambda: now_ms, sleep)
    yt = _yt(client, db, cfg, now_ms, api_key)
    results = {"streampulse": step_streampulse(client, db, cfg, now_ms),
               "youtube": step_youtube(yt, db, cfg, now_ms)}
    counts = match.rematch(db, youtube.channel_roles(db, cfg), now_ms)
    results["match"] = ", ".join(f"{what} {n}" for what, n in counts.items())
    results["retention"] = step_retention(yt, db, now_ms)
    store.set_meta(db, "last_run", now_ms)
    results["outputs"] = outputs.write_all(db, cfg.out_dir, now_ms, units_line(db, cfg, now_ms))
    for name, line in results.items():
        log.info("%s: %s", name, client.clean(line))
    return results


def review_list(db) -> int:
    rows = outputs.review_queue(db)
    if not rows:
        print("Review queue is empty.")
    for q in rows:
        print(f"#{q['id']}  {q['login']}  Moment {outputs._clock(q['offset_seconds'])}  "
              f"{q['reason']}  YouTube · {q['channel_title'] or '?'} · {q['title'] or '?'}  {q['url']}")
    return 0


def review_set(db, cfg, match_id, verdict, now_ms) -> int:
    changed = db.execute("UPDATE matches SET label = ?, reviewed_at = ? WHERE id = ?",
                         (verdict, now_ms, match_id)).rowcount
    db.commit()
    if not changed:
        print(f"No match #{match_id}. The queue holds the 3 strongest Moments per video and drops a row "
              "once a link proves another minute, so run `review list` again.", file=sys.stderr)
        return 2
    outputs.write_all(db, cfg.out_dir, now_ms, units_line(db, cfg, now_ms))
    print(f"Match #{match_id}: {verdict}.")
    return 0


def status(db, cfg, now_ms) -> int:
    def when(ms):
        return store.iso(int(ms)) if ms else "never"

    def count(sql, *args):
        return db.execute(sql, args).fetchone()[0]

    clocks = dict(db.execute("SELECT clock, COUNT(*) FROM moments GROUP BY clock").fetchall())
    labels = dict(db.execute("SELECT label, COUNT(*) FROM matches GROUP BY label").fetchall())
    entries = {e for ch in cfg.channels for e in ch.youtube}
    resolved = sum(1 for r in db.execute("SELECT entry, channel_id FROM yt_channels") if r[0] in entries and r[1])
    print(f"moments: {sum(clocks.values())} ("
          + ", ".join(f"{k} {clocks.get(k, 0)}" for k in ("pending", "verified", "no_clock")) + ")")
    print(f"clips: {count('SELECT COUNT(*) FROM clips')} · YouTube channels resolved: {resolved}/{len(entries)}"
          f" · YouTube videos: {count('SELECT COUNT(*) FROM yt_videos')}")
    print("matches: " + ", ".join(f"{k} {labels.get(k, 0)}" for k in ("exact", "needs_look", "checked", "rejected")))
    print(units_line(db, cfg, now_ms))
    for source in (streampulse.SOURCE, youtube.SOURCE):
        row = db.execute("SELECT * FROM source_state WHERE source = ?", (source,)).fetchone()
        nb = row["not_before"] if row else None
        print(f"source {source}: last ok {when(row and row['last_ok'])}, "
              f"not before {when(nb) if nb and nb > now_ms else '-'}, "
              f"last error {(row and row['last_error']) or '-'}")
    next_check = db.execute("SELECT MIN(due_at) FROM checks WHERE done_at IS NULL").fetchone()[0]
    polls = []
    for name, key, minutes in (("Moments", "moments_polled_at", cfg.moments_poll_minutes),
                               ("YouTube", "youtube_polled_at", cfg.youtube_poll_minutes)):
        last = store.get_meta(db, key)
        polls.append(f"next {name} poll {when(int(last) + minutes * 60_000) if last else 'next run'}")
    print("; ".join(polls) + f"; next S1 check {when(next_check) if next_check else 'none'}")
    print(f"last run: {when(store.get_meta(db, 'last_run'))}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="newsroom", description="Link outside coverage of StreamPulse Moments to the exact minute.")
    parser.add_argument("--config", required=True, help="path to newsroom.toml")
    parser.add_argument("-v", "--verbose", action="store_true", help="also log each request (keys redacted)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="one pass; what the systemd timer calls")
    review = sub.add_parser("review", help="the owner's review queue")
    actions = review.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="print the queue")
    verdict = actions.add_parser("set", help="store a verdict")
    verdict.add_argument("match_id", type=int)
    verdict.add_argument("verdict", choices=("checked", "rejected"))
    sub.add_parser("status", help="counts, quota, source states, next due times")
    sub.add_parser("purge", help="retention only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")

    try:
        cfg = config.load(args.config)
    except (OSError, ValueError) as err:  # ConfigError and tomllib.TOMLDecodeError are ValueErrors
        print(f"newsroom: cannot use config {args.config}: {err}", file=sys.stderr)
        return 2
    db = store.open_store(cfg.store)
    now_ms = int(time.time() * 1000)
    api_key = os.environ.get(KEY_ENV, "").strip() or None
    try:
        if args.cmd == "run":
            run_once(cfg, db, net.urllib_fetch, now_ms, api_key)
            return 0
        if args.cmd == "review":
            return review_list(db) if args.action == "list" else review_set(db, cfg, args.match_id,
                                                                             args.verdict, now_ms)
        if args.cmd == "status":
            return status(db, cfg, now_ms)
        client = net.Client(net.urllib_fetch, cfg.user_agent, lambda: now_ms)
        log.info("retention: %s", step_retention(_yt(client, db, cfg, now_ms, api_key), db, now_ms))
        outputs.write_all(db, cfg.out_dir, now_ms, units_line(db, cfg, now_ms))
        return 0
    finally:
        db.close()
