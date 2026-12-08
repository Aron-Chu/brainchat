"""The laptop Newsroom poller (laptop/newsroom): made-up channels, a fake fetch, a tmp_path store.

Nothing here touches the network: every request goes to ``World``, which serves hand-written JSON
in the shapes the brief gives, and the real urllib path is blocked for every test in this file.
"""

import ast
import importlib
import json
import logging
import re
import subprocess
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import pytest

LAPTOP = Path(__file__).resolve().parents[1] / "laptop"
if str(LAPTOP) not in sys.path:
    sys.path.insert(0, str(LAPTOP))

from newsroom import cli, config, match, net, outputs, store, streampulse, youtube  # noqa: E402

MIN, HOUR, DAY = 60_000, 3_600_000, 86_400_000
T0 = int(datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc).timestamp() * 1000)  # 02:00 in Los Angeles
SEEN = T0 + 18 * MIN  # T0's 6-minute hub bucket ends at +6 min and is read 12 min later
REAL_MAX_BUCKETS = streampulse.MAX_BUCKETS
API = "https://sp.example"
VOD = "100200300"
CHAN = "UC" + "a" * 22
UPLOADS = "UU" + "a" * 22
KEY = "AIzaFAKE-not-a-real-key-000"
CREATOR = "fakecreator9"  # a clip creator name that must never be stored or exported


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tests never reach the network")

    monkeypatch.setattr(net, "urllib_fetch", refuse)
    monkeypatch.setattr(net._OPENER, "open", refuse)
    monkeypatch.setattr("urllib.request.urlopen", refuse)


@pytest.fixture(autouse=True)
def _read_every_bucket(monkeypatch):
    monkeypatch.setattr(streampulse, "MAX_BUCKETS", 1000)  # the per-run cap has its own test


def moment(stream="s1", login="fakechan01", offset=3600, minute=T0, label="Hype", score=50):
    """A hub Moment: no id, a minute in ``at``, display fields the poller must drop."""
    return {"login": login, "displayName": login.title(), "profileImageUrl": "https://example.invalid/p.png",
            "streamId": stream, "offsetSeconds": offset, "at": minute, "score": score, "label": label,
            "kind": "hype", "source": "corpus_historical", "chatPerMin": 900, "viewers": 1200,
            "topEmoteCode": "KEKW", "confidence": 3, "category": "Just Chatting"}


def mid(stream="s1", minute=T0):
    return f"{stream}:{minute}"


def detail(vod=VOD, align=120.0, state="verified", duration=40_000):
    return {"vodId": vod, "vodAlignSeconds": align, "vodDurationSeconds": duration,
            "vodTiming": {"state": state, "source": "fake", "checkedAt": "2026-12-08T10:30:00Z"},
            "stream": {"streamId": "s1", "startedAt": "2026-12-08T09:00:00Z"}}


def clip(cid, video=VOD, offset=3700, duration=30, title=None):
    return {"id": cid, "title": title or f"clip {cid}", "url": f"https://clips.twitch.tv/{cid}",
            "videoId": video, "vodOffsetSeconds": offset, "durationSeconds": duration, "viewCount": 4321,
            "createdAt": store.iso(T0 + 5 * MIN), "creatorName": CREATOR, "creatorId": "fake-123"}


def video(vid, published, title="a video", desc="", channel=CHAN, channel_title="Fake Clips"):
    snippet = {"publishedAt": store.iso(published), "channelId": channel, "channelTitle": channel_title,
               "title": title, "description": desc}
    return {"id": vid, "snippet": snippet, "statistics": {"viewCount": "999"}}


class World:
    """A fake fetch that serves StreamPulse and YouTube JSON from plain dicts."""

    def __init__(self, tmp_path, channels=(("fakechan01", ["@fakechan01clips"], "creator"),), extra=""):
        lines = [f'api_base = "{API}"', f'store = "{(tmp_path / "stories.sqlite").as_posix()}"',
                 f'out_dir = "{(tmp_path / "out").as_posix()}"', extra]
        for streamer, entries, role in channels:
            lines += ["[[channel]]", f'streamer = "{streamer}"', f"youtube = {json.dumps(entries)}", f'role = "{role}"']
        self.config_path = tmp_path / "newsroom.toml"
        self.config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.cfg = config.load(self.config_path)
        self.db = store.open_store(self.cfg.store)
        self.out = Path(self.cfg.out_dir)
        self.calls, self.headers, self.sleeps, self.fail = [], [], [], {}
        self.moments, self.details, self.clips = [], {}, {}
        self.yt_channels, self.playlists, self.videos = {}, {}, {}

    def channel(self, entry, channel_id=CHAN, uploads=UPLOADS):
        self.yt_channels[entry] = {"items": [{"id": channel_id, "contentDetails": {
            "relatedPlaylists": {"uploads": uploads}}}]}

    def upload(self, item, uploads=UPLOADS):
        published = item["snippet"]["publishedAt"]
        self.playlists.setdefault(uploads, []).insert(0, {
            "contentDetails": {"videoId": item["id"], "videoPublishedAt": published},
            "snippet": {k: item["snippet"][k] for k in ("title", "description", "channelId", "channelTitle")}})
        self.videos[item["id"]] = item

    def __call__(self, url, headers):
        self.calls.append(url)
        self.headers.append(headers)
        for needle, answer in self.fail.items():
            if needle in url:
                return answer(url) if callable(answer) else answer
        parts = urllib.parse.urlsplit(url)
        q = dict(urllib.parse.parse_qsl(parts.query))
        path = parts.path
        if parts.netloc == "sp.example":
            if path == "/v1/public/hub/moments":
                assert q["activityWindow"] == "24h" and q["limit"] == "10"
                start = int(q["bucketT"]) // (6 * MIN) * (6 * MIN)
                found = [m for m in self.moments if start <= m["at"] < start + 6 * MIN][:10]
                body = {"bucketT": int(q["bucketT"]), "bucketStart": store.iso(start),
                        "bucketEnd": store.iso(start + 6 * MIN), "source": "corpus_historical",
                        "status": "ready" if found else "empty",
                        "reason": "" if found else "no_corpus_peaks_in_bucket",
                        "activityWindowMinutes": 1440, "moments": found}
            elif path.startswith("/v1/portal/analytics/streams/"):
                body = self.details.get(urllib.parse.unquote(path.rsplit("/", 1)[1]))
                if body is None:
                    return 404, {}, b'{"error":"not found"}'
            elif found := re.fullmatch(r"/v1/channels/([^/]+)/clips", path):
                body = {"items": self.clips.get(found[1], [])}
            else:
                return 404, {}, b"{}"
        elif parts.netloc == "www.googleapis.com":
            assert q.get("key") == KEY
            if path.endswith("/channels"):
                body = self.yt_channels.get(q.get("forHandle") or q.get("id"), {"items": []})
            elif path.endswith("/playlistItems"):
                body = {"items": self.playlists.get(q["playlistId"], [])[: int(q["maxResults"])]}
            elif path.endswith("/videos"):
                body = {"items": [self.videos[v] for v in q["id"].split(",") if v in self.videos]}
            else:
                raise AssertionError(f"unexpected YouTube endpoint {path}")
            assert "search" not in path
        else:
            raise AssertionError(f"unexpected host in {url}")
        return 200, {"Content-Type": "application/json"}, json.dumps(body).encode()

    def run(self, now, key=None):
        self.calls.clear()
        return cli.run_once(self.cfg, self.db, self, now, key, sleep=self.sleeps.append)

    def hits(self, needle):
        return [u for u in self.calls if needle in u]

    def matches(self, kind=None):
        sql = "SELECT * FROM matches" + (" WHERE kind = ?" if kind else "") + " ORDER BY id"
        return [dict(r) for r in self.db.execute(sql, (kind,) if kind else ())]


def story_world(tmp_path, desc="Full clip: https://clips.twitch.tv/ClipExactAbc", title="Big moment"):
    """One verified Moment (archive second 3720) with four clips and one YouTube upload 2 h later."""
    w = World(tmp_path)
    w.moments = [moment()]
    w.details["s1"] = detail()
    w.clips["fakechan01"] = [
        clip("ClipExactAbc", offset=3700),            # [3700, 3730) overlaps [3720, 3780)
        clip("ClipEdgeEnd", offset=3690),             # [3690, 3720): ends where the minute starts
        clip("ClipOtherVod", video="999", offset=3710),
        clip("ClipNoVod", video=None, offset=None),
    ]
    w.channel("@fakechan01clips")
    w.upload(video("vid00000001", T0 + 2 * HOUR, title=title, desc=desc))
    return w


# --- the rules -------------------------------------------------------------------------------

def test_trust_gate_and_archive_second():
    assert match.trusted_clock(detail()) == (VOD, 120.0)
    assert match.trusted_clock(detail(state="pending")) is None
    assert match.trusted_clock(detail(state="unverified")) is None
    assert match.trusted_clock({**detail(), "vodId": None}) is None
    assert match.trusted_clock({k: v for k, v in detail().items() if k != "vodTiming"}) is None
    assert match.trusted_clock(detail(align=21600.5)) is None
    assert match.trusted_clock(detail(align=-21601)) is None
    assert match.trusted_clock(detail(align=-21600)) == (VOD, -21600.0)
    assert match.archive_second(120.0, 3600) == 3720.0
    assert match.archive_second(-30.5, 100) == 69.5


@pytest.mark.parametrize("video_id, offset, duration, verdict", [
    (VOD, 3700, 30, "exact"),
    (VOD, 3690, 30, "no_overlap"),   # ends at 3720: end exclusive
    (VOD, 3690, 31, "exact"),
    (VOD, 3779, 5, "exact"),
    (VOD, 3780, 5, "no_overlap"),    # starts where the minute ends
    (VOD, 3730, 0, "no_overlap"),
    ("999", 3700, 30, "other_video"),
    (None, 3700, 30, "no_vod_data"),
    (VOD, None, 30, "no_vod_data"),
    (VOD, 3700, None, "no_vod_data"),
])
def test_clip_verdict(video_id, offset, duration, verdict):
    assert match.clip_verdict(video_id, offset, duration, VOD, 3720.0) == verdict


def test_vod_link_format():
    assert match.vod_url(VOD, 3723.9) == f"https://www.twitch.tv/videos/{VOD}?t=1h2m3s"
    assert match.vod_url(VOD, 5) == f"https://www.twitch.tv/videos/{VOD}?t=0h0m5s"
    assert match.vod_url(VOD, 36000) == f"https://www.twitch.tv/videos/{VOD}?t=10h0m0s"


def test_youtube_window():
    assert match.in_youtube_window(T0, T0)
    assert match.in_youtube_window(T0, T0 + 36 * HOUR)
    assert not match.in_youtube_window(T0, T0 + 36 * HOUR + 1)
    assert not match.in_youtube_window(T0, T0 - 1)


def test_parse_twitch_links():
    links = match.parse_twitch_links(
        "clip https://clips.twitch.tv/SlugOne-abc and www.twitch.tv/fakechan01/clip/SlugTwo_x "
        f"vod https://www.twitch.tv/videos/{VOD}?t=1h2m3s, m.twitch.tv/videos/42?foo=1&t=95 "
        "no t: twitch.tv/videos/7 and not mine: nottwitch.tv/videos/8?t=1s")
    assert links == {"clips": ["SlugOne-abc", "SlugTwo_x"], "vods": [[VOD, 3723], ["42", 95]]}


# --- StreamPulse side ------------------------------------------------------------------------

def bucket_of(url):
    return int(dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))["bucketT"])


def test_hub_buckets_newest_first_once_each_and_streamer_filter(tmp_path, monkeypatch):
    monkeypatch.setattr(streampulse, "MAX_BUCKETS", REAL_MAX_BUCKETS)
    w = World(tmp_path)
    w.moments = [moment(), moment(stream="s2", login="fakechan02"),
                 moment(stream="s3", login="FakeChan01", minute=T0 + MIN)]
    w.run(T0 + 13 * MIN)  # T0's bucket ended 7 min ago: not settled yet
    hub = w.hits("/v1/public/hub/moments")
    first = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(hub[0]).query))
    assert first == {"bucketT": str(T0 - 6 * MIN), "activityWindow": "24h", "limit": "10"}
    newest = [T0 - k * 6 * MIN for k in range(1, REAL_MAX_BUCKETS - streampulse.OLD_SLOTS + 1)]
    lo = T0 + 18 * MIN - 12 * HOUR  # the oldest start still inside the 12 h lookback
    assert [bucket_of(u) for u in hub] == newest + [lo + 6 * MIN, lo]
    assert w.db.execute("SELECT COUNT(*) FROM moments").fetchone()[0] == 0
    assert all(h["User-Agent"] == "streampulse-newsroom/0.1" for h in w.headers)
    assert w.sleeps == [net.PAUSE_S] * (len(w.calls) - 1)

    w.run(SEEN)
    hub = [bucket_of(u) for u in w.hits("/v1/public/hub/moments")]
    assert hub[0] == T0  # the newest settled bucket first
    assert hub[1] == newest[-1] - 6 * MIN  # then the newest one not read yet
    ids = {r["id"] for r in w.db.execute("SELECT id FROM moments")}
    assert ids == {mid(), mid("s3", T0 + MIN)}  # fakechan02 is not configured
    stored = "\n".join(w.db.iterdump())
    assert "Fakechan01" not in stored and "KEKW" not in stored and "example.invalid" not in stored


def test_hub_outage_answer_is_read_again_next_run(tmp_path):
    w = World(tmp_path)
    w.moments = [moment()]
    outage = {"status": "empty", "reason": "store_unavailable", "moments": []}
    w.fail["/v1/public/hub/moments"] = (200, {}, json.dumps(outage).encode())
    result = w.run(SEEN)
    assert len(w.hits("/v1/public/hub/moments")) == 1  # stops at the first such answer
    assert "answered empty; store_unavailable; read again next run" in result["streampulse"]
    w.fail.clear()
    w.run(SEEN + 5 * MIN)
    assert T0 in [bucket_of(u) for u in w.hits("/v1/public/hub/moments")]
    assert w.db.execute("SELECT COUNT(*) FROM moments").fetchone()[0] == 1


def test_a_long_catch_up_reads_every_bucket_in_the_lookback(tmp_path, monkeypatch):
    monkeypatch.setattr(streampulse, "MAX_BUCKETS", REAL_MAX_BUCKETS)
    w = World(tmp_path)
    start = T0 + 13 * MIN  # a fresh store: 12 h of buckets unread, as after a long stop
    lo = -(-(start - 12 * HOUR) // (6 * MIN)) * (6 * MIN)
    read = []
    for k in range(40):  # one run every 5 minutes
        w.run(start + k * 5 * MIN)
        read += [bucket_of(u) for u in w.hits("/v1/public/hub/moments")]
    last = (start + 39 * 5 * MIN - 18 * MIN) // (6 * MIN) * (6 * MIN)
    assert len(read) == len(set(read))
    assert sorted(read) == list(range(lo, last + 1, 6 * MIN))


def test_old_read_buckets_are_forgotten(tmp_path):
    w = World(tmp_path)
    w.run(SEEN)
    assert w.db.execute("SELECT MIN(start) FROM hub_buckets").fetchone()[0] >= SEEN - 12 * HOUR
    w.run(SEEN + 13 * HOUR)
    assert w.db.execute("SELECT MIN(start) FROM hub_buckets").fetchone()[0] >= SEEN + HOUR


def test_s1_schedule_pending_then_no_clock(tmp_path):
    w = World(tmp_path)
    w.moments = [moment()]
    w.details["s1"] = detail(state="pending")
    clock = lambda: w.db.execute("SELECT clock FROM moments WHERE id = ?", (mid(),)).fetchone()[0]  # noqa: E731

    w.run(T0 + 13 * MIN)
    assert w.hits("/streams/") == [] and w.db.execute("SELECT COUNT(*) FROM moments").fetchone()[0] == 0

    w.run(SEEN)  # found after +15 min, so that check runs at once
    due = [r[0] - T0 for r in w.db.execute("SELECT due_at FROM checks ORDER BY due_at")]
    assert due == [15 * MIN, 2 * HOUR, 8 * HOUR, 24 * HOUR]
    assert len(w.hits("/streams/s1")) == 1 and len(w.hits("/clips")) == 1 and clock() == "pending"
    w.run(T0 + 3 * HOUR)
    assert len(w.hits("/streams/s1")) == 1 and clock() == "pending"
    w.run(T0 + 25 * HOUR)  # +8 h and +24 h are both due: one check covers them
    assert len(w.hits("/streams/s1")) == 1 and len(w.hits("/clips")) == 1
    assert clock() == "no_clock"
    w.run(T0 + 26 * HOUR)
    assert w.hits("/streams/") == []
    assert w.matches() == []


def test_live_moment_pending_then_verified_links_vod_and_exact_clip(tmp_path):
    w = story_world(tmp_path)
    w.details["s1"] = detail(state="pending", vod=None)
    w.run(SEEN)
    assert w.matches() == []
    w.details["s1"] = detail()
    result = w.run(T0 + 2 * HOUR + MIN)
    assert "clips exact 1, not linked (no VOD data 1, other video 1, no overlap 1" in result["streampulse"]
    assert w.db.execute("SELECT clock FROM moments").fetchone()[0] == "verified"
    vod = w.matches("twitch_vod")
    assert [(m["source_id"], m["url"], m["label"]) for m in vod] == [
        (VOD, f"https://www.twitch.tv/videos/{VOD}?t=1h2m0s", "exact")]
    assert [(m["source_id"], m["label"]) for m in w.matches("twitch_clip")] == [("ClipExactAbc", "exact")]


def test_checks_read_a_stream_once_and_a_run_is_capped(tmp_path, monkeypatch):
    w = World(tmp_path)
    w.moments = [moment(), moment(offset=3660, minute=T0 + MIN), moment(offset=3720, minute=T0 + 2 * MIN)]
    w.details["s1"] = detail()
    w.run(SEEN)
    assert len(w.hits("/streams/s1")) == 1 and len(w.hits("/clips")) == 3
    monkeypatch.setattr(streampulse, "MAX_CHECKS", 2)
    w.run(T0 + 2 * HOUR + 2 * MIN)  # the +2 h check is due for all three
    assert len(w.hits("/clips")) == 2
    w.run(T0 + 2 * HOUR + 7 * MIN)
    assert len(w.hits("/clips")) == 1


def test_clock_beyond_vod_gives_no_vod_link(tmp_path):
    w = World(tmp_path)
    w.moments = [moment(offset=50)]
    w.details["s1"] = detail(align=-120)  # the Moment is before the VOD starts
    w.run(SEEN)
    assert w.matches("twitch_vod") == []


# --- YouTube matching ------------------------------------------------------------------------

def test_clip_link_decides_first(tmp_path):
    w = story_world(tmp_path)
    w.moments.append(moment(offset=7200, minute=T0 + HOUR))  # the video fits this one too
    w.run(T0 + 3 * HOUR, key=KEY)
    yt = w.matches("youtube")
    assert [(m["moment_id"], m["label"], m["reason"], m["role"]) for m in yt] == [
        (mid(), "exact", "clip_link", "creator")]


@pytest.mark.parametrize("t, label", [(3690, "exact"), (3689, "needs_look"), (3809, "exact"), (3810, "needs_look")])
def test_vod_link_decides_first(tmp_path, t, label):
    h, m, s = match.hms(t)
    w = story_world(tmp_path, desc=f"VOD: https://www.twitch.tv/videos/{VOD}?t={h}h{m}m{s}s")
    w.run(T0 + 3 * HOUR, key=KEY)
    (yt,) = w.matches("youtube")
    assert (yt["label"], yt["reason"]) == ((label, "vod_link") if label == "exact" else (label, "time_window"))


def test_vod_link_to_another_vod_does_not_prove(tmp_path):
    w = story_world(tmp_path, desc="VOD: https://www.twitch.tv/videos/555?t=1h2m0s")
    w.run(T0 + 3 * HOUR, key=KEY)
    assert [m["label"] for m in w.matches("youtube")] == ["needs_look"]


def test_name_in_title_never_links_and_two_moments_go_to_review(tmp_path):
    w = story_world(tmp_path, desc="no links here", title="fakechan01 loses it")
    w.moments.append(moment(offset=7200, minute=T0 + HOUR))
    w.run(T0 + 3 * HOUR, key=KEY)
    yt = w.matches("youtube")
    assert {(m["moment_id"], m["label"], m["reason"]) for m in yt} == {
        (mid(), "needs_look", "two_moments"), (mid(minute=T0 + HOUR), "needs_look", "two_moments")}


def test_review_queue_gets_only_the_three_strongest_moments(tmp_path):
    w = story_world(tmp_path, desc="no links here")
    for k, score in ((1, 10), (2, 90), (3, 70), (4, 30)):
        w.moments.append(moment(offset=3600 + k * 600, minute=T0 + k * 10 * MIN, score=score))
    w.run(T0 + 3 * HOUR, key=KEY)
    yt = w.matches("youtube")
    assert {m["moment_id"] for m in yt} == {mid(minute=T0 + 20 * MIN), mid(minute=T0 + 30 * MIN), mid()}
    assert {m["reason"] for m in yt} == {"two_moments"}


def test_video_outside_window_is_not_matched(tmp_path):
    w = story_world(tmp_path)
    w.videos.clear()
    w.playlists.clear()
    w.upload(video("vid00000002", T0 + 37 * HOUR, desc="https://clips.twitch.tv/ClipExactAbc"))
    w.run(T0 + 38 * HOUR, key=KEY)
    assert w.matches("youtube") == []


def test_review_list_and_set(tmp_path, capsys):
    w = story_world(tmp_path, desc="no links")
    w.run(T0 + 3 * HOUR, key=KEY)
    (yt,) = w.matches("youtube")
    assert yt["label"] == "needs_look"
    assert cli.main(["--config", str(w.config_path), "review", "list"]) == 0
    assert f"#{yt['id']}" in capsys.readouterr().out
    assert cli.main(["--config", str(w.config_path), "review", "set", str(yt["id"]), "checked"]) == 0
    w.run(T0 + 4 * HOUR, key=KEY)  # a later run keeps the owner's verdict
    assert w.matches("youtube")[0]["label"] == "checked"
    lines = (w.out / "brainchat-import.jsonl").read_text(encoding="utf-8").splitlines()
    assert any(item["label"] == "checked" for item in json.loads(lines[0])["items"])
    assert cli.main(["--config", str(w.config_path), "review", "set", "999", "rejected"]) == 2


# --- quota, errors, the key ------------------------------------------------------------------

def test_la_midnight_day_rollover():
    before = int(datetime(2026, 12, 9, 7, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)
    after = before + 1000
    for zone in (None, youtube.FIXED_LA):
        assert youtube.yt_day(before, zone) == "2026-12-08"
        assert youtube.yt_day(after, zone) == "2026-12-09"


def test_quota_cap_stops_calls_until_the_la_day_rolls(tmp_path):
    channels = (("fakechan01", ["@fakechan01clips", "@fakechan01vods", "@fakechan01live"], "clips"),)
    w = World(tmp_path, channels=channels, extra="youtube_daily_unit_cap = 2")
    for entry in ("@fakechan01clips", "@fakechan01vods", "@fakechan01live"):
        w.channel(entry)
    result = w.run(T0, key=KEY)
    assert len(w.hits("googleapis")) == 2
    assert "daily cap reached (2/2 units" in result["youtube"]
    assert youtube.usage(w.db, T0)[1:] == (2, False)

    w.run(T0 + 61 * MIN, key=KEY)
    assert w.hits("googleapis") == []
    next_day = int(datetime(2026, 12, 9, 8, 1, tzinfo=timezone.utc).timestamp() * 1000)
    w.run(next_day, key=KEY)
    assert len(w.hits("googleapis")) == 2
    assert youtube.usage(w.db, next_day)[:2] == ("2026-12-09", 2)


def test_429_retry_after_is_respected_next_run(tmp_path):
    w = World(tmp_path)
    w.moments = [moment()]
    w.fail["/v1/public/hub/moments"] = (429, {"Retry-After": "600"}, b"")
    result = w.run(SEEN)
    assert result["streampulse"].startswith("stopped for this run: HTTP 429, not before")
    assert store.not_before(w.db, "streampulse") == SEEN + 600_000
    w.fail.clear()
    result = w.run(SEEN + 5 * MIN)
    assert w.hits("sp.example") == [] and "waiting until" in result["streampulse"]
    w.run(SEEN + 10 * MIN)
    assert bucket_of(w.hits("/v1/public/hub/moments")[0]) == T0 + 6 * MIN
    assert w.db.execute("SELECT COUNT(*) FROM moments").fetchone()[0] == 1


def test_5xx_stops_only_that_source(tmp_path):
    w = story_world(tmp_path)
    w.fail["/v1/portal/analytics/streams/"] = (503, {}, b"down")
    result = w.run(SEEN, key=KEY)
    assert "HTTP 503" in result["streampulse"] and result["youtube"].startswith("ok")
    assert len(w.hits("/streams/")) == 1  # no retry


def test_403_quota_exceeded_marks_the_day(tmp_path):
    w = story_world(tmp_path)
    body = {"error": {"code": 403, "message": "quota", "errors": [{"reason": "quotaExceeded", "domain": "youtube.quota"}]}}
    w.fail["/youtube/v3/channels"] = (403, {}, json.dumps(body).encode())
    result = w.run(T0, key=KEY)
    assert "quota exhausted for YouTube day 2026-12-08" in result["youtube"]
    assert youtube.usage(w.db, T0)[2] is True
    w.fail.clear()
    result = w.run(T0 + 2 * HOUR, key=KEY)
    assert w.hits("googleapis") == [] and "quota exhausted" in result["youtube"]
    w.run(int(datetime(2026, 12, 9, 8, 30, tzinfo=timezone.utc).timestamp() * 1000), key=KEY)
    assert w.hits("googleapis")


def test_no_key_skips_youtube_and_the_rest_runs(tmp_path):
    w = story_world(tmp_path)
    result = w.run(SEEN)
    assert "YOUTUBE_API_KEY is not set" in result["youtube"]
    assert w.hits("googleapis") == [] and w.matches("twitch_clip")


def test_api_key_never_reaches_logs_or_errors(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    w = story_world(tmp_path)

    def reset(url):
        raise OSError(f"connection reset while reading {url}")

    w.fail["/youtube/v3/playlistItems"] = reset
    results = [w.run(SEEN, key=KEY)]
    assert any(KEY in url for url in w.calls)  # the key was sent, so the checks below mean something
    w.fail = {"/youtube/v3/videos": (403, {}, json.dumps({"error": f"bad key {KEY}"}).encode())}
    w.db.execute("DELETE FROM meta WHERE key = 'youtube_polled_at'")
    w.db.execute("UPDATE source_state SET not_before = NULL")
    results.append(w.run(T0 + 2 * HOUR, key=KEY))
    assert "key=REDACTED" in caplog.text
    assert KEY not in caplog.text
    assert KEY not in json.dumps(results)
    assert all(KEY not in line for line in w.db.iterdump())
    assert net.redact(f"https://x.example/v3/videos?id=1&key={KEY}&part=a") == \
        "https://x.example/v3/videos?id=1&key=REDACTED&part=a"


def test_config_refuses_a_key_and_example_loads(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text('youtube_api_key = "x"\n', encoding="utf-8")
    with pytest.raises(config.ConfigError):
        config.load(bad)
    example = config.load(LAPTOP / "newsroom" / "newsroom.example.toml")
    assert example.streamers == {"fakechan01", "fakechan02"}
    assert example.user_agent == "streampulse-newsroom/0.1"


# --- retention -------------------------------------------------------------------------------

def test_retention_refresh_at_25_days_and_delete_at_30(tmp_path):
    w = World(tmp_path)
    db = w.db
    db.execute("INSERT INTO moments (id, login, stream_id, offset_seconds, minute_start, clock, first_seen) "
               "VALUES ('m1', 'fakechan01', 's1', 3600, ?, 'verified', ?)", (T0, T0))
    db.execute("INSERT INTO stream_clock (stream_id, vod_id, align_s, state, trusted, checked_at) "
               "VALUES ('s1', ?, 120, 'verified', 1, ?)", (VOD, T0))
    db.execute("INSERT INTO yt_channels VALUES ('@fakechan01clips', ?, ?, ?)", (CHAN, UPLOADS, T0 + 20 * DAY))
    vod_links = json.dumps({"clips": [], "vods": [[VOD, 3700]]})
    for vid, links, published, fetched in (("vidA", vod_links, T0 + 2 * HOUR, T0 + 2 * HOUR),
                                           ("vidB", "{}", T0 + 3 * HOUR, T0 + 3 * HOUR),
                                           ("vidC", "{}", T0 + 4 * HOUR, T0 + 4 * HOUR)):
        db.execute("INSERT INTO yt_videos VALUES (?, ?, 'Fake Clips', 'a video', ?, ?, ?)",
                   (vid, CHAN, links, published, fetched))
    db.execute("INSERT INTO matches (moment_id, kind, source_id, url, label, reason, role, created_at, reviewed_at) "
               "VALUES ('m1', 'youtube', 'vidC', 'https://www.youtube.com/watch?v=vidC', 'checked', "
               "'time_window', 'creator', ?, ?)", (T0, T0 + DAY))
    db.commit()
    # YouTube no longer returns vidC
    w.videos["vidA"] = video("vidA", T0 + 2 * HOUR, desc=f"https://www.twitch.tv/videos/{VOD}?t=1h1m40s")

    now = T0 + 4 * HOUR + 25 * DAY
    store.set_meta(db, "youtube_polled_at", now)
    w.run(now, key=KEY)
    (refresh,) = w.hits("/youtube/v3/videos")
    assert "id=vidA%2CvidC" in refresh
    assert {r[0] for r in db.execute("SELECT id FROM yt_videos")} == {"vidA", "vidB"}
    assert db.execute("SELECT fetched_at FROM yt_videos WHERE id = 'vidA'").fetchone()[0] == now
    assert {(m["source_id"], m["label"]) for m in w.matches("youtube")} == {
        ("vidA", "exact"), ("vidB", "needs_look")}

    later = T0 + 3 * HOUR + 30 * DAY + 1
    store.set_meta(db, "youtube_polled_at", later)
    w.run(later, key=KEY)
    assert {r[0] for r in db.execute("SELECT id FROM yt_videos")} == {"vidA"}  # refreshed 5 days ago
    assert db.execute("SELECT COUNT(*) FROM moments").fetchone()[0] == 0
    assert w.matches() == []


def test_a_version_1_store_gains_the_score_column(tmp_path):
    import sqlite3
    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    old.executescript("CREATE TABLE schema_version (version INTEGER NOT NULL); INSERT INTO schema_version VALUES (1);"
                      "CREATE TABLE moments (id TEXT PRIMARY KEY, login TEXT NOT NULL, stream_id TEXT NOT NULL, "
                      "offset_seconds REAL NOT NULL, minute_start INTEGER NOT NULL, stream_live INTEGER NOT NULL "
                      "DEFAULT 0, reaction_key TEXT, reaction_label TEXT, clock TEXT NOT NULL DEFAULT 'pending', "
                      "first_seen INTEGER NOT NULL);")
    old.close()
    db = store.open_store(path)
    assert db.execute("SELECT version FROM schema_version").fetchone()[0] == 2
    assert "score" in [c["name"] for c in db.execute("PRAGMA table_info(moments)")]
    db.close()
    assert store.open_store(path).execute("SELECT version FROM schema_version").fetchone()[0] == 2


def test_a_failed_upgrade_leaves_version_1_whole(tmp_path):
    import sqlite3
    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    old.executescript("CREATE TABLE schema_version (version INTEGER NOT NULL); INSERT INTO schema_version VALUES (1);"
                      "CREATE TABLE moments (id TEXT PRIMARY KEY, login TEXT NOT NULL, stream_id TEXT NOT NULL, "
                      "offset_seconds REAL NOT NULL, minute_start INTEGER NOT NULL, stream_live INTEGER NOT NULL "
                      "DEFAULT 0, reaction_key TEXT, reaction_label TEXT, clock TEXT NOT NULL DEFAULT 'pending', "
                      "first_seen INTEGER NOT NULL);"
                      "CREATE TRIGGER stop BEFORE UPDATE ON schema_version BEGIN SELECT RAISE(ABORT, 'stop'); END;")
    old.close()
    with pytest.raises(sqlite3.DatabaseError):
        store.open_store(path)  # the version update fails after the column was added
    check = sqlite3.connect(path)
    assert "score" not in [c[1] for c in check.execute("PRAGMA table_info(moments)")]
    assert check.execute("SELECT version FROM schema_version").fetchone()[0] == 1
    check.execute("DROP TRIGGER stop")
    check.commit()
    check.close()
    assert store.open_store(path).execute("SELECT version FROM schema_version").fetchone()[0] == 2


def test_purge_deletes_old_clips_and_moments_with_matches(tmp_path):
    w = story_world(tmp_path)
    w.run(SEEN)
    assert w.matches()
    purged = store.purge(w.db, T0 + 31 * DAY)
    assert purged["moments"] == 1 and purged["clips"] == 4
    assert w.matches() == [] and w.db.execute("SELECT COUNT(*) FROM stream_clock").fetchone()[0] == 0


# --- outputs ---------------------------------------------------------------------------------

def test_export_has_no_authors_or_view_counts(tmp_path):
    w = story_world(tmp_path)
    w.run(T0 + 3 * HOUR, key=KEY)
    text = (w.out / "brainchat-import.jsonl").read_text(encoding="utf-8")
    (line,) = [json.loads(x) for x in text.splitlines()]
    assert set(line) == {"moment", "items"}
    assert set(line["moment"]) == {"id", "login", "streamId", "offsetSeconds", "minuteStart"}
    assert {item["kind"] for item in line["items"]} == {"twitch_clip", "twitch_vod", "youtube"}
    for item in line["items"]:
        assert set(item) == {"kind", "source", "title", "url", "at", "label"}
    for word in (CREATOR, "creator", "viewCount", "views", "displayName", "Fake Clips"):
        assert word not in text
    stored = "\n".join(w.db.iterdump())
    assert CREATOR not in stored and "fake-123" not in stored
    for (table,) in w.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        for col in w.db.execute(f"PRAGMA table_info({table})").fetchall():
            assert not re.search(r"viewer|view_?count|views|creator|author|display|commenter", col["name"]), (table, col["name"])


def test_preview_is_escaped_and_loads_nothing_remote(tmp_path):
    w = story_world(tmp_path, title='<script>alert("x")</script>')
    w.moments = [moment(label="<b>Hype</b>")]
    w.clips["fakechan01"][0]["title"] = '<img src="https://evil.example/x.png">'
    w.upload(video("vid00000003", T0 + 5 * HOUR, title="maybe <i>this</i>", channel_title="Fake & Clips"))
    w.run(T0 + 6 * HOUR, key=KEY)
    page = (w.out / "newsroom-preview.html").read_text(encoding="utf-8")
    assert "<script" not in page.lower() and "<img" not in page.lower() and "<b>" not in page
    assert "&lt;script&gt;" in page and "&lt;img src=" in page
    assert not re.search(r"<[^>]*\bsrc\s*=", page, re.I)  # no src= inside any real tag
    assert not re.search(r"<link|@import|url\(|<iframe|<object|<embed", page, re.I)
    for tag in re.findall(r"<(\w+)[^>]*\bhref=", page):
        assert tag == "a"
    for heading in ("Watch it on Twitch", "at the minute", "Beyond Twitch · 1", "Creator upload",
                    "YouTube · Fake Clips · 2 h after", "Review queue · 1", "Moment 1:00:00",
                    "YouTube units today"):
        assert heading in page
    assert "Fake &amp; Clips" in page


def test_outputs_are_written_atomically(tmp_path):
    w = story_world(tmp_path)
    w.run(SEEN)
    assert sorted(p.name for p in w.out.iterdir()) == ["brainchat-import.jsonl", "newsroom-preview.html"]


def test_purge_command_without_a_key_is_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    w = story_world(tmp_path)
    w.run(SEEN)
    (w.out / "newsroom-preview.html").unlink()
    assert cli.main(["--config", str(w.config_path), "purge"]) == 0  # the fixture refuses any real request
    assert (w.out / "newsroom-preview.html").exists()
    bad = tmp_path / "bad.toml"
    bad.write_text("not toml =", encoding="utf-8")
    assert cli.main(["--config", str(bad), "status"]) == 2
    assert "cannot use config" in capsys.readouterr().err


def test_status_runs(tmp_path, capsys):
    w = story_world(tmp_path)
    w.run(SEEN)
    assert cli.main(["--config", str(w.config_path), "status"]) == 0
    out = capsys.readouterr().out
    assert "moments: 1 (pending 0, verified 1, no_clock 0)" in out and "source streampulse" in out


# --- standard library only -------------------------------------------------------------------

def test_every_module_is_stdlib_only():
    files = sorted((LAPTOP / "newsroom").glob("*.py")) + [LAPTOP / "run_newsroom.py"]
    assert len(files) >= 10
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                assert top == "newsroom" or top in sys.stdlib_module_names, f"{path.name} imports {name}"
        if path.parent.name == "newsroom":
            importlib.import_module(f"newsroom.{path.stem}" if path.stem != "__init__" else "newsroom")


def test_launcher_starts_with_isolated_python():
    out = subprocess.run([sys.executable, "-I", str(LAPTOP / "run_newsroom.py"), "--help"],
                         capture_output=True, text=True, timeout=60, cwd=str(LAPTOP.parent / "tests"))
    assert out.returncode == 0, out.stderr
    assert "review" in out.stdout and "status" in out.stdout


def test_preview_lists_only_moments_seen_beyond_twitch():
    def story(mid, items):
        return {"moment": {"id": mid, "login": "fakechan01", "offset_seconds": 3600,
                           "minute_start": 1_765_188_000_000, "reaction_label": "Hype"},
                "items": items}
    vod = {"source": "twitch", "kind": "twitch_vod", "url": "https://www.twitch.tv/videos/1?t=1h0m0s",
           "title": "Twitch VOD at 1:00:00"}
    yt = {"source": "youtube", "kind": "youtube", "url": "https://www.youtube.com/watch?v=vid00000001",
          "title": "Seen beyond", "_channel": "Fake Clips", "_after": "2 h after", "_role": "clips"}
    page = outputs.render_html([story("m-twitch-only", [vod]), story("m-beyond", [vod, yt])], [], 0, "units")
    assert page.count('<article class="card">') == 1
    assert "Seen beyond" in page and "1 more Moment(s) have only Twitch links" in page
