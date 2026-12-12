"""``chatbrain watch``: BrainChat follows channels and loads each ended stream itself.

Made-up channels (``fakechan01``…``fakechan03``) with 4 VODs each on a fake Twitch, and a fake
ModelGateway that answers every call unless a test says otherwise. Every store lives in
``tmp_path``; no request leaves the test process. Runs pass ``--now`` to move the clock.
"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from test_picks_bridge import API, FakeRF
from test_scale_run import CHANNELS, TEXTS, VOD_S, FakeTwitch, FlakyGateway, _edges, _line, _no_chat, _num
from test_vod_export import SECRET_KEY, _empty_emote_transport

from chatbrain import cli, gateway, ingest, teacher, vod_export, watch
from chatbrain.picks import commands
from chatbrain.picks.replayforge import MemoryLink
from chatbrain.export_format import MAX_TEXT_LIFETIME, iso
from chatbrain.store import Store


FIX = "4 stream(s) imported before 8 Dec's chat fetch fix (that fetch could stop early)"

def _ok(call: int) -> None:
    return None


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A data folder, the fake Twitch and a fake ModelGateway; returns a ``chatbrain ...`` runner."""
    monkeypatch.setenv("MODELGATEWAY_API_KEY", SECRET_KEY)
    monkeypatch.delenv("CHATBRAIN_REPLAYFORGE_API", raising=False)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    twitch = FakeTwitch(now)
    gw = FlakyGateway(fail=_ok)

    def transport():
        return httpx.MockTransport(twitch)

    monkeypatch.setattr(cli, "_twitch_transport", transport)
    monkeypatch.setattr(cli, "_emote_transport", _empty_emote_transport)
    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(gw))
    monkeypatch.setattr(commands, "gql_transport", transport)

    def narrator(entry, args):
        return gateway.GatewayNarrator(
            gateway.api_key(entry), provider=entry, model=args.model or "auto",
            allow_fallback=not args.no_fallback, transport=cli._gateway_transport(), cooldown_s=0.05,
        )  # fmt: skip

    monkeypatch.setattr(cli, "_hosted_narrator", narrator)
    data = tmp_path / "data"

    def run(*argv: str) -> int:
        return cli.main(["--data-dir", str(data), *argv])

    def run_at(t: datetime, *argv: str) -> int:
        return run("watch", "run", *argv, "--now", t.isoformat())

    run.at = run_at  # type: ignore[attr-defined]
    run.now = now  # type: ignore[attr-defined]
    run.data = data  # type: ignore[attr-defined]
    run.twitch = twitch  # type: ignore[attr-defined]
    run.gw = gw  # type: ignore[attr-defined]
    return run


def _vods(env) -> dict[str, watch.VodRow]:
    with Store(env.data / cli.DB_NAME) as store:
        return watch.vods(store)


def _messages(env) -> dict[str, int]:
    """Stored messages per stream."""
    with Store(env.data / cli.DB_NAME) as store, store.lock:
        rows = store.conn.execute(
            "SELECT w.stream_id, COUNT(m.message_id) FROM windows w LEFT JOIN messages m ON m.window_id = w.window_id"
            " GROUP BY w.stream_id"
        ).fetchall()
    return dict(rows)


def _gate_passes(env, now: datetime) -> None:
    with Store(env.data / cli.DB_NAME) as store:
        ingest.require_fresh_deletion_check(store, now)


def _as_before_the_fix(env) -> None:
    """Forget the one-time fetch again after 8 Dec's fix, so the next run does it: since 9 Dec 2026
    (owner: streams are read once) it is the only time a run reads a stream again."""
    with Store(env.data / cli.DB_NAME) as store, store.transaction() as conn:
        conn.execute("DELETE FROM watch_refetched WHERE reason = ?", (watch.REFETCH,))


def _ids(channel: str) -> list[str]:
    c = CHANNELS.index(channel)
    return [f"9{c + 1}00{k + 1}0000" for k in range(4)]


def test_channels_are_added_listed_and_removed(env, capsys):
    assert env("watch", "list") == 0
    assert "watch: no channels" in capsys.readouterr().out
    assert env("watch", "run") == 2
    with Store(env.data / cli.DB_NAME) as store:
        assert not watch.recent_runs(store)
    assert (f"watch: no channels; add StreamPulse's top live ones: uv run chatbrain --data-dir {env.data}"
            " watch add --from-streampulse") in capsys.readouterr().out

    assert env("watch", "add", "not-a-name!") == 2
    assert "not a Twitch channel name" in capsys.readouterr().out
    assert env("watch", "add", "fakechan99") == 1
    assert "Twitch has no channel fakechan99; not added" in capsys.readouterr().out

    assert env("watch", "add", "fakechan01", "FakeChan02") == 0
    out = capsys.readouterr().out
    assert "watch: fakechan01 added; 4 past broadcast(s) from the last 14 days load on the next run" in out
    assert "watch: fakechan02 added" in out
    # one complete command for every channel named, with this run's --data-dir; nothing to fill in
    assert out.count("picks are off") == 1 and "<" not in out
    assert (f"watch: picks are off for fakechan01, fakechan02. Switch them on only if your ReplayForge workspace"
            f" may clip them: uv run chatbrain --data-dir {env.data} picks channel fakechan01 fakechan02 on") in out
    assert env("picks", "channel", "fakechan01", "fakechan02", "on") == 0
    assert "picks: 2 channels on" in capsys.readouterr().out
    assert env("picks", "channels") == 0
    assert "picks: 2 channel(s) on" in capsys.readouterr().out
    assert env("watch", "add", "fakechan01", "fakechan02") == 0
    assert "picks are off" not in capsys.readouterr().out
    assert env("picks", "channel", "fakechan02", "off") == 0
    assert "picks: channel off" in capsys.readouterr().out
    assert env("picks", "channel", "fakechan02", "maybe") == 2
    assert env("picks", "channel", "on") == 2
    assert env("picks", "channel", "fakechan01", "Bad!", "on") == 2
    capsys.readouterr()
    assert env("picks", "channel", "fakechan01", "off") == 0
    capsys.readouterr()
    assert env("watch", "add", "fakechan01") == 0
    assert "fakechan01 was already followed" in capsys.readouterr().out

    assert env("watch", "list") == 0
    out = capsys.readouterr().out
    assert "watch: 2 channel(s)" in out and "fakechan01: 0 VOD(s) done" in out and "picks off" in out
    assert "runs: none yet" in out

    assert env("watch", "remove", "fakechan02", "fakechan03") == 0
    out = capsys.readouterr().out
    assert "fakechan02 removed" in out and "fakechan03 was not followed" in out
    assert env("watch", "list") == 0
    out = capsys.readouterr().out
    assert "watch: 1 channel(s)" in out and "fakechan02" not in out
    _no_chat(out)


def test_runs_import_every_ended_stream_once_and_ask_every_moment(env, capsys):
    assert env("watch", "add", *CHANNELS) == 0
    capsys.readouterr()

    assert env.at(env.now, "--max-vods", "10") == 0
    out = capsys.readouterr().out
    assert "fakechan01: 4 ended stream(s) to import, 0 live or ended under an hour ago, 0 done before" in out
    assert "watch: importing the newest 10; 2 wait for the next run" in out
    assert out.count("import ") >= 10 and "import 10/10: VOD" in out
    for i in range(1, 10):  # each stream is asked about as soon as it is imported, before the next import
        vod = _num(_line(out, f"import {i}/10: VOD"), r"VOD (\d+)")
        assert out.index(f"import {i}/10:") < out.index(f"ask: VOD {vod}: ") < out.index(f"import {i + 1}/10:")
    assert "picks: off for every watched channel" in out
    last = _line(out, "watch: 10 imported")
    assert "10 imported, 10 done, 0 failed" in last and _num(last, r"; (\d+) call\(s\)") == env.gw.calls > 0
    oldest = {"920040000", "930040000"}  # the two oldest wait for the next run
    assert {v for v, r in _vods(env).items() if r.state == "done"} == {i for c in CHANNELS for i in _ids(c)} - oldest
    _no_chat(out)

    assert env.at(env.now + timedelta(minutes=60)) == 0
    out = capsys.readouterr().out
    assert "fakechan01: 0 ended stream(s) to import, 0 live or ended under an hour ago, 4 done before" in out
    assert "fakechan02: 1 ended stream(s) to import" in out
    assert "watch: 2 imported, 2 done, 0 failed" in out
    assert all(r.state == "done" for r in _vods(env).values()) and len(_vods(env)) == 12

    pages, calls = env.twitch.comment_pages, env.gw.calls
    assert env.at(env.now + timedelta(minutes=120)) == 0
    out = capsys.readouterr().out
    assert "watch: 0 imported, 0 done, 0 failed; 0 call(s)" in out
    assert env.twitch.comment_pages == pages and env.gw.calls == calls  # nothing fetched or asked twice

    assert env("watch", "list", "--now", (env.now + timedelta(minutes=121)).isoformat()) == 0
    out = capsys.readouterr().out
    # every Moment of a done stream is stored and answered, none left to ask
    m = re.search(r"fakechan01: 4 VOD\(s\) done, 0 still asking, 0 failed, 0 given up;"
                  r" Moments: (\d+) stored, (\d+) answered, 0 to ask; picks off", out)  # fmt: skip
    assert m and int(m[1]) > 0 and m[1] == m[2]
    assert f"calls in the last 24 hours: {calls}" in out
    assert out.count("; ok") == 3
    _no_chat(out)


def test_a_stream_still_live_waits_until_an_hour_after_it_ends(env, capsys):
    live = "910090000"
    env.twitch.vods[live] = {"channel": "fakechan01", "started": env.now - timedelta(minutes=20), "edges": _edges(99)}
    env.twitch.recent["fakechan01"].insert(0, live)  # still live: ends 20 minutes from now
    assert env("watch", "add", "fakechan01") == 0
    assert "4 past broadcast(s)" in capsys.readouterr().out

    assert env.at(env.now) == 0
    out = capsys.readouterr().out
    assert "fakechan01: 4 ended stream(s) to import, 1 live or ended under an hour ago, 0 done before" in out
    assert live not in _vods(env)

    assert env.at(env.now + timedelta(minutes=50)) == 0  # ended 30 minutes ago: still waits
    assert "1 live or ended under an hour ago" in capsys.readouterr().out

    assert env.at(env.now + timedelta(hours=2)) == 0
    out = capsys.readouterr().out
    assert "fakechan01: 1 ended stream(s) to import, 0 live or ended under an hour ago, 4 done before" in out
    assert f"import 1/1: VOD {live} (fakechan01)" in out
    assert _vods(env)[live].state == "done"
    _no_chat(out)


def test_a_vod_that_fails_to_import_is_tried_again(env, capsys):
    gone = "919990000"  # listed, but Twitch has no such VOD when asked for it
    env.twitch.recent["fakechan01"].insert(0, gone)
    assert env("watch", "add", "fakechan01") == 0
    capsys.readouterr()

    assert env.at(env.now) == 1
    out = capsys.readouterr().out
    assert f"VOD {gone} (fakechan01): export-vod:" in out and "watch: 4 imported, 4 done, 1 failed" in out
    assert _vods(env)[gone].state == "failed" and _vods(env)[gone].tries == 1

    assert env.at(env.now + timedelta(hours=1)) == 1
    out = capsys.readouterr().out
    assert "fakechan01: 1 ended stream(s) to import" in out and _vods(env)[gone].tries == 2
    assert env("watch", "list") == 0
    out = capsys.readouterr().out
    assert "1 failed" in out and "exit 1" in out
    _no_chat(out)


def test_a_stream_twitch_sends_no_chat_for_is_fetched_again_not_done(env, monkeypatch, capsys):
    """Twitch answers a burst with empty pages. A stream read as having no chat used to be
    marked done and never fetched again; now it is failed and fetched again next run."""
    monkeypatch.setattr(vod_export, "EMPTY_WAIT_S", (0, 0, 0))
    vod = "910010000"
    full = env.twitch.vods[vod]["edges"]
    env.twitch.vods[vod]["edges"] = []
    assert env("watch", "add", "fakechan01") == 0
    capsys.readouterr()

    assert env.at(env.now) == 1
    out = capsys.readouterr().out
    assert f"VOD {vod} (fakechan01): Twitch sent no chat" in out and "watch: 3 imported, 3 done, 1 failed" in out
    assert _vods(env)[vod].state == "failed" and f"twvod-{vod}" not in _messages(env)
    _no_chat(out)

    env.twitch.vods[vod]["edges"] = full  # Twitch answers this time
    assert env.at(env.now + timedelta(hours=1)) == 0
    out = capsys.readouterr().out
    assert "fakechan01: 1 ended stream(s) to import" in out and "watch: 1 imported, 1 done, 0 failed" in out
    assert _vods(env)[vod].state == "done" and _messages(env)[f"twvod-{vod}"] > 0
    _no_chat(out)


def test_a_recheck_that_reads_no_chat_keeps_the_stored_chat(env, monkeypatch, capsys):
    """A fetch again that reads no chat deleted every stored line as "deleted on Twitch".
    Now it keeps them, counts as failed, and the stream is checked again next run."""
    monkeypatch.setattr(vod_export, "EMPTY_WAIT_S", (0, 0, 0))
    assert env("watch", "add", "fakechan01") == 0
    assert env.at(env.now) == 0
    capsys.readouterr()
    before = _messages(env)
    vod = "910010000"
    full = env.twitch.vods[vod]["edges"]
    env.twitch.vods[vod]["edges"] = []

    _as_before_the_fix(env)
    later = env.now + timedelta(days=6)
    assert env.at(later) == 1
    out = capsys.readouterr().out
    assert f"re-check: VOD {vod}: Twitch sent no chat; checked again next run" in out
    assert f"{FIX}: 3 fetched again, 0 gone from Twitch (text dropped), 1 failed" in out
    assert _messages(env) == before
    _no_chat(out)

    env.twitch.vods[vod]["edges"] = full
    assert env.at(later + timedelta(hours=1)) == 0
    out = capsys.readouterr().out
    assert f"{FIX}: 4 fetched again" in out and _messages(env) == before
    _gate_passes(env, later + timedelta(hours=1))


def test_streams_marked_done_with_no_chat_before_the_fix_are_fetched_again_once(env, capsys):
    """Before 8 Dec's fix a stream Twitch pushed back on was marked done with nothing stored.
    Such a stream is fetched again once; one in another language (chat counted, no English
    window) stays done."""
    assert env("watch", "add", "fakechan01") == 0
    assert env.at(env.now) == 0
    capsys.readouterr()
    empty, other = "910090000", "910080000"
    for vod in (empty, other):
        env.twitch.vods[vod] = {"channel": "fakechan01", "started": env.now - timedelta(hours=3), "edges": _edges(77)}
        env.twitch.recent["fakechan01"].insert(0, vod)
    end = env.now - timedelta(hours=2)
    with Store(env.data / cli.DB_NAME) as store:
        for vod in (empty, other):
            watch.put_vod(store, vod, "fakechan01", end, "done", env.now)
        with store.transaction() as c:
            c.execute(
                "INSERT INTO stream_activity (stream_id, channel, start_at, end_at, bin_s, counts_json, exported_at,"
                " imported_at, expires_at) VALUES (?, 'fakechan01', ?, ?, 10, '[0, 4, 1]', ?, ?, ?)",
                (f"twvod-{other}", *[(env.now + timedelta(days=d)).isoformat() for d in (-1, -1, 0, 0, 29)]),
            )
            c.execute("DELETE FROM watch_refetched WHERE reason = ?", (watch.NO_CHAT,))  # as a store from before

    later = env.now + timedelta(hours=1)
    assert env.at(later) == 0
    out = capsys.readouterr().out
    assert "fakechan01: 1 ended stream(s) to import, 0 live or ended under an hour ago, 5 done before" in out
    assert f"import 1/1: VOD {empty} (fakechan01)" in out and _vods(env)[empty].state == "done"
    assert _messages(env)[f"twvod-{empty}"] > 0 and _vods(env)[other].state == "done"
    _no_chat(out)


def test_the_daily_cap_holds_over_runs_and_keeps_calls_for_new_streams_top_moments(env, capsys):
    assert env("watch", "add", "fakechan01") == 0  # 4 VODs, about 11 Moments each
    capsys.readouterr()

    # 1 channel, top 2: 2 of the day's 20 calls stay for the next new stream's strongest 2
    assert env.at(env.now, "--daily-calls", "20") == 0
    out = capsys.readouterr().out
    assert "20 for this run" in out
    for i in range(1, 5):  # each new stream's strongest 2 as it is imported
        vod = _num(_line(out, f"import {i}/4: VOD"), r"VOD (\d+)")
        assert f"ask: VOD {vod}: 2 asked, 2 answered" in out
    assert "; today's calls less the 2 kept for new streams' top 2 reached" in out  # then the rest, cut short
    assert "Moment(s) wait: 2 of today's calls are kept for new streams' top 2 (2 per watched channel)" in out
    assert env.gw.calls == 18 and "watch: 4 imported, " in out
    assert any(r.state == "imported" for r in _vods(env).values())

    new = "910090000"  # a stream that ended since: its strongest 2 get the 2 calls kept
    env.twitch.vods[new] = {"channel": "fakechan01", "started": env.now - timedelta(hours=2), "edges": _edges(77)}
    env.twitch.recent["fakechan01"].insert(0, new)
    assert env.at(env.now + timedelta(minutes=5), "--daily-calls", "20") == 0
    out = capsys.readouterr().out
    assert "18 of 20 call(s) for today used, 2 for this run" in out
    assert f"ask: VOD {new}: 2 asked, 2 answered" in out and "ask (rest)" not in out
    assert env.gw.calls == 20

    assert env.at(env.now + timedelta(minutes=10), "--daily-calls", "20") == 0
    out = capsys.readouterr().out
    assert "20 of 20 call(s) for today used, 0 for this run" in out
    assert "Moment(s) wait: the 20 calls for today are used up" in out
    assert env.gw.calls == 20

    assert env.at(env.now + timedelta(hours=25), "--daily-calls", "20") == 0
    out = capsys.readouterr().out
    assert "0 of 20 call(s) for today used, 20 for this run" in out
    assert "ask (rest): VOD " in out and env.gw.calls == 38
    _no_chat(out)


def _bursts(sizes: list[int]) -> list[dict]:
    """Background chat every 20 s and, every 200 s from 150 s, a burst by ``sizes[k]`` speakers."""
    out: list[tuple[int, int, str]] = [(off, 1 + (off // 20) % 30, TEXTS[off % len(TEXTS)])
                                       for off in range(10, VOD_S - 10, 20)]  # fmt: skip
    for k, size in enumerate(sizes):
        out += [(150 + 200 * k + j, 1 + j, TEXTS[j % len(TEXTS)]) for j in range(size)]
    out.sort()
    return [
        {"cursor": f"c{i}", "node": {
            "id": f"cid-b-{i}", "contentOffsetSeconds": off,
            "commenter": {"id": f"uid-{s}", "login": f"s{s}", "displayName": f"s{s}"},
            "message": {"body": text, "fragments": [{"text": text}]},
        }}
        for i, (off, s, text) in enumerate(out)
    ]  # fmt: skip


def test_each_streams_strongest_moments_are_asked_first(env, capsys):
    vod = "910010000"
    env.twitch.vods[vod]["edges"] = _bursts([8, 9, 10, 11, 12, 13, 14, 15, 16, 30, 24])  # the biggest come last
    env.twitch.recent["fakechan01"] = [vod]
    assert env("watch", "add", "fakechan01") == 0
    capsys.readouterr()

    assert env.at(env.now, "--daily-calls", "4") == 0  # 2 kept for new streams: only the top 2 are asked
    out = capsys.readouterr().out
    assert f"ask: VOD {vod}: 2 asked, 2 answered" in out and env.gw.calls == 2
    with Store(env.data / cli.DB_NAME) as store, store.lock:
        rows = store.conn.execute(
            "SELECT w.window_id, w.anchor_at, json_extract(f.json, '$.distinct_posters'),"
            " json_extract(f.json, '$.n_messages'), EXISTS (SELECT 1 FROM suggestions s WHERE s.window_id = w.window_id)"
            " FROM windows w JOIN features f ON f.window_id = w.window_id"
            " WHERE w.stream_id = ? AND w.anchor_kind = 'moment'",
            (f"twvod-{vod}",),
        ).fetchall()
    assert len(rows) > 4
    strongest = sorted(rows, key=lambda r: (-r[2], -r[3], r[1], r[0]))[:2]
    assert {r[0] for r in rows if r[4]} == {r[0] for r in strongest}
    assert {r[0] for r in strongest} != {r[0] for r in sorted(rows, key=lambda r: r[1])[:2]}  # not stream order
    _no_chat(out)

    assert env.at(env.now + timedelta(hours=25)) == 0  # a day on, the rest, strongest first
    out = capsys.readouterr().out
    assert f"ask (rest): VOD {vod}: {len(rows) - 2} asked" in out
    assert _vods(env)[vod].state == "done"


def test_fetches_run_ahead_of_the_import_being_asked_about(env, monkeypatch, capsys):
    real = cli._fetch_vod
    lock = threading.Lock()
    seen = {"now": 0, "most": 0, "full": {}}

    def fetch(now, args):
        with lock:
            seen["now"] += 1
            seen["most"] = max(seen["most"], seen["now"])
            seen["full"][args.vod] = args.full_chat
        try:
            time.sleep(0.05)
            return real(now, args)
        finally:
            with lock:
                seen["now"] -= 1

    monkeypatch.setattr(cli, "_fetch_vod", fetch)
    assert env("watch", "add", *CHANNELS) == 0
    with pytest.raises(SystemExit):
        env("watch", "run", "--fetch-workers", "9")
    assert "must be 8 or less" in capsys.readouterr().err
    capsys.readouterr()

    assert env.at(env.now, "--fetch-workers", "3") == 0
    out = capsys.readouterr().out
    assert seen["most"] > 1  # several VODs were fetched at the same time
    assert "watch: 12 imported, 12 done, 0 failed" in out
    for i in range(1, 12):  # still imported, and asked about, one at a time in order
        assert out.index(f"import {i}/12:") < out.index(f"import {i + 1}/12:")
    assert set(seen["full"]) == {i for c in CHANNELS for i in _ids(c)} and all(seen["full"].values())  # every line
    _no_chat(out)


def test_a_run_past_its_minutes_starts_no_new_read_and_the_rest_wait_for_the_next_run(env, monkeypatch, capsys):
    """After --max-minutes a run starts no read and asks about no new stream, so it ends inside the
    scheduled task's 3 hours (10 Dec 2026: a 60-day history load ran past them, Windows closed only
    the task's console window, and new streams waited behind the run), and no stream is read twice."""
    clock = {"s": 0.0}
    real_import, real_fetch = cli._quiet_import, cli._fetch_vod
    fetches: dict[str, int] = {}
    lock = threading.Lock()

    def import_50_minutes(*a, **k):  # each import takes 50 minutes on the run's clock
        try:
            return real_import(*a, **k)
        finally:
            clock["s"] += 50 * 60

    def fetch(now, args):
        with lock:
            fetches[args.vod] = fetches.get(args.vod, 0) + 1
        return real_fetch(now, args)

    monkeypatch.setattr(cli, "_watch_clock", lambda: clock["s"])
    monkeypatch.setattr(cli, "_quiet_import", import_50_minutes)
    monkeypatch.setattr(cli, "_fetch_vod", fetch)
    assert env("watch", "add", *CHANNELS) == 0
    capsys.readouterr()

    # reads start at 0, 0, 50 and 100 minutes; at 150 none starts, and the one fetched meanwhile is imported
    assert env.at(env.now, "--max-vods", "12", "--top-moments", "1") == 0
    out = capsys.readouterr().out
    assert "import 4/12:" in out and "import 5/12:" not in out
    assert "watch: 8 stream(s) not read: this run's 120 minutes are up; they wait for the next run" in out
    assert re.search(r"ask: \d+ Moment\(s\) wait for the next run: this run's 120 minutes are up", out)
    assert "ask (rest)" not in out and "picks: off for every watched channel" in out  # picks still run
    assert "watch: 4 imported, 0 done, 0 failed" in out
    assert len(fetches) == 4 and set(fetches.values()) == {1}
    _no_chat(out)

    assert env.at(env.now + timedelta(minutes=15), "--max-vods", "12", "--top-moments", "1") == 0
    out = capsys.readouterr().out
    assert "import 4/8:" in out and "watch: 4 stream(s) not read" in out
    assert env.at(env.now + timedelta(minutes=30), "--max-vods", "12", "--top-moments", "1") == 0
    out = capsys.readouterr().out
    assert "import 4/4:" in out and "not read" not in out
    assert len(fetches) == 12 and set(fetches.values()) == {1}  # every stream read once, none started over

    assert env.at(env.now + timedelta(minutes=45), "--top-moments", "1") == 0  # a run with time asks the rest
    out = capsys.readouterr().out
    assert "minutes are up" not in out and "watch: 0 imported, 12 done, 0 failed" in out
    assert all(r.state == "done" for r in _vods(env).values()) and len(fetches) == 12
    _no_chat(out)


def test_channels_import_every_line_unless_switched_to_windows_only(env, monkeypatch, capsys):
    real = cli._fetch_vod
    full: dict[str, bool] = {}

    def fetch(now, args):
        full[args.vod] = args.full_chat
        return real(now, args)

    monkeypatch.setattr(cli, "_fetch_vod", fetch)
    assert env("watch", "add", "fakechan01") == 0  # every line: the default since 9 Dec 2026
    assert "watch: fakechan01 added; 4 past broadcast(s)" in capsys.readouterr().out
    assert env("watch", "add", "fakechan02", "--no-full-chat") == 0
    assert "its streams import the text around Moments" in capsys.readouterr().out
    assert env("watch", "list") == 0
    out = capsys.readouterr().out
    none = "0 VOD(s) done, 0 still asking, 0 failed, 0 given up; Moments: 0 stored, 0 answered, 0 to ask"
    assert f"fakechan01: {none}; picks off\n" in out
    assert f"fakechan02: {none}; picks off; text around Moments only" in out

    assert env.at(env.now) == 0
    assert {v for v, on in full.items() if on} == set(_ids("fakechan01"))
    assert {v for v, on in full.items() if not on} == set(_ids("fakechan02"))
    assert all(r.state == "done" for r in _vods(env).values())
    _no_chat(capsys.readouterr().out)

    assert env("watch", "add", "fakechan01", "--no-full-chat") == 0
    out = capsys.readouterr().out
    assert "fakechan01 was already followed" in out and "its streams import the text around Moments" in out
    assert env("watch", "list") == 0
    assert "fakechan01: 4 VOD(s) done" in (out := capsys.readouterr().out) and "text around Moments only" in out
    full.clear()  # streams already read are never read again (owner, 9 Dec 2026): nothing is fetched
    assert env.at(env.now + timedelta(days=5, hours=1)) == 0
    assert full == {}
    _no_chat(capsys.readouterr().out)


def test_a_run_looks_back_14_days_unless_the_channel_has_history_on(env, capsys):
    old, older, oldest = "910050000", "910060000", "910070000"
    for vod, days in ((old, 20), (older, 58), (oldest, 70)):  # 70 days: past the text lifetime, never loaded
        env.twitch.vods[vod] = {"channel": "fakechan01", "started": env.now - timedelta(days=days), "edges": _edges(90)}
        env.twitch.recent["fakechan01"].append(vod)
    assert env("watch", "add", "fakechan01", "fakechan02") == 0
    out = capsys.readouterr().out
    assert "watch: fakechan01 added; 4 past broadcast(s) from the last 14 days load on the next run\n" in out
    assert env.at(env.now) == 0
    out = capsys.readouterr().out
    assert "fakechan01: 4 ended stream(s) to import, 0 live or ended under an hour ago, 0 done before" in out
    assert not {old, older, oldest} & set(_vods(env))

    assert env("watch", "add", "fakechan01", "--history") == 0
    out = capsys.readouterr().out
    assert ("watch: fakechan01 was already followed; 2 past broadcast(s) from the last 60 days load on the next run;"
            " history on: runs look back 60 days") in out
    assert env("watch", "list") == 0
    out = capsys.readouterr().out
    assert "fakechan01: 4 VOD(s) done" in out and "picks off; history on (60 days)\n" in out
    assert "fakechan02: 4 VOD(s) done" in out
    assert out.count("history on") == 1  # fakechan02 keeps the 14 days

    assert env.at(env.now + timedelta(hours=1)) == 0
    out = capsys.readouterr().out
    assert "fakechan01: 2 ended stream(s) to import, 0 live or ended under an hour ago, 4 done before" in out
    assert "fakechan02: 0 ended stream(s) to import" in out
    assert _vods(env)[old].state == _vods(env)[older].state == "done" and oldest not in _vods(env)
    _no_chat(out)

    assert env("watch", "add", "fakechan01", "--no-history") == 0
    out = capsys.readouterr().out
    assert "; 0 past broadcast(s) from the last 14 days load on the next run; history off: runs look back 14 days" in out
    assert env("watch", "list") == 0
    assert "history on" not in capsys.readouterr().out


def test_a_stream_cut_at_the_comment_cap_says_so_with_counts(env, monkeypatch, capsys):
    assert vod_export.MAX_COMMENTS >= 1_000_000  # the largest stream seen has about 250,000 lines
    real = vod_export.export_vod
    monkeypatch.setattr(vod_export, "export_vod", lambda *a, **k: real(*a, **{**k, "max_comments": 60}))
    assert env("watch", "add", "fakechan01") == 0
    capsys.readouterr()
    assert env.at(env.now) == 0
    out = capsys.readouterr().out
    assert out.count("window(s) added; comment cap reached at 60 line(s), later chat not read") == 4
    _no_chat(out)


def test_a_store_from_before_history_gains_the_column(tmp_path):
    with Store(tmp_path / "db.sqlite") as store:
        with store.lock:
            store.conn.executescript(
                "CREATE TABLE watch_channels (channel TEXT PRIMARY KEY, added_at TEXT NOT NULL,"
                " full_chat INTEGER NOT NULL DEFAULT 1);"
                "INSERT INTO watch_channels VALUES ('fakechan01', '2026-12-01T00:00:00Z', 1);"
            )
        watch.ensure(store)
        watch.ensure(store)  # twice is fine
        assert watch.history_channels(store) == set()  # off unless switched on
        assert watch.look_back("fakechan01", set()) == watch.LOOK_BACK == timedelta(days=14)
        assert watch.set_history(store, "fakechan01", True) and not watch.set_history(store, "fakechan01", True)
        assert watch.history_channels(store) == {"fakechan01"}
        assert watch.look_back("fakechan01", {"fakechan01"}) == MAX_TEXT_LIFETIME
        assert not watch.set_history(store, "fakechan99", True)  # not followed: nothing to switch
        assert watch.set_history(store, "fakechan01", False) and watch.history_channels(store) == set()


def test_listing_50_broadcasts_is_one_request():
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen.append(body["variables"])
        edges = [{"node": {"id": str(900000 + i), "lengthSeconds": 3600, "createdAt": "2026-11-01T00:00:00Z"}}
                 for i in range(body["variables"]["first"])]  # fmt: skip
        return httpx.Response(200, json={"data": {"user": {"videos": {"edges": edges}}}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        listed = vod_export.fetch_channel_vods(client, "fakechan01", cli.WATCH_RECENT)
    assert cli.WATCH_RECENT == 50 and len(listed) == 50
    assert len(seen) == 1 and seen[0]["first"] == 50


class FakeStreamPulse:
    """StreamPulse's public hub: live channels with viewers, and much else BrainChat ignores."""

    def __init__(self, live: list[dict], status: int = 200) -> None:
        self.live, self.status, self.requests = live, status, []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        body = {"poolSize": 1000, "moments": [{"title": "made-up"}], "liveChannels": self.live}
        return httpx.Response(self.status, json=body)


def _hub(monkeypatch, sp: FakeStreamPulse) -> None:
    monkeypatch.delenv("CHATBRAIN_STREAMPULSE_API", raising=False)
    monkeypatch.setattr(cli, "_streampulse_transport", lambda: httpx.MockTransport(sp))


def test_add_from_streampulse_follows_its_top_live_channels_by_viewers(env, monkeypatch, capsys):
    sp = FakeStreamPulse([
        {"login": "fakechan03", "viewers": 500, "chatPerMin": 9.5}, {"login": "fakechan02", "viewers": 900},
        {"login": "FakeChan01", "viewers": 500}, {"login": "fakechan04", "viewers": 100},  # fakechan04: not on Twitch
        {"login": "not a name!", "viewers": 9999}, {"login": "fakechan05", "viewers": True},
        {"login": "fakechan06"}, {"login": "fakechan01", "viewers": 50}, "junk",
    ])  # fmt: skip
    _hub(monkeypatch, sp)
    assert env("watch", "add", "--from-streampulse", "--top", "3") == 0
    out = capsys.readouterr().out
    assert "watch: StreamPulse lists 4 live channel(s); taking its top 3 by viewers" in out
    assert "watch: from StreamPulse, 3 added, 0 already followed; 12 past broadcast(s) from the last 14 days" in out
    assert "watch: added fakechan02, fakechan01, fakechan03" in out  # most viewers first, ties by name
    assert (f"watch: picks are off for fakechan02, fakechan01, fakechan03. Switch them on only if your ReplayForge"
            f" workspace may clip them: uv run chatbrain --data-dir {env.data} picks channel fakechan02 fakechan01"
            " fakechan03 on") in out and "<" not in out
    (req,) = sp.requests
    assert req.method == "GET" and str(req.url) == "https://api.streampulse.stream/v1/public/hub"
    assert req.content == b"" and "authorization" not in req.headers and "cookie" not in req.headers

    assert env("watch", "add", "fakechan01", "--from-streampulse", "--top", "4") == 0
    out = capsys.readouterr().out
    assert "watch: fakechan01 was already followed" in out
    assert "watch: from StreamPulse, 0 added, 2 already followed, 1 not on Twitch (not added);" in out
    assert env("watch", "list") == 0
    assert "watch: 3 channel(s)" in capsys.readouterr().out

    assert env.at(env.now, "--max-vods", "12") == 0  # chat comes from Twitch's VOD replay, as for any channel
    assert "watch: 12 imported, 12 done, 0 failed" in (out := capsys.readouterr().out)
    assert len(sp.requests) == 2  # a run never asks StreamPulse
    _no_chat(out)


@pytest.mark.parametrize(
    ("argv", "said", "code"),
    [
        ((), "name a channel, or add StreamPulse's top channels", 2),
        (("fakechan01", "--top", "5"), "--top goes with --from-streampulse", 2),
        (("--from-streampulse", "--full-chat"), "--full-chat is for channels you name", 2),
        (("--from-streampulse", "--history"), "--history is for channels you name", 2),
    ],
)
def test_add_refuses_what_it_cannot_do(env, monkeypatch, capsys, argv, said, code):
    _hub(monkeypatch, FakeStreamPulse([{"login": "fakechan01", "viewers": 5}]))
    assert env("watch", "add", *argv) == code
    assert said in capsys.readouterr().out
    assert env("watch", "list") == 0 and "watch: no channels" in capsys.readouterr().out


def test_add_from_streampulse_when_streampulse_cannot_be_read(env, monkeypatch, capsys):
    _hub(monkeypatch, FakeStreamPulse([], status=503))
    assert env("watch", "add", "--from-streampulse") == 1
    assert "StreamPulse's live channels could not be read: StreamPulse answered HTTP 503" in capsys.readouterr().out
    assert env("watch", "add", "fakechan01", "--from-streampulse") == 1  # the channels named are still added
    out = capsys.readouterr().out
    assert "could not be read" in out and "watch: fakechan01 added" in out

    _hub(monkeypatch, FakeStreamPulse([{"login": "not a name!", "viewers": 3}]))
    assert env("watch", "add", "--from-streampulse") == 1
    assert "StreamPulse listed no live channel" in capsys.readouterr().out


def test_a_store_from_before_full_chat_gains_the_column(tmp_path):
    with Store(tmp_path / "db.sqlite") as store:
        with store.lock:
            store.conn.executescript(
                "CREATE TABLE watch_channels (channel TEXT PRIMARY KEY, added_at TEXT NOT NULL);"
                "INSERT INTO watch_channels VALUES ('fakechan01', '2026-12-01T00:00:00Z');"
            )
        watch.ensure(store)
        watch.ensure(store)  # twice is fine
        # a channel from before 9 Dec 2026 imports every line too, like every channel now
        assert watch.channels(store) == ["fakechan01"] and watch.full_chat_channels(store) == {"fakechan01"}
        assert watch.set_full_chat(store, "fakechan01", False) and not watch.set_full_chat(store, "fakechan01", False)
        assert watch.full_chat_channels(store) == set()
        assert watch.set_full_chat(store, "fakechan01", True)
        assert watch.full_chat_channels(store) == {"fakechan01"}


def test_asking_stops_for_the_run_after_streams_in_a_row_stop_and_picks_up_next_run(env, capsys):
    env.gw.fail = lambda call: "down"  # every ask call can't reach the model
    assert env("watch", "add", "fakechan01") == 0  # 4 VODs
    capsys.readouterr()

    assert env.at(env.now) == 1
    out = capsys.readouterr().out
    stop = cli.SCALE_STOP_AFTER
    assert out.count("then stopped: ModelGateway request failed (ConnectError)") == stop
    assert f"ask: {stop} streams in a row stopped on ModelGateway; stopping" in out
    assert out.index("stopping") < out.index("import 4/4:")  # the imports go on, without asking
    assert f"ask: VOD {_num(_line(out, 'import 4/4: VOD'), r'VOD (\d+)')}" not in out
    assert "watch: 4 imported, 0 done, 0 failed" in out
    _no_chat(out)

    env.gw.fail = lambda call: None  # the model is back: the next run asks the streams it imported
    assert env.at(env.now + timedelta(minutes=60)) == 0
    out = capsys.readouterr().out
    assert "fakechan01: 0 ended stream(s) to import" in out and out.count("ask: VOD ") == 4
    assert "watch: 0 imported, 4 done, 0 failed" in out
    _no_chat(out)


def test_a_stream_that_keeps_failing_is_given_up(env, capsys):
    vod = "910010000"
    env.twitch.recent["fakechan01"] = [vod]
    env.gw.fail = lambda call: "500"  # every model fails every call
    assert env("watch", "add", "fakechan01") == 0
    capsys.readouterr()

    for i in range(watch.MAX_TRIES):  # failed asks are tried again next run; the last run gives up, exit 1
        assert env.at(env.now + timedelta(minutes=i)) == (1 if i == watch.MAX_TRIES - 1 else 0)
        out = capsys.readouterr().out
        assert "11 asked, 0 answered, errors: http_500 11" in out
        _no_chat(out)
        if i < watch.MAX_TRIES - 1:
            assert _vods(env)[vod].state == "imported" and _vods(env)[vod].tries == i + 1
    assert f"ask: VOD {vod}: given up after {watch.MAX_TRIES} runs with failures" in out
    assert _vods(env)[vod].state == "gave_up"

    calls = env.gw.calls
    assert env.at(env.now + timedelta(minutes=30)) == 0
    out = capsys.readouterr().out
    assert "fakechan01: 0 ended stream(s) to import, 0 live or ended under an hour ago, 1 done before" in out
    assert env.gw.calls == calls


def test_each_ask_line_counts_its_own_batch_when_no_wait_comes_between(env, monkeypatch, capsys):
    """A run asks a stream twice: its strongest Moments, then the rest. With no cooldown wait between
    the two (a slow machine: the 0.05 s bench was already over), Windows' coarse clock gave both
    batches the same start time, and the second line counted the first one's asks: "13 asked"."""
    real = cli._hosted_narrator

    def unbenched(entry, args):
        gw = real(entry, args)
        gw._cooldown_s = 0.0
        return gw

    monkeypatch.setattr(cli, "_hosted_narrator", unbenched)
    env.twitch.recent["fakechan01"] = ["910010000"]
    env.gw.fail = lambda call: "500"
    assert env("watch", "add", "fakechan01") == 0
    capsys.readouterr()
    assert env.at(env.now) == 0
    out = capsys.readouterr().out
    assert "ask: VOD 910010000: 2 asked, 0 answered, errors: http_500 2" in out
    assert "ask (rest): VOD 910010000: 11 asked, 0 answered, errors: http_500 11" in out and "waiting" not in out


def _delete_message(env, vod: str, offset: int) -> None:
    """Remove one comment from the fake Twitch, as when it is deleted there."""
    edges = env.twitch.vods[vod]["edges"]
    i = next(i for i, e in enumerate(edges) if e["node"]["contentOffsetSeconds"] == offset)
    del edges[i]
    for j, e in enumerate(edges):
        e["cursor"] = f"c{j}"


def test_a_message_deleted_on_twitch_is_dropped_when_fetched_again(env, capsys):
    assert env("watch", "add", "fakechan01") == 0
    assert env.at(env.now) == 0
    capsys.readouterr()
    before = _messages(env)
    vod = "910010000"
    _delete_message(env, vod, 352)  # in the burst at 350 s

    _as_before_the_fix(env)
    later = env.now + timedelta(days=6)
    assert env.at(later) == 0
    out = capsys.readouterr().out
    line = _line(out, "re-check:")
    assert f"{FIX}: 4 fetched again, 0 gone from Twitch (text dropped), 0 failed" in line
    dropped = _num(line, r"; (\d+) message\(s\) deleted")
    after = _messages(env)
    assert dropped >= 1 and before[f"twvod-{vod}"] - after[f"twvod-{vod}"] == dropped
    assert {k: v for k, v in after.items() if k != f"twvod-{vod}"} == {
        k: v for k, v in before.items() if k != f"twvod-{vod}"
    }  # nothing else was dropped
    _gate_passes(env, later + timedelta(days=30))  # a VOD read once stays good while its text lives
    _no_chat(out)


def test_a_stream_is_read_once(env, capsys):
    """Owner, 9 Dec 2026: runs no longer fetch a stream again after 5 days. A line deleted on Twitch
    after the read stays until the text expires, and asking and the freshness gate keep working."""
    assert env("watch", "add", "fakechan01") == 0
    assert env.at(env.now) == 0
    capsys.readouterr()
    before = _messages(env)
    _delete_message(env, "910010000", 352)
    for days in (6, 12, 40):
        later = env.now + timedelta(days=days)
        assert env.at(later) == 0
        out = capsys.readouterr().out
        assert "re-check:" not in out and "deletion check: stale" not in out
        assert _messages(env) == before
        _gate_passes(env, later)
        _no_chat(out)


def test_streams_imported_before_the_chat_fetch_fix_are_fetched_again_once(env, capsys):
    """A store from before 8 Dec's fix (no ``watch_refetched`` table) has every stream fetched
    again on its next run, once. A stream whose old fetch stopped early gains its Moments, and
    the same run asks about them."""
    assert env("watch", "add", "fakechan01") == 0
    vod = "910010000"
    sid = f"twvod-{vod}"
    full = env.twitch.vods[vod]["edges"]
    env.twitch.vods[vod]["edges"] = full[: len(full) // 4]  # the old fetch stopped a few minutes in
    assert env.at(env.now) == 0
    capsys.readouterr()
    with Store(env.data / cli.DB_NAME) as store:
        assert watch.refetched(store)  # a store with no stream yet has nothing to fetch again
        store.conn.executescript("DROP TABLE watch_refetched")  # as a store from before the fix
    env.twitch.vods[vod]["edges"] = full
    before = _messages(env)
    calls = env.gw.calls

    later = env.now + timedelta(hours=1)
    assert env.at(later) == 0
    out = capsys.readouterr().out
    line = _line(out, "re-check:")
    assert "4 stream(s) imported before 8 Dec's chat fetch fix (that fetch could stop early): 4 fetched again" in line
    after = _messages(env)
    assert after[sid] > before[sid] and env.gw.calls > calls  # its new Moments came in and were asked
    with Store(env.data / cli.DB_NAME) as store:
        assert watch.refetched(store) and teacher.moments_to_ask(store, later, sid) == 0
    assert _vods(env)[vod].state == "done"
    _no_chat(out)

    assert env.at(later + timedelta(hours=1)) == 0
    assert "re-check:" not in capsys.readouterr().out  # once only


def test_a_vod_gone_from_twitch_has_its_text_dropped(env, capsys):
    assert env("watch", "add", "fakechan01") == 0
    assert env.at(env.now) == 0
    capsys.readouterr()
    vod = "910020000"
    del env.twitch.vods[vod]
    env.twitch.recent["fakechan01"].remove(vod)

    _as_before_the_fix(env)
    later = env.now + timedelta(days=6)
    assert env.at(later) == 0
    out = capsys.readouterr().out
    assert "3 fetched again, 1 gone from Twitch (text dropped), 0 failed" in out
    after = _messages(env)
    assert after[f"twvod-{vod}"] == 0 and all(n > 0 for k, n in after.items() if k != f"twvod-{vod}")
    _gate_passes(env, later)
    _no_chat(out)


def test_only_one_run_at_a_time(env, capsys):
    assert env("watch", "add", "fakechan01") == 0
    capsys.readouterr()
    with watch.run_lock(env.data / "watch.lock") as mine:
        assert mine
        assert env("watch", "run") == 0
    out = capsys.readouterr().out
    assert "watch: another watch run is going; this one stops" in out
    with Store(env.data / cli.DB_NAME) as store:
        assert not watch.recent_runs(store)
    assert env.twitch.comment_pages == 0 and env.gw.calls == 0


def test_picks_are_sent_when_replayforge_is_set_up(env, monkeypatch, capsys):
    fake_rf = FakeRF()
    links = MemoryLink()
    monkeypatch.setenv("CHATBRAIN_REPLAYFORGE_API", API)
    monkeypatch.setattr(commands, "CredentialLink", lambda: links)
    monkeypatch.setattr(commands, "rf_transport", lambda: httpx.MockTransport(fake_rf))
    monkeypatch.setattr(commands.getpass, "getpass", lambda prompt: "ABCD-1234")
    assert env("picks", "link") == 0
    assert env("picks", "channel", "fakechan01", "on") == 0
    assert env("watch", "add", "fakechan01", "fakechan02") == 0
    capsys.readouterr()

    assert env.at(env.now) == 0
    out = capsys.readouterr().out
    assert "ReplayForge confirmed 1 channel(s)" in out
    sent = [p for r in fake_rf.pick_requests for p in json.loads(r.content)["picks"]]
    assert sent and {p["source"]["vod_id"] for p in sent} <= set(_ids("fakechan01"))
    _no_chat(out)
    for r in fake_rf.pick_requests:
        _no_chat(r.content.decode("utf-8"))


def test_watch_list_says_first_how_the_last_run_went_and_why_one_failed(env, capsys):
    """The hourly task may show no result of its own, so watch list starts with the last run, the
    last clean run and the last failure with its reason (Codex audit BC-AUD-04, 11 Dec 2026)."""
    gone = "919990000"  # listed, but Twitch has no such VOD when asked for it
    env.twitch.recent["fakechan01"].insert(0, gone)
    assert env("watch", "add", "fakechan01") == 0
    assert env.at(env.now) == 1
    capsys.readouterr()
    assert env("watch", "list") == 0
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert first.startswith(f"last run: {env.now.strftime('%Y-%m-%dT%H:%M:%S')}") and ", failed (exit 1): " in first
    assert "1 stream(s) failed to import" in first and "eligible for retry" in first
    assert f"last clean run: none in the last {watch.KEEP.days} days" in out
    assert "last failure:" not in out  # the last run is the failure
    assert out.index("last run:") < out.index("watch: 1 channel(s)")
    _no_chat(out)

    env.twitch.recent["fakechan01"].remove(gone)  # Twitch lists it no more: the next run is clean
    assert env.at(env.now + timedelta(hours=1)) == 0
    capsys.readouterr()
    assert env("watch", "list") == 0
    out = capsys.readouterr().out
    later = (env.now + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S")
    assert out.splitlines()[0].startswith(f"last run: {later}") and out.splitlines()[0].endswith(", ok")
    assert "last clean run" not in out  # the last run is the clean one
    assert (f"last failure: {env.now.strftime('%Y-%m-%dT%H:%M:%S')}" in out
            and "failed (exit 1): 1 stream(s) failed to import" in out)  # fmt: skip
    _no_chat(out)


def test_a_run_stopped_by_an_error_says_so_in_watch_list(env, monkeypatch, capsys):
    assert env("watch", "add", "fakechan01") == 0

    def boom(*a, **k):
        raise RuntimeError("zzqx made-up failure text")  # never stored or printed by watch list

    monkeypatch.setattr(cli, "_quiet_import", boom)
    with pytest.raises(RuntimeError):
        env.at(env.now)
    capsys.readouterr()
    assert env("watch", "list") == 0
    out = capsys.readouterr().out
    assert "failed (exit 1): interrupted" in out.splitlines()[0]
    assert "final totals unknown" in out and "zzqx" not in out
    assert "did not finish" not in out
    _no_chat(out)


def test_run_status_reads_old_stores_and_counts_a_run_that_never_finished(tmp_path):
    with Store(tmp_path / "db.sqlite") as store:
        with store.lock:
            store.conn.executescript(  # watch_runs from before 11 Dec 2026: no note
                "CREATE TABLE watch_runs (id INTEGER PRIMARY KEY, started_at TEXT NOT NULL, finished_at TEXT,"
                " imported INTEGER NOT NULL DEFAULT 0, done INTEGER NOT NULL DEFAULT 0,"
                " failed INTEGER NOT NULL DEFAULT 0, calls INTEGER NOT NULL DEFAULT 0, code INTEGER);"
                "INSERT INTO watch_runs (started_at, finished_at, code) VALUES"
                " ('2026-12-01T00:00:00Z', '2026-12-01T00:10:00Z', 0);"
            )
        watch.ensure(store)
        watch.ensure(store)  # twice is fine
        last, clean, failure = watch.run_status(store)
        assert last == clean and last.code == 0 and last.note is None and failure is None

        t = datetime(2026, 12, 2, tzinfo=timezone.utc)
        watch.start_run(store, t)  # killed: never finished
        last, _, failure = watch.run_status(store)
        assert last.finished_at is None and failure is None  # the newest may still be going
        ok = watch.start_run(store, t + timedelta(hours=1))
        watch.finish_run(store, ok, t + timedelta(hours=1), imported=0, done=0, failed=0, calls=0, code=0,
                         reasons={"lookup": 1})  # fmt: skip
        last, clean, failure = watch.run_status(store)
        assert last == clean and last.note is None
        assert failure is not None and failure.started_at == iso(t) and failure.finished_at is None
        bad = watch.start_run(store, t + timedelta(hours=2))
        watch.finish_run(store, bad, t + timedelta(hours=2), imported=0, done=0, failed=1, calls=0, code=1,
                         reasons={"x" * 400: 1, "lookup": 2, "gateway": -1})  # fmt: skip
        last, clean, failure = watch.run_status(store)
        assert last == failure and clean.started_at == iso(t + timedelta(hours=1))
        assert json.loads(failure.note) == {"lookup": 2}
        with store.transaction() as conn:  # old free-form notes must stay out of the status display
            conn.execute("UPDATE watch_runs SET note = 'zzqx legacy' WHERE id = ?", (bad,))
        assert "zzqx" not in " ".join(cli._watch_status(store))


@pytest.mark.parametrize("mixed", [False, True])
def test_last_import_failure_needs_manual_action_even_in_mixed_batch(env, capsys, mixed):
    terminal, retry = "919990000", "919980000"
    env.twitch.recent["fakechan01"] = [terminal]
    assert env("watch", "add", "fakechan01") == 0
    for i in range(watch.MAX_TRIES - 1):
        assert env.at(env.now + timedelta(hours=i)) == 1
    if mixed:
        env.twitch.recent["fakechan01"].append(retry)
    assert env.at(env.now + timedelta(hours=watch.MAX_TRIES)) == 1
    assert _vods(env)[terminal].state == "gave_up"
    if mixed:
        assert _vods(env)[retry].state == "failed"
    capsys.readouterr()
    assert env("watch", "list") == 0
    status = capsys.readouterr().out.splitlines()[0]
    assert "1 import(s) given up" in status and "export-vod VOD --import" in status
    assert ("1 stream(s) failed to import" in status and "eligible for retry" in status) == mixed
    assert "next run" not in status
    assert env.at(env.now + timedelta(hours=watch.MAX_TRIES + 1)) == int(mixed)
    assert _vods(env)[terminal].tries == watch.MAX_TRIES


def test_watch_notes_store_only_codes_and_counts_for_lookup_import_and_gateway_errors(env, monkeypatch, capsys):
    assert env("watch", "add", "fakechan01", "fakechan02", "fakechan03") == 0
    lookup, read = vod_export.channel_vods, cli._quiet_import

    def channels(ch, *args, **kwargs):
        if ch != "fakechan01":
            raise vod_export.VodExportError("zzqx lookup")
        return lookup(ch, *args, **kwargs)

    def import_vod(store, data, now, args, vod_id, **kwargs):
        if vod_id == "910010000":
            return 1, {}, 0.0, "export-vod: zzqx import"
        return read(store, data, now, args, vod_id, **kwargs)

    def check(self):
        raise gateway.GatewayError("zzqx gateway")

    monkeypatch.setattr(vod_export, "channel_vods", channels)
    monkeypatch.setattr(cli, "_quiet_import", import_vod)
    monkeypatch.setattr(gateway.GatewayNarrator, "check", check)
    assert env.at(env.now) == 1
    with Store(env.data / cli.DB_NAME) as store:
        last, _, _ = watch.run_status(store)
        assert json.loads(last.note) == {"lookup": 2, "import_retry": 1, "gateway": 1}
        assert watch.vods(store)["910010000"].note == "import_failed"
    assert "zzqx" not in capsys.readouterr().out
    assert env("watch", "list") == 0
    status = capsys.readouterr().out.splitlines()[0]
    assert "zzqx" not in status and "fakechan" not in status
    assert "2 channel" in status and "model" in status and "eligible for retry" in status


def test_interruption_preserves_import_and_model_call_for_daily_cap(env, monkeypatch, capsys):
    assert env("watch", "add", "fakechan01") == 0
    ask = cli._scale_ask

    def stop_after_ask(*args, **kwargs):
        # The completed import is already durable when the model starts.
        assert watch.recent_runs(args[0])[0][1:7] == (None, 1, 0, 0, 0, None)
        ask(*args, **kwargs)
        raise RuntimeError("zzqx interrupted after a call")

    monkeypatch.setattr(cli, "_scale_ask", stop_after_ask)
    with pytest.raises(RuntimeError):
        env.at(env.now, "--daily-calls", "1")
    assert env.gw.calls == 1
    with Store(env.data / cli.DB_NAME) as store:
        assert watch.calls_since(store, env.now - timedelta(hours=24)) == 1
        assert watch.recent_runs(store)[0][2:7] == (1, 0, 0, 1, 1)
    capsys.readouterr()
    assert env("watch", "list") == 0
    out = capsys.readouterr().out
    assert "1 imported" in out and "1 call(s)" in out and "final totals unknown" in out
    assert "zzqx" not in out
    assert env.at(env.now + timedelta(hours=1), "--daily-calls", "1") == 0
    assert "1 of 1 call(s) for today used, 0 for this run" in capsys.readouterr().out
    assert env.gw.calls == 1


def test_unfinished_run_shows_a_next_step_and_unknown_totals(env, capsys):
    assert env("watch", "add", "fakechan01") == 0
    with Store(env.data / cli.DB_NAME) as store:
        run = watch.RunProgress(watch.start_run(store, env.now), imported=1, calls=2)
        run.checkpoint(store)  # simulate a process killed between batches
    with Store(env.data / cli.DB_NAME) as store:
        assert watch.calls_since(store, env.now - timedelta(hours=24)) == 2
    capsys.readouterr()
    assert env("watch", "list") == 0
    out = capsys.readouterr().out
    status = out.splitlines()[0]
    assert "still going" in status and "watch run" in status and "final totals unknown" in status
    assert "Recorded so far: 1 imported, 0 done, 0 failed, 2 call(s)" in out


def test_watch_note_bounds_cover_all_reasons_and_ignore_free_text(tmp_path):
    with Store(tmp_path / "db.sqlite") as store:
        watch.ensure(store)
        t = datetime(2026, 12, 2, tzinfo=timezone.utc)
        counts = dict.fromkeys(watch.REASONS, 999_999_999)
        watch.finish_run(store, watch.start_run(store, t), t, imported=0, done=0, failed=1, calls=0, code=1,
                         reasons=counts)  # fmt: skip
        last, _, _ = watch.run_status(store)
        assert len(last.note) <= watch.NOTE_MAX and watch.reason_counts(last.note) == counts
        for old in ('{"lookup":"zzqx"}', '{"zzqx":1}', "zzqx" * 100):
            assert watch.describe_failure(old) == "no reason recorded"
