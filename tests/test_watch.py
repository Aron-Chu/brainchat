"""``chatbrain watch``: BrainChat follows channels and loads each ended stream itself.

Made-up channels (``fakechan01``…``fakechan03``) with 4 VODs each on a fake Twitch, and a fake
ModelGateway that answers every call unless a test says otherwise. Every store lives in
``tmp_path``; no request leaves the test process. Runs pass ``--now`` to move the clock.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from test_picks_bridge import API, FakeRF
from test_scale_run import CHANNELS, FakeTwitch, FlakyGateway, _edges, _line, _no_chat, _num
from test_vod_export import SECRET_KEY, _empty_emote_transport

from chatbrain import cli, gateway, ingest, teacher, watch
from chatbrain.picks import commands
from chatbrain.picks.replayforge import MemoryLink
from chatbrain.store import Store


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


def _ids(channel: str) -> list[str]:
    c = CHANNELS.index(channel)
    return [f"9{c + 1}00{k + 1}0000" for k in range(4)]


def test_channels_are_added_listed_and_removed(env, capsys):
    assert env("watch", "list") == 0
    assert "watch: no channels" in capsys.readouterr().out
    assert env("watch", "run") == 2
    assert "watch: no channels; add one: uv run chatbrain watch add <channel>" in capsys.readouterr().out

    assert env("watch", "add", "not-a-name!") == 2
    assert "not a Twitch channel name" in capsys.readouterr().out
    assert env("watch", "add", "fakechan99") == 1
    assert "Twitch has no channel fakechan99; not added" in capsys.readouterr().out

    assert env("watch", "add", "fakechan01", "FakeChan02") == 0
    out = capsys.readouterr().out
    assert "watch: fakechan01 added; 4 past broadcast(s) from the last 14 days load on the next run" in out
    assert "watch: fakechan02 added" in out
    assert "picks are off for fakechan01" in out and "picks channel fakechan01 on" in out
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

    assert env.at(env.now) == 0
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
    assert "fakechan01: 4 VOD(s) done, 0 still asking, 0 failed, 0 given up; picks off" in out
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


def test_the_daily_cap_holds_over_runs(env, capsys):
    assert env("watch", "add", "fakechan01") == 0  # 4 VODs, about 11 Moments each
    capsys.readouterr()

    assert env.at(env.now, "--daily-calls", "20") == 0
    out = capsys.readouterr().out
    assert "20 for this run" in out and "this run's 20 call(s) reached" in out
    assert env.gw.calls == 20 and "watch: 4 imported, " in out
    assert any(r.state == "imported" for r in _vods(env).values())

    assert env.at(env.now + timedelta(minutes=5), "--daily-calls", "20") == 0
    out = capsys.readouterr().out
    assert "20 of 20 call(s) for today used, 0 for this run" in out
    assert "Moment(s) wait: the 20 calls for today are used up" in out
    assert env.gw.calls == 20

    assert env.at(env.now + timedelta(hours=25), "--daily-calls", "20") == 0
    out = capsys.readouterr().out
    assert "0 of 20 call(s) for today used, 20 for this run" in out
    assert env.gw.calls == 40
    _no_chat(out)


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


def _delete_message(env, vod: str, offset: int) -> None:
    """Remove one comment from the fake Twitch, as when it is deleted there."""
    edges = env.twitch.vods[vod]["edges"]
    i = next(i for i, e in enumerate(edges) if e["node"]["contentOffsetSeconds"] == offset)
    del edges[i]
    for j, e in enumerate(edges):
        e["cursor"] = f"c{j}"


def test_a_message_deleted_on_twitch_is_dropped_at_the_recheck(env, capsys):
    assert env("watch", "add", "fakechan01") == 0
    assert env.at(env.now) == 0
    capsys.readouterr()
    before = _messages(env)
    vod = "910010000"
    _delete_message(env, vod, 352)  # in the burst at 350 s

    later = env.now + timedelta(days=6)  # the freshness gate's 7 days would end tomorrow
    assert env.at(later) == 0
    out = capsys.readouterr().out
    line = _line(out, "re-check:")
    assert "4 stream(s) last checked over 5 days ago: 4 fetched again, 0 gone from Twitch (text dropped), 0 failed" in line
    dropped = _num(line, r"; (\d+) message\(s\) deleted")
    after = _messages(env)
    assert dropped >= 1 and before[f"twvod-{vod}"] - after[f"twvod-{vod}"] == dropped
    assert {k: v for k, v in after.items() if k != f"twvod-{vod}"} == {
        k: v for k, v in before.items() if k != f"twvod-{vod}"
    }  # nothing else was dropped
    _gate_passes(env, later + timedelta(days=4))  # checked again 6 days on: good for 7 more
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
