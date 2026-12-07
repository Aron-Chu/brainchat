"""``chatbrain after-stream``: one ended stream, start to finish, on made-up chat.

A fake Twitch (``fakechan01``), a fake ModelGateway and a fake ReplayForge; every store lives
in ``tmp_path`` and no request leaves the test process.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from test_picks_bridge import API, TOKEN, FakeRF
from test_vod_export import SECRET_KEY, _empty_emote_transport, _mock_twitch_transport, _synthetic_gql_comments

from chatbrain import cli
from chatbrain import scheme as scheme_module
from chatbrain.picks import body as pb
from chatbrain.picks import commands
from chatbrain.picks.replayforge import MemoryLink
from chatbrain.store import Store

VOD = "999000111"
OTHER_VOD = "999000222"
CHAT = ("KEKW", "LETS GO", "nice stream", "KnownChatter", "CheerChatter", "bguser", "OtherStranger")


def _gateway(req: httpx.Request) -> httpx.Response:
    if "perf-metrics" in str(req.url):
        return httpx.Response(200, json={"data": {"windows": {"24h": {"models": [
            {"model_name": "gpt-6.1-terra", "request_count": 50, "success_rate": 99.0,
             "avg_latency_ms": 1500.0, "avg_tps": 20.0, "recent_error_rates": [0.0, 0.0, 0.0]}
        ]}}}})  # fmt: skip
    if req.url.path.endswith("/models"):
        return httpx.Response(200, json={"data": [{"id": "gpt-6.1-terra", "supported_endpoint_types": ["openai", "chat"]}]})
    answers = {
        "doing": {"value": ["laughing"], "not_sure": []},
        "aimed_at": {"value": "game_content", "not_sure": []},
        "feeling": {"value": "supportive", "not_sure": []},
        "tone": {"value": "playful", "not_sure": []},
    }
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answers)}}]})


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A data folder, fake Twitch and ModelGateway; returns a runner for ``chatbrain ...``."""
    monkeypatch.setenv("MODELGATEWAY_API_KEY", SECRET_KEY)
    started = datetime.now(timezone.utc) - timedelta(hours=3)
    edges = _synthetic_gql_comments(1200)
    twitch = {"vod": VOD}

    def transport() -> httpx.MockTransport:
        return _mock_twitch_transport(vod_id=twitch["vod"], started_at=started, duration_s=1200, edges=edges)

    monkeypatch.setattr(cli, "_twitch_transport", transport)
    monkeypatch.setattr(cli, "_emote_transport", _empty_emote_transport)
    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(_gateway))
    monkeypatch.setattr(commands, "gql_transport", transport)
    data = tmp_path / "data"

    def run(*argv: str) -> int:
        return cli.main(["--data-dir", str(data), *argv])

    run.data = data  # type: ignore[attr-defined]
    run.twitch = twitch  # type: ignore[attr-defined]
    return run


def _no_chat(out: str) -> None:
    for s in CHAT:
        assert s not in out
    assert SECRET_KEY not in out and TOKEN not in out


def _suggested_streams(data) -> dict[str, int]:
    with Store(data / cli.DB_NAME) as store, store.lock:
        rows = store.conn.execute(
            "SELECT w.stream_id, COUNT(*) FROM suggestions s JOIN windows w ON w.window_id = s.window_id"
            " WHERE s.error IS NULL GROUP BY w.stream_id"
        ).fetchall()
    return dict(rows)


def test_a_bad_vod_is_refused_before_anything_runs(env, capsys):
    assert env("after-stream", "https://example.com/videos/1234567") == 2
    assert "VOD must be" in capsys.readouterr().out
    assert not (env.data / cli.DB_NAME).exists() or _suggested_streams(env.data) == {}


def test_an_off_channel_is_read_but_not_picked_then_previewed_once_on(env, capsys):
    assert env("after-stream", f"https://www.twitch.tv/videos/{VOD}") == 0
    out = capsys.readouterr().out
    assert "after-stream 1/3" in out and "after-stream 2/3" in out and "after-stream 3/3" in out
    assert "picks are off for fakechan01" in out and "picks channel fakechan01 on" in out
    assert _suggested_streams(env.data).get(f"twvod-{VOD}", 0) >= 1
    _no_chat(out)

    assert env("picks", "channel", "fakechan01", "on") == 0
    capsys.readouterr()
    assert env("after-stream", VOD) == 0  # again: nothing is fetched twice or asked about twice
    out = capsys.readouterr().out
    assert "0 added" in out and "recorded 0 suggestion(s)" in out
    assert "is not set, so this is a preview" in out and "nothing was sent" in out
    envelopes = [json.loads(m) for m in re.findall(r"^\{\n.*?^\}", out, flags=re.S | re.M)]
    picks = [b for e in envelopes for b in e["picks"]]
    assert 1 <= len(picks) <= 5 and {b["source"]["vod_id"] for b in picks} == {VOD}
    for b in picks:
        pb.check(b, scheme_module.load())
    _no_chat(out)


def test_with_replayforge_linked_the_picks_are_sent(env, monkeypatch, capsys):
    fake_rf = FakeRF()
    links = MemoryLink()
    monkeypatch.setenv("CHATBRAIN_REPLAYFORGE_API", API)
    monkeypatch.setattr(commands, "CredentialLink", lambda: links)
    monkeypatch.setattr(commands, "rf_transport", lambda: httpx.MockTransport(fake_rf))
    monkeypatch.setattr(commands.getpass, "getpass", lambda prompt: "ABCD-1234")
    assert env("picks", "link") == 0
    assert env("picks", "channel", "fakechan01", "on") == 0
    capsys.readouterr()

    assert env("after-stream", VOD) == 0
    out = capsys.readouterr().out
    assert "request(s)" in out and "ReplayForge confirmed 1 channel(s)" in out
    sent = [p for r in fake_rf.pick_requests for p in json.loads(r.content)["picks"]]
    assert sent and {p["source"]["vod_id"] for p in sent} == {VOD}
    _no_chat(out)
    for r in fake_rf.pick_requests:
        _no_chat(r.content.decode("utf-8"))


def test_only_this_streams_moments_are_read(env, capsys):
    env.twitch["vod"] = OTHER_VOD
    assert env("export-vod", OTHER_VOD, "--import") == 0
    env.twitch["vod"] = VOD
    assert env("after-stream", VOD) == 0
    capsys.readouterr()
    got = _suggested_streams(env.data)
    assert got.get(f"twvod-{VOD}", 0) >= 1 and f"twvod-{OTHER_VOD}" not in got
