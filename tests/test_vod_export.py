"""Offline tests for ``vod_export``, ``export-vod``, ``suggest --all-moments``, and ``page --show-suggestions``.

All tests use made-up ``fakechan01`` GQL/JSON fixtures in ``tmp_path`` with ``httpx.MockTransport``.
Never touches real Twitch VODs, real chat, or ``CHATBRAIN_DATA``.
"""

from __future__ import annotations

import json
import random
import re
import threading
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from chatbrain import cli, export_format, gateway, paths, vod_export
from chatbrain import scheme as scheme_module
from chatbrain.ask import query as q_mod
from chatbrain.page import app as page_app
from chatbrain.store import Store

SECRET_KEY = "sk-test-vod-export-key-987654"


def _synthetic_gql_comments(duration_s: int = 1200) -> list[dict[str, Any]]:
    """Build synthetic Twitch GQL comment edges with two clear Moment bursts at ~180s and ~720s."""
    edges: list[dict[str, Any]] = []
    cid = 1
    # Background chatter across the stream (1-2 posters per 30s)
    for off in range(20, duration_s - 20, 25):
        u_num = (off % 5) + 1
        edges.append({
            "cursor": f"cur-{cid}",
            "node": {
                "id": f"cid-{cid}",
                "contentOffsetSeconds": off,
                "commenter": {"id": f"uid-bg-{u_num}", "login": f"bguser{u_num}", "displayName": f"BgUser{u_num}"},
                "message": {"body": "nice stream", "fragments": [{"text": "nice stream"}]},
            },
        })
        cid += 1

    # Moment 1 around 185s: 12 distinct posters laughing with emote + @mentions
    for i in range(12):
        off = 175 + (i % 18)
        mention = "@KnownChatter0" if i == 3 else ("@OtherStranger" if i == 4 else "")
        text = f"{mention} KEKW haha".strip()
        frags: list[dict[str, Any]] = []
        if mention:
            frags.append({"text": f"{mention} "})
        frags.append({"text": "KEKW", "emote": {"emoteID": "fake-kekw-1"}})
        frags.append({"text": " haha"})
        edges.append({
            "cursor": f"cur-{cid}",
            "node": {
                "id": f"cid-{cid}",
                "contentOffsetSeconds": off,
                "commenter": {"id": f"uid-m1-{i}", "login": f"KnownChatter{i}", "displayName": f"KnownChatter{i}"},
                "message": {"body": text, "fragments": frags},
            },
        })
        cid += 1

    # Moment 2 around 725s: 10 distinct posters cheering (same commenter uid-m1-0 posts again -> must get fresh sN!)
    for i in range(10):
        off = 715 + (i % 18)
        uid = "uid-m1-0" if i == 5 else f"uid-m2-{i}"
        login = "KnownChatter0" if i == 5 else f"CheerChatter{i}"
        edges.append({
            "cursor": f"cur-{cid}",
            "node": {
                "id": f"cid-{cid}",
                "contentOffsetSeconds": off,
                "commenter": {"id": uid, "login": login, "displayName": login},
                "message": {"body": "LETS GO PogChamp", "fragments": [{"text": "LETS GO "}, {"text": "PogChamp", "emote": {"emoteID": "fake-pog-2"}}]},
            },
        })
        cid += 1

    edges.sort(key=lambda e: (e["node"]["contentOffsetSeconds"], e["node"]["id"]))
    return edges


def _empty_emote_transport() -> httpx.MockTransport:
    return httpx.MockTransport(lambda _req: httpx.Response(404))


def _mock_twitch_transport(
    *,
    vod_id: str = "999000111",
    owner_id: str = "555444333",
    started_at: datetime,
    duration_s: int = 1200,
    edges: list[dict[str, Any]],
    trigger_integrity_once: bool = False,
) -> httpx.MockTransport:
    integrity_fired = [False]

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if "query" in body:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "video": {
                            "id": vod_id,
                            "title": "Fake Stream\tWith\nControl Chars",
                            "createdAt": started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "lengthSeconds": duration_s,
                            "language": "en",
                            "owner": {"id": owner_id, "login": "FakeChan01"},
                        }
                    }
                },
            )
        assert body.get("operationName") == "VideoCommentsByOffsetOrCursor"
        vars_ = body["variables"]
        if "cursor" in vars_:
            if trigger_integrity_once and not integrity_fired[0]:
                integrity_fired[0] = True
                return httpx.Response(200, json={"errors": [{"message": "failed integrity check"}]})
            cur = vars_["cursor"]
            idx = next((i + 1 for i, e in enumerate(edges) if e["cursor"] == cur), len(edges))
        else:
            off = vars_.get("contentOffsetSeconds", 0)
            idx = next((i for i, e in enumerate(edges) if e["node"]["contentOffsetSeconds"] >= off), len(edges))
        page = edges[idx : idx + 25]
        has_next = (idx + 25) < len(edges)
        return httpx.Response(
            200,
            json={"data": {"video": {"comments": {"edges": page, "pageInfo": {"hasNextPage": has_next}}}}},
        )

    return httpx.MockTransport(handler)


# --- 1. VOD ID / URL parsing ----------------------------------------------------------------------


def test_parse_vod_id() -> None:
    assert vod_export.parse_vod_id("2345678901") == "2345678901"
    assert vod_export.parse_vod_id("https://www.twitch.tv/videos/2345678901") == "2345678901"
    assert vod_export.parse_vod_id("https://twitch.tv/videos/2345678901?t=01h02m03s") == "2345678901"
    for bad in ("", "abc", "https://evil.example.com/videos/2345678901", "https://www.twitch.tv/fakechan01"):
        with pytest.raises(vod_export.VodExportError):
            vod_export.parse_vod_id(bad)


# --- 2. GQL pagination, integrity fallback, emotes, and strict anonymization ----------------------


def test_gql_export_privacy_mentions_emotes_and_integrity_fallback() -> None:
    now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
    started_at = now - timedelta(hours=3)
    edges = _synthetic_gql_comments(1200)
    transport = _mock_twitch_transport(started_at=started_at, duration_s=1200, edges=edges, trigger_integrity_once=True)

    res = vod_export.export_vod(
        "https://www.twitch.tv/videos/999000111",
        now=now,
        max_moments=5,
        ordinary=2,
        transport=transport,
        emote_transport=_empty_emote_transport(),
    )
    assert res.vod_id == "999000111"
    assert res.channel == "fakechan01"
    assert res.moments >= 2
    assert res.bins == 120

    # Must strictly pass BrainChat's own fail-closed parser
    parsed = export_format.parse_export(res.payload)
    # A live export looks clips up, so it is /4 even when the VOD has none (this mock serves none).
    assert parsed.format == export_format.EXPORT_FORMAT_V4
    assert parsed.streams[0].emote_people is not None and max(parsed.streams[0].emote_people) > 0
    assert len(parsed.streams) == 1
    assert parsed.streams[0].title == "Fake Stream With Control Chars"
    assert parsed.streams[0].clips == () and res.clips == 0

    # ZERO raw usernames / user IDs anywhere in exported bytes
    raw_text = res.payload.decode("utf-8")
    for forbidden in ("KnownChatter", "OtherStranger", "CheerChatter", "bguser", "uid-m1", "displayName", "commenter_login"):
        assert forbidden not in raw_text

    # Verify @KnownChatter0 was rewritten to @s<N> and @OtherStranger to @user in Moment 1
    m1 = next(w for w in parsed.windows if w.anchor_kind == "moment" and any(e.name == "KEKW" for m in w.messages for e in m.emotes))
    texts = [m.text for m in m1.messages]
    assert any("@s" in t for t in texts)
    assert any("@user" in t for t in texts)
    assert any(e.id == "tw-fake-kekw-1" and e.name == "KEKW" for m in m1.messages for e in m.emotes)


def test_export_refuses_too_new_and_too_old_vods() -> None:
    now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
    edges = _synthetic_gql_comments(600)

    # Ended 10 minutes ago (< 1h age rule)
    t_new = _mock_twitch_transport(started_at=now - timedelta(minutes=20), duration_s=600, edges=edges)
    with pytest.raises(vod_export.VodExportError, match="1 hour"):
        vod_export.export_vod("999000111", now=now, transport=t_new, emote_transport=_empty_emote_transport())

    # Ended 61 days ago (> 60d text lifetime)
    t_old = _mock_twitch_transport(started_at=now - timedelta(days=61, hours=1), duration_s=600, edges=edges)
    with pytest.raises(vod_export.VodExportError, match="60 days"):
        vod_export.export_vod("999000111", now=now, transport=t_old, emote_transport=_empty_emote_transport())


# --- 3. Offline --from-json TwitchDownloaderCLI conversion ----------------------------------------


def test_export_from_local_json_standalone_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    now = datetime.now(timezone.utc)
    started_at = now - timedelta(hours=4)
    td_doc = {
        "streamer": {"name": "fakechan02", "id": 12345},
        "video": {
            "id": "888777666",
            "title": "Offline Dump Test",
            "created_at": started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "length": 600,
        },
        "comments": [
            {
                "_id": f"td-{i}",
                "content_offset_seconds": 180 + (i % 10),
                "commenter": {"_id": f"u-{i}", "name": f"viewer{i}"},
                "message": {"body": "KEKW", "fragments": [{"text": "KEKW", "emoticon": {"emoticon_id": "e1"}}]},
            }
            for i in range(10)
        ],
    }
    src = tmp_path / "dump.json"
    out = tmp_path / "out-export.json"
    src.write_text(json.dumps(td_doc), encoding="utf-8")

    rc = cli.main(["export-vod", "--from-json", str(src), "--out", str(out)])
    stdout = capsys.readouterr().out
    assert rc == 0, stdout
    assert out.is_file()
    assert "viewer0" not in out.read_text(encoding="utf-8")
    parsed = export_format.parse_export(out.read_bytes())
    assert parsed.format == export_format.EXPORT_FORMAT_V2  # no clip lookup offline: /2 never wipes stored clips
    assert parsed.streams[0].channel == "fakechan02"
    assert any(w.anchor_kind == "moment" for w in parsed.windows)
    assert "viewer clip" not in stdout


def test_page_shows_stored_suggestions_unless_told_not_to():
    parse = cli._parser().parse_args
    assert parse(["page"]).show_suggestions is True
    assert parse(["page", "--show-suggestions"]).show_suggestions is True
    assert parse(["page", "--no-show-suggestions"]).show_suggestions is False


# --- 4. Full offline product loop: export-vod --import -> suggest --all-moments -> page --show-suggestions ---


def test_full_product_loop_export_suggest_all_moments_and_show_suggestions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    monkeypatch.setenv("MODELGATEWAY_API_KEY", SECRET_KEY)

    now = datetime.now(timezone.utc)
    started_at = now - timedelta(hours=3)
    edges = _synthetic_gql_comments(1200)
    monkeypatch.setattr(
        cli,
        "_twitch_transport",
        lambda: _mock_twitch_transport(started_at=started_at, duration_s=1200, edges=edges),
    )
    monkeypatch.setattr(cli, "_emote_transport", _empty_emote_transport)

    data = tmp_path / "data"
    rc = cli.main(["--data-dir", str(data), "export-vod", "999000111", "--import", "--max-moments", "5", "--ordinary", "2"])
    out1 = capsys.readouterr().out
    assert rc == 0, out1
    assert "import:" in out1

    # Mock ModelGateway for suggest --all-moments AND page Ask
    def gw_handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json={"data": {"windows": {"24h": {"models": [
                    {"model_name": "gpt-6.1-terra", "request_count": 50, "success_rate": 99.0,
                     "avg_latency_ms": 1500.0, "avg_tps": 20.0, "recent_error_rates": [0.0, 0.0, 0.0]}
                ]}}}},
            )
        if req.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"data": [{"id": "gpt-6.1-terra", "supported_endpoint_types": ["openai", "chat"]}]},
            )
        body = json.loads(req.content.decode("utf-8"))
        sys_txt = body["messages"][0]["content"]
        if "2-minute window" in sys_txt:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({
                    "doing": {"value": ["laughing"], "not_sure": []},
                    "aimed_at": {"value": "game_content", "not_sure": []},
                    "feeling": {"value": "supportive", "not_sure": []},
                    "tone": {"value": "playful", "not_sure": []},
                })}}]},
            )
        if body.get("response_format"):
            q = q_mod.blank() | {"intent": "find_moments", "doing": ["laughing"], "time": "all"}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(q)}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Chat laughed at {F1}."}}]})

    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(gw_handler))

    # --all-moments labels Moments directly without needing `assign`
    rc2 = cli.main(["--data-dir", str(data), "suggest", "--provider", "modelgateway", "--all-moments", "--limit", "5"])
    out2 = capsys.readouterr().out
    assert rc2 == 0, out2
    assert "errors: none" in out2
    assert "with answers" in out2

    scheme = scheme_module.load()
    with Store(data / cli.DB_NAME) as store:
        # Default (show_suggestions=False): Moments remain unlabeled (zero regression!)
        app_off = page_app.create_app(store, scheme, data / "models", imported_dir=data / "imported", show_suggestions=False)
        c_off = TestClient(app_off, base_url="http://127.0.0.1:14612")
        w_off = c_off.get("/api/v1/world").json()
        assert all(m["doing"] == [] for m in w_off["streams"][0]["moments"])

        # Opt-in (show_suggestions=True) + ModelGateway narrator:
        nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(gw_handler))
        try:
            app_on = page_app.create_app(
                store, scheme, data / "models", imported_dir=data / "imported", narrator=nr, show_suggestions=True
            )
            c_on = TestClient(app_on, base_url="http://127.0.0.1:14612")
            w_on = c_on.get("/api/v1/world").json()
            moments_on = w_on["streams"][0]["moments"]
            assert moments_on
            assert all(m["doing"] == ["laughing"] and m["source"] == "model_suggestion" for m in moments_on)

            # Ask SQL finds the ModelGateway-labeled laughing Moments!
            headers = {"origin": "http://127.0.0.1:14612", "content-type": "application/json"}
            a = c_on.post("/api/v1/ask", headers=headers, json={"q": "show laughing moments"}).json()
            assert a["pending"] is None
            assert a["intent"] == "find_moments"
            assert len(a["ids"]) == len(moments_on)

            # Owner label (origin='aron') overrides suggestion!
            wid0 = moments_on[0]["window_id"]
            with store.transaction() as conn:
                conn.execute(
                    "INSERT INTO labels (window_id, origin, project, provenance, labels_version, guide_version,"
                    " answers_json, not_sure_json, created_at) VALUES (?, 'aron', 'page', 'corrected-on-page', ?, ?, ?, '{}', ?)",
                    (wid0, scheme.version, scheme.guide_version, json.dumps({"doing": ["cheering"]}), export_format.iso(now)),
                )
            w_after = c_on.get("/api/v1/world").json()
            m0 = next(m for m in w_after["streams"][0]["moments"] if m["window_id"] == wid0)
            assert m0["doing"] == ["cheering"]
            assert m0["source"] == "owner_label"
            # Moment page glance shows "Model suggestions." (not "No model yet.") when show_suggestions=True
            home_html = c_on.get("/page").text
            assert "Model suggestions." in home_html
            assert "No model yet." not in home_html
        finally:
            nr.close()


# --- 5. Third-party emotes (7TV / BTTV / FFZ) -----------------------------------------------------


def test_fetch_third_party_emotes_precedence_and_fault_tolerance() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == "https://api.frankerfacez.com/v1/set/global":
            return httpx.Response(
                200,
                json={"sets": {"3": {"emoticons": [{"id": 10, "name": "Shared"}, {"id": 11, "name": "PogU"}]}}},
            )
        if url == "https://api.betterttv.net/3/cached/emotes/global":
            return httpx.Response(
                200,
                json=[{"id": "bglob1", "code": "Shared"}, {"id": "bglob2", "code": "catJAM"}],
            )
        if url == "https://7tv.io/v3/emote-sets/global":
            return httpx.Response(
                200,
                json={"emotes": [{"id": "sglob1", "name": "Shared"}, {"id": "sglob2", "name": "KEKW"}]},
            )
        if url == "https://api.frankerfacez.com/v1/room/id/555444333":
            return httpx.Response(
                200,
                json={"sets": {"9": {"emoticons": [{"id": 99, "name": "Shared"}, {"id": 100, "name": "FFZChan"}]}}},
            )
        if url == "https://api.betterttv.net/3/cached/users/twitch/555444333":
            return httpx.Response(
                200,
                json={
                    "channelEmotes": [{"id": "bchan1", "code": "Shared"}],
                    "sharedEmotes": [{"id": "bchan2", "code": "catJAM"}],
                },
            )
        if url == "https://7tv.io/v3/users/twitch/555444333":
            return httpx.Response(
                200,
                json={"emote_set": {"emotes": [{"id": "schan1", "name": "Shared"}]}},
            )
        return httpx.Response(404)

    emotes = vod_export.fetch_third_party_emotes("555444333", transport=httpx.MockTransport(handler))
    # 7TV channel wins over BTTV/FFZ channel and all globals
    assert emotes["Shared"] == export_format.Emote(id="7tv-schan1", name="Shared")
    # BTTV channel overrides BTTV global
    assert emotes["catJAM"] == export_format.Emote(id="bttv-bchan2", name="catJAM")
    # Global 7TV + global FFZ + channel FFZ all present
    assert emotes["KEKW"] == export_format.Emote(id="7tv-sglob2", name="KEKW")
    assert emotes["PogU"] == export_format.Emote(id="ffz-11", name="PogU")
    assert emotes["FFZChan"] == export_format.Emote(id="ffz-100", name="FFZChan")

    # Fault tolerance: 500, 404, and ConnectTimeout are all silently skipped
    def flaky_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "frankerfacez" in url:
            raise httpx.ConnectTimeout("timed out")
        if "betterttv" in url:
            return httpx.Response(500)
        if url == "https://7tv.io/v3/emote-sets/global":
            return httpx.Response(200, json={"emotes": [{"id": "ok7", "name": "KEKW"}]})
        return httpx.Response(404)

    partial = vod_export.fetch_third_party_emotes("555444333", transport=httpx.MockTransport(flaky_handler))
    assert partial == {"KEKW": export_format.Emote(id="7tv-ok7", name="KEKW")}


@pytest.mark.parametrize(
    "user_doc",
    [
        {"emote_set_id": "01FAKESET7TV"},  # no embedded set at all
        {"emote_set": {"id": "01FAKESET7TV"}},  # embedded set without its emotes
        {"emote_set": None, "emote_set_id": "01FAKESET7TV"},
    ],
)
def test_fetch_7tv_channel_falls_back_to_emote_set_id(user_doc: dict[str, object]) -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        seen.append(url)
        if url == "https://7tv.io/v3/users/twitch/555444333":
            return httpx.Response(200, json=user_doc)
        if url == "https://7tv.io/v3/emote-sets/01FAKESET7TV":
            return httpx.Response(200, json={"emotes": [{"id": "schan9", "name": "fake-chanemote"}]})
        return httpx.Response(404)

    emotes = vod_export.fetch_third_party_emotes("555444333", transport=httpx.MockTransport(handler))
    assert emotes == {"fake-chanemote": export_format.Emote(id="7tv-schan9", name="fake-chanemote")}
    assert seen.count("https://7tv.io/v3/emote-sets/01FAKESET7TV") == 1


def test_fetch_7tv_channel_skips_fallback_when_embedded_or_unsafe() -> None:
    seen: list[str] = []
    docs = iter(
        [
            {"emote_set": {"id": "01FAKESET7TV", "emotes": [{"id": "e1", "name": "fake-embedded"}]}},
            {"emote_set_id": "../users/me"},
        ]
    )

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        seen.append(url)
        if url == "https://7tv.io/v3/users/twitch/555444333":
            return httpx.Response(200, json=next(docs))
        return httpx.Response(404)

    embedded = vod_export.fetch_third_party_emotes("555444333", transport=httpx.MockTransport(handler))
    assert embedded == {"fake-embedded": export_format.Emote(id="7tv-e1", name="fake-embedded")}
    unsafe = vod_export.fetch_third_party_emotes("555444333", transport=httpx.MockTransport(handler))
    assert unsafe == {}
    assert not any("/emote-sets/" in u and not u.endswith("/global") for u in seen)


def test_export_vod_tags_third_party_emotes_in_order_and_hides_owner_id() -> None:
    now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
    started_at = now - timedelta(hours=3)
    edges = _synthetic_gql_comments(1200)
    # Inject a rich message inside Moment 1 (around 180s) combining native Twitch + 7TV (x2) + BTTV + FFZ
    edges.append({
        "cursor": "cur-tp",
        "node": {
            "id": "cid-tp-mix",
            "contentOffsetSeconds": 180,
            "commenter": {"id": "uid-tp-1", "login": "tpviewer", "displayName": "TPViewer"},
            "message": {
                "body": "Kappa KEKW KEKW catJAM PogU",
                "fragments": [
                    {"text": "Kappa", "emote": {"emoteID": "25"}},
                    {"text": " KEKW KEKW catJAM PogU"},
                ],
            },
        },
    })
    edges.sort(key=lambda e: (e["node"]["contentOffsetSeconds"], e["node"]["id"]))

    twitch_t = _mock_twitch_transport(owner_id="555444333", started_at=started_at, duration_s=1200, edges=edges)
    emote_calls: list[str] = []

    def emote_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        emote_calls.append(url)
        if url == "https://7tv.io/v3/users/twitch/555444333":
            return httpx.Response(
                200,
                json={"emote_set": {"emotes": [
                    {"id": "7tv1", "name": "KEKW"},
                    {"id": "7tvdup", "name": "Kappa"},  # must NOT duplicate native Twitch Kappa
                ]}},
            )
        if url == "https://api.betterttv.net/3/cached/emotes/global":
            return httpx.Response(200, json=[{"id": "bttv1", "code": "catJAM"}])
        if url == "https://api.frankerfacez.com/v1/room/id/555444333":
            return httpx.Response(200, json={"sets": {"1": {"emoticons": [{"id": 99, "name": "PogU"}]}}})
        return httpx.Response(404)

    res = vod_export.export_vod(
        "999000111",
        now=now,
        max_moments=5,
        ordinary=2,
        transport=twitch_t,
        emote_transport=httpx.MockTransport(emote_handler),
    )
    assert res.third_party_emotes == 4
    assert any("555444333" in u for u in emote_calls)

    # Strict contract parse + owner_id NEVER serialized anywhere in exported bytes
    raw = res.payload.decode("utf-8")
    assert "555444333" not in raw
    parsed = export_format.parse_export(res.payload)

    mix_msg = next(
        m for w in parsed.windows for m in w.messages if m.text == "Kappa KEKW KEKW catJAM PogU"
    )
    assert [(e.id, e.name) for e in mix_msg.emotes] == [
        ("tw-25", "Kappa"),
        ("7tv-7tv1", "KEKW"),
        ("7tv-7tv1", "KEKW"),
        ("bttv-bttv1", "catJAM"),
        ("ffz-99", "PogU"),
    ]

    # third_party_emotes=False skips all emote HTTP calls
    emote_calls.clear()
    res_off = vod_export.export_vod(
        "999000111",
        now=now,
        max_moments=5,
        ordinary=2,
        transport=_mock_twitch_transport(owner_id="555444333", started_at=started_at, duration_s=1200, edges=edges),
        third_party_emotes=False,
        emote_transport=httpx.MockTransport(emote_handler),
    )
    assert res_off.third_party_emotes == 0
    assert emote_calls == []


# --- 6. Retry/backoff on transient GQL failures & comment-cap truncation warning ------------------


def test_gql_retries_transient_errors_and_flags_comment_cap() -> None:
    now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
    started_at = now - timedelta(hours=3)
    edges = _synthetic_gql_comments(1200)
    base_handler = _mock_twitch_transport(started_at=started_at, duration_s=1200, edges=edges).handler
    calls = [0]

    def flaky_gql(req: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        if calls[0] == 3:
            raise httpx.ReadTimeout("slow")
        if calls[0] == 4:
            return httpx.Response(503)
        return base_handler(req)

    res = vod_export.export_vod(
        "999000111",
        now=now,
        max_moments=5,
        ordinary=2,
        transport=httpx.MockTransport(flaky_gql),
        emote_transport=_empty_emote_transport(),
        retry_base_s=0.0,
        sleep=lambda _s: None,
    )
    assert res.truncated is False
    assert res.comments_read == len(edges)

    # Hitting max_comments sets truncated=True
    res_cap = vod_export.export_vod(
        "999000111",
        now=now,
        max_moments=5,
        ordinary=2,
        max_comments=10,
        transport=_mock_twitch_transport(started_at=started_at, duration_s=1200, edges=edges),
        emote_transport=_empty_emote_transport(),
        retry_base_s=0.0,
        sleep=lambda _s: None,
    )
    assert res_cap.comments_read == 10
    assert res_cap.truncated is True


# --- 7. Live-fetch failure hardening (mocked HTTP only: 403, 429, shape, age, mid-fetch drop) ----


@pytest.mark.parametrize(
    ("case", "expect_fragment"),
    [
        ("403_meta", "HTTP 403"),
        ("403_comments", "HTTP 403"),
        ("429_exhausted", "HTTP 429"),
        ("shape_meta", "unexpected response shape"),
        ("shape_comments_missing", "unexpected response shape"),
        ("shape_comments_nodes", "unexpected response shape"),
        ("shape_comments_page2", "unexpected response shape"),
        ("too_new", "less than 1 hour ago"),
        ("too_old", "more than 60 days ago"),
        ("halfway_drop", "request failed"),
        ("halfway_stalled_cursor", "stopped halfway"),
    ],
)
def test_export_vod_live_fetch_failures_print_one_plain_line_no_chat_no_partial_file(
    case: str,
    expect_fragment: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every mocked live-fetch failure prints 1 plain line, leaks no chat, and leaves no partial file."""
    sentinel = "SECRET_CHAT_SENTINEL_991"
    fake_login = "secretlogin991"
    now = datetime.now(timezone.utc)
    if case == "too_new":
        started_at = now - timedelta(minutes=40)
        duration_s = 1200  # ended 20 min ago (< 1 h)
    elif case == "too_old":
        started_at = now - timedelta(days=62)
        duration_s = 1200  # ended > 60 days ago
    else:
        started_at = now - timedelta(hours=3)
        duration_s = 1200

    meta_ok = {
        "data": {
            "video": {
                "id": "999000111",
                "title": "Test VOD",
                "createdAt": export_format.iso(started_at),
                "lengthSeconds": duration_s,
                "language": "en",
                "owner": {"id": "12345", "login": "fakechan01"},
            }
        }
    }
    page1_edge = {
        "cursor": "cur-p1",
        "node": {
            "id": "cid-p1-1",
            "contentOffsetSeconds": 60,
            "commenter": {"id": "uid-991", "login": fake_login, "displayName": fake_login},
            "message": {"body": sentinel, "fragments": [{"text": sentinel}]},
        },
    }
    comment_calls = [0]

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        is_comments = body.get("operationName") == "VideoCommentsByOffsetOrCursor"
        if not is_comments:
            if case == "403_meta":
                return httpx.Response(403, json={"error": "Forbidden", "message": sentinel})
            if case == "429_exhausted":
                return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate limit"})
            if case == "shape_meta":
                return httpx.Response(200, json={"payload": {"vod": "renamed"}})
            return httpx.Response(200, json=meta_ok)

        comment_calls[0] += 1
        if case == "403_comments":
            return httpx.Response(403, json={"error": "Forbidden", "message": sentinel})
        if case == "shape_comments_missing":
            return httpx.Response(200, json={"data": {"video": {"chatMessages": []}}})
        if case == "shape_comments_nodes":
            return httpx.Response(
                200,
                json={"data": {"video": {"comments": {"edges": [{"item": {"text": sentinel}}], "pageInfo": {"hasNextPage": False}}}}},
            )
        if case == "shape_comments_page2":
            if comment_calls[0] == 1:
                return httpx.Response(
                    200,
                    json={"data": {"video": {"comments": {"edges": [page1_edge], "pageInfo": {"hasNextPage": True}}}}},
                )
            return httpx.Response(200, json={"data": {"video": {"comments": {"items": []}}}})
        if case == "halfway_drop":
            if comment_calls[0] == 1:
                return httpx.Response(
                    200,
                    json={"data": {"video": {"comments": {"edges": [page1_edge], "pageInfo": {"hasNextPage": True}}}}},
                )
            raise httpx.ReadError("connection dropped mid-fetch")
        if case == "halfway_stalled_cursor":
            return httpx.Response(
                200,
                json={"data": {"video": {"comments": {"edges": [page1_edge], "pageInfo": {"hasNextPage": True}}}}},
            )
        return httpx.Response(500)

    monkeypatch.setattr(cli, "_twitch_transport", lambda: httpx.MockTransport(handler))
    monkeypatch.setattr(cli, "_emote_transport", _empty_emote_transport)
    monkeypatch.setattr(vod_export.time, "sleep", lambda _s: None)

    out_dir = tmp_path / "out"
    out_file = out_dir / "vod.json"
    rc = cli.main(["export-vod", "999000111", "--out", str(out_file)])
    cap = capsys.readouterr()

    assert rc == 1
    assert cap.err == ""
    lines = [ln for ln in cap.out.splitlines() if ln.strip()]
    assert len(lines) == 1, f"expected 1 plain line, got: {lines!r}"
    assert lines[0].startswith("export-vod: ")
    assert expect_fragment in lines[0]
    assert sentinel not in cap.out and sentinel not in cap.err
    assert fake_login not in cap.out and fake_login not in cap.err
    assert not out_file.exists()
    assert not out_dir.exists() or list(out_dir.iterdir()) == []
    if case in ("too_new", "too_old"):
        assert comment_calls[0] == 0  # fails fast before fetching comments


def test_gql_client_posts_exact_path_without_trailing_slash() -> None:
    """Regression: httpx.Client(base_url='https://gql.twitch.tv/gql').post('') sent '/gql/' -> HTTP 404."""
    seen_urls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        if req.url.path != "/gql":
            return httpx.Response(404)
        return httpx.Response(
            200,
            json={
                "data": {
                    "video": {
                        "id": "123456789",
                        "title": "Test VOD",
                        "createdAt": "2026-11-24T18:00:00Z",
                        "lengthSeconds": 600,
                        "language": "en",
                        "owner": {"id": "42", "login": "fakechan01"},
                    }
                }
            },
        )

    with vod_export.make_gql_client(transport=httpx.MockTransport(handler)) as client:
        assert str(client.build_request("POST", vod_export.GQL_URL).url) == "https://gql.twitch.tv/gql"
        meta = vod_export.fetch_vod_metadata(client, "123456789")
        assert meta.channel == "fakechan01"
    assert seen_urls == ["https://gql.twitch.tv/gql"]


def test_gql_comments_retries_service_timeout_and_falls_back_on_persisted_query_not_found() -> None:
    """Transient HTTP-200 GQL timeouts retry; PersistedQueryNotFound falls back to inline query; raw text never leaks."""
    calls: list[dict[str, Any]] = []
    edge = {
        "cursor": "c1",
        "node": {
            "id": "m1",
            "contentOffsetSeconds": 10,
            "commenter": {"id": "u1", "login": "fakeviewer1"},
            "message": {"fragments": [{"text": "PogU"}]},
        },
    }

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(200, json={"errors": [{"message": "service timeout"}]})
        if len(calls) == 2:
            return httpx.Response(200, json={"errors": [{"message": "PersistedQueryNotFound"}]})
        assert "query" in body and "comments(" in body["query"]
        return httpx.Response(
            200,
            json={"data": {"video": {"comments": {"edges": [edge], "pageInfo": {"hasNextPage": False}}}}},
        )

    with vod_export.make_gql_client(transport=httpx.MockTransport(handler)) as client:
        rows = vod_export.fetch_vod_comments(client, "123456789", sleep=lambda _s: None)
    assert len(rows) == 1 and rows[0].text == "PogU"
    assert len(calls) == 4  # the last asks by offset after the line, to check the chat really ended
    assert calls[-1]["variables"].get("contentOffsetSeconds") == 11

    # Unknown error reports fixed safe tag only (never echoes raw sentinel text)
    sentinel = "SECRET_LEAK_TOKEN_999"
    with vod_export.make_gql_client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"errors": [{"message": f"weird {sentinel}"}]}))
    ) as client:
        with pytest.raises(vod_export.VodExportError) as exc_info:
            vod_export.fetch_vod_comments(client, "123456789", sleep=lambda _s: None)
    assert "(gql_error)" in str(exc_info.value)
    assert sentinel not in str(exc_info.value)


def test_gql_offset_mode_stays_sticky_and_skips_bucket_overlap() -> None:
    """After cursor integrity fallback, stay in offset mode and step cleanly past bucketed duplicate chunks."""
    seen_vars: list[dict[str, Any]] = []
    chunk1 = [
        {"cursor": "cur-1", "node": {"id": "m1", "contentOffsetSeconds": 5, "commenter": {"id": "u1", "login": "v1"}, "message": {"fragments": [{"text": "hi"}]}}},
        {"cursor": "cur-1", "node": {"id": "m2", "contentOffsetSeconds": 12, "commenter": {"id": "u2", "login": "v2"}, "message": {"fragments": [{"text": "PogU"}]}}},
    ]
    chunk2 = [
        {"cursor": "cur-2", "node": {"id": "m3", "contentOffsetSeconds": 22, "commenter": {"id": "u3", "login": "v3"}, "message": {"fragments": [{"text": "KEKW"}]}}},
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        v = json.loads(req.content)["variables"]
        seen_vars.append(dict(v))
        if "cursor" in v:
            return httpx.Response(200, json={"errors": [{"message": "failed integrity check"}]})
        off = int(v.get("contentOffsetSeconds", 0))
        if off < 18:
            # Simulate Twitch bucket snap-back returning chunk1 even for offset=13
            return httpx.Response(200, json={"data": {"video": {"comments": {"edges": chunk1, "pageInfo": {"hasNextPage": True}}}}})
        if off <= 25:
            return httpx.Response(200, json={"data": {"video": {"comments": {"edges": chunk2, "pageInfo": {"hasNextPage": True}}}}})
        return httpx.Response(200, json={"data": {"video": {"comments": {"edges": [], "pageInfo": {"hasNextPage": False}}}}})

    with vod_export.make_gql_client(transport=httpx.MockTransport(handler)) as client:
        rows, truncated = vod_export._fetch_vod_comments(client, "123456789", max_seconds=60, duration_s=60, sleep=lambda _s: None)
    assert not truncated
    assert [r.comment_id for r in rows] == ["m1", "m2", "m3"]
    # Cursor was attempted once, hit integrity, and NEVER sent again
    assert sum(1 for v in seen_vars if "cursor" in v) == 1


LONG_VOD_S = 4 * 3600  # long enough for every part: FETCH_PARTS parts of 40 minutes


def _long_vod_edges(duration_s: int = LONG_VOD_S) -> list[dict[str, Any]]:
    """Made-up chat for a long VOD: a line every 7 s, a 15-speaker burst every 30 minutes, and a
    line on each part's first second, so neighbouring parts meet on a second that has chat."""
    lines = [(off, 1 + off % 9, "nice play") for off in range(3, duration_s - 3, 7)]
    lines += [(b + k, 1 + k, "LETS GO") for b in range(900, duration_s - 60, 1800) for k in range(15)]
    lines += [(duration_s * i // vod_export.FETCH_PARTS, 1, "on the edge") for i in range(1, vod_export.FETCH_PARTS)]
    lines.sort()
    return [
        {
            "cursor": f"cur-{i}",
            "node": {
                "id": f"cid-{i}",
                "contentOffsetSeconds": off,
                "commenter": {"id": f"uid-{s}", "login": f"s{s}", "displayName": f"s{s}"},
                "message": {"body": text, "fragments": [{"text": text}]},
            },
        }
        for i, (off, s, text) in enumerate(lines)
    ]


def _comments_transport(
    edges: list[dict[str, Any]],
    offsets: list[int],
    *,
    fail_offset: int | None = None,
    empty_offset: int | None = None,
    empty_times: int | None = None,
    push_back: int = 0,
    quirk: str | None = None,
) -> httpx.MockTransport:
    """Comment pages of 25. Like Twitch, a page asked by offset starts a few lines early;
    ``offsets`` gets each offset asked, asking for ``fail_offset`` is always HTTP 500 and
    for ``empty_offset`` an empty page (only its first ``empty_times`` asks, when given).
    The first ``push_back`` requests get an empty page, as Twitch answers a burst. ``quirk``
    is a way Twitch says "no more" too early: ``cursor_empty`` (every page asked by cursor is
    empty), ``cursor_runs_out`` (no next page three cursor pages after an offset page) or
    ``offset_no_next`` (no next page on any page asked by offset)."""
    depth: dict[str, int] = {}
    asked = {"all": 0, "empty": 0}
    lock = threading.Lock()
    empty = httpx.Response(200, json={"data": {"video": {"comments": {"edges": [], "pageInfo": {}}}}})

    def handler(req: httpx.Request) -> httpx.Response:
        v = json.loads(req.content)["variables"]
        with lock:
            asked["all"] += 1
            if asked["all"] <= push_back:
                return empty
        if "cursor" in v:
            if quirk == "cursor_empty":
                return httpx.Response(200, json={"data": {"video": {"comments": {"edges": [], "pageInfo": {}}}}})
            start = int(v["cursor"].removeprefix("cur-")) + 1
            d = depth.get(v["cursor"], 0) + 1
        else:
            off = int(v.get("contentOffsetSeconds", 0))
            offsets.append(off)
            if off == fail_offset:
                return httpx.Response(500)
            if off == empty_offset:
                with lock:
                    asked["empty"] += 1
                    if empty_times is None or asked["empty"] <= empty_times:
                        return empty
            start = next((i for i, e in enumerate(edges) if e["node"]["contentOffsetSeconds"] >= off - 10), len(edges))
            d = 0
        page = edges[start : start + 25]
        more = start + 25 < len(edges)
        if (quirk == "cursor_runs_out" and d >= 3) or (quirk == "offset_no_next" and "cursor" not in v):
            more = False
        if page:
            depth[page[-1]["cursor"]] = d
        info = {"hasNextPage": more}
        return httpx.Response(200, json={"data": {"video": {"comments": {"edges": page, "pageInfo": info}}}})

    return httpx.MockTransport(handler)


def test_a_long_vod_is_fetched_in_parts_that_merge_to_what_one_fetch_returns() -> None:
    edges = _long_vod_edges()
    offsets: list[int] = []
    transport = _comments_transport(edges, offsets)
    clients: list[httpx.Client] = []

    def new_client() -> httpx.Client:
        clients.append(vod_export.make_gql_client(transport=transport))
        return clients[-1]

    with vod_export.make_gql_client(transport=transport) as client:
        one, one_cut = vod_export._fetch_vod_comments(client, "999000111", duration_s=LONG_VOD_S)
        assert [r.comment_id for r in one] == [e["node"]["id"] for e in edges] and not one_cut
        offsets.clear()
        parts, cut = vod_export._fetch_comments_in_parts(client, new_client, "999000111", duration_s=LONG_VOD_S)
        assert parts == one and not cut  # same lines, same order, no repeats where parts meet
        n = vod_export.FETCH_PARTS
        assert len(clients) == n and all(c.is_closed for c in clients)  # a client per part, each closed
        assert sorted(offsets)[:n] == [LONG_VOD_S * i // n for i in range(n)]  # each part starts at its own offset
        assert len(offsets) == n + 1  # and the last part checks by offset that the chat really ended

        clients.clear()
        short, _ = vod_export._fetch_comments_in_parts(client, new_client, "999000111", duration_s=1200)
        assert clients == [] and short == one  # under an hour: one fetch, on the given client


def test_when_a_part_fails_the_vod_is_fetched_again_in_one_go() -> None:
    edges = _long_vod_edges()
    offsets: list[int] = []
    transport = _comments_transport(edges, offsets, fail_offset=LONG_VOD_S // 2)  # the fourth part's start

    with vod_export.make_gql_client(transport=transport) as client:
        rows, cut = vod_export._fetch_comments_in_parts(
            client, lambda: vod_export.make_gql_client(transport=transport), "999000111", duration_s=LONG_VOD_S,
            sleep=lambda _s: None,
        )  # fmt: skip
    assert [r.comment_id for r in rows] == [e["node"]["id"] for e in edges] and not cut
    assert offsets.count(0) == 2  # the first part, then the fetch from the start


@pytest.mark.parametrize("quirk", ["cursor_empty", "cursor_runs_out", "offset_no_next"])
def test_twitch_saying_no_more_with_vod_left_loses_no_chat(quirk: str) -> None:
    """Twitch can send an empty page, or no next page, hours before a VOD's chat ends. One fetch
    and the parts both still get every line: each part used to stop there, so the chat line
    showed a burst at the start of each part and nothing between."""
    edges = _long_vod_edges()
    want = [e["node"]["id"] for e in edges]
    offsets: list[int] = []
    transport = _comments_transport(edges, offsets, quirk=quirk)
    with vod_export.make_gql_client(transport=transport) as client:
        one, _ = vod_export._fetch_vod_comments(client, "999000111", duration_s=LONG_VOD_S)
        offsets.clear()
        parts, cut = vod_export._fetch_comments_in_parts(
            client, lambda: vod_export.make_gql_client(transport=transport), "999000111", duration_s=LONG_VOD_S
        )
    assert [r.comment_id for r in one] == want
    assert [r.comment_id for r in parts] == want and not cut
    assert offsets.count(0) == 1  # every part finished on its own: no fetch again from the start


def test_a_part_cut_short_gives_way_to_one_fetch_from_the_start() -> None:
    """An empty page asked by offset inside a part, with the VOD going on, leaves a hole. It is
    asked again after each wait; still empty, the part is fetched again on its own, and still
    empty after that, the parts give way to one fetch from the start."""
    edges = _long_vod_edges()
    offsets: list[int] = []
    waits: list[float] = []
    third = LONG_VOD_S * 2 // vod_export.FETCH_PARTS
    transport = _comments_transport(edges, offsets, empty_offset=third)
    with vod_export.make_gql_client(transport=transport) as client:
        rows, cut = vod_export._fetch_comments_in_parts(
            client, lambda: vod_export.make_gql_client(transport=transport), "999000111", duration_s=LONG_VOD_S,
            sleep=waits.append,
        )  # fmt: skip
    assert [r.comment_id for r in rows] == [e["node"]["id"] for e in edges] and not cut
    tries = 1 + len(vod_export.EMPTY_WAIT_S)
    assert offsets.count(0) == 2 and offsets.count(third) == 2 * tries  # the part twice, then the fetch from the start
    assert waits == [*vod_export.EMPTY_WAIT_S] * 2


def test_twitch_pushing_back_with_empty_pages_loses_no_chat() -> None:
    """8 Dec: Twitch answers a burst of requests with empty pages for about 10 seconds. The
    fetch waits and asks again, where it used to read the whole VOD as having no chat."""
    edges = _long_vod_edges()
    offsets: list[int] = []
    waits: list[float] = []
    transport = _comments_transport(edges, offsets, push_back=2)
    with vod_export.make_gql_client(transport=transport) as client:
        rows, cut = vod_export._fetch_vod_comments(client, "999000111", duration_s=LONG_VOD_S, sleep=waits.append)
    assert [r.comment_id for r in rows] == [e["node"]["id"] for e in edges] and not cut
    assert waits == [*vod_export.EMPTY_WAIT_S[:2]] and offsets[0] == 0  # the third ask, still from the start

    waits.clear()  # pushing back for longer than every wait: no chat read
    transport = _comments_transport(edges, offsets, push_back=99)
    with vod_export.make_gql_client(transport=transport) as client:
        rows, _ = vod_export._fetch_vod_comments(client, "999000111", duration_s=LONG_VOD_S, sleep=waits.append)
    assert rows == [] and waits == [*vod_export.EMPTY_WAIT_S]


def test_a_part_that_fails_is_fetched_again_on_its_own() -> None:
    """A part Twitch pushed back on is fetched again alone once the others are done, not the
    whole VOD from the start."""
    edges = _long_vod_edges()
    offsets: list[int] = []
    third = LONG_VOD_S * 2 // vod_export.FETCH_PARTS
    tries = 1 + len(vod_export.EMPTY_WAIT_S)
    transport = _comments_transport(edges, offsets, empty_offset=third, empty_times=tries)
    with vod_export.make_gql_client(transport=transport) as client:
        rows, cut = vod_export._fetch_comments_in_parts(
            client, lambda: vod_export.make_gql_client(transport=transport), "999000111", duration_s=LONG_VOD_S,
            sleep=lambda _s: None,
        )  # fmt: skip
    assert [r.comment_id for r in rows] == [e["node"]["id"] for e in edges] and not cut
    assert offsets.count(0) == 1 and offsets.count(third) == tries + 1  # no fetch from the start


def test_export_vod_of_a_long_vod_writes_what_one_fetch_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 11, 6, 12, 0, tzinfo=timezone.utc)
    started = now - timedelta(hours=6)
    edges = _long_vod_edges()
    starts: list[int] = []
    fetch = vod_export._fetch_vod_comments

    def spy(*a: Any, **k: Any) -> tuple[list[vod_export.RawComment], bool]:
        starts.append(k.get("start_s", 0))
        return fetch(*a, **k)

    monkeypatch.setattr(vod_export, "_fetch_vod_comments", spy)

    def export() -> bytes:
        transport = _mock_twitch_transport(started_at=started, duration_s=LONG_VOD_S, edges=edges)
        res = vod_export.export_vod("999000111", now=now, max_moments=5, ordinary=2, transport=transport,
                                    emote_transport=_empty_emote_transport())  # fmt: skip
        assert res.moments >= 1
        return res.payload

    in_parts = export()
    n = vod_export.FETCH_PARTS
    assert sorted(starts) == [LONG_VOD_S * i // n for i in range(n)]
    starts.clear()
    monkeypatch.setattr(vod_export, "PART_MIN_S", 10**9)  # one part: the fetch from the start
    assert export() == in_parts and starts == [0]


def test_export_vod_full_chat_keeps_every_line_once() -> None:
    """full_chat=True tiles all chat outside Moments: every line in exactly one window, no identity leaks.

    Windows may overlap since 9 Dec 2026 (a gap's last window ends where the gap ends); a line
    belongs to the first window that covers it, so none is in two."""
    now = datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc)
    started = now - timedelta(hours=3)
    meta = vod_export.VodMeta(
        vod_id="888777666",
        channel="fakechan01",
        title="Full Chat Test",
        started_at=started,
        duration_s=900,
    )
    comments: list[vod_export.RawComment] = []
    # Steady chatter every 20 seconds across the 15-minute VOD + one big spike around 400 s
    cid = 0
    for sec in range(10, 890, 20):
        cid += 1
        comments.append(vod_export.RawComment(f"c{cid}", sec * 1000, f"u{cid % 8}", f"login{cid % 8}", "chatting here"))
    for k in range(30):
        cid += 1
        comments.append(vod_export.RawComment(f"s{cid}", (395 + (k % 15)) * 1000, f"spike{k}", f"slogin{k}", "PogU huge play"))

    res = vod_export.build_vod_export(meta, comments, now=now, max_moments=2, full_chat=True)
    exp = export_format.parse_export(res.payload)
    assert res.moments >= 1 and res.ordinary >= 4
    # every line is kept, each in one window only (sent_at tells the made-up lines apart)
    sent = sorted(w.start_at + timedelta(milliseconds=m.rel_ms) for w in exp.windows for m in w.messages)
    assert sent == sorted(started + timedelta(milliseconds=c.offset_ms) for c in comments)
    # Each window numbers its own messages m01, m02, ...: no Twitch comment ID reaches the file
    for w in exp.windows:
        width = len(str(len(w.messages)))
        assert [m.message_id for m in w.messages] == [f"m{i:0{width}d}" for i in range(1, len(w.messages) + 1)]
    assert b"m-c" not in res.payload and b"m-s" not in res.payload
    assert b"slogin" not in res.payload and b"login0" not in res.payload


def test_vod_metadata_game_embedded_in_activity_title() -> None:
    """Twitch GQL game { name } is prefixed into StreamActivity.title without changing export schema."""
    now = datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc)
    started = now - timedelta(hours=3)
    long_title = "Playing an intense ranked session with chat " * 4

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert "game { name }" in body["query"]
        return httpx.Response(
            200,
            json={
                "data": {
                    "video": {
                        "id": "555444333",
                        "title": long_title,
                        "createdAt": started.isoformat().replace("+00:00", "Z"),
                        "lengthSeconds": 600,
                        "language": "en",
                        "game": {"name": "GeoGuessr"},
                        "owner": {"id": "12345", "login": "fakechan01"},
                    }
                }
            },
        )

    with vod_export.make_gql_client(transport=httpx.MockTransport(handler)) as client:
        meta = vod_export.fetch_vod_metadata(client, "555444333")
    assert meta.game == "GeoGuessr"

    comments = [
        vod_export.RawComment(f"c{i}", (60 + i) * 1000, f"u{i}", f"login{i}", "click the island!")
        for i in range(10)
    ]
    res = vod_export.build_vod_export(meta, comments, now=now)
    exp = export_format.parse_export(res.payload)
    act_title = exp.streams[0].title
    assert act_title is not None
    assert act_title.startswith("[GeoGuessr] ")
    assert len(act_title) <= export_format.MAX_TITLE_CHARS

    # When game is already in title, do not duplicate
    meta_dup = vod_export.VodMeta(
        vod_id="555444334",
        channel="fakechan01",
        title="GeoGuessr World Cup Finals",
        started_at=started,
        duration_s=600,
        game="GeoGuessr",
    )
    act_dup = vod_export.build_activity(meta_dup, comments, duration_s=600)
    assert act_dup.title == "GeoGuessr World Cup Finals"

    # When game is omitted, title is unchanged
    meta_none = vod_export.VodMeta(
        vod_id="555444335",
        channel="fakechan01",
        title="Chill Stream",
        started_at=started,
        duration_s=600,
        game=None,
    )
    act_none = vod_export.build_activity(meta_none, comments, duration_s=600)
    assert act_none.title == "Chill Stream"


# --- Viewer clip titles (format /3) -----------------------------------------------------------------


def _clip_node(offset: Any, title: Any, views: Any = 5) -> dict[str, Any]:
    return {"videoOffsetSeconds": offset, "title": title, "viewCount": views}


def _clip_transport(
    pages: list[list[dict[str, Any]]],
    seen: list[dict[str, Any]],
    *,
    inner: httpx.MockTransport | None = None,
    fail: dict[int, httpx.Response] | None = None,
) -> httpx.MockTransport:
    """Serve the clips query page by page (cursor ``c<page>-<i>``); hand anything else to ``inner``."""

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if "clips(" not in body.get("query", ""):
            assert inner is not None, "unexpected request"
            return inner.handle_request(req)
        seen.append(body)
        after = body["variables"]["after"]
        n = 0 if after is None else int(after[1 : after.index("-")]) + 1
        if fail and n in fail:
            return fail[n]
        edges = [{"cursor": f"c{n}-{i}", "node": node} for i, node in enumerate(pages[n])]
        clips = {"edges": edges, "pageInfo": {"hasNextPage": n + 1 < len(pages)}}
        return httpx.Response(200, json={"data": {"video": {"clips": clips}}})

    return httpx.MockTransport(handler)


def test_fetch_vod_clips_pages_rewrites_mentions_and_bounds_titles() -> None:
    long_words = "what a play " * 13  # 156 characters: cut between words
    long_mention = "x" * 137 + " @FakeClipper"  # the cut would land inside the mention
    long_solid = "y" * 138 + "@FakeClipper"  # no space at all: the partial mention is dropped
    pages = [
        [
            _clip_node(10, "@FakeClipper what a PLAY @fake_mod2", 50),
            _clip_node(20, "line\nbreak\tand\u2028sep", 7),
            _clip_node(1200, "at the end: dropped", 999),
            _clip_node(-1, "before the start: dropped", 999),
            _clip_node(30, None, 999),
            _clip_node(40, "   ", 999),
            _clip_node("50", "string offset: dropped", 999),
        ],
        [
            _clip_node(60, long_words, 10**15),
            _clip_node(70, long_mention, -3),
            _clip_node(80, long_solid, None),
            "not a node",
            _clip_node(90, "tie on views, later offset", 7),
        ],
    ]
    seen: list[dict[str, Any]] = []
    with vod_export.make_gql_client(transport=_clip_transport(pages, seen)) as client:
        clips = vod_export.fetch_vod_clips(client, "999000111", duration_s=1200, sleep=lambda _s: None)

    assert [s["variables"] for s in seen] == [{"id": "999000111", "after": None}, {"id": "999000111", "after": "c0-6"}]
    query = seen[0]["query"]
    for field in ("curator", "creator", "broadcaster", "login", "displayName", "slug", "url", "thumbnail"):
        assert field not in query
    by_offset = {c.offset_s: c for c in clips}
    assert set(by_offset) == {10, 20, 60, 70, 80, 90}
    assert [c.offset_s for c in clips] == [60, 10, 20, 90, 70, 80]  # most viewed first, then by offset
    assert by_offset[10].title == "@user what a PLAY @user" and by_offset[10].views == 50
    assert by_offset[20].title == "line break and sep"
    assert by_offset[60].views == export_format.MAX_CLIP_VIEWS
    assert by_offset[60].title == "what a play " * 11 + "what a"  # 138 characters
    assert by_offset[70].title == "x" * 137 and by_offset[70].views == 0
    assert by_offset[80].title == "y" * 138 and by_offset[80].views == 0
    for c in clips:
        assert len(c.title) <= export_format.MAX_TITLE_CHARS
        assert "Fake" not in c.title and "fake_mod2" not in c.title


@pytest.mark.parametrize(
    "fail",
    [
        {1: httpx.Response(200, json={"errors": [{"message": "service error"}]})},
        {1: httpx.Response(403)},
        {1: httpx.Response(500)},
        {1: httpx.Response(200, content=b"not json")},
        {1: httpx.Response(200, json={"data": {"video": None}})},
    ],
    ids=["gql_error", "refused", "server_error", "not_json", "no_video"],
)
def test_fetch_vod_clips_keeps_what_it_read_when_a_page_fails(fail: dict[int, httpx.Response]) -> None:
    pages = [[_clip_node(10, "first page", 3)], [_clip_node(20, "second page", 9)]]
    seen: list[dict[str, Any]] = []
    with vod_export.make_gql_client(transport=_clip_transport(pages, seen, fail=fail)) as client:
        clips = vod_export.fetch_vod_clips(client, "999000111", duration_s=1200, max_retries=1, sleep=lambda _s: None)
    assert clips == (export_format.Clip(offset_s=10, title="first page", views=3),)


def test_fetch_vod_clips_stops_at_max_pages_and_caps_count() -> None:
    pages = [[_clip_node(i, f"clip {i}", i) for i in range(p * 100, p * 100 + 100)] for p in range(7)]
    seen: list[dict[str, Any]] = []
    with vod_export.make_gql_client(transport=_clip_transport(pages, seen)) as client:
        clips = vod_export.fetch_vod_clips(client, "999000111", duration_s=1200, max_pages=6, sleep=lambda _s: None)
    assert len(seen) == 6
    assert len(clips) == export_format.MAX_CLIPS
    assert clips[0].offset_s == 599 and clips[-1].offset_s == 100  # the 500 most viewed


def test_export_vod_writes_v4_with_viewer_clips_and_v2_without() -> None:
    now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
    started_at = now - timedelta(hours=3)
    pages = [[_clip_node(300, "fake clip for @FakeClipper", 12), _clip_node(1500, "past the VOD's end", 99)]]

    def run(viewer_clips: bool) -> tuple[vod_export.VodExportResult, list[dict[str, Any]]]:
        inner = _mock_twitch_transport(started_at=started_at, duration_s=1200, edges=_synthetic_gql_comments(1200))
        seen: list[dict[str, Any]] = []
        res = vod_export.export_vod(
            "999000111",
            now=now,
            max_moments=3,
            ordinary=1,
            transport=_clip_transport(pages, seen, inner=inner),
            emote_transport=_empty_emote_transport(),
            viewer_clips=viewer_clips,
        )
        return res, seen

    res, seen = run(True)
    parsed = export_format.parse_export(res.payload)
    assert parsed.format == export_format.EXPORT_FORMAT_V4 and len(seen) == 1
    assert parsed.streams[0].emote_people is not None  # /4 carries the emote counts
    assert res.clips == 1
    assert parsed.streams[0].clips == (export_format.Clip(offset_s=300, title="fake clip for @user", views=12),)
    assert b"FakeClipper" not in res.payload

    res, seen = run(False)
    parsed = export_format.parse_export(res.payload)
    assert parsed.format == export_format.EXPORT_FORMAT_V2 and seen == []
    assert res.clips == 0 and parsed.streams[0].clips == ()
    assert parsed.streams[0].emote_people is None and parsed.streams[0].top_emotes is None


def test_build_keeps_only_clips_inside_the_48_hour_activity_line() -> None:
    now = datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc)
    cap = export_format.MAX_ACTIVITY_BINS * export_format.ACTIVITY_BIN_S  # 48 h of counts
    meta = vod_export.VodMeta(
        vod_id="888777666", channel="fakechan01", title="Long fake VOD",
        started_at=now - timedelta(seconds=cap + 3 * 3600), duration_s=cap + 600,
    )  # fmt: skip
    comments = [vod_export.RawComment(f"c{i}", (60 + i) * 1000, f"u{i}", None, "hi chat") for i in range(10)]
    clips = [
        export_format.Clip(offset_s=cap - 1, title="last second of the counts", views=3),
        export_format.Clip(offset_s=cap + 30, title="past the counts", views=9),
    ]
    res = vod_export.build_vod_export(meta, comments, now=now, clips=clips)
    exp = export_format.parse_export(res.payload)
    assert res.clips == 1
    assert [c.title for c in exp.streams[0].clips] == ["last second of the counts"]


# --- Scrub v2 and per-window message IDs (made-up names only) -------------------------------------

_ZW = ("​", "‌", "‍", "⁠", "﻿")
_FAKE_CHATTERS = [  # (login, display name): Latin, CJK, Hangul, emoji and an emoji ZWJ sequence
    ("fakeviewer9", "FakeViewer9"),
    ("fakeviewer10", "名前テスト"),
    ("fakeviewer11", "🦊kitsune"),
    ("fakeviewer12", "가짜시청자"),
    ("fakeviewer13", "🧑‍🚀astro"),
    ("fakeviewer14", "ねこ好き"),
    ("fake_viewer_15", "Fake_Viewer_15"),
    ("fakeviewer16", "假名观众"),
]
_TEMPLATES = (
    "{n} is right",
    "@{n}",
    "lol @{n}, same",
    "!so {n}",
    "twitch.tv/{n}",
    "https://www.twitch.tv/{n}/clip/FakeSlug",
    "{n}さん草",
    "gg {n}!!",
    "KEKW {n} KEKW",
    "({n})",
    "{n}: hi",
)


def _plain(text: str) -> str:
    """NFKC, case-folded, format characters dropped: written apart from ``scrub.norm`` on purpose."""
    return unicodedata.normalize("NFKC", "".join(ch for ch in text if unicodedata.category(ch) != "Cf")).casefold()


def _name_survives(key: str, line: str) -> bool:
    if re.fullmatch(r"[a-z0-9_]+", key):
        return re.search(rf"(?<![a-z0-9_]){re.escape(key)}(?![a-z0-9_])", line) is not None
    return key in line


def _disguise(rng: random.Random, name: str) -> str:
    """The name as chat might type it: another case, full-width, a zero-width character inside."""
    s = rng.choice([name, name.upper(), name.lower(), name.title()])
    if s.isascii() and rng.random() < 0.3:
        s = "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in s)
    if len(s) > 1 and rng.random() < 0.5:
        k = rng.randrange(1, len(s))
        s = s[:k] + rng.choice(_ZW) + s[k:]
    return s


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_known_login_or_display_name_survives_in_any_exported_line(seed: int) -> None:
    rng = random.Random(seed)
    now = datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc)
    meta = vod_export.VodMeta(
        vod_id="777000111", channel="fakechan01", title="Scrub property test",
        started_at=now - timedelta(hours=3), duration_s=900,
    )  # fmt: skip
    comments: list[vod_export.RawComment] = []
    for i in range(700):
        off_s = rng.choice([rng.randrange(0, 890), 400 + rng.randrange(0, 20)])  # chatter + one burst
        who = rng.randrange(len(_FAKE_CHATTERS))
        target = rng.choice(_FAKE_CHATTERS)[rng.randrange(2)]
        text = rng.choice(_TEMPLATES).format(n=_disguise(rng, target))
        login, display = _FAKE_CHATTERS[who]
        comments.append(vod_export.RawComment(f"cid-{i}", off_s * 1000, f"uid-{who}", login, text, (), display))
    comments.sort(key=lambda c: c.offset_ms)
    clips = [
        export_format.Clip(offset_s=60 * k, title=f"{_disguise(rng, d)} vs @{_disguise(rng, lg)}", views=k)
        for k, (lg, d) in enumerate(_FAKE_CHATTERS, start=1)
    ]

    res = vod_export.build_vod_export(meta, comments, now=now, max_moments=3, full_chat=True, clips=clips)
    exp = export_format.parse_export(res.payload)  # the PC's own mention rule passes on every line
    lines = [m.text for w in exp.windows for m in w.messages] + [c.title for c in exp.streams[0].clips]
    assert len(lines) > 400 and len(exp.streams[0].clips) == len(_FAKE_CHATTERS)

    keys = {_plain(n) for pair in _FAKE_CHATTERS for n in pair}
    for line in lines:
        plain = _plain(line)
        assert not [k for k in keys if _name_survives(k, plain)], "a name survived the scrub"
    raw = res.payload.decode("utf-8")
    assert "fakeviewer" not in raw and "fake_viewer" not in raw and "cid-" not in raw and "uid-" not in raw
    assert any("@s" in t for t in lines) and any("@user" in t for t in lines)
    counts = res.scrubbed
    assert min(counts.mentions, counts.names, counts.shoutouts, counts.links) > 0
    assert counts.emails == counts.phones == counts.ips == 0


def test_overlapping_windows_share_no_message_and_number_their_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """Moments claim their comments first, then ordinary windows, so a message is never in two windows,
    and each window numbers its own speakers and message IDs from what it holds."""
    now = datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc)
    meta = vod_export.VodMeta(
        vod_id="777000222", channel="fakechan01", title="Overlap test",
        started_at=now - timedelta(hours=3), duration_s=600,
    )  # fmt: skip
    comments = [
        vod_export.RawComment(f"cid-{s}", s * 1000, f"uid-{s % 7}", f"fakeviewer{s % 7}", f"line {s}")
        for s in range(150, 340, 2)
    ]
    comments += [
        vod_export.RawComment("cid-a", 291_000, "uid-21", "fakeviewer21", "first post"),  # in B only
        vod_export.RawComment("cid-b", 297_000, "uid-22", "fakeviewer22", "@fakeviewer21 hi"),  # B: posted here
        vod_export.RawComment("cid-c", 321_000, "uid-23", "fakeviewer23", "@fakeviewer21 bye"),  # C: never posted
    ]
    comments.sort(key=lambda c: c.offset_ms)
    # A [155, 275) and B [185, 305) are Moments, C [215, 335) is ordinary: all three overlap
    monkeypatch.setattr(vod_export, "detect_moments", lambda *a, **k: [185, 215])
    monkeypatch.setattr(vod_export, "pick_ordinary", lambda *a, **k: [245])

    res = vod_export.build_vod_export(meta, comments, now=now, full_chat=False)  # only the Moments and the one ordinary window
    exp = export_format.parse_export(res.payload)
    a, b, c = exp.windows
    assert (a.anchor_kind, b.anchor_kind, c.anchor_kind) == ("moment", "moment", "ordinary")
    assert a.end_at > b.start_at and b.end_at > c.start_at  # the windows overlap

    texts = [m.text for w in exp.windows for m in w.messages]
    assert len(texts) == len(set(texts)) == sum(155_000 <= x.offset_ms < 335_000 for x in comments)
    assert {m.text for m in a.messages} == {f"line {s}" for s in range(156, 275, 2)}
    assert all(m.rel_ms >= 90_000 for m in b.messages)  # B keeps only what A didn't take
    for w in exp.windows:
        width = len(str(len(w.messages)))
        assert [m.message_id for m in w.messages] == [f"m{i:0{width}d}" for i in range(1, len(w.messages) + 1)]
        assert w.messages[0].speaker == "s1"
    assert next(m.text for m in b.messages if m.text.endswith(" hi")).startswith("@s")
    assert next(m.text for m in c.messages if m.text.endswith(" bye")) == "@user bye"
    assert b"cid-" not in res.payload and b"uid-" not in res.payload  # comment and user IDs stay in memory


def test_export_from_json_scrubs_display_names_and_pii_and_prints_counts_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    now = datetime.now(timezone.utc)
    started_at = now - timedelta(hours=4)
    lines = [
        "@名前テスト KEKW",
        "名前テストさん草 KEKW",
        "fakeviewer3 is right KEKW",
        "!so fakechan02 KEKW",
        "twitch.tv/fakeviewer3 KEKW",
        "mail fake.viewer@example.com KEKW",
        "call 555-123-4567 KEKW",
        "host 10.0.0.7 KEKW",
        "KEKW",
        "KEKW KEKW",
    ]
    td_doc = {
        "streamer": {"name": "fakechan01", "id": 12345},
        "video": {
            "id": "888777000",
            "title": "Scrub CLI test",
            "created_at": started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "length": 600,
        },
        "comments": [
            {
                "_id": f"td-{i}",
                "content_offset_seconds": 180 + i,
                "commenter": {
                    "_id": f"u-{i}",
                    "name": f"fakeviewer{i}",
                    "display_name": "名前テスト" if i == 9 else f"FakeViewer{i}",
                },
                "message": {"body": text, "fragments": [{"text": text}]},
            }
            for i, text in enumerate(lines)
        ],
    }
    src = tmp_path / "dump.json"
    out = tmp_path / "out-export.json"
    src.write_text(json.dumps(td_doc, ensure_ascii=False), encoding="utf-8")

    rc = cli.main(["export-vod", "--from-json", str(src), "--out", str(out)])
    stdout = capsys.readouterr().out
    assert rc == 0, stdout
    texts = [m.text for w in export_format.parse_export(out.read_bytes()).windows for m in w.messages]
    assert texts and not [t for t in texts if "名前" in t or "fakeviewer" in t or "fakechan02" in t]
    for gone in ("example.com", "555-123", "10.0.0.7"):
        assert not [t for t in texts if gone in t]
    scrub_line = next(line for line in stdout.splitlines() if "scrubbed" in line)
    assert scrub_line == (
        "export-vod: scrubbed 1 mention(s), 2 name(s), 1 shoutout(s), 1 twitch link(s), 1 email(s),"
        " 1 phone number(s), 1 IP address(es)"
    )
    for leak in ("名前", "fakeviewer", "fakechan02", "example.com", "555-123", "KEKW"):
        assert leak not in stdout


# --- Emote counts per 10 s (format /4; combined graph ENGINE.md section 1) ----------------------


def _emote_meta(duration_s: int = 60) -> vod_export.VodMeta:
    started = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    return vod_export.VodMeta(
        vod_id="777000111", channel="fakechan01", title="Made-up emotes", started_at=started, duration_s=duration_s
    )


def _say(i: int, at_s: float, speaker: str, *emotes: str) -> vod_export.RawComment:
    """A made-up comment by ``speaker`` at ``at_s`` with ``fake-<name>`` emotes."""
    em = tuple(export_format.Emote(id=f"fake-{e.lower()}", name=e) for e in emotes)
    return vod_export.RawComment(f"c{i}", int(at_s * 1000), speaker, None, " ".join(emotes) or "hi chat", em)


def test_emote_people_counts_each_poster_once_and_never_more_than_chatters() -> None:
    comments = [_say(i, 1 + i * 0.5, "s1", "KEKW") for i in range(10)]  # one poster, ten emote lines
    comments += [_say(20, 3, "s2"), _say(21, 4, "s3")]  # two posters with no emote
    comments += [_say(30, 12, "s4"), _say(31, 15, "s5", "LUL", "KEKW"), _say(32, 16, "s5", "LUL")]
    act = vod_export.build_activity(_emote_meta(), comments, duration_s=60)
    assert act.chatters == (3, 2, 0, 0, 0, 0)
    assert act.emote_people == (1, 1, 0, 0, 0, 0)
    assert act.top_emotes == ("fake-kekw", "fake-kekw", None, None, None, None)  # one person each: the lower ID
    assert act.emote_names == (export_format.Emote(id="fake-kekw", name="KEKW"),)
    assert all(e <= c for e, c in zip(act.emote_people, act.chatters))


def test_top_emote_is_the_one_most_people_used_ties_to_the_lowest_id() -> None:
    lines = [
        _say(1, 1, "s1", "LUL"), _say(2, 2, "s1", "LUL"), _say(3, 3, "s1", "LUL"),  # 1 person, 3 lines
        _say(4, 4, "s2", "Pog"), _say(5, 5, "s3", "Pog"),  # 2 people: wins on people, not lines
        _say(6, 12, "s1", "Pog"), _say(7, 13, "s2", "KEKW"),  # a tie: fake-kekw < fake-pog
        _say(8, 14, "s3", "Pog"), _say(9, 15, "s4", "KEKW"),
    ]  # fmt: skip
    for comments in (lines, list(reversed(lines))):  # the same chat counts the same in any order
        act = vod_export.build_activity(_emote_meta(), comments, duration_s=60)
        assert act.top_emotes[:2] == ("fake-pog", "fake-kekw")
        assert act.emote_people[:2] == (3, 4)
        assert [e.id for e in act.emote_names] == ["fake-kekw", "fake-pog"]


def test_a_7tv_emote_counts_once_tagged() -> None:
    seventv = {"fakeLaugh": export_format.Emote(id="7tv-fake-laugh", name="fakeLaugh")}
    comments = [
        vod_export.RawComment("c1", 2000, "s1", None, "fakeLaugh fakeLaugh"),
        vod_export.RawComment("c2", 3000, "s2", None, "so fakeLaugh"),
        vod_export.RawComment("c3", 4000, "s3", None, "no emote here"),
    ]
    untagged = vod_export.build_activity(_emote_meta(), comments, duration_s=60)
    assert untagged.emote_people[0] == 0 and untagged.top_emotes[0] is None
    act = vod_export.build_activity(_emote_meta(), vod_export.apply_third_party_emotes(comments, seventv), duration_s=60)
    assert act.chatters[0] == 3 and act.emote_people[0] == 2
    assert act.top_emotes[0] == "7tv-fake-laugh"
    assert act.emote_names == (export_format.Emote(id="7tv-fake-laugh", name="fakeLaugh"),)


def test_v4_export_carries_emote_counts_and_no_names_of_people() -> None:
    meta = _emote_meta(600)
    now = meta.started_at + timedelta(days=1)
    comments = [_say(i, 5 + i, f"s{i % 7 + 1}", "KEKW" if i % 3 else "LUL") for i in range(400)]
    exp = export_format.parse_export(vod_export.build_vod_export(meta, comments, now=now, clips=()).payload)
    s = exp.streams[0]
    assert exp.format == export_format.EXPORT_FORMAT_V4
    assert len(s.emote_people) == len(s.chatters) == 60
    assert s.top_emotes[1] == "fake-kekw" and s.emote_names[0].name == "KEKW"
    assert all(e is None or 0 <= e <= c for e, c in zip(s.emote_people, s.chatters))
    # without the clip lookup it stays /2, so a re-import never wipes the stored clips
    exp2 = export_format.parse_export(vod_export.build_vod_export(meta, comments, now=now).payload)
    assert exp2.format == export_format.EXPORT_FORMAT_V2 and exp2.streams[0].emote_people is None
