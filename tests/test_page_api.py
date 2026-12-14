"""The JSON routes Studio reads: /api/v1/world and /api/v1/ask, on made-up chat in tmp_path."""

from __future__ import annotations

import dataclasses
import json
import math
import re
from datetime import timedelta

import pytest

import pagekit
from chatbrain import fake

ORIGIN = {"origin": f"http://{pagekit.app_mod.HOST}:{pagekit.app_mod.PORT}"}
JSON = {**ORIGIN, "content-type": "application/json"}
# Keys that would carry a person or a stable per-message value: none may appear anywhere in a reply.
NEVER = ("login", "display_name", "commenter_login", "sender_hash", "message_id")
SPEAKER = re.compile(r"s[0-9]+")


@pytest.fixture
def world(tmp_path):
    w = pagekit.build_world(tmp_path)
    pagekit.truth_labels(w, skip={"fake3-w0021"})
    yield w
    w.store.close()


def keys(obj) -> set[str]:
    if isinstance(obj, dict):
        return set(obj) | {k for v in obj.values() for k in keys(v)}
    if isinstance(obj, list):
        return {k for v in obj for k in keys(v)}
    return set()


def ask(c, body: dict, headers=JSON):
    return c.post("/api/v1/ask", content=json.dumps(body), headers=headers)


def test_world_lists_streams_counts_and_moments(world):
    r = pagekit.client(world).get("/api/v1/world")
    assert r.status_code == 200
    w = r.json()
    assert w["version"] == 1 and len(w["rev"]) == 12
    ids = [s["stream_id"] for s in w["streams"]]
    assert ids[0] == world.new and world.old in ids  # newest first
    s = w["streams"][0]
    assert s["channel"] and s["bin_s"] == 10 and s["counts"] == "active"
    assert s["people"]["first_s"] == 0 and len(s["people"]["bins"]) > 0
    assert [m["window_id"] for m in s["moments"]] == world.new_moments
    assert [m["n"] for m in s["moments"]] == list(range(1, len(world.new_moments) + 1))
    m = s["moments"][0]
    win = world.windows[m["window_id"]]
    assert m["to_s"] - m["from_s"] == pytest.approx((win.end_at - win.start_at).total_seconds())
    assert m["from_s"] <= m["anchor_s"] < m["to_s"]
    assert m["source"] == "owner_label" and m["doing"] and m["messages"] is not None


def test_world_and_answer_agree_on_games_and_coverage(world):
    # each stream's games are its game parts, or null when they were never looked up
    pagekit.store_games(world.store, world.old, ((0, 60, "Paper Harbor"), (60, 120, "Orbit Rally")))
    c = pagekit.client(world)
    streams = {s["stream_id"]: s for s in c.get("/api/v1/world").json()["streams"] if s["channel"] == "fakechan01"}
    assert "category" not in streams[world.old]
    assert streams[world.old]["games"] == [
        {"offset_s": 0, "length_s": 60, "name": "Paper Harbor"}, {"offset_s": 60, "length_s": 120, "name": "Orbit Rally"},
    ]
    assert streams[world.new]["games"] is None
    one = ask(c, {"q": "What games did they play?", "stream_id": world.old}).json()
    assert one["reach"]["stream_id"] == world.old
    assert one["category_summary"] == {
        "streams": 1, "known": 1, "partial": False,
        "games": [{"name": "Orbit Rally", "streams": 1}, {"name": "Paper Harbor", "streams": 1}],
    }
    many = ask(c, {"q": "Which games did fakechan01 play across all streams?", "stream_id": world.old}).json()
    assert many["reach"]["time"] == "all" and many["reach"]["stream_id"] is None
    assert many["category_summary"]["streams"] == len(streams) == 2
    assert many["category_summary"]["known"] == 1 and many["category_summary"]["partial"] is True
    assert not many["ids"]


def test_world_and_ask_carry_no_people(world):
    c = pagekit.client(world)
    w = c.get("/api/v1/world").json()
    a = ask(c, {"q": "What were the biggest moments last stream?"}).json()
    assert not (keys(w) | keys(a)) & set(NEVER)
    blob = json.dumps(w) + json.dumps(a)
    ids = {m.message_id for win in world.export.windows for m in win.messages}
    assert not [i for i in ids if f'"{i}"' in blob]  # no message ID, as a value either
    lines = [ln for s in w["streams"] for m in s["moments"] for ln in m["lines"]]
    assert lines and all(SPEAKER.fullmatch(ln["speaker"]) for ln in lines)  # per-window speakers only


def _lines_of(world, wid):
    return sorted(world.windows[wid].messages, key=lambda m: (m.rel_ms, m.message_id))


def test_world_moments_carry_the_lines_nearest_the_anchor(world):
    from chatbrain.page import api as api_mod

    s = pagekit.client(world).get("/api/v1/world").json()["streams"][0]
    shown = [m for m in s["moments"] if m["text"] == "shown"]
    assert shown
    for m in shown:
        win = world.windows[m["window_id"]]
        msgs = _lines_of(world, m["window_id"])
        anchor_ms = (win.anchor_at - win.start_at).total_seconds() * 1000
        near = sorted(range(len(msgs)), key=lambda i: (abs(msgs[i].rel_ms - anchor_ms), i))[: api_mod.PREVIEW_LINES]
        assert [ln["text"] for ln in m["lines"]] == [msgs[i].text for i in sorted(near)]  # in time order
        assert [ln["id"] for ln in m["lines"]] == [f"{m['window_id']}#{i + 1}" for i in sorted(near)]
        for ln in m["lines"]:
            assert m["from_s"] <= ln["at_s"] <= m["to_s"]
            assert all(e in w_emotes(world, m["window_id"]) for e in ln["emotes"])


def w_emotes(world, wid) -> set[str]:
    return {e.id for m in world.windows[wid].messages for e in m.emotes}


def test_world_names_every_emote_it_uses_with_its_picture(world):
    w = pagekit.client(world).get("/api/v1/world").json()
    used = {e for s in w["streams"] for m in s["moments"] for ln in m["lines"] for e in ln["emotes"]}
    used |= {e["id"] for s in w["streams"] for m in s["moments"] for e in m["emotes"]}
    assert used and set(w["emotes"]) == used
    assert all(v["name"] and v["url"] is None for v in w["emotes"].values())  # made-up emotes have no picture
    m = next(m for s in w["streams"] for m in s["moments"] if m["emotes"])
    counts = pagekit.counts(world.store, m["window_id"])["emote_counts"]
    assert all(counts[e["id"]] == e["count"] for e in m["emotes"])
    assert [e["count"] for e in m["emotes"]] == sorted((e["count"] for e in m["emotes"]), reverse=True)


def test_world_sends_no_lines_once_the_text_expires(world):
    c = pagekit.client(world, now=pagekit.NOW + timedelta(days=5))  # page start expires the old stream's text
    w = c.get("/api/v1/world").json()
    old = next(s for s in w["streams"] if s["stream_id"] == world.old)
    assert old["moments"] and all(m["text"] == "expired" and m["lines"] == [] for m in old["moments"])
    assert all(m["emotes"] for m in old["moments"] if pagekit.counts(world.store, m["window_id"]).get("emote_counts"))
    blob = json.dumps(old)  # made-up chat repeats phrases, and the newer stream's text still shows
    for wid in world.old_moments:
        assert not [m.text for m in world.windows[wid].messages if len(m.text) > 12 and m.text in blob]


def test_lines_route_returns_all_of_a_moments_lines(world):
    c = pagekit.client(world)
    wid = world.new_moments[0]
    r = c.get(f"/api/v1/moments/{wid}/lines")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    body = r.json()
    msgs = _lines_of(world, wid)
    assert body["text"] == "shown" and body["total"] == len(msgs)
    assert [ln["text"] for ln in body["lines"]] == [m.text for m in msgs]
    assert {e for ln in body["lines"] for e in ln["emotes"]} == set(body["emotes"])
    assert not keys(body) & set(NEVER)
    s = c.get("/api/v1/world").json()["streams"][0]
    m = next(m for m in s["moments"] if m["window_id"] == wid)
    assert all(ln in body["lines"] for ln in m["lines"])  # the world's preview lines are the same lines


def test_lines_route_sends_none_past_expiry_and_404s_the_rest(world):
    now = [pagekit.NOW]
    c = pagekit.client(world, clock=lambda: now[0])
    wid = world.old_moments[0]
    assert c.get(f"/api/v1/moments/{wid}/lines").json()["lines"]
    now[0] = world.store.window(wid).text_expires_at  # no hourly run since page start
    body = c.get(f"/api/v1/moments/{wid}/lines").json()
    assert body["text"] == "expired" and body["lines"] == [] and body["emotes"] == {}
    ordinary = next(w.window_id for w in world.export.windows if w.anchor_kind != "moment")
    for bad in ("nope", ordinary):
        assert c.get(f"/api/v1/moments/{bad}/lines").status_code == 404


@pytest.mark.parametrize(
    "emote_id, url",
    [
        ("tw-25", "https://static-cdn.jtvnw.net/emoticons/v2/25/default/dark/2.0"),
        ("tw-emotesv2_abc123", "https://static-cdn.jtvnw.net/emoticons/v2/emotesv2_abc123/default/dark/2.0"),
        ("7tv-01F6MQ33FG000FFJ97ZB8MWV52", "https://cdn.7tv.app/emote/01F6MQ33FG000FFJ97ZB8MWV52/2x.webp"),
        ("bttv-54fa925e01e468494b85b54d", "https://cdn.betterttv.net/emote/54fa925e01e468494b85b54d/2x.webp"),
        ("ffz-128054", "https://cdn.frankerfacez.com/emote/128054/2"),
        ("fake-pog", None),
        ("tw-", None),
        ("7tv-../x", None),
        ("bttv-a.b", None),
        ("emote-1", None),
    ],
)
def test_emote_url_is_the_providers_public_picture(emote_id, url):
    from chatbrain.page import api as api_mod

    assert api_mod.emote_url(emote_id) == url


def test_world_carries_the_channel_picture_once_known(world):
    c = pagekit.client(world)
    s = c.get("/api/v1/world").json()["streams"][0]
    assert s["avatar"] is None  # no picture asked for: initials
    pics = c.app.state.page.pictures
    pics._urls[s["channel"]] = "https://static-cdn.jtvnw.net/jtv_user_pictures/x-profile_image-70x70.png"
    assert c.get("/api/v1/world").json()["streams"][0]["avatar"] == pics._urls[s["channel"]]


def test_world_reply_is_kept_until_what_it_reads_changes(world, monkeypatch):
    from chatbrain.page import api as api_mod

    built = []  # each read of preview lines: the costly part of the World
    real = api_mod._previews
    monkeypatch.setattr(api_mod, "_previews", lambda page, wins: built.append(1) or real(page, wins))
    c = pagekit.client(world)
    first = c.get("/api/v1/world")
    assert c.get("/api/v1/world").content == first.content
    assert first.headers["content-type"].startswith("application/json")
    assert len(built) == 1  # a reload, or a second tab, gets the kept reply
    assert c.get("/api/v1/world/streams", params={"ids": world.old}).json()["streams"][0]["moments"]
    assert len(built) == 1  # a stream already built is cut from what is kept
    a = _with_emote_counts(pagekit.activity_line(world, world.new))
    assert pagekit.store_activity(world.store, a) == "written"
    assert c.get("/api/v1/world").json()["rev"] != first.json()["rev"]
    assert len(built) == 2  # newer counts: built again


def test_opening_studio_reads_chat_lines_for_the_stream_shown_only(world, monkeypatch):
    from chatbrain.page import api as api_mod

    read = []  # each read of preview lines: the Moments it read them for
    real = api_mod._previews
    monkeypatch.setattr(api_mod, "_previews", lambda page, wins: read.append({w.window_id for w in wins}) or real(page, wins))
    c = pagekit.client(world)
    assert c.get("/api/v1/world/index").json()["streams"]
    assert read == []  # the index reads no chat, however many Moments the store holds
    got = c.get("/api/v1/world/streams", params={"ids": world.new}).json()["streams"][0]
    shown = {m["window_id"] for m in got["moments"] if m["text"] == "shown"}
    assert shown and read == [shown] and shown <= set(world.new_moments)  # that stream's Moments only
    light = c.get("/api/v1/world/streams", params={"ids": world.old, "lines": "0"}).json()
    assert light["lines"] is False and len(read) == 1  # without lines: nothing more read
    assert all("lines" not in m for m in light["streams"][0]["moments"])
    whole = c.get("/api/v1/world/streams", params={"ids": world.old}).json()
    assert whole["lines"] is True
    no_lines = [{k: v for k, v in m.items() if k != "lines"} for m in whole["streams"][0]["moments"]]
    assert light["streams"][0] == {**whole["streams"][0], "moments": no_lines}
    assert c.get("/api/v1/world/streams", params={"lines": "yes"}).status_code == 400


def test_previews_route_sends_the_lines_of_the_moments_named(world):
    full = pagekit.client(world).get("/api/v1/world").json()
    by_id = {m["window_id"]: (s["stream_id"], m) for s in full["streams"] for m in s["moments"]}
    c = pagekit.client(world)  # a page that has built nothing yet
    wid = world.new_moments[0]
    r = c.get("/api/v1/world/previews", params={"ids": f"{wid},nope,{wid}"})
    assert r.status_code == 200
    got = r.json()
    sid, m = by_id[wid]
    assert got["moments"] == [{"window_id": wid, "stream_id": sid, "text": m["text"], "lines": m["lines"]}]
    assert m["lines"] and got["missing"] == ["nope"] and got["rev"] == full["rev"]
    assert {e for ln in m["lines"] for e in ln["emotes"]} == set(got["emotes"])
    assert c.get("/api/v1/world/previews").status_code == 400
    too_many = ",".join(f"x{i}" for i in range(501))
    assert c.get("/api/v1/world/previews", params={"ids": too_many}).status_code == 400
    assert not keys(got) & set(NEVER)
    later = pagekit.client(world, now=pagekit.NOW + timedelta(days=5))  # the old stream's text has expired
    old = later.get("/api/v1/world/previews", params={"ids": world.old_moments[0]}).json()["moments"]
    assert old == [{"window_id": world.old_moments[0], "stream_id": world.old, "text": "expired", "lines": []}]


def test_world_without_counts_says_missing(world):
    pagekit.clear_activity(world.store)
    s = pagekit.client(world).get("/api/v1/world").json()["streams"][0]
    assert s["counts"] == "missing" and s["people"] is None and s["usual"] is None
    assert all(m["peak"] is None for m in s["moments"])


def test_ask_runs_and_stores_like_the_page(world):
    c = pagekit.client(world)
    r = ask(c, {"q": "What were the biggest moments last stream?"})
    assert r.status_code == 200, r.text
    a = r.json()
    assert len(a["thread_id"]) == 16 and a["ask_id"] >= 1
    assert a["intent"] in ("find_moments", "top_moments") and a["refused"] is None
    assert a["line"] and a["ids"] and a["streams"] == [world.new]
    assert a["steps"] and all(s["state"] in ("done", "skipped", "failed") for s in a["steps"])
    stored = world.store.conn.execute("SELECT thread_id, question FROM asks WHERE id = ?", (a["ask_id"],)).fetchone()
    assert stored == (a["thread_id"], "What were the biggest moments last stream?")
    # a follow-up in the same thread
    b = ask(c, {"q": "only the laughing ones", "thread_id": a["thread_id"]}).json()
    assert b["thread_id"] == a["thread_id"] and b["ask_id"] > a["ask_id"]


def test_ask_about_one_moment(world):
    wid = world.new_moments[0]
    a = ask(pagekit.client(world), {"q": "What was chat doing here?", "window_id": wid}).json()
    assert a["window_id"] == wid and a["ids"] == [wid]


def test_ask_line_says_time_into_the_stream(world):
    from chatbrain import ask as ask_mod
    from chatbrain.page import api as api_mod

    c = pagekit.client(world)
    wid = world.new_moments[0]
    s = c.get("/api/v1/world").json()["streams"][0]
    anchor_s = next(m["anchor_s"] for m in s["moments"] if m["window_id"] == wid)
    a = ask(c, {"q": "What was chat doing here?", "window_id": wid}).json()
    clock = pagekit.app_mod.clock_text(world.windows[wid].anchor_at)
    assert api_mod.offset_text(anchor_s) in a["line"] and clock not in a["line"]
    # the page's own re-run of the same ask keeps its local clock time
    assert clock in ask_mod.one(c.app.state.page, a["ask_id"]).answer.line_text


@pytest.mark.parametrize("seconds, text", [(0, "0:00"), (2.5, "0:03"), (59.6, "1:00"), (2480, "41:20"), (3750, "1:02:30"), (-5, "0:00")])
def test_offset_text_matches_studio(seconds, text):
    from chatbrain.page import api as api_mod

    assert api_mod.offset_text(seconds) == text


def test_refusal_keeps_no_text(world):
    a = ask(pagekit.client(world), {"q": "Who is s1 really?"}).json()
    assert a["refused"] and a["ids"] == [] and a["steps"] == []
    q = world.store.conn.execute("SELECT question FROM asks WHERE id = ?", (a["ask_id"],)).fetchone()[0]
    assert q.startswith("[refused: ")


def test_stream_id_keeps_the_ask_to_its_channel(tmp_path):
    raw = fake.make_export(3, 12, 16, pagekit.NOW, channels=2)  # build_world keeps to one channel
    (tmp_path / "e.json").write_bytes(raw)
    store = pagekit.Store(tmp_path / "cb.db")
    pagekit.ingest.import_export(store, tmp_path / "e.json", tmp_path / "imported", pagekit.NOW)
    try:
        world = pagekit.SimpleNamespace(store=store, tmp=tmp_path, models=tmp_path / "models")
        c = pagekit.client(world)
        streams = c.get("/api/v1/world").json()["streams"]
        channels = sorted({s["channel"] for s in streams})
        assert len(channels) == 2
        older = next(s for s in streams if s["channel"] != streams[0]["channel"])
        a = ask(c, {"q": "What were the biggest moments?", "stream_id": older["stream_id"]}).json()
        assert a["channel"] == [older["channel"]]
        assert set(a["streams"]) <= {s["stream_id"] for s in streams if s["channel"] == older["channel"]}
        # a question that names its channel keeps it
        named = ask(c, {"q": f"biggest moments in {streams[0]['channel']}", "stream_id": older["stream_id"]}).json()
        assert named["channel"] == [streams[0]["channel"]]
    finally:
        store.close()


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        ({"q": "biggest moments"}, ORIGIN, 415),  # not JSON
        ({"q": "biggest moments", "extra": "x"}, JSON, 400),
        ({"q": 7}, JSON, 400),
        ({"q": ""}, JSON, 400),
        ({"q": "x" * 301}, JSON, 400),
        ({"q": "biggest moments", "thread_id": "nope"}, JSON, 400),
        ({"q": "biggest moments", "window_id": "fake9-w9999"}, JSON, 404),
        ({"q": "biggest moments", "stream_id": "no-such-stream"}, JSON, 404),
    ],
)
def test_ask_refuses_bad_input(world, body, headers, status):
    r = ask(pagekit.client(world), body, headers)
    assert r.status_code == status, r.text
    assert "error" in r.json()


def test_ask_from_another_site_is_refused(world):
    c = pagekit.client(world)
    r = ask(c, {"q": "biggest moments"}, {"origin": "http://evil.test", "content-type": "application/json"})
    assert r.status_code == 403
    r = ask(c, {"q": "biggest moments"}, {"sec-fetch-site": "cross-site", "content-type": "application/json"})
    assert r.status_code == 403
    assert world.store.conn.execute("SELECT COUNT(*) FROM asks").fetchone()[0] == 0


def test_api_ask_runs_gateway_step1_and_step2_caption_without_leaks(world):
    import httpx
    from chatbrain import gateway
    from chatbrain.ask import query as q_mod

    wid = world.new_moments[0]

    def handler(req: httpx.Request) -> httpx.Response:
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
        if body.get("response_format"):
            q = q_mod.blank() | {"intent": "moment_detail", "time": "all"}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(q)}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Chat reacted at {F1} [1]."}}]})

    nr = gateway.GatewayNarrator("sk-test-api-key", transport=httpx.MockTransport(handler))
    try:
        c = pagekit.client(world, narrator=nr)
        w = c.get("/api/v1/world").json()
        assert w["model"] is True
        assert w["model_name"] is not None

        r = ask(c, {"q": "tell me about this moment", "window_id": wid})
        assert r.status_code == 200, r.text
        a = r.json()
        assert a["pending"] is None
        assert a["window_id"] == wid
        assert a["caption"] is not None and "[1]" in a["caption"]
        from chatbrain import narrator
        assert a["run"]["mode"] == "classic" and a["run"]["prompt_version"] == narrator.PROMPT_VERSION
        assert a["run"]["status"] == "answered" and a["run"]["model"] == "gpt-6.1-terra"
        assert a["answer_model"] == a["run"]["model"]
        assert any("caption" in s["label"].lower() for s in a["steps"])
        assert not (keys(a) & set(NEVER))
        said = {m.text for win in world.export.windows for m in win.messages if len(m.text) > 12}
        blob = json.dumps(a)
        assert not [t for t in said if t in blob]
    finally:
        nr.close()


def test_api_ask_stream_id_preserved_across_model_refinement(tmp_path):
    import httpx
    from chatbrain import gateway
    from chatbrain.ask import query as q_mod

    raw = fake.make_export(3, 12, 16, pagekit.NOW, channels=2)
    (tmp_path / "e.json").write_bytes(raw)
    store = pagekit.Store(tmp_path / "cb.db")
    pagekit.ingest.import_export(store, tmp_path / "e.json", tmp_path / "imported", pagekit.NOW)
    try:
        world = pagekit.SimpleNamespace(store=store, tmp=tmp_path, models=tmp_path / "models")

        def handler(req: httpx.Request) -> httpx.Response:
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
            # Model refines intent to top_moments with channel=[] -> must keep stream_id's channel!
            q = q_mod.blank() | {"intent": "top_moments", "sort": "posters", "channel": []}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(q)}}]})

        nr = gateway.GatewayNarrator("sk-test-api-key", transport=httpx.MockTransport(handler))
        try:
            c = pagekit.client(world, narrator=nr)
            streams = c.get("/api/v1/world").json()["streams"]
            older = next(s for s in streams if s["channel"] != streams[0]["channel"])
            a = ask(c, {"q": "biggest moments", "stream_id": older["stream_id"]}).json()
            assert a["pending"] is None
            assert a["channel"] == [older["channel"]]
            assert set(a["streams"]) <= {s["stream_id"] for s in streams if s["channel"] == older["channel"]}
        finally:
            nr.close()
    finally:
        store.close()


def test_api_ask_falls_back_to_keywords_when_gateway_fails(world):
    import httpx
    from chatbrain import gateway

    def fail_handler(req: httpx.Request) -> httpx.Response:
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
        return httpx.Response(503, json={"error": "down"})

    nr = gateway.GatewayNarrator("sk-test-api-key", transport=httpx.MockTransport(fail_handler))
    try:
        c = pagekit.client(world, narrator=nr)
        a = ask(c, {"q": "What were the biggest moments last stream?"}).json()
        assert a["pending"] is None
        assert a["how"] == "keywords"
        assert a["ids"]
    finally:
        nr.close()


def test_api_ask_resolves_stream_offsets_and_end_of_stream(tmp_path):
    """Studio asks use stream offsets (1:42:00, 41:20, 15:15) and 'end of the stream'."""
    from datetime import datetime, timedelta, timezone
    from chatbrain.export_format import EXPORT_FORMAT_V2, Export, Message, StreamActivity, Window, dump_export

    now = datetime(2026, 11, 6, 22, 0, 0, tzinfo=timezone.utc)
    # Stream started at 18:00 UTC (far from 01:42 local in any timezone near UTC-7..UTC+2)
    start = datetime(2026, 11, 6, 18, 0, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=2)

    def make_win(wid: str, offset_s: int) -> Window:
        anchor = start + timedelta(seconds=offset_s)
        return Window(
            window_id=wid, channel="fakechan01", stream_id="off-s1", anchor_kind="moment",
            anchor_at=anchor, start_at=anchor - timedelta(seconds=30), end_at=anchor + timedelta(seconds=90),
            language="en", text_expires_at=end + timedelta(days=14),
            messages=(Message(f"{wid}-m1", 30_000, "s1", "hello", ()), Message(f"{wid}-m2", 31_000, "s2", "world", ())),
        )

    exp = Export(
        format=EXPORT_FORMAT_V2,
        exported_at=now,
        source="vod",
        windows=(
            make_win("off-w1", 15 * 60 + 15),          # 15:15
            make_win("off-w2", 41 * 60 + 20),          # 41:20
            make_win("off-w3", 1 * 3600 + 42 * 60 + 15),  # 1:42:15
        ),
        streams=(
            StreamActivity(
                stream_id="off-s1", channel="fakechan01", started_at=start, ended_at=end,
                title="Two hour offset test", bin_s=10, chatters=(5,) * 720,
            ),
        ),
    )
    (tmp_path / "e.json").write_bytes(dump_export(exp))
    store = pagekit.Store(tmp_path / "cb.db")
    try:
        pagekit.ingest.import_export(store, tmp_path / "e.json", tmp_path / "imported", now)
        w = pagekit.SimpleNamespace(store=store, tmp=tmp_path, models=tmp_path / "models")
        c = pagekit.client(w, now=now)

        # Bug 1: "what happened at 1:42:00" must hit 1:42:15 (NOT 15:15!)
        r_hms = ask(c, {"q": "what happened at 1:42:00", "stream_id": "off-s1"}).json()
        assert r_hms["ids"] == ["off-w3"]
        assert r_hms["closest"] is False
        assert "1:42:15" in r_hms["line"]

        # 41:20 (MM:SS >= 24) hits off-w2
        r_41 = ask(c, {"q": "what happened at 41:20", "stream_id": "off-s1"}).json()
        assert r_41["ids"] == ["off-w2"]
        assert r_41["closest"] is False

        # 15:15 (MM:SS < 24 in Studio stream_time mode) hits off-w1
        r_15 = ask(c, {"q": "what happened at 15:15", "stream_id": "off-s1"}).json()
        assert r_15["ids"] == ["off-w1"]
        assert r_15["closest"] is False

        # Bare "1:42" (no seconds) falls back to 1:42:00 when 0:01:42 has no Moment within 5 min, and says so
        r_bare = ask(c, {"q": "what happened at 1:42", "stream_id": "off-s1"}).json()
        assert r_bare["ids"] == ["off-w3"]
        assert r_bare["closest"] is False
        assert "1:42 read as 1:42:00 because no Moment was near 0:01:42" in r_bare["line"]

        # Explicit "0:01:42" stays at 0:01:42 (does NOT jump to 1:42:00)
        r_explicit = ask(c, {"q": "what happened at 0:01:42", "stream_id": "off-s1"}).json()
        assert r_explicit["ids"] == ["off-w1"]
        assert r_explicit["closest"] is True
        assert "read as" not in r_explicit["line"]

        # Bug 4: "what was chat doing at the end of the stream" hits off-w3 and never says "nothing sure"
        r_end = ask(c, {"q": "what was chat doing at the end of the stream", "stream_id": "off-s1"}).json()
        assert r_end["ids"] == ["off-w3"]
        assert "1:42:15" in r_end["line"]
        assert "nothing sure" not in r_end["line"]

        # world_rev changes when a valid suggestion is added
        rev_before = c.get("/api/v1/world").json()["rev"]
        with store.transaction() as conn:
            conn.execute(
                "INSERT INTO suggestions (window_id, teacher_model, prompt_version, labels_version,"
                " answers_json, error, created_at) VALUES (?, 'gpt-6.1-terra', 'v1', ?, ?, NULL, ?)",
                ("off-w3", pagekit.SCHEME.version,
                 json.dumps({"answers": {"doing": ["laughing"]}, "not_sure": {}}), pagekit.iso(now)),
            )
        rev_after = c.get("/api/v1/world").json()["rev"]
        assert rev_after != rev_before

        # and when `fill-games` stores a stream's games played: an open page shows them at once
        from chatbrain.export_format import GameSegment

        assert store.put_stream_games("off-s1", (GameSegment(0, 3600, "Fake Puzzle Game"),), now)
        world = c.get("/api/v1/world").json()
        assert world["rev"] != rev_after
        assert [g["name"] for g in world["streams"][0]["games"]] == ["Fake Puzzle Game"]
    finally:
        store.close()


def test_api_ask_caption_uses_stream_offset_not_wall_clock(tmp_path):
    """Step 2 captions for Studio asks (stream_time=True) receive F1 as stream offset, not local clock."""
    from datetime import datetime, timedelta, timezone
    import httpx
    from chatbrain import gateway
    from chatbrain.ask import query as q_mod
    from chatbrain.export_format import EXPORT_FORMAT_V2, Export, Message, StreamActivity, Window, dump_export

    now = datetime(2026, 11, 6, 22, 0, 0, tzinfo=timezone.utc)
    start = datetime(2026, 11, 6, 18, 0, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=2)
    anchor = start + timedelta(hours=1, minutes=42, seconds=15)  # offset 1:42:15

    win = Window(
        window_id="cap-w1", channel="fakechan01", stream_id="cap-s1", anchor_kind="moment",
        anchor_at=anchor, start_at=anchor - timedelta(seconds=30), end_at=anchor + timedelta(seconds=90),
        language="en", text_expires_at=end + timedelta(days=14),
        messages=(Message("cap-m1", 30_000, "s1", "KEKW", ()), Message("cap-m2", 31_000, "s2", "LULW", ())),
    )
    exp = Export(
        format=EXPORT_FORMAT_V2, exported_at=now, source="vod", windows=(win,),
        streams=(StreamActivity(
            stream_id="cap-s1", channel="fakechan01", started_at=start, ended_at=end,
            title="Caption offset test", bin_s=10, chatters=(5,) * 720,
        ),),
    )
    (tmp_path / "e.json").write_bytes(dump_export(exp))
    store = pagekit.Store(tmp_path / "cb.db")
    seen_caption_prompts: list[str] = []
    try:
        pagekit.ingest.import_export(store, tmp_path / "e.json", tmp_path / "imported", now)
        w = pagekit.SimpleNamespace(store=store, tmp=tmp_path, models=tmp_path / "models")

        def handler(req: httpx.Request) -> httpx.Response:
            if "perf-metrics" in str(req.url):
                return httpx.Response(200, json={"data": {"windows": {"24h": {"models": [
                    {"model_name": "gpt-6.1-terra", "request_count": 50, "success_rate": 99.0,
                     "avg_latency_ms": 1500.0, "avg_tps": 20.0, "recent_error_rates": [0.0, 0.0, 0.0]}
                ]}}}})
            if req.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "gpt-6.1-terra", "supported_endpoint_types": ["openai", "chat"]}]})
            body = json.loads(req.content)
            user_msg = body["messages"][-1]["content"]
            if "F1 = " in user_msg:
                seen_caption_prompts.append(user_msg)
                return httpx.Response(200, json={"choices": [{"message": {"content": "At {F1}, chat spiked with {F2} [1]."}}]})
            q = q_mod.blank() | {"intent": "moment_detail", "at": "1:42:00"}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(q)}}]})

        nr = gateway.GatewayNarrator("sk-test-api-key", transport=httpx.MockTransport(handler))
        try:
            c = pagekit.client(w, now=now, narrator=nr)
            world_json = c.get("/api/v1/world").json()
            assert world_json["model"] is True
            assert world_json["model_provider"] == "modelgateway"
            assert world_json["model_provider_label"] == "ModelGateway"
            home_html = c.get("/page").text
            assert (
                "Uses ModelGateway (modelgateway.co). Asking sends your question and the chat lines BrainChat picks"
                " for it, with speakers as s1… and never usernames; a caption sends up to 5 lines."
                " ModelGateway passes each request to one of its marketplace sellers."
            ) in home_html
            assert "Runs on this PC." not in home_html

            r = ask(c, {"q": "What happened at 1:42:00?", "stream_id": "cap-s1"}).json()
            assert r["pending"] is None
            assert r["intent"] == "moment_detail"
            assert r["ids"] == ["cap-w1"]
            assert seen_caption_prompts and "F1 = 1:42:15" in seen_caption_prompts[0]
            assert r["caption"] is not None
            assert "1:42:15" in r["caption"]

            # Keep the time correction next to the caption, without a second sentence.
            r_bare_cap = ask(c, {"q": "What happened at 1:42?", "stream_id": "cap-s1"}).json()
            assert r_bare_cap["ids"] == ["cap-w1"]
            assert r_bare_cap["caption"].endswith(" (1:42 read as 1:42:00 because no Moment was near 0:01:42).")
            assert r_bare_cap["caption"].count(".") == 1
        finally:
            nr.close()
    finally:
        store.close()


# --- Emote counts per 10 s (format /4; combined graph ENGINE.md section 1) ----------------------


def _with_emote_counts(a, tops=("fake-kekw", "fake-heron31laugh")):
    """``a`` with made-up emote counts: a third of its people (null where its bins are), top emotes taking turns."""
    from chatbrain.export_format import Emote

    people = tuple(None if c is None else c // 3 for c in a.chatters)
    top = tuple(None if n is None or n == 0 else tops[i % len(tops)] for i, n in enumerate(people))
    names = tuple(Emote(t, {"fake-kekw": "KEKW"}.get(t, "Heron31Laugh")) for t in sorted(set(tops)))
    return dataclasses.replace(a, emote_people=people, top_emotes=top, emote_names=names)


def test_world_carries_emote_counts_next_to_bins(world):
    c = pagekit.client(world)
    before = c.get("/api/v1/world").json()
    for s in before["streams"]:  # made-up /2 streams: counts, but no emote counts
        assert s["people"]["emote_bins"] is None and s["people"]["top_emotes"] is None

    a = _with_emote_counts(pagekit.activity_line(world, world.new, gaps=((4, 3),)))
    assert pagekit.store_activity(world.store, a) == "written"
    w = c.get("/api/v1/world").json()
    assert w["rev"] != before["rev"]  # same number of lines, newer counts: Studio reads again
    s = next(s for s in w["streams"] if s["stream_id"] == world.new)
    p = s["people"]
    assert p["bins"] == list(a.chatters)
    # each bin's top emote is its place in the stream's sorted top emote IDs, not the long ID itself
    assert p["top_emote_ids"] == sorted({t for t in a.top_emotes if t is not None})
    tops = [None if i is None else p["top_emote_ids"][i] for i in p["top_emotes"]]
    assert p["emote_bins"] == list(a.emote_people) and tops == list(a.top_emotes)
    assert len(p["emote_bins"]) == len(p["top_emotes"]) == len(p["bins"])
    # missed chat stays missed, in both
    assert [i for i, b in enumerate(p["bins"]) if b is None] == [4, 5, 6]
    assert p["emote_bins"][4:7] == [None] * 3 and p["top_emotes"][4:7] == [None] * 3
    assert all(e <= b for e, b in zip(p["emote_bins"], p["bins"]) if b is not None)
    # each top emote comes with its name and picture, a name only the export knew included
    assert w["emotes"]["fake-kekw"]["name"] == "KEKW"
    assert w["emotes"]["fake-heron31laugh"] == {"name": "Heron31Laugh", "url": None}  # made-up: no picture
    assert not keys(w) & set(NEVER)
    other = next(s for s in w["streams"] if s["stream_id"] != world.new)
    assert other["people"]["emote_bins"] is None and other["people"]["top_emotes"] is None
    assert other["people"]["top_emote_ids"] is None


def test_world_emote_counts_go_with_the_counts(world):
    a = _with_emote_counts(pagekit.activity_line(world, world.new))
    pagekit.store_activity(world.store, a)
    pagekit.clear_activity(world.store)
    s = next(s for s in pagekit.client(world).get("/api/v1/world").json()["streams"] if s["stream_id"] == world.new)
    assert s["people"] is None  # no counts: no emote counts either


# --- asking about a part of a stream (the graph's picked range) ----------------------------------


def _part(c, stream_id: str, n: int = 0) -> tuple[dict, list[dict], tuple[float, float]]:
    """The stream's World row, its Moments, and a part on 10 s edges around its ``n``-th Moment."""
    s = next(s for s in c.get("/api/v1/world").json()["streams"] if s["stream_id"] == stream_id)
    m = s["moments"][n]
    return s, s["moments"], (math.floor(m["from_s"] / 10) * 10, math.ceil(m["to_s"] / 10) * 10)


def _overlapping(moments: list[dict], part: tuple[float, float]) -> set[str]:
    return {m["window_id"] for m in moments if m["from_s"] <= part[1] and m["to_s"] >= part[0]}


def test_ask_about_a_part_reaches_only_the_moments_in_it(world):
    c = pagekit.client(world)
    s, ms, part = _part(c, world.new)
    inside = _overlapping(ms, part)
    assert inside and len(inside) < len(ms)  # the part leaves some Moments out
    a = ask(c, {"q": "What happened here?", "stream_id": world.new, "from_s": part[0], "to_s": part[1]})
    assert a.status_code == 200, a.text
    a = a.json()
    assert a["ids"] and set(a["ids"]) <= inside and ms[0]["window_id"] in a["ids"]
    whole = ask(c, {"q": "What happened here?", "stream_id": world.new}).json()
    assert set(whole["ids"]) - inside  # without the part, the answer reaches past it


def test_ask_about_a_part_of_an_older_stream_stays_on_it(world):
    c = pagekit.client(world)
    s, ms, part = _part(c, world.old)
    a = ask(c, {"q": "What happened here?", "stream_id": world.old, "from_s": part[0], "to_s": part[1]}).json()
    assert a["streams"] == [world.old] and set(a["ids"]) <= _overlapping(ms, part)


def test_ask_part_beats_a_time_in_the_words_and_follow_ups_keep_it(world):
    from chatbrain.page import api as api_mod

    c = pagekit.client(world)
    s, ms, part = _part(c, world.new)
    inside = _overlapping(ms, part)
    last = ms[-1]
    at = api_mod.offset_text(last["anchor_s"])  # a time well outside the part
    a = ask(c, {"q": f"What happened at {at}?", "stream_id": world.new, "from_s": part[0], "to_s": part[1]}).json()
    assert a["ids"] and set(a["ids"]) <= inside
    # a follow-up sending the thread alone (a suggestion button) keeps the part
    b = ask(c, {"q": "only the laughing ones", "thread_id": a["thread_id"]}).json()
    assert set(b["ids"]) <= inside
    notes = json.loads(
        world.store.conn.execute("SELECT query_json FROM asks WHERE id = ?", (b["ask_id"],)).fetchone()[0]
    )["notes"]
    assert notes["span"] == [part[0], part[1]] and notes["stream_id"] == world.new
    # Studio sends its stream with every ask: without the part, the part is dropped
    d = ask(c, {"q": "What happened here?", "thread_id": a["thread_id"], "stream_id": world.new}).json()
    stored = world.store.conn.execute("SELECT query_json FROM asks WHERE id = ?", (d["ask_id"],)).fetchone()[0]
    assert "span" not in json.loads(stored)["notes"]


@pytest.mark.parametrize(
    "extra, needs_stream",
    [
        ({"from_s": 10}, True),  # one edge alone
        ({"to_s": 20}, True),
        ({"from_s": 20, "to_s": 20}, True),  # empty
        ({"from_s": 30, "to_s": 20}, True),  # backwards
        ({"from_s": -10, "to_s": 20}, True),  # before the start
        ({"from_s": 0, "to_s": 10_000_000}, True),  # past the end
        ({"from_s": True, "to_s": 20}, True),  # not a number
        ({"from_s": "0", "to_s": "20"}, True),
        ({"from_s": 0, "to_s": 20}, False),  # no stream to count from
    ],
)
def test_ask_part_is_refused_when_it_isnt_a_part_of_the_stream(world, extra, needs_stream):
    c = pagekit.client(world)
    body = {"q": "What happened here?", **extra, **({"stream_id": world.new} if needs_stream else {})}
    r = ask(c, body)
    assert r.status_code == 400 and r.json()["error"].startswith("Not asked:")
    assert world.store.conn.execute("SELECT COUNT(*) FROM asks").fetchone()[0] == 0


def test_world_index_is_every_stream_without_its_counts_and_moments(world):
    c = pagekit.client(world)
    full = c.get("/api/v1/world").json()
    r = c.get("/api/v1/world/index")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
    idx = r.json()
    assert idx["version"] == 1 and idx["rev"] == full["rev"] and idx["model"] == full["model"]
    assert idx["accounts"] is False  # the sign-in routes are off unless CHATBRAIN_ACCOUNTS=1
    assert "emotes" not in idx
    assert [s["stream_id"] for s in idx["streams"]] == [s["stream_id"] for s in full["streams"]]
    for s, whole in zip(idx["streams"], full["streams"]):
        assert "people" not in s and "moments" not in s
        assert s["moment_count"] == len(whole["moments"])
        assert {k: v for k, v in whole.items() if k not in ("people", "moments")} == {
            k: v for k, v in s.items() if k != "moment_count"
        }
    assert not keys(idx) & set(NEVER)


def test_world_streams_sends_the_streams_asked_for_whole(world):
    c = pagekit.client(world)
    full = c.get("/api/v1/world").json()
    by_id = {s["stream_id"]: s for s in full["streams"]}
    r = c.get("/api/v1/world/streams", params={"ids": f"{world.old},nope"})
    assert r.status_code == 200
    got = r.json()
    assert [s["stream_id"] for s in got["streams"]] == [world.old] and got["missing"] == ["nope"]
    assert got["streams"][0] == by_id[world.old] and got["rev"] == full["rev"]
    named = {e["id"] for m in got["streams"][0]["moments"] for e in m["emotes"]}
    named |= {e for m in got["streams"][0]["moments"] for ln in m["lines"] for e in ln["emotes"]}
    assert named <= set(got["emotes"]) <= set(full["emotes"])  # every emote it names, and no others
    every = c.get("/api/v1/world/streams").json()
    assert every["streams"] == full["streams"] and every["missing"] == []
    too_many = ",".join(f"x{i}" for i in range(api_max_ids() + 1))
    assert c.get("/api/v1/world/streams", params={"ids": too_many}).status_code == 400
    assert not keys(got) & set(NEVER)


def api_max_ids() -> int:
    from chatbrain.page import api as api_mod

    return api_mod.STREAM_IDS_MAX


def test_world_routes_are_gzipped_for_a_client_that_takes_it(world):
    c = pagekit.client(world)
    gz = c.get("/api/v1/world", headers={"accept-encoding": "gzip"})
    plain = c.get("/api/v1/world", headers={"accept-encoding": "identity"})
    assert gz.headers.get("content-encoding") == "gzip" and "content-encoding" not in plain.headers
    assert gz.json() == plain.json() and "Accept-Encoding" in gz.headers["vary"]
    assert int(gz.headers["content-length"]) < len(plain.content)
    s = c.get("/api/v1/world/streams", headers={"accept-encoding": "gzip"})
    assert s.headers.get("content-encoding") == "gzip"


def test_world_index_says_when_accounts_are_on(world):
    c = pagekit.client(world)
    c.app.state.accounts = object()  # what create_app keeps when CHATBRAIN_ACCOUNTS=1 built the sign-ins
    assert c.get("/api/v1/world/index").json()["accounts"] is True


def test_suggestions_tag_only_answers_that_use_them(tmp_path):
    from chatbrain import ask as ask_mod
    from chatbrain.page import api

    world = pagekit.build_world(tmp_path)
    try:
        page = pagekit.client(world).app.state.page
        page.show_suggestions = True
        wid = "fake3-w0018"
        with world.store.transaction() as conn:
            conn.execute(
                "INSERT INTO suggestions (window_id, teacher_model, prompt_version, labels_version,"
                " answers_json, error, created_at) VALUES (?, 'fake-teacher', 'v1', ?, ?, NULL, ?)",
                (wid, pagekit.SCHEME.version, json.dumps({"answers": {"doing": ["laughing"]}, "not_sure": {}}),
                 pagekit.iso(pagekit.NOW)),
            )

        def reply(q, **kw):
            return api.asked(page, *ask_mod.submit(page, q, stream_time=True, **kw))

        assert reply("What was chat doing?", window_id=wid)["uses_suggestions"]
        assert reply("How often did chat laugh?")["uses_suggestions"]
        assert reply("Show laughing moments")["uses_suggestions"]
        assert not reply("Show laughing moments", stream_id=world.old, span=(0, 7000))["uses_suggestions"]
        assert not reply("What were the top emotes?")["uses_suggestions"]
        assert not reply("What games did they play?")["uses_suggestions"]
        assert not reply("How many times did chat say hype?")["uses_suggestions"]
        pagekit.label(world.store, wid, {"doing": ["laughing"]}, at=9)
        assert not reply("Show laughing moments")["uses_suggestions"]
    finally:
        world.store.close()
