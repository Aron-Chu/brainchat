"""The games played on a stream (format /5): fetched with a VOD export, kept per stream, and read
by the ask agent and the keyword reader for a Moment, a picked part or the whole stream.

Made-up data only: channels fakechan01..., speakers s1..., everything in pytest's tmp_path.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

import pagekit
from chatbrain import cli, export_format, fake, ingest, paths, vod_export
from chatbrain.ask import agent as agent_mod
from chatbrain.ask import keywords
from chatbrain.ask import query as q_mod
from chatbrain.ask.answer import offset_text as off
from chatbrain.export_format import EXPORT_FORMAT_V4, EXPORT_FORMAT_V5, Export, GameSegment, dump_export, parse_export
from chatbrain.store import Store
from test_ask_page import ORIGIN
from test_vod_export import _empty_emote_transport, _mock_twitch_transport, _synthetic_gql_comments

_API = {**ORIGIN, "content-type": "application/json"}
NOW = pagekit.NOW
TWO = (GameSegment(0, 600, "Just Chatting"), GameSegment(600, 600, "Fake Game One"))


# --- format /5 ---------------------------------------------------------------------------------------


def _v5(games: Any) -> bytes:
    """A made-up /5 export whose streams all carry ``games`` (a GameSegment tuple, or raw JSON)."""
    ex = parse_export(fake.make_export(5, 4, 4, NOW, channels=1))
    streams = tuple(
        replace(s, emote_people=tuple(None if c is None else 0 for c in s.chatters), top_emotes=(None,) * len(s.chatters),
                games=games if isinstance(games, tuple) or games is None else ())
        for s in ex.streams
    )  # fmt: skip
    raw = dump_export(Export(EXPORT_FORMAT_V5, ex.exported_at, ex.source, ex.windows, streams))
    if isinstance(games, tuple) or games is None:
        return raw
    doc = json.loads(raw)
    for s in doc["streams"]:
        s["games"] = games
    return json.dumps(doc).encode("utf-8")


def test_a_v5_export_round_trips_its_games_and_v4_stays_without():
    ex = parse_export(_v5(TWO))
    assert ex.format == EXPORT_FORMAT_V5
    assert all(s.games == TWO for s in ex.streams)
    assert parse_export(dump_export(ex)) == ex
    assert all(s.games is None for s in parse_export(_v5(None)).streams)  # null: nobody looked

    v4 = Export(EXPORT_FORMAT_V4, ex.exported_at, ex.source, ex.windows, ex.streams)
    with pytest.raises(export_format.ExportRejected):
        dump_export(v4)  # games only go in a /5 file
    v4_raw = json.loads(dump_export(Export(EXPORT_FORMAT_V4, ex.exported_at, ex.source, ex.windows,
                                           tuple(replace(s, games=None) for s in ex.streams))))  # fmt: skip
    assert all("games" not in s for s in v4_raw["streams"])


@pytest.mark.parametrize(
    "games",
    [
        [{"offset_s": 0, "length_s": 600, "name": "A"}, {"offset_s": 500, "length_s": 100, "name": "B"}],  # overlap
        [{"offset_s": 600, "length_s": 600, "name": "B"}, {"offset_s": 0, "length_s": 600, "name": "A"}],  # order
        [{"offset_s": 0, "length_s": 10**7, "name": "A"}],  # past the stream's end
        [{"offset_s": -1, "length_s": 10, "name": "A"}],
        [{"offset_s": 0, "length_s": 0, "name": "A"}],
        [{"offset_s": 0, "length_s": 10, "name": "  "}],
        [{"offset_s": 0, "length_s": 10, "name": "A", "login": "s1"}],  # an extra key
        [{"offset_s": "0", "length_s": 10, "name": "A"}],
        [{"offset_s": i, "length_s": 1, "name": "A"} for i in range(export_format.MAX_GAMES + 1)],
        {"offset_s": 0},
    ],
)
def test_a_v5_export_with_bad_games_is_refused(games):
    with pytest.raises(export_format.ExportRejected):
        parse_export(_v5(games))


# --- fetching them from Twitch -------------------------------------------------------------------------


def test_game_parts_sorts_cuts_merges_and_bounds():
    raw = [
        (900_000, 400_000, "Fake Game Two"),  # runs past the end: cut at 1200
        (0, 300_500, "Just Chatting"),  # ends at 300.5 s, but the next starts at 300
        (300_000, 300_000, "Fake Game One"),
        (600_000, 300_000, "Fake Game One"),  # the same game again, back to back: one part
        (1_300_000, 10_000, "After the end"),
        (-5, 1000, "Before the start"),
        (100_000, 0, "No length"),
    ]
    assert vod_export.game_parts(raw, 1200) == (
        GameSegment(0, 300, "Just Chatting"),
        GameSegment(300, 600, "Fake Game One"),
        GameSegment(900, 300, "Fake Game Two"),
    )


def _games_transport(video: dict[str, Any] | None, seen: list[dict[str, Any]], status: int = 200):
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen.append(body)
        if status != 200:
            return httpx.Response(status)
        return httpx.Response(200, json={"data": {"video": video}})

    return httpx.MockTransport(handler)


def _chapter(pos_ms: int, len_ms: int, name: str | None) -> dict[str, Any]:
    game = {"name": (name or "").lower(), "displayName": name} if name else None
    return {"node": {"type": "GAME_CHANGE", "positionMilliseconds": pos_ms, "durationMilliseconds": len_ms,
                     "description": name, "details": {"game": game}}}  # fmt: skip


def test_fetch_vod_games_reads_chapters_or_the_one_game_and_is_none_when_twitch_fails():
    seen: list[dict[str, Any]] = []
    chapters = {"lengthSeconds": 1200, "game": {"name": "fake game two", "displayName": "Fake Game Two"},
                "moments": {"edges": [_chapter(0, 600_000, "Just Chatting"), _chapter(600_000, 600_000, "Fake Game Two"),
                                      {"node": {"type": "OTHER"}}]}}  # fmt: skip
    with vod_export.make_gql_client(transport=_games_transport(chapters, seen)) as client:
        assert vod_export.fetch_vod_games(client, "999000111", sleep=lambda _s: None) == (
            GameSegment(0, 600, "Just Chatting"), GameSegment(600, 600, "Fake Game Two"),
        )  # fmt: skip
        # cut to the part the export covers
        assert vod_export.fetch_vod_games(client, "999000111", duration_s=700, sleep=lambda _s: None) == (
            GameSegment(0, 600, "Just Chatting"), GameSegment(600, 100, "Fake Game Two"),
        )  # fmt: skip
    assert seen[0]["variables"] == {"id": "999000111"} and "GAME_CHANGE" in seen[0]["query"]
    for field in ("login", "comments", "curator", "creator", "messages"):
        assert field not in seen[0]["query"]

    one = {"lengthSeconds": 1200, "game": {"name": "fake game one", "displayName": "Fake Game One"}, "moments": {"edges": []}}
    with vod_export.make_gql_client(transport=_games_transport(one, [])) as client:
        assert vod_export.fetch_vod_games(client, "999000111") == (GameSegment(0, 1200, "Fake Game One"),)
    none = {"lengthSeconds": 1200, "game": None, "moments": {"edges": []}}
    with vod_export.make_gql_client(transport=_games_transport(none, [])) as client:
        assert vod_export.fetch_vod_games(client, "999000111") == ()
    for video, status in ((None, 200), ({"lengthSeconds": 1200}, 200), (chapters, 500)):
        with vod_export.make_gql_client(transport=_games_transport(video, [], status)) as client:
            got = vod_export.fetch_vod_games(client, "999000111", max_retries=1, sleep=lambda _s: None)
            assert got is None


def _with_chapters(inner: httpx.MockTransport, video_games: dict[str, Any]) -> httpx.MockTransport:
    """``inner`` (the made-up VOD), plus the games query answered with ``video_games``."""

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if "VIDEO_CHAPTER_MARKERS" in str(body.get("query", "")):
            return httpx.Response(200, json={"data": {"video": video_games}})
        return inner.handle_request(req)

    return httpx.MockTransport(handler)


def test_export_vod_import_keeps_the_games_and_fill_games_fills_older_streams(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    now = datetime.now(timezone.utc)
    started_at = now - timedelta(hours=3)
    edges = _synthetic_gql_comments(1200)
    chapters = {"lengthSeconds": 1200, "game": {"name": "x", "displayName": "Fake Game Two"},
                "moments": {"edges": [_chapter(0, 400_000, "Just Chatting"), _chapter(400_000, 800_000, "Fake Game Two")]}}  # fmt: skip
    monkeypatch.setattr(cli, "_twitch_transport", lambda: _with_chapters(
        _mock_twitch_transport(started_at=started_at, duration_s=1200, edges=edges), chapters))  # fmt: skip
    monkeypatch.setattr(cli, "_emote_transport", _empty_emote_transport)
    data = tmp_path / "data"
    rc = cli.main(["--data-dir", str(data), "export-vod", "999000111", "--import", "--max-moments", "5", "--ordinary", "2"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "export-vod: 2 game(s) played" in out
    with Store(data / cli.DB_NAME) as s:
        act = s.stream_activity("twvod-999000111", now=now)
        assert act is not None and [g.name for g in act.games] == ["Just Chatting", "Fake Game Two"]
        assert act.games[0].offset_s == 0 and act.games[-1].end_s <= (act.ended_at - act.started_at).total_seconds()
        # a stream from before /5: no games, until fill-games asks Twitch for them
        with s.conn:
            s.conn.execute("UPDATE stream_activity SET games_json = NULL")
        assert s.streams_without_games(now) == [("twvod-999000111", round((act.ended_at - act.started_at).total_seconds()))]

    rc = cli.main(["--data-dir", str(data), "fill-games"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "fill-games: 1 Twitch stream(s) had no games; 1 filled (2 part(s)), 0 not" in out
    rc = cli.main(["--data-dir", str(data), "fill-games"])  # again: nothing left to do
    assert "fill-games: 0 Twitch stream(s) had no games; 0 filled" in capsys.readouterr().out
    with Store(data / cli.DB_NAME) as s:
        assert [g.name for g in s.stream_activity("twvod-999000111", now=now).games] == ["Just Chatting", "Fake Game Two"]


def test_fill_games_leaves_a_stream_twitch_did_not_answer_for(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    data = tmp_path / "data"
    now = datetime.now(timezone.utc)
    ex = parse_export(fake.make_export(5, 4, 4, now, channels=1))
    stream = replace(ex.streams[0], stream_id="twvod-999000222")
    wins = tuple(replace(w, stream_id="twvod-999000222") for w in ex.windows if w.stream_id == ex.streams[0].stream_id)
    (tmp_path / "e.json").write_bytes(dump_export(Export(ex.format, ex.exported_at, ex.source, wins, (stream,))))
    with Store(paths.data_dir({paths.ENV_VAR: str(data)}) / cli.DB_NAME) as s:
        ingest.import_export(s, tmp_path / "e.json", tmp_path / "imported", now)
    # the VOD is gone from Twitch
    monkeypatch.setattr(cli, "_twitch_transport", lambda: httpx.MockTransport(
        lambda _r: httpx.Response(200, json={"data": {"video": None}})))  # fmt: skip
    rc = cli.main(["--data-dir", str(data), "fill-games"])
    assert rc == 0
    assert "1 Twitch stream(s) had no games; 0 filled (0 part(s)), 1 not" in capsys.readouterr().out


# --- the store -----------------------------------------------------------------------------------------


def test_the_store_keeps_games_through_an_export_without_them_and_adds_its_column_to_an_old_file(tmp_path):
    raw = _v5(TWO)
    (tmp_path / "e.json").write_bytes(raw)
    ex = parse_export(raw)
    now = NOW
    sid = ex.streams[0].stream_id
    s = Store(tmp_path / "cb.db")
    ingest.import_export(s, tmp_path / "e.json", tmp_path / "imported", now)
    assert s.stream_activity(sid, now=now).games == TWO
    assert s.streams_without_games(now) == []

    with s.transaction():  # a newer export that didn't look the games up keeps the stored ones
        s.put_stream_activity(replace(ex.streams[0], games=None, title="Made-up stream again"), now + timedelta(hours=1), now)
    assert s.stream_activity(sid, now=now).games == TWO
    with s.transaction():  # one that did look replaces them
        s.put_stream_activity(replace(ex.streams[0], games=(GameSegment(0, 60, "Fake Game Two"),)), now + timedelta(hours=2), now)
    assert s.stream_activity(sid, now=now).games == (GameSegment(0, 60, "Fake Game Two"),)

    assert s.put_stream_games(sid, (), now) and s.stream_activity(sid, now=now).games == ()
    assert not s.put_stream_games("fake5-c99-s9", TWO, now)  # no such stream
    with pytest.raises(ValueError):
        s.put_stream_games(sid, (GameSegment(0, 10**7, "Fake Game One"),), now)
    s.close()

    c = sqlite3.connect(tmp_path / "cb.db")  # a store file from before the games
    c.execute("ALTER TABLE stream_activity DROP COLUMN games_json")
    c.commit()
    c.close()
    with Store(tmp_path / "cb.db") as s2:
        cols = [r[1] for r in s2.conn.execute("PRAGMA table_info(stream_activity)")]
        assert cols[-1] == "games_json"
        assert s2.stream_activity(sid, now=now).games is None
        assert sid in [x for x, _ in s2.streams_without_games(now)]


def test_made_up_games_cover_the_whole_stream_the_same_way_each_time():
    for span in (3600, 10_800, 90):
        g = fake.games("fake101-c53-s1", span)
        assert g == fake.games("fake101-c53-s1", span)
        assert g[0] == GameSegment(0, g[0].length_s, "Just Chatting") and g[-1].end_s == span
        assert all(a.end_s == b.offset_s for a, b in zip(g, g[1:])) and all(x.length_s > 0 for x in g)
        assert all(x.name in fake.GAME_NAMES for x in g)
    assert fake.games("x", 30) == (GameSegment(0, 30, "Just Chatting"),)


# --- asking ----------------------------------------------------------------------------------------------


@pytest.fixture
def world(tmp_path):
    w = pagekit.build_world(tmp_path)
    yield w
    w.store.close()


def _offsets(world, wid: str) -> tuple[float, float]:
    act = world.store.stream_activity(world.new, now=NOW)
    w = world.windows[wid]
    return (w.start_at - act.started_at).total_seconds(), (w.end_at - act.started_at).total_seconds()


def _split_new_stream(world) -> tuple[int, int]:
    """Give the newest stream two games, the change in the middle of its first Moment."""
    act = world.store.stream_activity(world.new, now=NOW)
    span = round((act.ended_at - act.started_at).total_seconds())
    lo, hi = _offsets(world, world.new_moments[0])
    mid = round((lo + hi) / 2)
    assert world.store.put_stream_games(
        world.new, (GameSegment(0, mid, "Fake Game One"), GameSegment(mid, span - mid, "Fake Game Two")), NOW
    )
    assert _offsets(world, world.new_moments[-1])[0] >= mid
    return mid, span


def _ask(c, body: dict) -> dict:
    r = c.post("/api/v1/ask", content=json.dumps(body), headers=_API)
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize(
    "question",
    ["what games were played in this moment", "What game was he playing?", "which category is this",
     "what was fakechan01 playing", "games played", "what was being played"],
)  # fmt: skip
def test_a_game_question_reads_as_a_games_query(question):
    held = q_mod.Held(channels=("fakechan01",))
    for wid in (None, "w1"):
        got = q_mod.check(keywords.parse(question, pagekit.SCHEME, held, window_id=wid).query, pagekit.SCHEME, held,
                          question=question)  # fmt: skip
        assert got.query["intent"] == "games" and not got.codes


@pytest.mark.parametrize(
    "question",
    ["what game did chat talk about", "which game got the most emotes", "what was chat doing",
     # a ranking or a label of chat's reaction asks about Moments (reviewer, 12 Dec 2026)
     "Which games this week had the funniest moments?", "How many games last week were hype?",
     "What game today had the most laughs?"],
)  # fmt: skip
def test_a_question_about_what_chat_said_of_a_game_is_not_a_games_query(question):
    held = q_mod.Held(channels=("fakechan01",))
    assert keywords.games_question(question) is None
    assert keywords.parse(question, pagekit.SCHEME, held).query["intent"] != "games"


@pytest.mark.parametrize("question", ["Which game did they play the most?", "what game was played most recently"])
def test_most_about_the_games_themselves_is_still_a_games_query(question):
    assert keywords.games_question(question) is not None


def test_the_keyword_reader_names_the_games_for_a_moment_a_part_and_the_stream(world):
    mid, span = _split_new_stream(world)
    c = pagekit.client(world)
    first, last = world.new_moments[0], world.new_moments[-1]
    a = _ask(c, {"q": "what games were played in this moment", "window_id": first, "stream_id": world.new})
    assert a["intent"] == "games"
    lo, hi = _offsets(world, first)
    assert a["line"] == (f"Twitch listed Fake Game One ({off(lo)}–{off(mid)}), then Fake Game Two ({off(mid)}–{off(hi)})"
                         " during this Moment.")  # fmt: skip
    assert a["steps"][-1]["label"] == "Read the games Twitch lists for the stream"
    assert "Fake Game One" not in _ask(c, {"q": "what game was this", "window_id": last, "stream_id": world.new})["line"]

    part = _ask(c, {"q": "what game was played here", "stream_id": world.new, "from_s": 0, "to_s": 60})
    assert part["line"] == "Twitch listed Fake Game One during the picked part (0:00–1:00)."

    whole = _ask(c, {"q": "what games were played", "stream_id": world.new})
    assert whole["line"] == (f"Twitch listed Fake Game One (0:00–{off(mid)}),"
                             f" then Fake Game Two ({off(mid)}–{off(span)}) for fakechan01's stream.")  # fmt: skip
    assert "fakechan01's stream" in _ask(c, {"q": "what did fakechan01 play"})["line"]  # the newest stream

    old = _ask(c, {"q": "what games were played", "stream_id": world.old})
    assert old["line"] == "The game history is missing for fakechan01's stream."


def test_the_agent_gets_the_games_for_the_moment_the_part_and_the_stream(world):
    mid, span = _split_new_stream(world)
    page = pagekit.client(world).app.state.page
    first, last = world.new_moments[0], world.new_moments[-1]

    doc, _ = agent_mod._read_selected_stretch(page, stream_id=None, span=None, window_id=first)
    lo, hi = _offsets(world, first)
    assert doc["games"] == [
        {"game": "Fake Game One", "from": off(lo), "to": off(mid)},
        {"game": "Fake Game Two", "from": off(mid), "to": off(hi)},
    ]
    doc, _ = agent_mod._read_selected_stretch(page, stream_id=None, span=None, window_id=last)
    assert [g["game"] for g in doc["games"]] == ["Fake Game Two"]
    doc, _ = agent_mod._read_selected_stretch(page, stream_id=world.new, span=[0, 60], window_id=None)
    # The selected minutes agree with the keyword reader. Only the whole stream shows the full game.
    assert doc["games"] == [{"game": "Fake Game One", "from": "0:00", "to": "1:00"}]
    assert "selection" in doc["game_times"]

    over, _ = agent_mod._tool_get_stream_overview(page, {}, default_stream_id=world.new)
    assert over["target_stream"]["games"] == [
        {"game": "Fake Game One", "from": "0:00", "to": off(mid)},
        {"game": "Fake Game Two", "from": off(mid), "to": off(span)},
    ]
    assert "game_times" not in over["target_stream"]
    over, _ = agent_mod._tool_get_stream_overview(page, {"stream_id": world.old}, default_stream_id=None)
    assert "games" not in over["target_stream"]  # never fetched for this stream
    assert "`games`" in agent_mod.AGENT_SYSTEM


def test_the_made_up_big_world_script_writes_v5_with_games():
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_big_world", Path(__file__).parents[1] / "scripts" / "make_big_world.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ex = parse_export(mod._with_emote_counts(fake.make_export(7, 6, 4, NOW, channels=2), 7))
    assert ex.format == EXPORT_FORMAT_V5
    for s in ex.streams:
        assert s.games == fake.games(s.stream_id, int((s.ended_at - s.started_at).total_seconds()))
