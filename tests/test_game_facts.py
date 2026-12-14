"""The games Twitch lists and chat counts in the same local answer, on fictional /5 imports."""

import json
from datetime import timedelta

import pytest

import pagekit
from chatbrain import ask, ingest, vod_export
from chatbrain.ask import query, sql
from chatbrain.export_format import GameSegment
from chatbrain.page.app import Page
from chatbrain.store import Store

RECENT, OLDER, UNKNOWN = "twvod-999000111", "twvod-999000222", "twvod-999000333"
QUESTION = "Which game did they play and when did chat peak?"


@pytest.fixture
def page(tmp_path):
    now = pagekit.NOW
    store = Store(tmp_path / "cb.db")
    try:
        for sid, days, game, at, count in [
            (RECENT, 1, "Orbit Rally", 1080, 40),
            (OLDER, 4, "Paper Harbor", 2100, 45),
            (UNKNOWN, 12, None, 120, 50),
        ]:
            meta = vod_export.VodMeta(sid[6:], "fakechan01", "[Castle Cove] finals", now - timedelta(days=days), 3600)
            comments = [
                vod_export.RawComment(str(i), sec * 1000, f"s{i}", None, "nice work")
                for i, sec in enumerate([600] * 7 + [at] * count + [3420] * 5, 1)
            ]
            path = tmp_path / f"{sid}.json"
            parts = None if game is None else (GameSegment(0, 3600, game),)
            path.write_bytes(vod_export.build_vod_export(meta, comments, now=now, clips=(), games=parts).payload)
            ingest.import_export(store, path, tmp_path / "imported", now)
        yield Page(
            store, pagekit.SCHEME, tmp_path / "models", imported_dir=tmp_path / "imported",
            clock=lambda: now, review_ids=frozenset(),
        )
    finally:
        store.close()


def _facts(page, detail="peak", *, time="last_stream", **notes):
    q = query.blank() | {"intent": "games", "time": time, "channel": ["fakechan01"]}
    return ask.run(page, q, notes={"game_question": True, "game_detail": detail, **notes})


@pytest.mark.parametrize("sid, label, peak, at", [
    (RECENT, "Orbit Rally", 40, "18:00"),
    (OLDER, "Paper Harbor", 45, "35:00"),
    (UNKNOWN, "game history is missing", 50, "2:00"),
])
def test_peak_and_category_are_independent_local_facts(page, sid, label, peak, at):
    _, aid = ask.submit(page, QUESTION, stream_id=sid, stream_time=True)
    asked = ask.one(page, aid)
    assert asked.pending is None
    answer = asked.answer
    assert label in answer.line_text and "Castle Cove" not in answer.line_text
    assert f"{peak} chatters in 10 seconds" in answer.line_text and at in answer.line_text
    assert answer.reach["stream_id"] == sid
    assert answer.category_summary["partial"] == (sid == UNKNOWN)
    assert label not in json.dumps(page.store.ask(aid, page.now()))
    with page.store.transaction() as conn:
        conn.execute("INSERT INTO stream_activity_expired (stream_id) VALUES (?)", [sid])
    expired = ask.one(page, aid).answer
    assert "game history is missing" in expired.line_text and "peak" in expired.line_text
    assert f"{peak} chatters" not in expired.line_text and not expired.category_summary["known"]


def test_range_only_considers_complete_intervals_in_the_selection(page):
    part = _facts(page, stream_id=RECENT, span=[600, 1085])
    assert "Orbit Rally" in part.line_text and "the picked part" in part.line_text
    assert "7 chatters in 10 seconds" in part.line_text and "10:00" in part.line_text
    assert "40 chatters" not in part.line_text
    assert part.reach["time"] == "range" and part.reach["to_s"] == 1085
    short = _facts(page, stream_id=RECENT, span=[1080, 1085])
    assert "40 chatters" not in short.line_text and "peak" in short.line_text


def test_history_peak_and_labels_share_the_same_recordings(page):
    week = _facts(page, time="7d", stream_id=RECENT)
    assert week.scope_n == week.total == 2
    assert "45 chatters" in week.line_text and "35:00" in week.line_text
    assert "50 chatters" not in week.line_text
    all_streams = _facts(page, time="all")
    assert "2 of 3" in all_streams.line_text
    assert "50 chatters" in all_streams.line_text and "2:00" in all_streams.line_text
    # The older recording still has windows in the last week, but its peak now falls outside it.
    page.clock = lambda: pagekit.NOW + timedelta(days=3, seconds=2110)
    edge = _facts(page, time="7d")
    assert edge.scope_n == 2 and "40 chatters" in edge.line_text and "45 chatters" not in edge.line_text


def test_unknown_bins_are_distinct_from_measured_silence(page):
    with page.store.transaction() as conn:
        conn.execute("UPDATE stream_activity SET counts_json = ? WHERE stream_id = ?", [json.dumps([None] * 360), RECENT])
    gap = _facts(page)
    assert "Orbit Rally" in gap.line_text and "peak" in gap.line_text and "0 chatters" not in gap.line_text
    with page.store.transaction() as conn:
        conn.execute("UPDATE stream_activity SET counts_json = ? WHERE stream_id = ?", [json.dumps([0] * 360), RECENT])
    quiet = _facts(page)
    # no peak time is named (the only 0:00 is where the game part starts)
    assert "0 chatters, so there was no chat peak" in quiet.line_text and "peak came at" not in quiet.line_text


def test_a_slow_peak_lookup_preserves_the_local_category(page, monkeypatch):
    one = sql.ReadOnly.one

    def bounded(self, stmt, args):
        if "counts_json" in stmt:
            raise sql.TooSlow()
        return one(self, stmt, args)

    monkeypatch.setattr(sql.ReadOnly, "one", bounded)
    answer = _facts(page)
    assert "Orbit Rally" in answer.line_text and "peak lookup timed out" in answer.line_text
    assert "40 chatters" not in answer.line_text


@pytest.mark.parametrize("question, said", [
    ("How long did they play Paper Harbor?", "Twitch listed Paper Harbor for 1:00:00"),
    ("Did they play more than one game during this VOD?", "No, Twitch listed only Paper Harbor"),
])
def test_game_parts_give_play_time_and_switches(page, question, said):
    # Codex's single category could not say either; the game parts Twitch records can
    _, aid = ask.submit(page, question, stream_id=OLDER)
    asked = ask.one(page, aid)
    assert asked.pending is None
    line = asked.answer.line_text
    assert said in line and "Orbit Rally" not in line and "Castle Cove" not in line
