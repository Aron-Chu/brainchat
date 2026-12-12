"""The games Twitch lists for each stream (its game parts), made-up channels and chat only.

The games themselves travel as export /5 ``games`` (tests/test_games.py); here they are stored as
``fill-games`` stores them."""

import json
from dataclasses import replace
from datetime import timedelta

import pytest

import pagekit
from chatbrain import ask, ingest
from chatbrain.ask import games
from chatbrain.export_format import dump_export

OLD_GAME, NEW_GAME = "Paper Harbor", "Orbit Rally"


@pytest.fixture
def world(tmp_path):
    w = pagekit.build_world(tmp_path)
    try:
        w.page = pagekit.client(w).app.state.page
        pagekit.store_games(w.store, w.old, OLD_GAME)
        pagekit.store_games(w.store, w.new, NEW_GAME)
        w.new_game, w.old_game = NEW_GAME, OLD_GAME
        yield w
    finally:
        w.store.close()


def _ask(world, question="What games did they play?", **kw):
    _, ask_id = ask.submit(world.page, question, **kw)
    return ask.one(world.page, ask_id)


def test_selected_stream_and_moment_stay_on_their_own_vod(world):
    latest = _ask(world).answer
    assert world.new_game in latest.line_text and world.old_game not in latest.line_text
    assert latest.total == 1 and "Twitch lists 1 game" in latest.line_text and not latest.ids
    assert latest.reach["time"] == "last_stream" and latest.reach["stream_id"] == world.new
    older = _ask(world, stream_id=world.old, stream_time=True).answer
    assert world.old_game in older.line_text and world.new_game not in older.line_text
    assert "fakechan01" in older.line_text
    assert older.category_summary == {
        "games": [{"name": world.old_game, "streams": 1}], "streams": 1, "known": 1, "partial": False,
    }
    assert older.reach == {
        "channels": ["fakechan01"], "time": "stream", "stream_id": world.old, "from_s": None, "to_s": None,
    }
    for options in ({"window_id": world.old_moments[0]}, {"stream_id": world.old, "span": (0, 90)}):
        at = _ask(world, "What game was she playing?", **options).answer
        assert world.old_game in at.line_text and world.new_game not in at.line_text
        assert at.line_text.startswith(("Twitch had this Moment", "Twitch had the picked part"))
        assert at.reach["stream_id"] == world.old and at.reach["time"] == "range"


def test_category_count_distinguishes_distinct_labels_from_streams(world):
    question = "How many different games did they play across all streams?"
    assert "2 games" in _ask(world, question).answer.line_text
    pagekit.store_games(world.store, world.old, world.new_game)
    counted = _ask(world, question).answer
    assert "1 game" in counted.line_text and "(2 streams)" in counted.line_text and "2 of 2" in counted.line_text


def test_title_tags_are_not_game_evidence_and_partial_coverage_is_visible(world):
    old = world.page.activity(world.old, pagekit.NOW)
    pagekit.store_activity(world.store, replace(old, games=None, title="[Decoy Game] made-up title"))
    missing = _ask(world, stream_id=world.old).answer
    assert "no games stored" in missing.line_text and "Decoy Game" not in missing.line_text
    counted = _ask(world, "Which games did they play across all streams?", stream_id=world.old).answer
    assert counted.total == 1 and counted.scope_n == 2
    assert world.new_game in counted.line_text and "1 of 2" in counted.line_text
    assert counted.reach["time"] == "all" and counted.reach["stream_id"] is None
    assert counted.category_summary["partial"] is True
    assert "Decoy Game" not in counted.line_text


def test_inventory_question_reads_all_saved_streams_and_time_words_narrow_it(world):
    a = _ask(world, "What streams and games are stored for fakechan01?").answer
    assert a.scope_n == 2 and a.reach["time"] == "all"
    assert world.new_game in a.line_text and world.old_game in a.line_text
    today = _ask(world, "What games did they play today?", stream_id=world.old).answer
    assert today.scope_n == 0 and today.reach["time"] == "24h"
    assert world.new_game not in today.line_text and world.old_game not in today.line_text


def test_categories_count_once_per_stream_and_filter_by_time_channel_and_expiry(world):
    pagekit.store_games(world.store, world.old, world.new_game.lower())
    now = pagekit.NOW
    rows = games.game_counts(world.page, now, channels=["fakechan01"])
    assert rows == {"streams": 2, "known": 2, "games": [{"name": world.new_game, "streams": 2}], "partial": False}
    assert games.game_counts(world.page, now, channels=["fakechan02"])["streams"] == 0
    assert games.game_counts(world.page, now, time="24h")["streams"] == 0
    assert games.game_counts(world.page, now, time="last_stream")["streams"] == 1
    unknown = {"streams": 2, "known": 0, "games": [], "partial": True}
    assert games.game_counts(world.page, now + timedelta(days=90)) == unknown
    with world.store.transaction() as conn:
        conn.execute("INSERT INTO stream_activity_expired (stream_id) VALUES (?)", (world.new,))
    assert games.game_counts(world.page, now, stream_id=world.new) == unknown | {"streams": 1}


def test_category_summary_caps_names_but_keeps_totals_and_channel_selection(world):
    # New streams on another channel with only ordinary windows.
    source = next(w for w in world.export.windows if w.stream_id == world.new)
    activity = world.page.activity(world.new, pagekit.NOW)
    windows, streams = [], []
    for i in range(6):
        stream_id = f"fake-extra-{i}"
        windows.append(replace(source, stream_id=stream_id, channel="fakechan02", anchor_kind="ordinary",
                               window_id=f"fake-win-{i}"))
        streams.append(replace(activity, stream_id=stream_id, channel="fakechan02", games=None))
    path = world.tmp / "other.json"
    path.write_bytes(dump_export(replace(world.export, streams=tuple(streams), windows=tuple(windows))))
    ingest.import_export(world.store, path, world.tmp / "imported", pagekit.NOW)
    for i in range(6):
        pagekit.store_games(world.store, f"fake-extra-{i}", f"Game {i}")
    a = _ask(world, "Which games did fakechan02 play across all streams?", stream_id=world.new).answer
    assert a.category_summary == {
        "streams": 6, "known": 6, "partial": True,
        "games": [{"name": f"Game {i}", "streams": 1} for i in range(5)],
    }
    assert a.reach["channels"] == ["fakechan02"] and a.reach["time"] == "all"
    assert "1 more" in a.line_text and world.new_game not in a.line_text


def test_old_thread_rechecks_metadata_and_never_stores_a_game_as_a_model_answer(world):
    asked = _ask(world, "What game was she playing at 0:03:10?", stream_id=world.new, stream_time=True)
    assert asked.pending is None and "at 3:10" in asked.answer.line_text
    assert world.new_game in asked.answer.line_text
    assert world.new_game not in json.dumps(world.store.ask(asked.id, pagekit.NOW))
    pagekit.store_games(world.store, world.new, "Just Chatting")
    assert "Just Chatting" in ask.one(world.page, asked.id).answer.line_text


@pytest.mark.parametrize("text", [
    "What games did they play?", "What game is this?", "What was the streamer playing?",
    "Which games did fakechan01 play last week?", "List games played across all streams",
    "What streams and games are stored for fakechan01?", "What game was the streamer playing during this stream?",
    "What games have they been playing lately?", "Which game was being played?", "What's that game?",
    "What category was this stream in?", "What games were played?", "What did she play?",
])
def test_direct_game_questions(text):
    assert games.is_game_question(text)


@pytest.mark.parametrize("text", [
    "When did chat say what game is this?", "What games did chat mention?", "Did chat like the game?",
    "What games did he ask about?", 'Find "what games did they play?"', "What music did she play?",
    "What games did they play that chat loved?", "What happened at the end of the game?",
])
def test_other_questions_are_not_category_lookups(text):
    assert not games.is_game_question(text)
