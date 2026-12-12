"""Category routing and scope changes against generated stream metadata only."""

import json

import pytest

import pagekit
from chatbrain import ask
from chatbrain.ask import games, keywords, query


@pytest.mark.parametrize("question", [
    "What game was he on?",
    "Which games were on stream?",
    "What was she streaming?",
    "Tell me what games they played.",
    "Can you tell me everything they played on stream?",
    "What'd they play?",
    "Which video game did the broadcaster play?",
    "What was being played?",
    "Game name pls",
    "Which game was on at 00:18:00?",
    "Was that game being played at 18:00?",
    "Remind me which title the broadcaster spent this broadcast playing.",
])
def test_natural_game_question(question):
    parsed = keywords.parse(question, pagekit.SCHEME, query.Held(), stream_time=True)
    assert games.is_game_question(question) and parsed.game_question and parsed.query["intent"] == "games"
    assert parsed.query["time"] == "last_stream"


@pytest.mark.parametrize("question", [
    "Which games did chat want to see?",
    "What was the biggest moment of the game?",
    "What did she play on the piano?",
    "What music was being played?",
    "When did chat peak?",
    "What game did chat mention when chat peaked?",
    "How long did chat talk about the game?",
    "What was the stream title?",
    "What was this stream about?",
    "What was on stream?",
    "Which games did the streamer mention?",
    'Find "which game did they play and when did chat peak?"',
])
def test_keep_unrelated_requests_out_of_category_lookup(question):
    assert not games.is_game_question(question)


@pytest.mark.parametrize(("question", "period"), [
    ("Which games has this channel streamed across all VODs?", "all"),
    ("What are all the games they played across both streams?", "all"),
    ("What games has this channel been streaming lately?", "7d"),
    ("What games did fakechan01 stream last week?", "7d"),
    ("What games did fakechan01 stream over 7 days?", "7d"),
    ("Which games did fakechan01 stream over the past 14 days?", "14d"),
    ("Which games did fakechan01 stream today?", "24h"),
    ("Which games did fakechan01 stream across all saved streams?", "all"),
])
def test_explicit_game_scope_beats_the_verb_stream(question, period):
    parsed = keywords.parse(question, pagekit.SCHEME, query.Held(("fakechan01",)))
    assert parsed.game_question
    assert parsed.query["time"] == period
    if "fakechan01" in question:
        assert parsed.query["channel"] == ["fakechan01"]


@pytest.fixture
def world(tmp_path):
    w = pagekit.build_world(tmp_path)
    try:
        w.page = pagekit.client(w).app.state.page
        # classic mode: every games question is read from the game parts, no model step
        pagekit.store_games(w.store, w.old, "Paper Harbor")
        pagekit.store_games(w.store, w.new, "Orbit Rally")
        yield w
    finally:
        w.store.close()


def _local(world, question, **options):
    thread, ask_id = ask.submit(world.page, question, stream_time=True, **options)
    asked = ask.one(world.page, ask_id)
    notes = json.loads(world.store.ask(ask_id, pagekit.NOW)["query_json"])["notes"]
    assert "model" not in notes and asked.pending is None
    assert asked.answer.category_summary is not None
    return thread, asked.answer, notes


def test_game_subject_follows_only_scope_changes(world):
    thread, initial, _ = _local(world, "What games did they play?", window_id=world.old_moments[0])
    assert initial.reach["stream_id"] == world.old
    _, week, _ = _local(world, "And over the last 7 days?", thread_id=thread)
    assert week.reach["time"] == "7d" and week.reach["stream_id"] is None
    _, all_streams, _ = _local(world, "What about across all saved streams?", thread_id=thread)
    assert all_streams.reach["time"] == "all" and all_streams.scope_n == 2
    _, selected, _ = _local(world, "And just this stream?", thread_id=thread)
    assert selected.reach["stream_id"] == world.old and selected.scope_n == 1
    _, at, _ = _local(world, "And at 18:00?", thread_id=thread)
    assert at.query["at"] == "0:18:00" and "at 18:00" in at.line_text
    world.page.narrator = None
    _, next_id = ask.submit(world.page, "Only the laughing ones", thread_id=thread)
    assert ask.one(world.page, next_id).answer.category_summary is None


def test_range_overrides_graph_selection_and_new_stream_wins(world):
    thread, week, _ = _local(
        world, "What games did fakechan01 stream last week?", stream_id=world.old, span=(0, 90),
    )
    assert week.reach["time"] == "7d" and week.reach["stream_id"] is None
    _, selected, _ = _local(world, "Just this VOD?", stream_id=world.new, thread_id=thread)
    assert selected.reach["stream_id"] == world.new and selected.scope_n == 1


@pytest.mark.parametrize(("question", "detail"), [
    ("How long did they play Orbit Rally?", "duration"),
    ("How long did they play it?", "duration"),
    ("Did they play more than one game during this VOD?", "multiple"),
    ("Did she switch games?", "multiple"),
    ("Which game did they play and when did chat peak?", "peak"),
    ("When was chat busiest and what were they playing?", "peak"),
])
def test_game_limits_and_mixed_queries_are_local(world, question, detail):
    _, answer, notes = _local(world, question, stream_id=world.old)
    assert answer.reach["stream_id"] == world.old and notes["game_detail"] == detail
