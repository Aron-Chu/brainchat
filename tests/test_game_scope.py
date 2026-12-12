"""Category lookups use the requested recording and never guess a missing channel."""

import pytest

import pagekit
from chatbrain import ask
from chatbrain.ask import games, keywords, query


@pytest.mark.parametrize("question,detail", [
    ("What was the name of the game?", "category"),
    ("Which category did this VOD have?", "category"),
    ("List all the games played in the last week.", "category"),
    ("Name every game played on this VOD.", "category"),
    ("Tell me the games they streamed.", "category"),
    ("What games have they played on all their streams?", "category"),
    ("Which game did she start with?", "point"),
    ("What were they playing at the end of this VOD?", "point"),
    ("What game was played the longest?", "duration"),
    ("How long was Orbit Rally played?", "duration"),
    ("Did they switch to a different game?", "multiple"),
    ("What was she playing when chat was busiest?", "peak"),
    ("What games did they play and when was chat most active?", "peak"),
])
def test_recording_phrases(question, detail):
    assert games.game_intent(question) == detail
    assert keywords.parse(question, pagekit.SCHEME, query.Held()).game_question


@pytest.mark.parametrize("question", [
    "What did she play on the drums?", "Which game did they play that viewers hated?",
    "What was he playing on the violin?", "What did they play on Spotify?",
    "Find 'what game was she playing?'", "What game did people suggest?",
    "What did they play and how did everyone react?", "What was the game plan?",
])
def test_other_subjects_do_not_trigger_a_category_lookup(question):
    assert not games.is_game_question(question)


@pytest.fixture
def world(tmp_path):
    w = pagekit.build_world(tmp_path)
    try:
        w.page = pagekit.client(w).app.state.page
        # classic mode: every games question is read from the game parts, no model step
        w.names = {w.old: "Paper Harbor", w.new: "Orbit Rally"}
        for sid, name in w.names.items():
            pagekit.store_games(w.store, sid, name)
        yield w
    finally:
        w.store.close()


def _ask(w, question, **options):
    thread, aid = ask.submit(w.page, question, stream_time=True, **options)
    asked = ask.one(w.page, aid)
    assert asked.pending is None
    return thread, asked.answer


def test_latest_and_selected_are_distinct_even_with_a_moment(world):
    for options in ({"stream_id": world.old}, {"window_id": world.old_moments[0]},
                    {"stream_id": world.old, "span": (0, 90)}):
        thread, a = _ask(world, "Which game did they play in their latest VOD?", **options)
        assert a.reach["stream_id"] == world.new and a.reach["time"] == "last_stream"
        assert world.names[world.new] in a.line_text and world.names[world.old] not in a.line_text
        _, selected = _ask(world, "Just this stream?", thread_id=thread)
        assert selected.reach["stream_id"] == world.old
        _, recent = _ask(world, "And the most recent broadcast?", thread_id=thread)
        assert recent.reach["stream_id"] == world.new


def test_stream_determiners_are_not_channel_names(world):
    for question in ("What category was this stream in?", "What game was that stream?",
                     "What game was the stream on?", "What game was being played?"):
        _, a = _ask(world, question, stream_id=world.old)
        assert world.names[world.old] in a.line_text and a.reach["stream_id"] == world.old


@pytest.mark.parametrize("period,expected", [
    ("7d", "7d"), ("14d", "14d"), ("fourteen days", "14d"), ("two weeks", "14d"),
    ("seven days", "7d"), ("24h", "24h"), ("week", "7d"),
])
def test_game_history_period_matches_followup(period, expected):
    previous = query.blank() | {"channel": ["fakechan01"]}
    held = query.Held(("fakechan01", "fakechan02"))
    initial = keywords.parse(f"What games did they play over the past {period}?", pagekit.SCHEME, held)
    follow = keywords.parse(f"And for fakechan02 over the past {period}?", pagekit.SCHEME, held,
                            previous=previous, previous_game=True)
    assert initial.game_question and follow.game_question
    assert initial.query["time"] == follow.query["time"] == expected
    assert follow.query["channel"] == ["fakechan02"]


def test_history_inventory_and_point_do_not_invent_precision(world):
    for scope in ("all his streams", "every saved VOD", "both recordings"):
        _, a = _ask(world, f"What games did he play across {scope}?", stream_id=world.old)
        assert a.scope_n == 2 and a.reach["time"] == "all"
    _, a = _ask(world, "Which game did she start with?", stream_id=world.old)
    assert world.names[world.old] in a.line_text and "at its start" in a.line_text


def test_unknown_channel_or_unsupported_period_never_returns_an_unrelated_category(world):
    for q in ("What did @fakechan99 play?", "Which games did fakechan99 play?",
              "What did they play on fakechan99's stream?", "What did they play in the last 30 days?",
              "What games did they play over the last two streams?", "What games did they play in the last 30d?"):
        _, a = _ask(world, q, stream_id=world.old)
        assert not a.total and all(label not in a.line_text for label in world.names.values())
        assert a.reach["stream_id"] is None and not a.reach["channels"]


def test_explicit_channel_beats_a_different_selected_moment_and_emote_name(world):
    with world.store.transaction() as conn:
        conn.execute("UPDATE windows SET channel='fakechan02' WHERE stream_id=?", [world.new])
        conn.execute("UPDATE stream_activity SET channel='fakechan02' WHERE stream_id=?", [world.new])
    for q in ("What was played on fakechan02's last stream?", "Which game did @fakechan02 play?",
              "What game was played on fakechan02’s VOD?"):
        _, a = _ask(world, q, window_id=world.old_moments[0])
        assert a.reach["channels"] == ["fakechan02"] and a.reach["stream_id"] == world.new
        assert world.names[world.new] in a.line_text and world.names[world.old] not in a.line_text
    held = query.Held(("fakechan02",), {"fakechan02": (("fakechan01", "fake-fakechan02"),)})
    parsed = keywords.parse("Which game did @fakechan02 play?", pagekit.SCHEME, held)
    assert parsed.query["channel"] == ["fakechan02"]


def test_most_recent_is_not_a_week_and_pairs_are_explicit(world):
    _, a = _ask(world, "What did she play most recently?", stream_id=world.old)
    assert a.reach["stream_id"] == world.new
    assert world.names[world.old] not in a.line_text
    _, b = _ask(world, "What games did they play across these two streams?", stream_id=world.new)
    assert all(name in b.line_text for name in world.names.values())
    _, c = _ask(world, "Give me the games played over the past week", stream_id=world.new)
    assert c.reach["time"] == "7d"


def test_previous_recording_is_resolved_before_category_lookup(world):
    _, a = _ask(world, "Which game was on the previous stream?", stream_id=world.new)
    assert a.reach["stream_id"] == world.old
    assert world.names[world.old] in a.line_text and world.names[world.new] not in a.line_text
    _, b = _ask(world, "Which game was on the previous stream?", stream_id=world.old)
    assert "earlier saved" in b.line_text
    assert not any(name in b.line_text for name in world.names.values())


@pytest.mark.parametrize("text, expected", [
    ("Show me the game the streamer was playing yesterday", "category"),
    ("Which category Twitch listed for the newest VOD?", "category"),
    ("Which category did Twitch show for this stream?", "category"),
    ("Which category did viewers want Twitch to show?", None),
    ("Broadcast category please", "category"),
    ("Which game was shown for this VOD?", "category"),
    ("Can I have a list of games streamed?", "category"),
    ("Tell me which game that was", "category"),
    ("Find chat mentions of this VOD category", None),
    ("Which game was shown in the clip?", None),
    ("What she was playing during this VOD?", "category"),
    ("Game for that broadcast?", "category"),
    ("Which game did he open the stream with?", "point"),
    ("List the game and when chat was busiest in this recording", "peak"),
    ("Name the game and tell me what time chat peaked", "peak"),
    ("Did the game switch midway?", "multiple"),
    ("Tell me what they were playing on guitar", None),
    ("Which game did chat recommend?", None),
    ("Game plan for this recording?", None),
    ("What were the chances they played well?", None),
])
def test_short_and_indirect_game_requests(text, expected):
    assert games.game_intent(text) == expected


def test_recorded_library_includes_older_categories(world):
    _, answer = _ask(world, "What games has the channel played across all recorded streams?", stream_id=world.new)
    assert all(name in answer.line_text for name in world.names.values())
