"""Category lookups use the requested recording and never guess a missing channel."""

import pytest

import pagekit
from chatbrain import ask
from chatbrain.ask import games, keywords, query


@pytest.mark.parametrize("question,detail", [
    ("What was the name of the game?", "category"),
    ("Which category did this VOD have?", "category"),
    ("What were all the Twitch categories on the broadcast?", "category"),
    ("What Twitch game was listed during this VOD?", "category"),
    ("How many distinct Twitch games did we play?", "game_count"),
    ("When did I change Twitch categories?", "switch_times"),
    ("How much time in each Twitch category?", "duration"),
    ("What did they open this broadcast with, game-wise?", "point"),
    ("Game wise, what did she finish on?", "point"),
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
    "Which Twitch games did the viewers want?", "What is the Twitch game plan?",
    "Which Twitch category did she mention?", "What did we play on Twitch chat?",
    "What did we end on, music-wise?", "What was his recommendation game-wise?",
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


@pytest.mark.parametrize("text", [
    "How long did we play each game?", "What games did we play and for how long?",
    "How much time in each game?", "How long was each game?",
])
def test_time_played_is_only_the_overlap_with_the_picked_part(world, text):
    pagekit.store_games(world.store, world.new, ((0, 600, "First"), (600, 900, "Second"), (1500, 300, "First")))
    _, a = _ask(world, text, stream_id=world.new, span=(570, 1510))
    assert a.line_text == "Twitch listed Second for 15:00, First for 0:40 during the picked part (9:30–25:10)."


@pytest.mark.parametrize("words, start, end, expected", [
    ("from 9:00 to 11:00", 540, 660, ["First", "Second"]),
    ("between 10:00 and 25:00", 600, 1500, ["Second"]),
    ("before 10:00", 0, 600, ["First"]),
    ("after 0:25:00", 1500, None, ["Third"]),
    ("10:00–25:01", 600, 1501, ["Second", "Third"]),
])
def test_game_questions_with_offsets_are_half_open_ranges(world, words, start, end, expected):
    pagekit.store_games(world.store, world.new, ((0, 600, "First"), (600, 900, "Second"), (1500, 200, "Third")))
    _, a = _ask(world, f"What games did we play {words}?", stream_id=world.new)
    assert [g["name"] for g in a.category_summary["games"]] == expected
    assert a.reach["from_s"] == start and a.reach["time"] == "range"
    if end is not None:
        assert a.reach["to_s"] == end
    assert " at " not in a.line_text


def test_picked_part_wins_over_a_typed_interval(world):
    pagekit.store_games(world.store, world.new, ((0, 600, "First"), (600, 900, "Second")))
    _, a = _ask(world, "What games did we play between 1:00 and 4:00?", stream_id=world.new, span=(620, 900))
    assert "First" not in a.line_text and "Second" in a.line_text
    assert a.reach["from_s"] == 620 and a.reach["to_s"] == 900


@pytest.mark.parametrize("period", [
    "on Tuesday", "on Dec 1", "on 2026-11-14", "last month", "in the last 2 months",
    "between 22:00 and 20:00", "after the break", "at 25:00 and 30:00",
])
def test_games_never_substitute_the_latest_stream_or_one_instant_for_an_unsupported_period(world, period):
    _, a = _ask(world, f"What games did we play {period}?", stream_id=world.new)
    assert not a.total and all(label not in a.line_text for label in world.names.values())
    assert "Choose" in a.line_text or "range" in a.line_text


def test_missing_chapters_at_open_and_close_never_become_a_first_or_last_game(world):
    pagekit.store_games(world.store, world.new, ((120, 600, "First"), (820, 800, "Last")))
    for q in ("Which game did we start with?", "Which game did we end with?"):
        _, a = _ask(world, q, stream_id=world.new)
        assert not a.total and "no game" in a.line_text


def test_switch_time_and_distinct_game_count_across_return_visits(world):
    pagekit.store_games(world.store, world.new, ((0, 600, "First"), (600, 900, "Second"), (1500, 300, "First")))
    _, a = _ask(world, "When did we switch games?", stream_id=world.new)
    assert a.line_text == "The category changed to Second at 10:00 and back to First at 25:00."
    _, a = _ask(world, "How many different games did we play?", stream_id=world.new)
    assert a.line_text == "Twitch listed 2 different games on fakechan01's stream (First and Second)."
    assert a.total == 2


@pytest.mark.parametrize("text,limit", [
    ("What were we playing when chat laughed?", None),
    ("Which game got the biggest reaction?", 1),
    ("Which games had the loudest reactions?", None),
    ("which games had the funniest moments", None),
    ("games with the funniest moments", None),
    ("funniest moments and their games", None),
])
def test_game_questions_about_reactions_preserve_the_requested_number(world, text, limit):
    pagekit.truth_labels(world)
    _, a = _ask(world, text, stream_id=world.new, show_moment_games=True)
    assert a.game_hits and world.names[world.new] in a.line_text
    if limit:
        assert len(a.game_hits) == limit


@pytest.mark.parametrize("words, start, end", [
    ("in the first 12 minutes", 0, 720),
    ("for the opening ten minutes", 0, 600),
    ("in the final five minutes", 28440, 28740),
    ("for the last 45 seconds", 28695, 28740),
    ("in the last hour", 25140, 28740),
])
def test_relative_offsets_use_this_recordings_actual_length(world, words, start, end):
    _, a = _ask(world, "Which games did we play " + words + "?", stream_id=world.new)
    assert a.reach["time"] == "range"
    assert (a.reach["from_s"], a.reach["to_s"]) == (start, end)
    assert "Orbit Rally" in a.line_text and "Paper Harbor" not in a.line_text


@pytest.mark.parametrize("digits, words, start, end", [
    ("Which games did we play in the first 2 hours?", "Which games did we play in the first two hours?", 0, 7200),
    ("What game was on at 2 hours in?", "What game was on at two hours in?", 7200, 7201),
])
def test_hours_in_digits_reach_the_same_part_as_hours_in_words(world, digits, words, start, end):
    for question in (digits, words):
        _, a = _ask(world, question, stream_id=world.new)
        assert (a.reach["from_s"], a.reach["to_s"]) == (start, end), question
        assert "Orbit Rally" in a.line_text and "Choose" not in a.line_text


def test_a_day_of_hours_is_still_a_period_not_a_part_of_the_recording(world):
    _, a = _ask(world, "Which games did we play in the last 48 hours?", stream_id=world.new)
    assert not a.total and "Orbit Rally" not in a.line_text


def test_a_one_second_studio_point_and_a_typed_point_say_the_same_thing(world):
    pagekit.store_games(world.store, world.new, ((0, 600, "First"), (600, 900, "Second")))
    q = "What game was played at 10:00?"
    _, typed = _ask(world, q, stream_id=world.new)
    _, selected = _ask(world, q, stream_id=world.new, span=(600, 601))
    assert selected.line_text == typed.line_text == "Twitch listed Second at 10:00 on fakechan01's stream (10:00–25:00)."
    _, none = _ask(world, q, stream_id=world.new, span=(1800, 1801))
    assert none.line_text == "Twitch lists no game at 30:00 on fakechan01's stream."


def test_asked_times_show_the_overlap_with_each_game(world):
    pagekit.store_games(world.store, world.new, ((0, 600, "First"), (600, 900, "Second")))
    _, a = _ask(world, "Which games did we play?", stream_id=world.new, span=(585, 641))
    assert a.line_text == "Twitch listed First (9:45–10:00), then Second (10:00–10:41) during the picked part."
    _, a = _ask(world, "Which games did we play?", stream_id=world.new, span=(1430, 1780))
    assert a.line_text == "Twitch listed Second (23:50–25:00) during the picked part."


@pytest.mark.parametrize("question", [
    "What time did they switch games?", "At what time did the streamer change categories?",
    "What times did I change games?", "When did the game change?",
])
def test_time_of_switch_asks_for_a_timestamp(world, question):
    pagekit.store_games(world.store, world.new, ((0, 423, "First"), (423, 600, "Second")))
    _, a = _ask(world, question, stream_id=world.new)
    assert a.line_text == "The category changed to Second at 7:03."


@pytest.mark.parametrize("question", [
    "Which game did I win?", "What games did the streamer lose?", "Which games did fakechan01 win?",
    "Did we win that game?", "Which game did they beat?",
])
def test_game_results_are_not_twitch_categories(world, question):
    _, a = _ask(world, question, stream_id=world.new)
    assert a.query["intent"] == "cant_answer" and a.query["reason"] == "on_stream"
    assert "game result" in a.line_text
    assert all(name not in a.line_text for name in world.names.values())


@pytest.mark.parametrize("question", [
    "Which games did we not play?", "What game did I skip?", "What categories are missing?",
    "Which games didn't they stream?", "Which games did I lose?",
])
def test_recording_history_does_not_establish_absence_or_game_outcome(question):
    from chatbrain.ask import keywords

    assert keywords.games_question(question) is None


@pytest.mark.parametrize("words,start,end,names", [
    ("two minutes before 10:30", 510, 511, ["First"]),
    ("15 seconds after 9:45", 600, 601, ["Second"]),
    ("during the 45 seconds before 10:15", 570, 615, ["First", "Second"]),
    ("in the two minutes after 10:30", 630, 750, ["Second"]),
])
def test_time_relative_to_a_clock_distinguishes_a_point_from_a_range(world, words, start, end, names):
    pagekit.store_games(world.store, world.new, ((0, 600, "First"), (600, 900, "Second")))
    _, a = _ask(world, "Which game did we play " + words + "?", stream_id=world.new)
    assert (a.reach["from_s"], a.reach["to_s"]) == (start, end)
    assert [game["name"] for game in a.category_summary["games"]] == names


def test_time_before_the_start_is_not_the_end_of_the_stream(world):
    _, a = _ask(world, "What game was played 45 seconds before 0:40?", stream_id=world.new)
    assert not a.total and "time range" in a.line_text


def test_same_game_with_different_capitalization_is_one_title_and_duration(world):
    pagekit.store_games(world.store, world.new, ((0, 600, "First"), (600, 900, "Second"), (1500, 300, "FIRST")))
    for question in ("How many different games did we play?", "List all the games played.", "How long in each game?"):
        _, answer = _ask(world, question, stream_id=world.new)
        assert answer.total == 2
    assert answer.line_text == "Twitch listed First for 15:00, Second for 15:00 on fakechan01's stream."
    _, switches = _ask(world, "When did we change game?", stream_id=world.new)
    assert switches.line_text == "The category changed to Second at 10:00 and back to First at 25:00."


def test_disjoint_categories_do_not_prove_a_switch_at_a_specific_time(world):
    pagekit.store_games(world.store, world.new, ((0, 600, "Day"), (700, 900, "Night")))
    _, answer = _ask(world, "Did we switch games?", stream_id=world.new)
    assert answer.line_text == "Twitch listed Day (0:00–10:00), then Night (11:40–26:40), with a gap in the history."


def test_singular_game_at_a_selected_moment_uses_its_anchor_but_plural_keeps_the_overlap(world):
    wid = world.new_moments[0]
    win = world.page.window(wid)
    mid = int((win.anchor - world.page.counts(world.new, world.page.now())[1].started_at).total_seconds())
    assert mid > 0
    pagekit.store_games(world.store, world.new, ((0, mid, "Fog City"), (mid, 900, "Tea Shop")))
    _, point = _ask(world, "Which category was listed at this Moment?", window_id=wid)
    assert "Tea Shop" in point.line_text and "Fog City" not in point.line_text
    assert (point.reach["from_s"], point.reach["to_s"]) == (mid, mid+1)
    _, both = _ask(world, "Which games were played during this Moment?", window_id=wid)
    assert "Fog City" in both.line_text and "Tea Shop" in both.line_text


def test_natural_elapsed_time_looks_up_a_point_without_filling_a_gap(world):
    pagekit.store_games(world.store, world.new, ((0, 600, "Fog City"), (600, 240, "Tea Shop"), (1080, 1200, "Fog City")))
    for question, start, title in [
        ("What game were they playing ten minutes in?", 600, "Tea Shop"),
        ("What game was on at about 11 minutes?", 660, "Tea Shop"),
        ("Which category was listed around 15 minutes into this stream?", 900, None),
        ("What did they play 18 minutes into this VOD?", 1080, "Fog City"),
    ]:
        _, answer = _ask(world, question, stream_id=world.new)
        assert (answer.reach["from_s"], answer.reach["to_s"]) == (start, start + 1)
        if title:
            assert [row["name"] for row in answer.category_summary["games"]] == [title]
        else:
            assert "Twitch lists no game" in answer.line_text
    _, picked = _ask(world, "Which category was listed around 15 minutes in?", stream_id=world.new, span=(653, 666))
    assert "Tea Shop" in picked.line_text and picked.reach["from_s"] == 653


def test_chapter_count_never_claims_an_exact_switch_across_a_hole(world):
    pagekit.store_games(world.store, world.new, (
        (0, 420, "Tea Shop"), (420, 400, "Fog City"), (820, 70, "TEA SHOP"), (1010, 360, "Moon Garden"),
    ))
    for q in ("How many times did we change games?", "How many game switches were listed?",
              "How many changes were there in the category timeline?"):
        _, answer = _ask(world, q, stream_id=world.new)
        assert answer.line_text == (
            "Twitch listed 3 changes across 3 games (Tea Shop, Fog City, Tea Shop, Moon Garden), "
            "but a gap hides the exact time of 1 change."
        )
    _, story = _ask(world, "Give me a game timeline with times.", stream_id=world.new)
    assert "Tea Shop (0:00–7:00)" in story.line_text and "Moon Garden (16:50–22:50)" in story.line_text
    assert "gap" in story.line_text


def test_switch_count_joins_consecutive_equal_names(world):
    pagekit.store_games(world.store, world.new, ((0, 420, "Tea Shop"), (420, 80, "Tea Shop"), (500, 300, "Fog City")))
    _, a = _ask(world, "How often did I switch categories?", stream_id=world.new)
    assert a.line_text == "Twitch listed 1 change across 2 games (Tea Shop, Fog City)."
    _, b = _ask(world, "How many times did I change games?", stream_id=world.old)
    assert b.line_text == "Twitch listed only Paper Harbor, with no category changes."


def test_timing_categories_clips_to_the_selection_and_combines_returns(world):
    pagekit.store_games(world.store, world.new, (
        (60, 120, "Mint & Ice"), (180, 160, "Bells"), (400, 210, "MINT & ICE"),
    ))
    for question, expected in [
        ("How long was Mint & Ice listed?", "Mint & Ice for 5:30"),
        ("How much longer was the second Mint & Ice stretch than the first?", "1:30 longer"),
        ("How much of the stream has no category?", "2:00 with no category"),
        ("How much has a game category recorded?", "8:10 of 10:10"),
        ("Which category had the most total time?", "Mint & Ice for 5:30"),
    ]:
        _, a = _ask(world, question, stream_id=world.new, span=(0, 610))
        assert expected in a.line_text, a.line_text
    _, a = _ask(world, "How much time did Mint & Ice get?", stream_id=world.new, span=(140, 410))
    assert "Mint & Ice for 0:50" in a.line_text
    _, a = _ask(world, "How long was Bells listed?", stream_id=world.new, span=(141, 171))
    assert "didn’t list Bells" in a.line_text
    for text in ("How long did chat talk about Bells?", "How many minutes was Bells played last week?"):
        assert games.timing_request(text, world.page.counts(world.new, world.page.now())[1].games) is None


def test_title_membership_never_infers_a_game_from_the_question(world):
    pagekit.store_games(world.store, world.new, ((4, 81, "Blue Ski"), (85, 91, "Puzzle & Co."), (178, 27, "Blue Ski")))
    _, yes = _ask(world, "Was puzzle & co. ever listed as the game here?", stream_id=world.new)
    assert yes.line_text.startswith("Yes, Twitch listed Puzzle & Co.")
    _, no = _ask(world, "Was Glue Town recorded as a category during this stream?", stream_id=world.new)
    assert no.line_text.startswith("No,") and "Glue Town" not in no.line_text
    _, short = _ask(world, "Was Blue Ski listed as the game?", stream_id=world.new, span=(85, 119))
    assert short.line_text.startswith("No,")
    _, ordered = _ask(world, "List the titles in order, even repeated games.", stream_id=world.new)
    assert ordered.line_text.count("Blue Ski") == 2 and "Puzzle & Co." in ordered.line_text
    assert "gap" in ordered.line_text
    assert games.game_intent("Was chat listed as the game?") is None


def test_relative_day_uses_the_displayed_calendar_and_requires_one_stream(world):
    from types import SimpleNamespace

    streams = world.page.streams(world.page.now())
    dates = {s.stream_id: s.start.astimezone().date() for s in streams}
    difference = (dates[world.new] - dates[world.old]).days
    assert difference > 0
    q = f"What game was listed in the recording from {difference} days earlier?"
    _, a = _ask(world, q, stream_id=world.new)
    assert a.reach["stream_id"] == world.old and "Paper Harbor" in a.line_text
    _, none = _ask(world, q, stream_id=world.old)
    assert "single recording" in none.line_text and "Paper Harbor" not in none.line_text
    old = next(s for s in streams if s.stream_id == world.old)
    duplicate = SimpleNamespace(start=old.start, stream_id="synthetic-other", channel=old.channel)
    assert games.recording_on_day([*streams, duplicate], world.new, games.RECORDING_DAY.search(q), world.page.now()) is None
