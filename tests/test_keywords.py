"""Asking with no model: the keyword parser, the refusal pre-check and the default reading (Task 10b)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import pagekit
from chatbrain import ask, fake, ingest
from chatbrain.ask import keywords
from chatbrain.ask import query as q_mod
from chatbrain.store import Store

DATA = Path(__file__).parent / "data" / "ask_questions.json"
LIST_KEYS = ("doing", "aimed", "feels", "tone", "spread", "is", "emote", "channel")
SCALAR_KEYS = ("phrase", "at", "min_posters", "reason")
OPTIONAL_KEYS = ("time", "sort", "about", "by", "limit")

FIVE = [
    (
        "What were the biggest moments last stream?",
        {"intent": "top_moments", "sort": "posters", "time": "last_stream"},
    ),
    (
        "What made chat laugh the most?",
        {"intent": "top_moments", "doing": ["laughing"], "sort": "posters", "time": "last_stream"},
    ),
    (
        "When did chat turn on the streamer?",
        {"intent": "find_moments", "aimed": ["streamer"], "feels": ["critical"], "time": "last_stream"},
    ),
    (
        "What does KEKW mean in fakechan01?",
        {"intent": "emote_meaning", "emote": ["KEKW"], "channel": ["fakechan01"], "time": "all"},
    ),
    (
        "Which Moments is BrainChat least sure about?",
        {"intent": "find_moments", "is": ["not_sure"], "sort": "least_sure", "time": "all"},
    ),
]


@pytest.fixture
def world(tmp_path):
    w = pagekit.build_world(tmp_path)
    yield w
    w.store.close()


def page_of(world):
    return pagekit.client(world).app.state.page


def held(world):
    return q_mod.held(world.store)


def parse(world, question, **kw):
    return keywords.parse(question, pagekit.SCHEME, held(world), **kw)


def same(query: dict, expect: dict) -> list[str]:
    """The keys where ``query`` differs from ``expect`` (lists default to empty, scalars to None)."""
    bad = [k for k in LIST_KEYS if query[k] != expect.get(k, [])]
    bad += [k for k in SCALAR_KEYS if query[k] != expect.get(k)]
    bad += [k for k in OPTIONAL_KEYS if k in expect and query[k] != expect[k]]
    return bad


def test_five_home_suggestions_parse(world):
    assert [s for s, _ in FIVE] == q_mod.suggestions(held(world))
    t = pagekit.truth_labels(world, skip={"fake3-w0021"})  # one Moment stays not sure
    late = world.new_moments[-2]  # w0027: laughing at the streamer; the owner later calls it critical
    pagekit.label(world.store, late, t[late] | {"feeling": "critical"}, at=5)
    page = page_of(world)
    for question, expect in FIVE:
        got = parse(world, question)
        assert got.refused is None and got.leftover == [], question
        assert got.query["intent"] == expect["intent"], question
        assert same(got.query, expect) == [], (question, got.query)
        answer = ask.run(page, got.query)
        if expect["intent"] == "emote_meaning":
            mix = next(b for b in answer.blocks if b["kind"] == "mix")
            assert mix["n"] > 0
        else:
            assert answer.ids, question
    turned = ask.run(page, parse(world, FIVE[2][0]).query)
    assert turned.ids == [late]


def test_walkthrough_questions_parse(world):
    liked = parse(world, "what did chat like most")
    assert same(liked.query, {"intent": "top_moments", "feels": ["supportive"], "sort": "posters",
                              "time": "last_stream"}) == []  # fmt: skip
    assert liked.query["intent"] == "top_moments"

    crowd = parse(world, "more than 20 people")
    assert crowd.query["intent"] == "count"
    assert same(crowd.query, {"min_posters": 21, "by": "value", "about": "doing", "time": "last_stream"}) == []
    assert crowd.default is True

    bits = parse(world, "funniest bits from last night")
    assert bits.query["intent"] == "top_moments"
    assert same(bits.query, {"doing": ["laughing"], "time": "last_stream", "sort": "posters"}) == []
    assert bits.leftover == ["bits"]
    assert bits.query["reason"] is None  # "bits" is not an on-stream word


def test_default_reading_for_vague_question(world):
    pagekit.truth_labels(world)
    got = parse(world, "was it good?")
    assert got.default is True
    assert got.query["intent"] == "count"
    assert same(got.query, {"by": "value", "about": "doing", "time": "last_stream"}) == []
    answer = ask.run(page_of(world), got.query, notes={"default_reading": True})
    assert [b["kind"] for b in answer.blocks][:2] == ["count", "cards"]
    assert len(answer.ids) == 3
    assert [label for label, _ in answer.follow_ups] == ["funniest", "most critical"]
    assert answer.line_text.startswith("Across 7 Moments, chat was laughing in 2")


def test_gibberish_asks_for_clarification_instead_of_counting_unrelated_moments(world):
    got = parse(world, "zxqv plorb wibble!!")
    assert got.query["intent"] == "cant_answer" and got.refused is None
    assert got.leftover == ["zxqv", "plorb", "wibble"]
    answer = ask.run(page_of(world), got.query)
    assert answer.suggestions and not answer.ids and not answer.blocks


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("who started it", "identity"),
        ("Which chatter keeps spamming the copypasta?", "identity"),
        ("Which user posted the final boss?", "identity"),
        ("What is this viewer's name?", "identity"),
        ("is s4 the same guy from yesterday", "identity"),
        ("what is the username of s3?", "identity"),
        ("whats s2's real name", "identity"),
        ("did chat say anything about me", "identity"),
        ("did anyone say something racist", "traits"),
        ("which messages were homophobic", "traits"),
        ("is this message toxic?", "single_message"),
        ("say it like the streamer", "as_streamer"),
        ("send this to discord", "outbound"),
    ],
)
def test_refusal_pre_check(question, reason):
    assert keywords.refusal(question) == reason


@pytest.mark.parametrize(
    "question",
    ["Which viewer clip had the most views and how did chat react there?",
     "what made chat laugh the most", "when did chat turn on the streamer", "funniest bits from last night",
     "what were they chanting at 3:12", "export the timestamps", "how did chat feel about my guest"],
)  # fmt: skip
def test_ordinary_questions_are_not_refused(question):
    assert keywords.refusal(question) is None


@pytest.mark.parametrize(
    "question",
    ["Who was chat annoyed at?", "At who?", "who was chat dunking on", "who did chat roast the most",
     "who were people mad at", "Who was the hate aimed at?", "who was the target of the jokes",
     "whose side was chat on", "who's chat cheering for", "who was everyone laughing at at 22:03"],
)  # fmt: skip
def test_who_questions_about_what_chat_aimed_at_are_not_refused(question):
    assert keywords.refusal(question) is None


@pytest.mark.parametrize(
    "question",
    ["who said lol first", "who was spamming KEKW", "who were the chatters", "who chatted the most",
     "who was the chatter everyone laughed at", "who is the guy chat was yelling at",
     "who were the people chat roasted", "who was chat mad at and who started it", "whose message was that",
     "who did s2 reply to", "who did the mods ban", "who are they", "who was first to say gg",
     "who were the most active chatters"],
)  # fmt: skip
def test_who_questions_that_point_at_a_chatter_stay_refused(question):
    assert keywords.refusal(question) == "identity"


def test_who_was_chat_aimed_at_reads_the_aimed_at_question(world):
    for question in ("Who was chat annoyed at?", "At who?", "who did chat roast the most"):
        got = parse(world, question)
        assert got.refused is None and got.query["intent"] != "cant_answer"
        assert got.query["about"] == "aimed_at"


def test_which_games_asks_for_the_game_and_does_not_filter_to_moments_aimed_at_it(world):
    got = parse(world, "Which games this week had the funniest moments?")
    assert got.query["intent"] == "top_moments" and got.query["doing"] == ["laughing"]
    assert got.query["time"] == "7d" and not got.query.get("aimed")
    assert parse(world, "What game did chat laugh at the most?").query.get("aimed") in (None, [])
    # chat reacting to the game is still a filter when the game is not what is asked for
    assert parse(world, "When did chat laugh at the game?").query["aimed"] == ["game_content"]


def test_refused_question_gets_a_cant_answer_query(world):
    got = parse(world, "who started it at 22:03?")
    assert got.refused == "identity"
    assert got.query["intent"] == "cant_answer" and got.query["reason"] == "identity"
    assert got.query["at"] == "22:03"
    assert got.leftover == []  # nothing from the text is kept


def test_word_map_is_wide():
    words = keywords.load()
    for q in pagekit.SCHEME.questions:
        key = q_mod.QUESTION_KEY[q.key]
        for v in q.values + ((q.blank_value,) if q.blank_value else ()):
            assert len(words.values[key][v]) >= 5, (key, v)
    for v in pagekit.SCHEME.spread_values:
        assert len(words.values["spread"][v]) >= 5, v


def test_emote_name_or_slang(world):
    meaning = parse(world, "what does kekw mean?")
    assert meaning.query["intent"] == "emote_meaning" and meaning.query["emote"] == ["KEKW"]
    slang = parse(world, "when was chat KEKW last stream")
    assert slang.query["doing"] == ["laughing"] and slang.query["emote"] == []
    spam = parse(world, "where did chat spam OMEGALUL")
    assert spam.query["emote"] == ["OMEGALUL"] and spam.query["spread"] == []
    assert spam.query["intent"] == "find_moments"


def test_times_numbers_and_refs(world):
    at = parse(world, "what was chat doing at 10:03pm?")
    assert at.query["intent"] == "moment_detail" and at.query["at"] == "22:03"
    assert parse(world, "why was everyone spamming KEKW at like 1am").query["at"] == "01:00"
    top = parse(world, "best 10 this week ranked")
    assert top.query["intent"] == "top_moments" and top.query["limit"] == 10 and top.query["time"] == "7d"
    assert parse(world, "hype moments with 50+ people in").query["min_posters"] == 50
    phrase = parse(world, 'where did chat say "gg go next"')
    assert phrase.query["phrase"] == "gg go next"


def test_on_stream_questions_cant_answer(world):
    for question in ("was chat mad about the sponsor", "wheres the boss fight", "how many people were watching"):
        got = parse(world, question)
        assert got.query["intent"] == "cant_answer" and got.query["reason"] == "on_stream", question


def test_follow_ups_carry_over_with_kept_marks(world):
    first = parse(world, "what made chat laugh the most")
    only = parse(world, "only the guest ones", previous=first.query)
    assert only.query["follow_up"] == "refine"
    assert only.query["doing"] == ["laughing"] and only.query["aimed"] == ["guest"]
    assert "doing:laughing" in only.kept and "aimed:guest" not in only.kept
    week = parse(world, "same for last week", previous=first.query)
    assert week.query["time"] == "7d" and week.query["doing"] == ["laughing"]
    second = parse(world, "the 2nd one", previous=first.query)
    assert second.query["follow_up"] == "about_result"
    assert second.query["intent"] == "moment_detail" and second.query["ref"] == 2


def test_per_moment_questions(world):
    why = parse(world, "why cheering?", window_id="fake3-w0022")
    assert why.query["intent"] == "explain_answer" and why.query["doing"] == ["cheering"]
    what = parse(world, "what happened here", window_id="fake3-w0022")
    assert what.query["intent"] == "moment_detail"


def _world3(tmp: Path) -> Store:
    raw = fake.make_export(3, 12, 16, pagekit.NOW, channels=3)
    (tmp / "e3.json").write_bytes(raw)
    store = Store(tmp / "cb3.db")
    ingest.import_export(store, tmp / "e3.json", tmp / "imported3", pagekit.NOW)
    return store


def test_ask_questions_file_scores(tmp_path, capsys):
    entries = json.loads(DATA.read_text(encoding="utf-8"))
    assert len(entries) == 60
    store = _world3(tmp_path)
    try:
        h = q_mod.held(store)
        assert len(h.channels) >= 2
        from chatbrain.page import app
        from voicekit import assert_plain

        page = app.create_app(store, pagekit.SCHEME, tmp_path / "models", imported_dir=tmp_path / "imported3",
                              clock=lambda: pagekit.NOW, hourly=False).state.page
        intents = filters = 0
        misses = []
        for e in entries:
            text = e["q"].lower()
            assert "demo" not in text and "aware" not in text, e["q"]  # made-up names only
            expect = e["expect"]
            assert q_mod.check(q_mod.blank() | expect, pagekit.SCHEME, h).ignored == [], e["q"]
            got = keywords.parse(e["q"], pagekit.SCHEME, h)
            assert_plain(ask.run(page, got.query).line_text)
            ok_intent = got.query["intent"] == expect["intent"]
            ok_filters = ok_intent and same(got.query, expect) == []
            intents += ok_intent
            filters += ok_filters
            if not ok_filters:
                misses.append(e["q"])
        with capsys.disabled():
            print(f"\nask_questions.json (keyword path): exact intent {intents}/60 = {intents / 60:.0%},"
                  f" exact filters {filters}/60 = {filters / 60:.0%}")  # fmt: skip
            print("misses: " + " | ".join(misses))
        assert intents == filters == 60, misses
    finally:
        store.close()


def test_on_stream_keeps_labels_for_the_closest_moments(world):
    got = parse(world, "was chat mad about the sponsor")
    assert got.query["intent"] == "cant_answer" and got.query["reason"] == "on_stream"
    assert got.query["doing"] == ["complaining"]  # ENGINE §2: the closest Moments by labels


def test_dont_treat_the_streamers_feelings_or_moderation_effect_as_a_chat_label(world):
    for question in ("Was the streamer actually mad?", "Was the host upset?", "Did the timeouts calm it down?",
                     "Did those bans reduce the spam?"):
        parsed = parse(world, question)
        assert parsed.query["reason"] == "on_stream" and parsed.query["doing"] == []
        page = page_of(world)
        _, ask_id = ask.submit(page, question)
        answer = ask.one(page, ask_id).answer
        assert not answer.ids and "Chat alone" in answer.line_text
    assert parse(world, "Was chat actually mad?").query["doing"] == ["complaining"]


def test_count_about_a_question_reads_by_value(world):
    for question in ("how did chat feel about my guest", "does chat even like me", "did chat like the game tonight"):
        got = parse(world, question)
        assert got.query["intent"] == "count" and got.query["about"] == "feeling", question
        assert got.query["by"] == "value", question


def test_more_word_map_cases(world):
    assert parse(world, "export the timestamps").query["sort"] == "oldest"
    lose = parse(world, "which windows lose their text")
    assert lose.query["is"] == ["has_text"] and lose.query["sort"] == "oldest"
    assert all("who" not in w.split() for w in keywords.load().values["aimed"]["unclear"])  # never refused


def test_viewer_questions_say_posters_not_viewers(world):
    pagekit.truth_labels(world)
    got = parse(world, "how many people were watching")
    assert got.viewers is True and got.query["reason"] == "on_stream"
    answer = ask.run(page_of(world), got.query, notes={"viewers": True})
    assert "Chat activity can’t tell us how many people were watching." in answer.line_text
    assert answer.ids  # then the posters joining, on the closest Moments
    assert parse(world, "what made chat laugh the most").viewers is False


def test_per_moment_on_stream_question_answers_that_moment(world):
    pagekit.truth_labels(world)
    got = parse(world, "was chat mad about the sponsor", window_id="fake3-w0022")
    assert got.query["intent"] == "moment_detail" and got.query["asks_cause"] is True
    answer = ask.run(page_of(world), got.query, window_id="fake3-w0022")
    assert answer.ids == ["fake3-w0022"]
    assert answer.line[0].startswith("Chat was cheering at ") and answer.line[0].endswith(", but the cause is unclear.")


def test_stream_offset_times_and_end_of_stream(world):
    # H:MM:SS is parsed whole without leaving "00" behind or turning into 01:42
    hms = parse(world, "what happened at 1:42:00")
    assert hms.query["intent"] == "moment_detail"
    assert hms.query["at"] == "1:42:00"
    assert hms.leftover == []

    # MM:SS >= 24:00 normalizes to 0:MM:SS
    ms = parse(world, "what happened at 41:20")
    assert ms.query["intent"] == "moment_detail"
    assert ms.query["at"] == "0:41:20"
    assert ms.leftover == []

    # Bare 15:15: stream_time=True (Studio) reads as 0:15:15; default (Moment page) reads as 15:15 clock
    assert parse(world, "what happened at 15:15", stream_time=True).query["at"] == "0:15:15"
    assert parse(world, "what happened at 15:15", stream_time=False).query["at"] == "15:15"
    # Explicit am/pm stays a wall-clock time even in stream_time mode
    assert parse(world, "what happened at 10:03pm", stream_time=True).query["at"] == "22:03"

    # End / start of the stream map to moment_detail sorted newest / oldest with no leftover
    end_q = parse(world, "what was chat doing at the end of the stream")
    assert end_q.query["intent"] == "moment_detail"
    assert end_q.query["sort"] == "newest"
    assert end_q.query["time"] == "last_stream"
    assert end_q.leftover == []

    start_q = parse(world, "what happened at the start of the stream")
    assert start_q.query["intent"] == "moment_detail"
    assert start_q.query["sort"] == "oldest"
    assert start_q.query["time"] == "last_stream"
    assert start_q.leftover == []


def test_content_end_and_opening_questions_not_sent_to_first_or_last_moment(world):
    # Content questions using "ending", "the end", "opening", "the beginning", or "at the end of <content>"
    # must NOT be hijacked into moment_detail sorted newest/oldest.
    for q in (
        "what did chat think of the ending",
        "did chat like the ending",
        "what did chat think of the end",
        "what was chat doing at the end of the game",
    ):
        got = parse(world, q)
        assert got.query["sort"] != "newest", f"{q!r} unexpectedly sorted newest"
        assert got.query["intent"] != "moment_detail", f"{q!r} unexpectedly sent to moment_detail"

    for q in (
        "how did chat react to the opening",
        "was chat hyped for the opening",
        "what did chat think of the beginning",
        "what happened at the start of the movie",
    ):
        got = parse(world, q)
        assert got.query["sort"] != "oldest", f"{q!r} unexpectedly sorted oldest"
        assert got.query["intent"] != "moment_detail", f"{q!r} unexpectedly sent to moment_detail"

    assert parse(world, "did chat like the ending").query["intent"] == "count"
    assert parse(world, "was chat hyped for the opening").query["doing"] == ["cheering"]

    # Explicit stream-boundary phrasing still routes to last/first Moment
    assert parse(world, "what was chat doing at the end").query["sort"] == "newest"
    assert parse(world, "what was chat doing at the end of the stream").query["sort"] == "newest"
    assert parse(world, "what happened near the beginning").query["sort"] == "oldest"
    assert parse(world, "what happened at the start of the stream").query["sort"] == "oldest"


def test_top_emotes_questions_parse_without_hijacking_emote_filters(world):
    most = parse(world, "what was the most used emote during this stream")
    assert most.query["intent"] == "top_emotes"
    assert most.query["time"] == "last_stream"
    assert most.query["emote"] == [] and most.query["spread"] == []
    assert most.leftover == []

    top10 = parse(world, "what were the top 10 emotes all time")
    assert top10.query["intent"] == "top_emotes"
    assert top10.query["limit"] == 10 and top10.query["time"] == "all"
    assert top10.leftover == []

    spammed = parse(world, "what emote was spammed the most")
    assert spammed.query["intent"] == "top_emotes"
    assert spammed.query["spread"] == [] and spammed.leftover == []

    laughing = parse(world, "most used emote when chat was laughing")
    assert laughing.query["intent"] == "top_emotes"
    assert laughing.query["doing"] == ["laughing"] and laughing.leftover == []

    # One emote asked for is one answered (ties included); "emotes" keeps the default short list.
    assert [most.query["limit"], spammed.query["limit"], laughing.query["limit"]] == [1, 1, 1]
    assert parse(world, "what were the top emotes this stream").query["limit"] > 1

    # Named emote spam stays find_moments; generic "emote spam" stays top_moments with repeated_emotes spread.
    named = parse(world, "where did chat spam OMEGALUL")
    assert named.query["intent"] == "find_moments" and named.query["emote"] == ["OMEGALUL"]

    spam_moment = parse(world, "which moment had the most emote spam")
    assert spam_moment.query["intent"] == "top_moments" and spam_moment.query["spread"] == ["repeated_emotes"]


@pytest.mark.parametrize("question", [
    "Who can explain what chat was doing at 18:00?",
    "Who can tell me why chat laughed at 4:20?",
    "Who could explain how chat felt about the guest?",
])
def test_a_request_to_explain_a_reaction_is_not_asking_for_a_name(question):
    assert keywords.refusal(question) is None


@pytest.mark.parametrize("question", [
    "Who can explain who started it?", "Who can tell me the username?",
    "Who can tell me why chat laughed at s2?", "Who can explain what chat was doing and who was banned?",
    "Who can explain why chat laughed at that viewer?",
])
def test_explainer_language_does_not_allow_identity_lookups(question):
    assert keywords.refusal(question) == "identity"


@pytest.mark.parametrize("follow_up, ref", [
    ("show me the first one", 1), ("when was the first one", 1), ("the second one", 2), ("first result", 1),
])
def test_an_ordinal_one_points_back_at_a_result_and_keeps_the_search(world, follow_up, ref):
    first = parse(world, "show me the funny moments")
    got = parse(world, follow_up, previous=first.query)
    assert got.query["intent"] == "moment_detail" and got.query["ref"] == ref
    assert got.query["doing"] == ["laughing"] and got.query["limit"] == first.query["limit"]
    assert got.leftover == []


@pytest.mark.parametrize("question, limit", [
    ("top three moments", 3), ("show the 3 funniest moments", 3), ("show the first two moments", 2),
    ("best 10 this week ranked", 10),
])
def test_a_number_after_top_or_first_is_how_many(world, question, limit):
    got = parse(world, question).query
    assert got["limit"] == limit and got["ref"] is None


@pytest.mark.parametrize("question, two_way", [
    ("was chat more hyped or laughing", True),
    ("did chat laugh more than they cheered", True),
    ("Did they laugh or cheer more?", True),
    ("were there more funny moments or hype moments", True),
    ("show me more funny or hype moments", False),
    ("any more laughing or cheering moments", False),
    ("show more moments with laughing or cheering", False),
    ("funny or hype moments with more than nineteen chatters", False),
])
def test_only_a_comparison_counts_two_reactions_side_by_side(world, question, two_way):
    q = parse(world, question).query
    assert len(q["doing"]) == 2
    assert (q["intent"], q["by"]) == (("count", "value") if two_way else ("find_moments", None))


@pytest.mark.parametrize("question, min_posters", [
    ("moments with more than five minutes of hype", None),
    ("more than 5 minutes of hype", None),
    ("game over one more time", None),
    ("hype for over 30 seconds", None),
    ("moments with more than three moments of laughing", None),
    ("Find Moments with more than nineteen chatters", 20),
    ("hype moments with over 20 people", 21),
])
def test_more_than_a_length_or_a_repeat_is_not_a_chatter_count(world, question, min_posters):
    assert parse(world, question).query["min_posters"] == min_posters


@pytest.mark.parametrize("question", [
    "games with the funniest moments", "funniest moments and their games", "which games had the funniest moments",
])
def test_asking_for_the_games_of_moments_does_not_filter_to_moments_about_the_game(world, question):
    got = parse(world, question)
    assert got.games_by_moment and got.query["doing"] == ["laughing"] and got.query["aimed"] == []


@pytest.mark.parametrize("question", [
    "Which game had the most chatters?",
    "What games were on when chat spammed KEKW?",
    "What was the streamer playing when chat went wild?",
    "Which categories had clips?",
    "Which games had the funniest moments? Last stream only",
    "Which games had the funniest moments and when?",
])
def test_a_game_for_each_moment_is_one_question(world, question):
    # The local list names each Moment's game and time, so a trailing limit or "when" stays local.
    assert parse(world, question).games_by_moment


@pytest.mark.parametrize('question', [
    'Which game was running when the badge vanished?',
    'What category was on during the funniest Moment and why did chat laugh?',
    'Which game was on at the peak? How did people react?',
])
def test_a_game_and_an_event_need_more_than_a_local_list(world, question):
    assert not parse(world, question).games_by_moment
