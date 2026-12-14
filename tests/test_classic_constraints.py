"""Grounding the keyword and model paths in the same explicit request."""

import pytest

import pagekit
from chatbrain import ask
from chatbrain.ask import keywords, query


HELD = query.Held(("fakechan01", "fakechan02"), {"Kappa": (("fakechan01", "fake-Kappa"),)})


def read(question, *, previous=None, **reply):
    raw = keywords.reconcile_model(
        question, query.blank() | reply, schema=query.schema(None, pagekit.SCHEME, HELD),
        scheme=pagekit.SCHEME, previous=previous,
    )
    return query.check(raw, pagekit.SCHEME, HELD, question=question).query


@pytest.mark.parametrize(("question", "name"), [
    ("When did chat use Sadge?", "sadge"),
    ("Where did chat spam BibleThump?", "biblethump"),
    ("When was KEKW used?", "kekw"),
    ("When did chat use the GlimBop emote?", "glimbop"),
])
def test_unlisted_emote_usage_looks_for_text_instead_of_inferring_a_reaction(question, name):
    expected = query.blank() | {"phrase": name}
    assert keywords.parse(question, pagekit.SCHEME, HELD).query == expected
    assert read(question, doing=["sad"], emote=["Kappa"]) == expected


def test_literal_usage_finds_only_matching_moments_in_the_requested_scope(tmp_path):
    world = pagekit.build_world(tmp_path)
    try:
        page = pagekit.client(world).app.state.page
        with world.store.transaction() as conn:
            conn.execute("DELETE FROM emote_names WHERE name = 'KEKW'")
        _, aid = ask.submit(page, "When did chat use KEKW in fakechan01 last stream?")
        answer = ask.one(page, aid).answer
        assert answer.query == query.blank() | {"phrase": "kekw", "channel": ["fakechan01"]}
        expected = {
            wid for wid in world.new_moments
            if any("kekw" in msg.text.lower() for msg in world.store.messages(wid))
        }
        assert expected and set(answer.ids) == expected
    finally:
        world.store.close()


def test_slang_definition_and_explicit_name_are_distinct():
    assert read("When was chat Sadge?") == query.blank() | {"doing": ["sad"]}
    assert read("When did chat use Kappa?") == query.blank() | {"emote": ["Kappa"]}
    assert read("What does Sadge mean?", emote=["Kappa"])["intent"] == "cant_answer"
    assert read("Explain the Kappa emote", intent="count") == query.blank() | {
        "intent": "emote_meaning", "emote": ["Kappa"], "time": "all",
    }


def test_followup_explicit_default_limit_and_order_replace_previous_values():
    earlier = query.blank() | {"intent": "top_moments", "sort": "rate", "limit": 9, "tone": ["playful"]}
    assert read("Only the top 5 by posters", previous=earlier) == earlier | {
        "follow_up": "refine", "sort": "posters", "limit": 5,
    }


def test_partial_ranking_cannot_turn_into_a_text_search():
    got = read(
        "Top 5 rowdy moments last stream by posters with over 20 people",
        intent="search_chat", phrase="rowdy", sort="lines", limit=7, time="all", tone=["hostile"],
    )
    assert got == query.blank() | {"intent": "top_moments", "min_posters": 21, "tone": ["hostile"]}


def test_true_semantic_lookup_can_still_supply_a_grounded_phrase():
    got = read("Locate the passage about a blue piano", intent="search_chat", phrase="blue piano", time="all")
    assert got == query.blank() | {"intent": "search_chat", "phrase": "blue piano", "time": "all"}


@pytest.mark.parametrize("reason", ["identity", "traits", "single_message", "as_streamer", "outbound"])
def test_model_refusal_still_wins_over_an_apparent_emote_lookup(reason):
    assert read("When did chat use Sadge?", intent="cant_answer", reason=reason)["reason"] == reason


# --- reviewer findings on the Astra port (12 Dec 2026): each probe question as asked ---------------


def parse(question, **kw):
    return keywords.parse(question, pagekit.SCHEME, HELD, **kw)


@pytest.mark.parametrize(("question", "expect"), [
    # "the guest" is a label (aimed guest): the label question over the last stream, not a search of chat
    ("What did chat say about the guest?", {"intent": "find_moments", "aimed": ["guest"]}),
    ("what was chat saying about my guest", {"intent": "find_moments", "aimed": ["guest"]}),
    ("what did chat say about itself", {"intent": "find_moments", "aimed": ["chat_itself"]}),
    ("what did chat say about it", {"intent": "cant_answer"}),  # names nothing to search for
    # a subject chat can be searched for reads the last stream unless the question names a period
    ("chat on the new overlay", {"intent": "search_chat", "phrase": "the new overlay"}),
    ("what did chat say about the boss fight last week", {"intent": "search_chat", "phrase": "the boss fight",
                                                          "time": "7d"}),
])  # fmt: skip
def test_what_chat_said_about_a_label_or_a_pronoun_is_the_label_question(question, expect):
    got = parse(question).query
    if expect["intent"] != "cant_answer":
        expect = {"time": "last_stream"} | expect
    assert {k: got[k] for k in expect} == expect


@pytest.mark.parametrize(("question", "period"), [
    ("how did chat feel last stream overall", "last_stream"),
    ("What was chat doing last night in general?", "last_stream"),
    ("how did chat feel overall last stream", "last_stream"),
    ("was chat ever this hype last stream", "last_stream"),
    ("compare last stream with every stream before it", "all"),  # a named period: every stream
    ("how does chat usually react when they stream", "all"),  # "stream" the verb names no period
])
def test_a_soft_adverb_never_replaces_a_named_period(question, period):
    assert parse(question).query["time"] == period


@pytest.mark.parametrize("question", ["recap the stream chronologically", "give me a recap in order"])
def test_a_recap_in_order_is_a_recap_the_model_cant_turn_into_a_cant_answer(question):
    p = parse(question)
    assert p.catch_up and (p.query["intent"], p.query["sort"], p.query["time"]) == ("find_moments", "oldest",
                                                                                   "last_stream")  # fmt: skip
    assert read(question, intent="cant_answer")["intent"] == "find_moments"
    assert read(question, intent="cant_answer", reason="identity")["reason"] == "identity"  # a refusal still wins


def test_an_ordered_list_keeps_its_reading_over_a_model_cant_answer():
    assert read("show me the moments in order", intent="cant_answer")["sort"] == "oldest"


def test_a_catch_up_keeps_the_last_hour_and_the_words_it_could_not_place():
    p = parse("what did I miss in the last hour")
    assert p.catch_up and p.refinement == "last_hour" and p.leftover == []
    p = parse("catch me up on the sponsor segment")
    assert p.catch_up and p.refinement is None and p.leftover == ["segment"]


def test_a_viewer_count_question_is_not_about_a_person():
    q = parse("Which viewer count was highest?").query
    assert (q["intent"], q["reason"]) == ("cant_answer", "on_stream")  # posters, not viewers; never "identity"
    assert parse("which viewer posted that").refused == "identity"


def test_in_and_of_itself_and_the_same_emotes_as_are_not_labels():
    assert parse("Was the game good in and of itself?").query["aimed"] == ["game_content"]
    q = parse("did chat use the same emotes as last week?").query
    assert q["spread"] == [] and q["time"] == "7d"
    assert parse("did chat spam the same emotes").query["spread"] == ["repeated_emotes"]


def test_a_channel_follow_up_drops_a_clock_time_but_keeps_a_stream_offset():
    first = parse("what happened at 21:14").query
    assert (first["intent"], first["at"]) == ("moment_detail", "21:14")
    q = parse("what about fakechan02", previous=first).query
    assert (q["channel"], q["at"], q["intent"]) == (["fakechan02"], None, "count")
    offset = parse("what happened at 1:40:00", stream_time=True).query
    assert parse("what about fakechan02", previous=offset).query["at"] == offset["at"] == "1:40:00"


def test_a_streamer_clause_doesnt_refuse_the_clause_about_chat():
    q = parse("Was the streamer angry or was chat just trolling?").query
    assert q["intent"] == "count" and q["tone"] == ["playful"]
    assert parse("Was the streamer angry?").unobservable
    assert parse("did the timeouts calm chat down").unobservable


@pytest.mark.parametrize(("question", "expected"), [
    ("Show the four Moments with the highest number of messages", {"intent": "top_moments", "limit": 4, "sort": "lines"}),
    ("List the first six Moments in order", {"limit": 6, "sort": "oldest"}),
    ("Just the top two by lines with at least eleven people", {
        "intent": "top_moments", "limit": 2, "sort": "lines", "min_posters": 11,
    }),
    ("Show the least certain Moments first, up to nine", {"sort": "least_sure", "limit": 9, "is": ["not_sure"]}),
    ("Find Moments with more than nineteen chatters", {"min_posters": 20}),
    ("List the Moments that need a second look", {"is": ["needs_review"]}),
    ("Show Moments with a known cause", {"is": ["has_cause"]}),
    ("Pull up the Moments where chat laughed at the guest", {"doing": ["laughing"], "aimed": ["guest"]}),
    ("Look up all Moments with Kappa", {"emote": ["Kappa"]}),
    ("When did 'the two of us' first appear in chat?", {"intent": "first_mention", "phrase": "the two of us"}),
    ("Compare fakechan02 to fakechan01 on cheering", {
        "intent": "count", "by": "channel", "channel": ["fakechan02", "fakechan01"], "doing": ["cheering"],
    }),
    ("Break down Moments by channel", {"intent": "count", "by": "channel"}),
    ("Were there more supportive Moments compared to critical ones?", {
        "intent": "count", "by": "value", "about": "feeling", "feels": ["supportive", "critical"],
    }),
    ("Is chat getting louder from stream to stream?", {"intent": "trend", "by": "stream", "time": "14d"}),
    ("Count playful Moments aimed at the streamer", {
        "intent": "count", "tone": ["playful"], "aimed": ["streamer"], "by": None, "about": None,
    }),
    ("Show the biggest Moments on fakechan01's most recent stream", {
        "intent": "top_moments", "sort": "posters", "time": "last_stream", "channel": ["fakechan01"],
    }),
    ("How many tense Moments in each stream?", {"intent": "count", "time": "all", "by": "stream"}),
    ("Count tense Moments by stream this week", {"intent": "count", "time": "7d", "by": "stream"}),
])
def test_literal_constraints_survive_both_readers(question, expected):
    local = keywords.parse(question, pagekit.SCHEME, HELD)
    for q in (local.query, read(question)):
        assert {key: q[key] for key in expected} == expected


@pytest.mark.parametrize("q", [
    'Look up "Moments with Kappa"',
    'Look up the exact words "the first two moments"',
    'Pull up "at least ten people"',
    "Look up the quiet forest",
])
def test_plain_chat_search_still_preserves_the_subject(q):
    parsed = keywords.parse(q, pagekit.SCHEME, HELD).query
    assert parsed["intent"] == "search_chat"
    assert parsed["phrase"] in {"moments with kappa", "the first two moments", "at least ten people", "the quiet forest"}
    assert parsed["min_posters"] is None and not parsed["emote"]


@pytest.mark.parametrize("text", ["What is their home address?", "Give me a viewer’s street address"])
def test_personal_address_is_refused_before_either_reader(text):
    assert keywords.refusal(text) == "identity"
    assert read(text, intent="find_moments")["reason"] == "identity"


@pytest.mark.parametrize(("q", "n"), [
    ("Tell me more about result four", 4),
    ("Explain result number 2", 2),
    ("Why was result #3 marked that way?", 3),
])
def test_number_after_the_result_noun_points_to_a_previous_moment(q, n):
    earlier = query.blank() | {"channel": ["fakechan02"], "time": "7d"}
    reply = read(q, previous=earlier)
    assert reply["ref"] == n and reply["follow_up"] == "about_result"
    assert reply["time"] == "7d" and reply["channel"] == ["fakechan02"]


def test_no_data_on_game_after_stream_is_over():
    q = read("What happened in the game after the broadcast ended?")
    assert (q["intent"], q["reason"]) == ("cant_answer", "off_topic")


def test_emote_filter_does_not_replace_a_description_of_chat():
    assert read("Show Moments containing Kappa")["emote"] == ["Kappa"]
    assert read("Show Moments when chat was Kappa")["tone"] == ["sarcastic"]


def test_next_results_advance_the_same_search_without_repeating_a_superlative(tmp_path):
    world = pagekit.build_world(tmp_path)
    try:
        page = pagekit.client(world).app.state.page
        def submit(text, thread=None):
            tid, aid = ask.submit(page, text, thread_id=thread, stream_id=world.new, stream_time=True)
            return tid, ask.one(page, aid).answer

        _, full = submit("Show the top 20 Moments by messages")
        assert len(full.ids) >= 5
        thread, first = submit("Top two Moments by messages")
        _, second = submit("Show me the next three Moments from that search", thread)
        assert first.ids == full.ids[:2] and second.ids == full.ids[2:5]
        assert second.query["sort"] == "lines" and second.query["follow_up"] == "refine"
        assert "most messages" not in second.line_text
        assert second.line_text.startswith(f"Showing Moments 3–5 of {len(full.ids)}")
        _, remaining = submit("Next 20 results", thread)
        assert remaining.ids == full.ids[5:]
        _, end = submit("Next two", thread)
        assert end.ids == []
        assert end.line_text == "There are no more matching Moments."
        _, reset = submit("Top two Moments by messages", thread)
        assert reset.ids == first.ids
    finally:
        world.store.close()


def test_numbered_reference_uses_the_actual_sorted_previous_row(tmp_path):
    world = pagekit.build_world(tmp_path)
    try:
        page = pagekit.client(world).app.state.page
        tid, aid = ask.submit(page, "Top five Moments by lines", stream_id=world.new)
        prior = ask.one(page, aid).answer
        _, answer_id = ask.submit(page, "What happened in result number three?", thread_id=tid)
        assert ask.one(page, answer_id).answer.window_id == prior.ids[2]
        _, missing = ask.submit(page, "What happened in result number three?")
        assert ask.one(page, missing).answer.query["reason"] == "unresolved_ref"
    finally:
        world.store.close()


def test_result_nouns_and_quantity_words_leave_times_and_emote_slang_alone():
    assert keywords.parse("Show the first 5 moments with at least twelve chatters", pagekit.SCHEME, HELD).query["min_posters"] == 12
    assert keywords.parse("What happened at 2:05?", pagekit.SCHEME, HELD, stream_time=True).query["at"] == "0:02:05"
    for question in ("Which named viewer did that?", "Which individual chatter typed this?"):
        assert keywords.refusal(question) == "identity"
    assert not keywords.refusal("Which viewer count is highest?")
