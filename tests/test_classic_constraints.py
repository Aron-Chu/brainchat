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
