"""Classic hosted interpretation, with synthetic questions and a stub JSON reply."""

from types import SimpleNamespace

import pytest

from chatbrain import gateway, narrator, scheme
from chatbrain.ask import query


SCHEME = scheme.load()
HELD = query.Held(("fakechan01", "fakechan02"), {"Zing": (("fakechan01", "fake-Zing"),)})
SCHEMA = query.schema(None, SCHEME, HELD)


def read(question, *, previous=None, **reply):
    stub = SimpleNamespace(_run_with_failover=lambda *_args, **_kwargs: ("", query.blank() | reply))
    raw = gateway.GatewayNarrator.interpret(
        stub, question, schema=SCHEMA, scheme=SCHEME, previous=previous, previous_rows=[]
    )
    carried = previous.get("phrase") if previous else None
    return query.check(raw, SCHEME, HELD, question=question, carried_phrase=carried)


def test_explicit_ranking_and_scope_survive_a_conflicting_reply():
    got = read(
        "Top 3 sarcastic moments in fakechan01 this week with over 14 posters",
        intent="count", by="value", channel=["fakechan02"], limit=8, min_posters=14, tone=["hostile"],
    ).query
    assert got == query.blank() | {
        "intent": "top_moments", "tone": ["sarcastic"], "channel": ["fakechan01"],
        "limit": 3, "time": "7d", "min_posters": 15,
    }


def test_model_supplies_an_unmapped_meaning_alongside_literal_filters():
    got = read(
        'Show moments in fakechan02 last stream where chat was in stitches over "piano"',
        doing=["laughing"], time="all", channel=["fakechan01"], emote=["Zing"],
    ).query
    assert got["doing"] == ["laughing"]
    assert got["channel"] == ["fakechan02"] and got["time"] == "last_stream"
    assert got["phrase"] == "piano" and got["emote"] == []


def test_model_supplies_an_intent_outside_the_word_map():
    got = read("Did the mood sour as broadcasts progressed?", intent="trend", feels=["critical"], by="stream", time="14d")
    assert got.query == query.blank() | {"intent": "trend", "feels": ["critical"], "by": "stream", "time": "14d"}


def test_lookup_does_not_turn_a_quoted_subject_into_filters():
    got = read('When did chat first say "guest Zing" in fakechan02?', intent="emote_meaning", emote=["Zing"])
    assert got.query == query.blank() | {
        "intent": "first_mention", "phrase": "guest zing", "time": "all", "channel": ["fakechan02"],
    }


def test_clock_and_held_emote_are_not_model_guesses():
    assert read("What happened at 9:37 pm?", intent="count", at="09:37").query == query.blank() | {
        "intent": "moment_detail", "at": "21:37",
    }
    assert read("What does Zing mean?", intent="top_emotes").query == query.blank() | {
        "intent": "emote_meaning", "emote": ["Zing"], "time": "all",
    }


def test_refinement_keeps_the_query_and_switches_only_the_named_channel():
    previous = query.blank() | {"intent": "first_mention", "phrase": "marble", "channel": ["fakechan01"], "time": "all"}
    got = read("How about fakechan02?", previous=previous, intent="count")
    assert got.query == previous | {"follow_up": "refine", "channel": ["fakechan02"]}


def test_previous_result_is_a_reference_and_does_not_start_a_new_search():
    previous = query.blank() | {"intent": "top_moments", "doing": ["laughing"], "time": "7d"}
    got = read("Explain the fourth result", previous=previous, intent="find_moments")
    assert got.query == previous | {"intent": "explain_answer", "follow_up": "about_result", "ref": 4}


@pytest.mark.parametrize("question,reply", [
    ("Which user made the chant?", {"intent": "find_moments"}),
    ("Show moments with a chant", {"intent": "cant_answer", "reason": "identity"}),
])
def test_refusal_from_either_path_stands(question, reply):
    got = read(question, **reply)
    assert got.query["intent"] == "cant_answer" and got.query["reason"] == "identity"


def test_invalid_intent_and_fabricated_search_phrases_fail_validation():
    assert "unusable" in read("Show playful moments", intent="invalid").codes
    assert "unusable" in read("Recall our mascot", intent="search_chat", phrase="invented").codes


def test_refinement_respects_scope_and_order_when_counting_people():
    q = read("List the tense moments with at least 34 people, newest first.", sort="newest").query
    assert q["sort"] == "newest" and q["min_posters"] == 34


def test_an_incomplete_count_request_cannot_turn_offstream_facts_into_chat_counts():
    q = read("How much did the guest pay for the stage rental?", intent="cant_answer", reason="on_stream").query
    assert q["intent"] == "cant_answer" and q["reason"] == "on_stream"


def test_prompt_covers_the_full_intent_vocabulary():
    system = narrator.read_system(SCHEMA, SCHEME)
    assert all(intent in system for intent in query.INTENTS)
