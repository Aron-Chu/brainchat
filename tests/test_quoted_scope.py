"""Quoted chat text and the filters outside it are independent."""
import pytest

from chatbrain import scheme
from chatbrain.ask import keywords, query

SCHEME = scheme.load()
HELD = query.Held(("fakechan01", "fakechan02"))


@pytest.mark.parametrize(("question", "intent", "literal", "time", "channels", "sort"), [
    ('How often did viewers type "the red balloon" this week on fakechan02?',
     "first_mention", "the red balloon", "7d", ["fakechan02"], "lines"),
    ('When did people say “fakechan01 today” in fakechan02 over the past 14 days?',
     "first_mention", "fakechan01 today", "14d", ["fakechan02"], "posters"),
    ('Search chat for "three white cats" today', "search_chat", "three white cats", "24h", [], "posters"),
    ('When was the first time people posted "leave tomorrow" on fakechan02?',
     "first_mention", "leave tomorrow", "all", ["fakechan02"], "posters"),
    ('How many times did chat say "the moon" in this stream?',
     "first_mention", "the moon", "last_stream", [], "lines"),
])
def test_separate_quoted_text_from_scope(question, intent, literal, time, channels, sort):
    parsed = keywords.parse(question, SCHEME, HELD)
    expected = query.blank() | dict(intent=intent, phrase=literal, time=time, channel=channels, sort=sort)
    assert parsed.query == expected
    assert query.check(parsed.query, SCHEME, HELD, question=question).query == expected
    wrong = query.blank() | {"intent": "count", "time": "all", "channel": ["fakechan01"]}
    assert keywords.reconcile_model(
        question, wrong, schema=query.schema(None, SCHEME, HELD), scheme=SCHEME, previous=None,
    ) == expected


def test_quoted_filter_does_not_replace_a_ranked_moment_request():
    q = keywords.parse('Top 4 moments with "the moon" in fakechan02', SCHEME, HELD).query
    assert (q["intent"], q["limit"], q["phrase"], q["channel"]) == ("top_moments", 4, "the moon", ["fakechan02"])


@pytest.mark.parametrize("lead", ["Give me", "Find me", "Show me"])
def test_request_recipient_is_not_reaction_target_and_a_rate_has_units(lead):
    question = f"{lead} the top 9 moments by lines per minute"
    q = keywords.parse(question, SCHEME, HELD).query
    assert (q["sort"], q["aimed"], q["limit"]) == ("rate", [], 9)
    explicit = keywords.parse(lead + " moments where chat laughed at me", SCHEME, HELD).query
    assert explicit["aimed"] == ["streamer"]


def test_question_lead_is_not_a_chat_label():
    held = query.Held((), {"Ding": (("fakechan01", "fake-Ding"),)})
    definition = keywords.parse("How do viewers use Ding and what does it mean?", SCHEME, held).query
    assert definition["intent"] == "emote_meaning" and definition["doing"] == []
    label = keywords.parse("Find moments with questions", SCHEME, held).query
    assert label["doing"] == ["asking"]


@pytest.mark.parametrize(("question", "intent", "sort"), [
    ("Rank highlights by the number of lines", "top_moments", "lines"),
    ("Top 7 moments by number of chatters", "top_moments", "posters"),
    ("Best moments by count of messages per minute", "top_moments", "rate"),
    ("How many moments were in the top 7 by number of lines?", "count", "lines"),
    ("Number of cheering moments this week", "count", "posters"),
])
def test_sort_metric_is_not_the_operation(question, intent, sort):
    q = keywords.parse(question, SCHEME, HELD).query
    assert (q["intent"], q["sort"]) == (intent, sort)
    suggested = query.blank() | {"intent": intent}
    result = keywords.reconcile_model(
        question, suggested, schema=query.schema(None, SCHEME, HELD), scheme=SCHEME, previous=None,
    )
    assert (result["intent"], result["sort"]) == (intent, sort)
