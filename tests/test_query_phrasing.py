"""Compositional checks for ordinary requests. No hosted service or recordings."""
import pytest

from chatbrain import scheme
from chatbrain.ask import keywords, query

S = scheme.load()
H = query.Held(("fakechan01", "fakechan02"), {"Waffle": (("fakechan02", "fake-Waffle"),)})


@pytest.mark.parametrize(("question", "fields"), [
    ("What were the top 3 emotes across every VOD?", {"intent": "top_emotes", "time": "all"}),
    ("Tell me about the moment at 1:34:20", {"intent": "moment_detail", "at": "1:34:20"}),
    ("Explain Waffle on fakechan02", {"intent": "emote_meaning", "emote": ["Waffle"]}),
    ("Why was it labelled sarcastic?", {"intent": "explain_answer", "is": []}),
    ("How did the model classify this as hostile?", {"intent": "explain_answer"}),
    ("Did the tone become less sarcastic by stream?", {"intent": "trend", "by": "stream"}),
    ("Look for 'red kite' across all saved chat", {"intent": "search_chat", "phrase": "red kite", "time": "all"}),
    ("Could you get us a clip of that?", {"intent": "cant_answer", "reason": "make_clip"}),
    ("What is the rationale behind the hostile classification?", {"intent": "explain_answer"}),
    ("Count laughing moments by channel", {"intent": "count", "by": "channel"}),
    # This compares reactions within the same scope, never two channels.
    ("Compare laughing vs cheering", {
        "intent": "count", "by": "value", "about": "doing", "doing": ["laughing", "cheering"], "channel": [],
    }),
    ("Across all recordings, list the 6 moments with the most messages",
     {"intent": "top_moments", "sort": "lines", "limit": 6, "time": "all"}),
    ("Which 7 emotes got used most?", {"intent": "top_emotes", "limit": 7}),
    ("fakechan01’s top 8 moments by lines please", {"intent": "top_moments", "channel": ["fakechan01"]}),
    ("Show me the distribution of tone across all VODs", {"intent": "count", "about": "tone", "by": "value", "time": "all"}),
    ("Split the moments by mood", {"intent": "count", "about": "feeling", "by": "value", "feels": []}),
    ("Why did the model mark chat as cheering?", {"intent": "explain_answer", "doing": ["cheering"]}),
    ("Can you create a Twitch clip?", {"intent": "cant_answer", "reason": "make_clip"}),
    ("What do people mean by Waffle?", {"intent": "emote_meaning", "emote": ["Waffle"]}),
    ("Show moments on fakechan02 with Waffle", {"intent": "find_moments", "emote": ["Waffle"]}),
    ("Search chat for purple balloons", {"intent": "search_chat", "phrase": "purple balloons"}),
    ("Look up ‘lights out’ in chat", {"intent": "search_chat", "phrase": "lights out"}),
    ("Count mentions of “night sky” on fakechan01", {"intent": "first_mention", "sort": "lines", "phrase": "night sky", "channel": ["fakechan01"]}),
    ("Earliest mention of ‘Waffle’ in chat", {"intent": "first_mention", "phrase": "waffle"}),
    ("Find the very first time someone wrote “hello world”", {"intent": "first_mention", "phrase": "hello world"}),
    ("Show 7 moments about nothing", {"intent": "find_moments"}),
    ("Count messages about 12 emotes", {"limit": 5}),
    ("Where did chat cheer for me?", {"aimed": ["streamer"]}),
    ("Who used Waffle first?", {"intent": "cant_answer", "reason": "identity"}),
])
def test_composed_queries(question, fields):
    result = keywords.parse(question, S, H).query
    assert {k: result[k] for k in fields} == fields
