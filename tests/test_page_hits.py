"""Studio's ask reply carries the times chat said something (the answer's ``hits`` block), so
Studio reads links and times from there, never from the sentence. Made-up chat only (fakechan01,
speakers s1..., in tmp_path), from ``test_ask_text``'s store."""

from __future__ import annotations

import json

from test_ask_text import NEW, OLD, page  # noqa: F401  (``page`` is that file's fixture)

from chatbrain import ask as ask_mod
from chatbrain.page import api


def test_ask_reply_carries_each_time_chat_said_it(page):  # noqa: F811
    thread_id, ask_id = ask_mod.submit(page, "When was zorblax quint first mentioned in fakechan01?")
    hits = api.asked(page, thread_id, ask_id)["hits"]
    assert hits["total"] == 3
    assert [r["window_id"] for r in hits["rows"]] == [f"{OLD}-w030", f"{NEW}-w010", f"{NEW}-w040"]
    assert [r["stream_id"] for r in hits["rows"]] == [OLD, NEW, NEW]
    assert [r["offset_s"] for r in hits["rows"]] == [3602, 1202, 4802]
    assert hits["rows"][0]["link"] == "https://www.twitch.tv/videos/900000001?t=1h0m2s"
    assert all(set(r) <= set(api.HIT_KEYS) for r in hits["rows"])
    # what it searched: fakechan01's chat, all of it still kept; the matches are in 2 streams
    assert hits["reach"] == {"channels": ["fakechan01"], "time": "all", "stream_id": None, "from_s": None, "to_s": None}
    assert (hits["asked"], hits["streams"]) == ("first", 2)
    json.dumps(hits)  # it goes out as JSON


def test_a_block_stored_without_a_reach_gets_one_from_its_query():
    # before 10 Dec 2026 the engine's block had no reach; the reply derives it as the engine read it then
    rows = [{"stream_id": NEW}]
    assert api._reach({"channel": [], "time": "7d"}, rows) == {"channels": [], "time": "7d", "stream_id": None, "from_s": None, "to_s": None}
    assert api._reach({"channel": ["fakechan01"], "time": "last_stream"}, rows) == {
        "channels": ["fakechan01"], "time": "last_stream", "stream_id": NEW, "from_s": None, "to_s": None,
    }  # fmt: skip
    assert api._reach({"channel": ["fakechan01"], "time": "today"}, rows)["time"] == "all"


def test_a_text_answer_that_found_nothing_still_says_what_it_searched(page):  # noqa: F811
    thread_id, ask_id = ask_mod.submit(page, "when was flumpotron first mentioned")
    hits = api.asked(page, thread_id, ask_id)["hits"]
    assert (hits["rows"], hits["total"], hits["streams"], hits["asked"]) == ([], 0, 0, "first")
    assert hits["reach"] == {"channels": [], "time": "all", "stream_id": None, "from_s": None, "to_s": None}


def test_an_answer_without_times_carries_no_hits(page):  # noqa: F811
    thread_id, ask_id = ask_mod.submit(page, "When was chat busiest?")
    assert api.asked(page, thread_id, ask_id)["hits"] is None
