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
    json.dumps(hits)  # it goes out as JSON


def test_an_answer_without_times_carries_no_hits(page):  # noqa: F811
    thread_id, ask_id = ask_mod.submit(page, "when was flumpotron first mentioned")
    assert api.asked(page, thread_id, ask_id)["hits"] is None  # nothing said it: no block
    thread_id, ask_id = ask_mod.submit(page, "When was chat busiest?")
    assert api.asked(page, thread_id, ask_id)["hits"] is None
