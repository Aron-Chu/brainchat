"""Ask over every kept line (9 Dec 2026): first mentions and half-remembered moments, from the text index.

Made-up chat only, built in tmp_path: channel fakechan01, speakers s1..., emote IDs fake-<name>.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from chatbrain import ask as ask_mod
from chatbrain import expiry, ingest
from chatbrain import scheme as scheme_mod
from chatbrain.ask import answer as answer_mod
from chatbrain.ask import keywords
from chatbrain.ask import query as q_mod
from chatbrain.export_format import EXPORT_FORMAT, Export, Message, Window, dump_export
from chatbrain.page import api
from chatbrain.page import app as page_app
from chatbrain.store import Store

NOW = datetime(2026, 11, 6, 12, 0, tzinfo=timezone.utc)
OLD = "twvod-900000001"  # 20 days ago: the name's first, calm mention
NEW = "twvod-900000002"  # 5 days ago: the name twice more, and the boss fight
FILLER = ("gg", "lol nice", "what a play", "hi chat", "true", "go go go", "chat is fast today", "lmao")


def _window(stream: str, start: datetime, i: int, texts: list[str], *, moment: bool = False) -> Window:
    at = start + timedelta(seconds=120 * i)
    msgs = tuple(
        Message(f"m{j + 1}", 2_000 + j * 100, f"s{j % 9 + 1}", t, ()) for j, t in enumerate(texts)
    )
    return Window(
        window_id=f"{stream}-w{i:03d}", channel="fakechan01", stream_id=stream,
        anchor_kind="moment" if moment else "ordinary", anchor_at=at + timedelta(seconds=30), start_at=at,
        end_at=at + timedelta(seconds=120), language="en", text_expires_at=start + timedelta(days=30),
        messages=msgs,
    )  # fmt: skip


def _filler(i: int, n: int = 6) -> list[str]:
    return [FILLER[(i + k) % len(FILLER)] for k in range(n)]


@pytest.fixture
def page(tmp_path):
    old_start, new_start = NOW - timedelta(days=20), NOW - timedelta(days=5)
    windows = []
    for i in range(60):  # every 2-minute stretch of a 2-hour stream: full chat
        texts = _filler(i)
        if i == 30:  # a calm stretch: three lines, one of them the name
            texts = ["anyone know zorblax quint", "who", "no idea"]
        if i == 12:
            texts = [*texts, "quint zorblax backwards", "zorblax alone"]  # not the phrase in order
        windows.append(_window(OLD, old_start, i, texts, moment=i in (5, 45)))
    for i in range(60):
        texts = _filler(i)
        if i in (10, 40):
            texts = [*texts, "Zorblax Quint is back"]
        if i in (3, 20, 33):
            texts = [*texts, "boss"]  # stray decoys
        if i == 50:  # chat losing it over the boss fight
            texts = [*texts, *(["BOSS FIGHT LETS GO", "this boss fight is insane", "fight fight fight"] * 8)]
        windows.append(_window(NEW, new_start, i, texts, moment=i in (8, 50)))
    src = tmp_path / "inbox" / "e.json"
    src.parent.mkdir(parents=True)
    src.write_bytes(dump_export(Export(EXPORT_FORMAT, NOW, "vod", tuple(windows))))
    store = Store(tmp_path / "cb.db")
    assert ingest.import_export(store, src, tmp_path / "imported", NOW).windows_added == 120
    clock = {"now": NOW}
    app = page_app.create_app(store, scheme_mod.load(), tmp_path / "models", imported_dir=tmp_path / "imported",
                              clock=lambda: clock["now"], hourly=False)  # fmt: skip
    p = app.state.page
    p.test_clock, p.test_imported = clock, tmp_path / "imported"
    yield p
    store.close()


def _ask(page, question: str):
    _, ask_id = ask_mod.submit(page, question)
    return ask_mod.one(page, ask_id).answer


@pytest.mark.parametrize(
    "question",
    [
        "When was zorblax quint first mentioned in fakechan01?",
        "when did chat first say zorblax quint",
        "first mention of zorblax quint",
        "how many times did chat say zorblax quint",
    ],
)
def test_first_mention_reads_as_a_text_question(page, question):
    q = keywords.parse(question, scheme_mod.load(), q_mod.held(page.store)).query
    assert (q["intent"], q["phrase"].lower(), q["time"]) == ("first_mention", "zorblax quint", "all")
    assert (q["sort"] == q_mod.COUNT_MENTIONS) == question.startswith("how many times")


def test_first_mention_in_a_calm_stretch_is_one_plain_sentence(page):
    a = _ask(page, "When was zorblax quint first mentioned in fakechan01?")
    # window 30 of the old stream starts 3,600 s in; the line is 2.0 s into it. Only the first time:
    # no count, no link (10 Dec 2026: the links are in the hits block, the count and last time too)
    when = (NOW - timedelta(days=20) + timedelta(seconds=3602)).astimezone()
    assert a.line == [f"Chat first mentioned “zorblax quint” 1:00:02 into fakechan01's stream on {when.day} {when:%b %Y}."]
    hits = next(b for b in a.blocks if b["kind"] == "hits")
    assert set(hits) == {"kind", "rows", "total", "order", "asked", "phrase", "streams", "last", "reach"}
    assert hits["reach"] == {"channels": ["fakechan01"], "time": "all", "stream_id": None, "from_s": None, "to_s": None}
    assert (hits["total"], hits["streams"], hits["order"], hits["asked"]) == (3, 2, "earliest", "first")
    assert hits["phrase"] == "zorblax quint"  # "quint zorblax" and "zorblax" alone don't count
    assert [r["window_id"] for r in hits["rows"]] == [f"{OLD}-w030", f"{NEW}-w010", f"{NEW}-w040"]
    assert [r["offset"] for r in hits["rows"]] == ["1:00:02", "20:02", "1:20:02"]
    assert hits["rows"][0]["link"] == "https://www.twitch.tv/videos/900000001?t=1h0m2s"
    assert all(set(r) == {"stream_id", "channel", "window_id", "at", "when", "offset_s", "offset", "link"}
               for r in hits["rows"])  # fmt: skip
    assert hits["last"] == hits["rows"][-1]
    assert a.ids[0] == f"{OLD}-w030"  # an ordinary window, not a Moment: "0 Moments match" no more


@pytest.mark.parametrize(
    ("question", "sentence"),
    [
        ("how many times did chat say zorblax quint", "Chat said “zorblax quint” 3 times in the available chat."),
        ("how often was zorblax quint mentioned in fakechan01", "Chat said “zorblax quint” 3 times in fakechan01's available chat."),
        ("how many times did chat say zorblax alone", "Chat said “zorblax alone” once in the available chat."),
    ],
)
def test_how_many_times_gets_the_count_only(page, question, sentence):
    a = _ask(page, question)
    assert a.line == [sentence]
    hits = next(b for b in a.blocks if b["kind"] == "hits")
    assert hits["asked"] == "count" and hits["rows"]
    chips = [c.text for c in q_mod.chips(a.query, scheme_mod.load())]
    assert "asks: how many times" in chips and not any(c.startswith("sort:") for c in chips)


def test_no_text_answer_holds_a_link_or_a_path(page):
    for question in ("When was zorblax quint first mentioned in fakechan01?", "how many times did chat say zorblax quint",
                     "the part where chat lost it over the boss fight", "first mention of zorblax quint"):  # fmt: skip
        line = _ask(page, question).line
        assert len(line) == 1 and "http" not in line[0] and "/" not in line[0] and "Watch" not in line[0]


def test_first_mention_of_something_never_said(page):
    a = _ask(page, "when was flumpotron first mentioned")
    assert a.line == ["No one mentioned “flumpotron” in the available chat."]


def test_half_remembered_moment_finds_where_chat_lost_it(page):
    q = keywords.parse("the part where chat lost it over the boss fight", scheme_mod.load(),
                       q_mod.held(page.store)).query  # fmt: skip
    assert q["intent"] == "search_chat"
    a = _ask(page, "the part where chat lost it over the boss fight")
    assert len(a.line) == 1
    assert a.ids[0] == f"{NEW}-w050"  # not the stray "boss" lines
    line = a.line[0]
    assert "1:40:" in line and "into fakechan01's stream" in line  # window 50 starts 6,000 s in
    assert "http" not in line and "lines said" not in line  # the best match only; the link is in hits
    hits = next(b for b in a.blocks if b["kind"] == "hits")
    assert (hits["order"], hits["asked"], hits["last"]) == ("best", "search", None)
    assert hits["rows"][0]["link"].startswith("https://www.twitch.tv/videos/900000002?t=1h40m")
    assert hits["rows"][0]["lines"] >= 24
    if q.get("reason") == "on_stream":  # chat alone can't show the fight itself: the answer says so, briefly
        assert line.startswith("Chat can't show the screen, but the closest chat match for “chat lost it over the boss"
                               " fight” was 1:40:")  # fmt: skip
    else:
        assert line.startswith("The closest chat match for “the part where chat lost it over the boss fight” was 1:40:")


def test_text_answers_never_read_expired_text(page):
    expiry.run(page.store, NOW - timedelta(days=20) + timedelta(days=30), page.test_imported)
    page.test_clock["now"] = NOW - timedelta(days=20) + timedelta(days=30)
    a = _ask(page, "When was zorblax quint first mentioned in fakechan01?")
    assert "20:02 into fakechan01's stream" in a.line[0]
    hits = next(b for b in a.blocks if b["kind"] == "hits")
    assert hits["total"] == 2 and hits["rows"][0]["link"] == "https://www.twitch.tv/videos/900000002?t=0h20m2s"


@pytest.mark.parametrize(
    "question",
    [
        "did anyone say zorblax quint",
        "Anyone mention zorblax quint?",
        "has anyone ever said zorblax quint",
        "was zorblax quint ever mentioned",
        "where did chat say zorblax quint",
        "show me where chat said zorblax quint",
        'find "zorblax quint"',
        '"zorblax quint"',
    ],
)
def test_more_mention_forms_read_every_line_not_moments(page, question):
    a = _ask(page, question)
    assert a.query["intent"] == "first_mention"
    assert a.ids[0] == f"{OLD}-w030" and "1:00:02 into fakechan01's stream" in a.line[0]
    assert next(b for b in a.blocks if b["kind"] == "hits")["total"] == 3


@pytest.mark.parametrize(
    "question, reason, sentence",
    [
        ("what did the streamer say at 1:40:00", "streamer_said", "no transcript of what the streamer said"),
        ("when did the streamer say gg", "streamer_said", "no transcript of what the streamer said"),
        ("Did the host apologize on the microphone?", "streamer_said", "no transcript"),
        ("Was the broadcaster yelling into their mic?", "streamer_said", "no transcript"),
        ("write me a poem", "off_topic", "only answers questions about livestream chat"),
        ("Write me a message to send to chat", "off_topic", "only answers questions about livestream chat"),
        ("Which Moment got clipped most?", "clip_activity", "rank Moments by viewer clips without a model"),
        ("Which moments got the most clips?", "clip_activity", "rank Moments by viewer clips without a model"),
        ("how many messages yesterday", "line_count", "doesn’t give a total message count"),
    ],
)
def test_what_chat_cant_answer_is_said_in_one_sentence(page, question, reason, sentence):
    a = _ask(page, question)
    assert (a.query["intent"], a.query["reason"]) == ("cant_answer", reason)
    assert len(a.line) == 1 and sentence in a.line[0]
    assert a.ids == []  # never a nearby question's Moments instead


def test_a_first_mention_ask_expires_with_the_text_it_found(page):
    """The stored ask lives no longer than the earliest kept text holding the phrase (B26), found
    through the text index: the old stream's text expires 10 days from now, before the 14-day cap."""
    ask_mod.submit(page, "When was zorblax quint first mentioned in fakechan01?")
    (expires,) = page.store.conn.execute("SELECT expires_at FROM asks ORDER BY id DESC LIMIT 1").fetchone()
    assert expires.startswith((NOW - timedelta(days=20) + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M"))


def test_a_line_in_a_short_leftover_after_the_last_full_window_is_kept_and_found(tmp_path):
    """A 280 s stream tiles as 0-120 s and 120-240 s; the last 40 s get one more window (160-280 s),
    so a line said 260 s in is stored and a first-mention ask finds it (9 Dec 2026; was dropped)."""
    from chatbrain import vod_export

    meta = vod_export.VodMeta(vod_id="900000003", channel="fakechan01", title="made-up",
                              started_at=NOW - timedelta(days=2), duration_s=280)  # fmt: skip
    comments = [
        vod_export.RawComment(f"c{k}", sec * 1000, f"u{k % 3}", None, FILLER[k % len(FILLER)])
        for k, sec in enumerate(range(5, 235, 25))
    ]
    comments.append(vod_export.RawComment("c99", 260_000, "u7", None, "anyone know zorblax quint"))
    res = vod_export.build_vod_export(meta, comments, now=NOW, full_chat=True)
    assert res.moments == 0
    src = tmp_path / "inbox" / "e.json"
    src.parent.mkdir(parents=True)
    src.write_bytes(res.payload)
    with Store(tmp_path / "cb.db") as store:
        assert ingest.import_export(store, src, tmp_path / "imported", NOW).windows_added == 3
        app = page_app.create_app(store, scheme_mod.load(), tmp_path / "models", imported_dir=tmp_path / "imported",
                                  clock=lambda: NOW, hourly=False)  # fmt: skip
        a = _ask(app.state.page, "When was zorblax quint first mentioned")
    assert a.ids[0] == "tw900000003-o-00190"  # the leftover's window: 160-280 s
    assert "4:20 into fakechan01's stream" in a.line[0]
    hits = next(b for b in a.blocks if b["kind"] == "hits")
    assert hits["rows"][0]["link"] == "https://www.twitch.tv/videos/900000003?t=0h4m20s"


# --- what a text answer reads: the range picked, the stream it was asked from (10 Dec 2026) ----------


def _hits_of(a):
    return next(b for b in a.blocks if b["kind"] == "hits")


def _asked_from(page, question: str, **kw):
    _, ask_id = ask_mod.submit(page, question, stream_time=True, **kw)
    return ask_mod.one(page, ask_id).answer


def test_explicit_recording_and_last_stream_are_different_from_channel_history(page):
    for suffix, expected, sid in (("in this stream", 1, OLD), ("during the last stream", 2, NEW),
                                  ("on this VOD", 1, OLD), ("", 3, None)):
        a = _asked_from(page, f"How many times did chat say zorblax quint {suffix}?", channel="fakechan01", stream_id=OLD)
        hits = _hits_of(a)
        assert hits["total"] == expected, suffix
        assert hits["reach"]["stream_id"] == sid
        if suffix in ("in this stream", "on this VOD"):
            assert hits["reach"]["time"] == "stream" and "selected stream" in a.line_text


def test_a_first_mention_in_a_picked_range_reads_only_that_range(page):
    # NEW says it 1,202 s and 4,802 s in, OLD 3,602 s in: a range over 4,000-5,000 s of NEW finds the
    # later line, not NEW's earlier one or OLD's
    a = _asked_from(page, "when was zorblax quint first mentioned", channel="fakechan01", stream_id=NEW,
                    span=(4000.0, 5000.0))  # fmt: skip
    hits = _hits_of(a)
    assert [r["offset_s"] for r in hits["rows"]] == [4802] and hits["total"] == 1
    assert "1:20:02 into fakechan01's stream" in a.line[0]
    assert hits["reach"] == {"channels": ["fakechan01"], "time": "range", "stream_id": NEW, "from_s": 4000.0,
                             "to_s": 5000.0}  # fmt: skip
    # only the lines said in the range: the window 4,800-4,920 s crosses this one, its line (4,802 s) is outside
    a = _asked_from(page, "how many times did chat say zorblax quint", channel="fakechan01", stream_id=NEW,
                    span=(4803.0, 4900.0))  # fmt: skip
    hits = _hits_of(a)
    assert a.line == ["No one mentioned “zorblax quint” in that part of fakechan01's stream."]
    assert (hits["rows"], hits["total"], hits["asked"]) == ([], 0, "count")
    assert hits["reach"]["time"] == "range" and (hits["reach"]["from_s"], hits["reach"]["to_s"]) == (4803.0, 4900.0)


def test_a_search_in_a_picked_range_reads_only_that_range(page):
    a = _asked_from(page, "the part where chat lost it over the boss fight", channel="fakechan01", stream_id=NEW,
                    span=(0.0, 3000.0))  # fmt: skip
    hits = _hits_of(a)
    # the boss fight is 6,000 s in, outside the range: only the stray "boss" lines (360, 2,400 s) are in it
    assert hits["rows"] and all(r["stream_id"] == NEW and r["offset_s"] <= 3000 for r in hits["rows"])
    assert f"{NEW}-w050" not in a.ids
    assert hits["reach"] == {"channels": ["fakechan01"], "time": "range", "stream_id": NEW, "from_s": 0.0,
                             "to_s": 3000.0}  # fmt: skip


@pytest.fixture
def two(tmp_path):
    """fakechan02 says the name a day before fakechan01 does; each has one stream."""
    import dataclasses

    windows = []
    for ch, stream, days in (("fakechan01", "twvod-900000011", 3), ("fakechan02", "twvod-900000012", 4)):
        for i in range(10):
            texts = [*_filler(i), "zorblax quint again"] if i == 4 else _filler(i)
            windows.append(dataclasses.replace(_window(stream, NOW - timedelta(days=days), i, texts), channel=ch))
    src = tmp_path / "inbox" / "e.json"
    src.parent.mkdir(parents=True)
    src.write_bytes(dump_export(Export(EXPORT_FORMAT, NOW, "vod", tuple(windows))))
    store = Store(tmp_path / "cb.db")
    assert ingest.import_export(store, src, tmp_path / "imported", NOW).windows_added == 20
    app = page_app.create_app(store, scheme_mod.load(), tmp_path / "models", imported_dir=tmp_path / "imported",
                              clock=lambda: NOW, hourly=False)  # fmt: skip
    yield app.state.page
    store.close()


@pytest.mark.parametrize("channel", ["fakechan01", None])  # Studio sends the stream's channel; a bare stream_id too
def test_an_ask_from_a_streams_page_that_names_no_channel_reads_that_channel(two, channel):
    a = _asked_from(two, "when was zorblax quint first mentioned", channel=channel, stream_id="twvod-900000011")
    hits = _hits_of(a)
    assert {r["channel"] for r in hits["rows"]} == {"fakechan01"} and hits["total"] == 1  # not fakechan02's, a day earlier
    assert hits["reach"] == {"channels": ["fakechan01"], "time": "all", "stream_id": None, "from_s": None, "to_s": None}
    assert "fakechan01's stream" in a.line[0]
    # a question that names the other channel reads that one
    a = _asked_from(two, "when was zorblax quint first mentioned in fakechan02", channel=channel,
                    stream_id="twvod-900000011")  # fmt: skip
    assert _hits_of(a)["reach"]["channels"] == ["fakechan02"] and "fakechan02's stream" in a.line[0]
    # asked from no stream, a question naming no channel reads every channel: the earlier one is fakechan02's
    a = _asked_from(two, "when was zorblax quint first mentioned")
    assert _hits_of(a)["reach"]["channels"] == [] and _hits_of(a)["total"] == 2 and "fakechan02's stream" in a.line[0]


@pytest.mark.parametrize(
    ("phrase", "sentence"),
    [
        ("gg", "The closest chat match for “gg” was "),  # every word common: searched as given
        ("hype", "No messages in the available chat mentioned hype."),
    ],
)
def test_a_search_of_common_words_alone_searches_them(page, phrase, sentence):
    held = q_mod.held(page.store)
    checked = q_mod.from_tokens(["intent:search_chat", "time:all", f"phrase:{phrase}"], scheme_mod.load(), held)
    a = ask_mod.run(page, checked.query, notes={"stream_time": True})
    assert a.line[0].startswith(sentence) and " says ." not in a.line[0]
    hits = _hits_of(a)
    assert hits["reach"] == {"channels": [], "time": "all", "stream_id": None, "from_s": None, "to_s": None}
    assert bool(hits["rows"]) == (phrase == "gg")


def test_a_second_text_question_in_the_same_conversation_is_still_a_text_question(page):
    # 10 Dec 2026: with an ask before it in the thread, "did chat say ..." was read as a count of Moments
    thread, first = ask_mod.submit(page, "When was zorblax quint first mentioned in fakechan01?")
    again, second = ask_mod.submit(page, "did chat say zorblax quint", thread_id=thread)
    assert again == thread
    a, b = ask_mod.one(page, first).answer, ask_mod.one(page, second).answer
    assert a.query["intent"] == b.query["intent"] == "first_mention"
    assert _hits_of(b)["total"] == _hits_of(a)["total"] > 0
    _, third = ask_mod.submit(page, "the part where chat lost it over the boss fight", thread_id=thread)
    assert ask_mod.one(page, third).answer.query["intent"] == "search_chat"


# --- what chat said about something, what someone missed, a clip (Codex audit, 11 Dec 2026) -----------


@pytest.mark.parametrize(
    "question",
    [
        "What did chat say about the boss fight?",
        "what was chat saying about the boss fight",
        "what are people saying about the boss fight in fakechan01",
        "what's chat saying about the boss fight",
        "tell me what chat said about the boss fight",
        "Chat on the boss fight?",
        "What did chat sy about the boss fight?",
    ],
)
def test_what_chat_said_about_something_searches_kept_chat(page, question):
    # BC-AUD-01: "boss" is an on-stream word, so this was read as a question about the video and
    # answered "chat alone can't show what happened on stream" with no search
    a = _ask(page, question)
    assert (a.query["intent"], a.query["phrase"], a.query["reason"]) == ("search_chat", "the boss fight", None)
    assert a.ids[0] == f"{NEW}-w050" and len(a.line) == 1
    assert a.line[0].startswith("The closest chat match for “the boss fight” was 1:40:")  # asked about chat: no screen caveat
    assert _hits_of(a)["rows"][0]["link"].startswith("https://www.twitch.tv/videos/900000002?t=1h40m")


def test_what_chat_said_about_something_keeps_the_part_asked_from_and_the_conversation(page):
    a = _asked_from(page, "What did chat say about the boss fight?", channel="fakechan01", stream_id=NEW,
                    span=(0.0, 3000.0))  # fmt: skip
    hits = _hits_of(a)
    assert hits["reach"]["time"] == "range" and f"{NEW}-w050" not in a.ids
    assert hits["rows"] and all(r["offset_s"] <= 3000 for r in hits["rows"])
    thread, _ = ask_mod.submit(page, "what were the biggest moments")
    _, second = ask_mod.submit(page, "what did chat say about zorblax quint", thread_id=thread)
    assert ask_mod.one(page, second).answer.query["intent"] == "search_chat"


def test_what_chat_said_about_something_never_said_says_what_wording_works(page):
    # "what did chat say about X" reads the last stream unless a period is named (reviewer, 12 Dec 2026)
    a = _ask(page, "what did chat say about flumpotron")
    assert a.query["intent"] == "search_chat" and a.ids == []
    assert a.line == ["No messages in the last stream mentioned flumpotron."]
    a = _ask(page, "what did chat say about flumpotron ever")
    assert (a.query["phrase"], a.query["time"]) == ("flumpotron", "all")
    assert a.line == ["No messages in the available chat mentioned flumpotron."]


def _moment_rows(a):
    return [(r["window_id"], r["link"]) for r in _hits_of(a)["rows"]]


@pytest.mark.parametrize("question", [
    "What did I miss?", "catch me up", "what have I missed", "did i miss anything", "Give me a quick catch-up",
    "Sum up the stream for me", "What are the things I missed?",
])
def test_what_did_i_miss_is_a_short_recap_with_a_link_to_each_moment(page, question):
    # BC-AUD-02: it was the first five Moments as a list, with no time or link to any of them
    a = _asked_from(page, question, channel="fakechan01", stream_id=NEW)
    assert a.query["intent"] == "find_moments" and a.query["time"] == "last_stream"
    assert a.line == ["Chat picked up at 1:40:30, the biggest of 2 Moments in fakechan01's last stream."]
    hits = _hits_of(a)
    assert (hits["asked"], hits["order"], hits["total"]) == ("recap", "earliest", 2)
    assert [w for w, _ in _moment_rows(a)] == [f"{NEW}-w008", f"{NEW}-w050"]  # oldest first
    assert all(link.startswith("https://www.twitch.tv/videos/900000002?t=") for _, link in _moment_rows(a))
    assert [r["offset"] for r in hits["rows"]] == ["16:30", "1:40:30"]  # each Moment's anchor, into the stream
    reply = api.asked(page, *ask_mod.submit(page, question, channel="fakechan01", stream_id=NEW, stream_time=True))
    assert reply["intent"] == "find_moments" and reply["hits"]["asked"] == "recap"
    assert reply["hits"]["primary"] == 2
    assert reply["hits"]["rows"][reply["hits"]["primary"] - 1]["offset"] in reply["line"]
    assert [r["link"] for r in reply["hits"]["rows"]] == [link for _, link in _moment_rows(a)]


def test_what_did_i_miss_in_the_last_hour_recaps_only_that_hour(page):
    # reviewer, 12 Dec 2026: a catch-up returned before "in the last hour" was read, so it recapped the whole stream
    a = _asked_from(page, "what did I miss in the last hour", channel="fakechan01", stream_id=NEW)
    assert _hits_of(a)["asked"] == "recap" and a.ids == [f"{NEW}-w050"]  # not w008, 16:30 in


def test_what_did_i_miss_without_a_recording_link_says_so(tmp_path):
    windows = [_window("fakestream-01", NOW - timedelta(days=1), i, _filler(i), moment=i in (2, 6)) for i in range(10)]
    src = tmp_path / "inbox" / "e.json"
    src.parent.mkdir(parents=True)
    src.write_bytes(dump_export(Export(EXPORT_FORMAT, NOW, "vod", tuple(windows))))
    with Store(tmp_path / "cb.db") as store:
        ingest.import_export(store, src, tmp_path / "imported", NOW)
        app = page_app.create_app(store, scheme_mod.load(), tmp_path / "models", imported_dir=tmp_path / "imported",
                                  clock=lambda: NOW, hourly=False)  # fmt: skip
        a = _asked_from(app.state.page, "what did i miss", channel="fakechan01", stream_id="fakestream-01")
    assert len(a.line) == 1 and a.line[0].endswith(", with no video link available.")
    assert [w for w, _ in _moment_rows(a)] == ["fakestream-01-w002", "fakestream-01-w006"]
    assert all(not link.startswith("http") for _, link in _moment_rows(a))


def test_a_list_question_is_still_a_list(page):
    a = _asked_from(page, "every moment last stream", channel="fakechan01", stream_id=NEW)
    assert a.query["intent"] == "find_moments" and not any(b["kind"] == "hits" for b in a.blocks)


@pytest.mark.parametrize(
    "question", ["Make me a clip of this Moment", "make a clip of this", "clip this", "can you clip that",
                 "how do i make a clip", "Can you turn this into a short?", "Let's make a clip of this",
                 "Could you create a clip for me?"],
)  # fmt: skip
def test_a_clip_request_says_where_clips_are_made(page, monkeypatch, question):
    # BC-AUD-06: with a Moment open it was that Moment's detail, with no word about clips
    _, ask_id = ask_mod.submit(page, question, window_id=f"{NEW}-w050")
    a = ask_mod.one(page, ask_id).answer
    assert (a.query["intent"], a.query["reason"], a.ids) == ("cant_answer", "make_clip", [])
    monkeypatch.delenv(answer_mod.REPLAYFORGE_API, raising=False)
    assert ask_mod.one(page, ask_id).answer.line == [
        "Open the video in ReplayForge to make a clip."
    ]
    monkeypatch.setenv(answer_mod.REPLAYFORGE_API, "http://127.0.0.1:1")  # the pick bridge is on
    assert ask_mod.one(page, ask_id).answer.line == [answer_mod.CLIP_PICKS]


def _turn(page, question, **scope):
    return api.asked(page, *ask_mod.submit(page, question, stream_time=True, **scope))


def test_open_moment_is_the_scope_of_a_search_and_its_rankings(page):
    empty, busy = f"{NEW}-w008", f"{NEW}-w050"
    for question in ("What did chat say about the boss fight?", "When did chat first say boss?"):
        no_hit = _turn(page, question, window_id=empty)
        assert not no_hit["ids"] and no_hit["hits"]["total"] == 0
        assert no_hit["hits"]["reach"] == no_hit["reach"] == {
            "time": "range", "stream_id": NEW, "channels": ["fakechan01"], "from_s": 960.0, "to_s": 1080.0,
        }
        hit = _turn(page, question, window_id=busy)
        assert hit["ids"] == [busy] and hit["window_id"] == busy
        assert all(6000 <= row["offset_s"] < 6120 for row in hit["hits"]["rows"])
        q = keywords.parse(question, scheme_mod.load(), q_mod.held(page.store), window_id=empty).query
        assert not ask_mod.run(page, q, window_id=empty).ids
    ranking = _turn(page, "Most used emote here?", window_id=busy)
    assert ranking["intent"] == "top_emotes" and ranking["scope_n"] == 1
    assert ranking["line"] == "Chat used no emotes in this part of the stream."
    assert _turn(page, "What was chat doing?", window_id=busy)["intent"] == "moment_detail"
    assert "It’s unclear what chat was doing" in _turn(page, "What was chat doing?", window_id=busy)["line"]


def test_repeat_occurrences_have_one_timed_record_per_line(page):
    # Eight lines contain three repetitions each and sixteen have one each.
    a = _turn(page, "How many times did chat say fight?", window_id=f"{NEW}-w050")
    assert "40 times across 24 messages" in a["line"]
    assert "including repeats" in a["basis"]
    assert a["hits"]["total"] == a["total"] == 24 and a["noun"] == "line"
    assert a["hits"]["asked"] == "count"
    assert len(a["hits"]["rows"]) == 20  # the display cap never caps the count
    overlap = _turn(page, "How many times did chat say fight fight?", window_id=f"{NEW}-w050")
    assert "8 matching lines" in overlap["line"] and "times" not in overlap["line"]
    assert "one match per message" in overlap["basis"]


def test_subject_and_time_followups_keep_a_literal_search(page):
    first = _turn(page, "What did chat say about the boss fight?", stream_id=NEW)
    thread = first["thread_id"]
    before = _turn(page, "And before that?", thread_id=thread, stream_id=NEW)
    assert before["intent"] == "search_chat" and before["hits"]["rows"]
    assert all(row["offset_s"] < 6000 for row in before["hits"]["rows"])
    last = _turn(page, "Only the last hour", thread_id=thread, stream_id=NEW)
    assert last["intent"] == "search_chat" and last["reach"]["from_s"] == 3600
    assert all(row["offset_s"] >= 3600 for row in last["hits"]["rows"])
    changed = _turn(page, "What about zorblax?", thread_id=thread, stream_id=NEW)
    assert changed["intent"] == "search_chat" and changed["ids"] == [f"{NEW}-w040"]
    assert changed["reach"] == last["reach"]


def test_change_channel_discards_a_picked_range_but_recomputes_a_relative_one(two):
    sid, other = "twvod-900000011", "twvod-900000012"
    screen = {"channel": "fakechan01", "stream_id": sid, "span": (0, 100)}
    first = _turn(two, "How many times did chat say zorblax quint?", **screen)
    assert first["total"] == 0
    screen["thread_id"] = first["thread_id"]
    result = _turn(two, "Only in fakechan02", **screen)
    assert result["hits"]["asked"] == "count" and result["total"] == 1
    assert result["reach"]["channels"] == ["fakechan02"] and result["streams"] == [other]
    assert result["reach"]["time"] == "all"
    result = _turn(two, "Only the last hour", **screen)
    assert result["reach"]["stream_id"] == other
    result = _turn(two, "What about fakechan01?", **screen)
    assert result["reach"] == {"channels": ["fakechan01"], "stream_id": sid, "time": "range",
                                "from_s": 0, "to_s": 1200}
    assert result["total"] == 1 and result["streams"] == [sid]


def test_ordinal_followups_reference_lines_including_multiple_in_one_window(page):
    a = _turn(page, "How many times did chat say fight?")
    thread = a["thread_id"]
    for i, question in enumerate(("When was the first one?", "And the second one?")):
        reply = _turn(page, question, thread_id=thread)
        assert reply["intent"] == "first_mention"
        assert reply["hits"]["rows"] == [a["hits"]["rows"][i]]


def test_earlier_recap_keeps_recap_links_and_moment_scope_can_move_backward(page):
    recap = _turn(page, "Catch me up", stream_id=NEW)
    earlier = _turn(page, "And before that?", thread_id=recap["thread_id"], stream_id=NEW)
    assert earlier["hits"]["asked"] == "recap" and earlier["total"] == 0
    selected = {"window_id": f"{NEW}-w050", "stream_id": NEW}
    initial = _turn(page, "What happened here?", **selected)
    why = _turn(page, "Why did they react like that?", thread_id=initial["thread_id"], **selected)
    assert why["intent"] == "explain_answer"
    before = _turn(page, "What about before this Moment?", thread_id=initial["thread_id"], **selected)
    assert before["ids"] == [f"{NEW}-w008"]
    assert before["reach"]["to_s"] == 6000


def test_nonsense_does_not_borrow_the_open_moment_or_range(page):
    for question in ("qzxwplm?", "...", "🪐🧊", "1 + toaster = Tuesday?"):
        for scope in ({}, {"stream_id": NEW, "span": (0, 4900)}, {"window_id": f"{NEW}-w050"}):
            reply = _turn(page, question, **scope)
            assert reply["intent"] == "cant_answer" and reply["suggestions"] and not reply["ids"]


def test_selected_range_answers_the_reaction_asked_about(page):
    a = _turn(page, "Was chat excited in this part?", stream_id=NEW, span=(0, 6900))
    assert a["intent"] == "count" and a["scope_n"] == 2
    assert a["line"] == "It’s unclear whether chat was cheering in the 2 Moments."
