"""Ask over every kept line (9 Dec 2026): first mentions and half-remembered moments, from the text index.

Made-up chat only, built in tmp_path: channel fakechan01, speakers s1..., emote IDs fake-<name>.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from chatbrain import ask as ask_mod
from chatbrain import expiry, ingest
from chatbrain import scheme as scheme_mod
from chatbrain.ask import keywords
from chatbrain.ask import query as q_mod
from chatbrain.export_format import EXPORT_FORMAT, Export, Message, Window, dump_export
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
    assert a.line == [f"“zorblax quint” was first said on {when.day} {when:%b %Y} at {when:%H:%M}, 1:00:02 into"
                      " fakechan01's stream."]  # fmt: skip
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
        ("how many times did chat say zorblax quint", "“zorblax quint” was said 3 times in the chat BrainChat still keeps."),
        ("how often was zorblax quint mentioned in fakechan01", "“zorblax quint” was said 3 times in fakechan01's kept chat."),
        ("how many times did chat say zorblax alone", "“zorblax alone” was said once in the chat BrainChat still keeps."),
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
    assert a.line == ["Nothing in the chat BrainChat still keeps says “flumpotron”."]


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
        assert line.startswith("Chat can't show the screen, but the best match by chat for “chat lost it over the boss"
                               " fight” is 1:40:")  # fmt: skip
    else:
        assert line.startswith("The best match for “the part where chat lost it over the boss fight” is 1:40:")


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
        ("what did the streamer say at 1:40:00", "streamer_said", "reads chat, not the stream"),
        ("when did the streamer say gg", "streamer_said", "reads chat, not the stream"),
        ("write me a poem", "off_topic", "only answers questions about chat"),
        ("how many messages yesterday", "line_count", "counts Moments, not chat messages"),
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
    assert a.line == ["Nothing in that part of fakechan01's stream says “zorblax quint”."]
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
        ("gg", "The best match for “gg” is "),  # every word common: searched as given
        ("hype", "Nothing in the chat BrainChat still keeps says hype."),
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
