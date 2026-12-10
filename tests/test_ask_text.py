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
    assert a.line == [f"Chat first said it on {when.day} {when:%b %Y} at {when:%H:%M}, 1:00:02 into fakechan01's stream."]
    hits = next(b for b in a.blocks if b["kind"] == "hits")
    assert set(hits) == {"kind", "rows", "total", "order", "asked", "phrase", "streams", "last"}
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
        ("how many times did chat say zorblax quint", "Chat said it 3 times in what BrainChat still keeps."),
        ("how often was zorblax quint mentioned in fakechan01", "fakechan01's chat said it 3 times."),
        ("how many times did chat say zorblax alone", "Chat said it once in what BrainChat still keeps."),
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
        assert "zorblax" not in line[0] and "boss fight" not in line[0]  # nothing a chat line holds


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
        assert line.startswith("Chat can't show the screen, but the best match by chat is 1:40:")
    else:
        assert line.startswith("The best match in chat is 1:40:")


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
