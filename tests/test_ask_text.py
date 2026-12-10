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


def test_first_mention_in_a_calm_stretch_with_count_and_times(page):
    a = _ask(page, "When was zorblax quint first mentioned in fakechan01?")
    assert len(a.line) == 1  # one sentence by default
    line = a.line[0]
    # window 30 of the old stream starts 3,600 s in; the line is 2.0 s into it
    assert "1:00:02 into fakechan01's stream" in line
    assert "https://www.twitch.tv/videos/900000001?t=1h0m2s" in line
    assert "3 times in all across 2 streams" in line  # "quint zorblax" and "zorblax" alone don't count
    hits = next(b for b in a.blocks if b["kind"] == "hits")
    assert hits["total"] == 3
    assert [r["window_id"] for r in hits["rows"]] == [f"{OLD}-w030", f"{NEW}-w010", f"{NEW}-w040"]
    assert [r["offset"] for r in hits["rows"]] == ["1:00:02", "20:02", "1:20:02"]
    assert all(r["link"].startswith("https://www.twitch.tv/videos/") for r in hits["rows"])
    assert a.ids[0] == f"{OLD}-w030"  # an ordinary window, not a Moment: "0 Moments match" no more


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
    assert "https://www.twitch.tv/videos/900000002?t=1h40m" in line
    if q.get("reason") == "on_stream":  # chat alone can't show the fight itself: the answer says so
        assert line.startswith("Chat alone can't show what happened on stream")


def test_text_answers_never_read_expired_text(page):
    expiry.run(page.store, NOW - timedelta(days=20) + timedelta(days=30), page.test_imported)
    page.test_clock["now"] = NOW - timedelta(days=20) + timedelta(days=30)
    a = _ask(page, "When was zorblax quint first mentioned in fakechan01?")
    assert "https://www.twitch.tv/videos/900000002?t=0h20m2s" in a.line[0]
    assert "2 times in all" in a.line[0]
