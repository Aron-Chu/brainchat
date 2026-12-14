"""Approved wording for every keyword answer family, on pagekit's two made-up streams."""

import dataclasses
import json
import re
from pathlib import Path

import pagekit
from chatbrain import ask, prompts
from chatbrain.ask import agent, answer, query, sql
from chatbrain.page import api
from voicekit import assert_plain


def test_answer_template_goldens(tmp_path, monkeypatch):
    monkeypatch.delenv(answer.REPLAYFORGE_API, raising=False)
    w = pagekit.build_world(tmp_path)
    try:
        pagekit.truth_labels(w, skip={"fake3-w0021"})
        page = pagekit.client(w).app.state.page
        pagekit.store_games(w.store, w.old, "Paper Harbor")
        pagekit.store_games(w.store, w.new, "Orbit Rally")
        cases = json.loads((Path(__file__).parent / "data" / "answer_voice.json").read_text(encoding="utf-8"))
        assert len({case["case"] for case in cases}) == len(cases) >= 100
        assert set(answer._INTENTS) <= {case["query"]["intent"] for case in cases}
        assert set(answer.CANT) <= {case["query"].get("reason") for case in cases}
        for case in cases:
            q = case["query"].copy()
            notes = q.pop("notes", {})
            if "span" in notes:
                notes = {"stream_id": w.new, **notes}
            wid = q.pop("window_id", None)
            if wid and wid.startswith("#"):
                wid = w.new_moments[int(wid[1:])]
            result = ask.run(page, query.blank() | q, notes=notes, window_id=wid, clock=api._stream_clock(page))
            assert result.line_text == case["line"], case["case"]
            assert_plain(result.line_text)
            assert not re.search(r"[.!?]\s+(?=[A-Z])", result.line_text), result.line_text
    finally:
        w.store.close()


def test_prompt_examples_and_local_replies_are_plain():
    for example in prompts.EXAMPLES:
        assert_plain(example["answer"])
    for line in [*agent.REFUSAL_MESSAGES.values(), *answer.CANT.values(), answer.SLOW, answer.CLIP_PICKS]:
        assert_plain(line)


def test_a_ranked_moments_number_is_the_count_it_was_ranked_by(tmp_path):
    """"biggest" and "most messages" rank by the chatters or messages that joined in, never by every
    chatter or message: the sentence's number is that row's field, and its words say "joining in"."""
    w = pagekit.build_world(tmp_path)
    try:
        page = pagekit.client(w).app.state.page
        clock = api._stream_clock(page)
        lines = ask.run(page, query.blank() | {"intent": "top_moments", "sort": "lines"}, clock=clock)
        c = pagekit.counts(w.store, lines.ids[0])
        assert c["joining_lines"] < c["n_messages"]  # a subset: calling it "messages" alone would be false
        assert lines.line_text.endswith(
            f"had the most messages joining in ({c['joining_lines']} of its {c['n_messages']})."
        )
        assert max(pagekit.counts(w.store, wid)["joining_lines"] for wid in w.new_moments) == c["joining_lines"]
        posters = ask.run(page, query.blank() | {"intent": "top_moments", "sort": "posters"}, clock=clock)
        tops = [pagekit.counts(w.store, wid) for wid in posters.ids[:2]]
        assert tops[0]["joining_posters"] == tops[1]["joining_posters"] < tops[0]["distinct_posters"]
        assert posters.line_text.endswith(
            f"tied for biggest, with {tops[0]['joining_posters']} chatters joining in at each."
        )
        one = ask.run(page, query.blank() | {"intent": "top_moments", "sort": "posters", "limit": 1}, clock=clock)
        assert one.ids == posters.ids[:1] and one.line_text == posters.line_text  # the tie shows past limit 1
        for result in (lines, posters):
            bars = next(b for b in result.blocks if b["kind"] == "bars")["rows"]
            assert all(r["text"].endswith(" joined in") for r in bars)
            assert_plain(result.line_text)
    finally:
        w.store.close()


def test_a_single_top_emote_names_every_emote_tied_with_it(tmp_path, monkeypatch):
    """limit 1 names the leader alone, or every emote tied with it (three here, past the two rows
    once read); a list (limit 5) goes on after the leaders."""
    w = pagekit.build_world(tmp_path)
    try:
        page = pagekit.client(w).app.state.page
        real = answer.sql_mod.top_emotes
        ranks = [sql.EmoteRank(name, uses, 1, 1) for name, uses in (
            ("fakeAAA", 9), ("fakeBBB", 9), ("fakeCCC", 9), ("fakeDDD", 4), ("fakeEEE", 2), ("fakeFFF", 1),
        )]  # fmt: skip

        def three_way(ro, sc, limit, examples=3):
            return dataclasses.replace(real(ro, sc, limit, examples), rows=ranks[:limit])

        monkeypatch.setattr(answer.sql_mod, "top_emotes", three_way)
        one = ask.run(page, query.blank() | {"intent": "top_emotes", "limit": 1})
        assert one.line_text == "fakeAAA, fakeBBB, and fakeCCC tied for first with 9 uses each."
        assert [r["label"] for r in next(b for b in one.blocks if b["kind"] == "bars")["rows"]] == [
            "fakeAAA", "fakeBBB", "fakeCCC",
        ]
        five = ask.run(page, query.blank() | {"intent": "top_emotes", "limit": 5})
        assert five.line_text == (
            "fakeAAA, fakeBBB, and fakeCCC tied for first with 9 uses each, followed by fakeDDD (4) and fakeEEE (2)."
        )
        ranks[1:3] = [sql.EmoteRank("fakeBBB", 5, 1, 1), sql.EmoteRank("fakeCCC", 4, 1, 1)]
        assert ask.run(page, query.blank() | {"intent": "top_emotes", "limit": 1}).line_text == "fakeAAA led with 9 uses."
    finally:
        w.store.close()


def test_clip_recommendation_distinguishes_quiet_from_unknown(tmp_path):
    w = pagekit.build_world(tmp_path)
    try:
        page = pagekit.client(w).app.state.page
        q = query.blank() | {"intent": "top_moments", "limit": 1}
        for base, line in (
            (None, "Try clipping 2:53:00, when 11 chatters joined in."),
            (0, "There’s a Moment at 2:53:00, but chat was quiet at that point."),
            (1, "Try clipping 2:53:00, with 1 chatter active in 10 seconds."),
        ):
            pagekit.store_activity(w.store, pagekit.activity_line(w, w.new, base=base))
            result = ask.run(page, q, notes={"clip_pick": True}, clock=api._stream_clock(page))
            assert result.line_text == line
            assert_plain(result.line_text)
    finally:
        w.store.close()
