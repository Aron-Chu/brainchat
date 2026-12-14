"""Regression checks for evidence and interactive model selection."""
import pytest

from chatbrain import gateway
from chatbrain.ask import agent


def test_partial_window_id_cannot_cite_an_unread_window():
    evidence = '{"window_id": "fake-w120"}'
    assert agent.grounding_problems("It peaked [1].", ["fake-w12"], evidence, lambda wid: True)
    assert agent.valid_citations(["fake-w12", "fake-w120"], evidence, lambda wid: True) == ["fake-w120"]


@pytest.mark.parametrize("claim", ["999000111 lines", "487 chatters", "52 messages", "42 posters"])
def test_ids_and_clock_components_are_not_support_for_counts(claim):
    evidence = '{"stream_id":"twvod-999000111","window_id":"fake-w-487","time":"52:00","source":"2026-12-12T00:42:00"}'
    assert agent.grounding_problems(claim, [], evidence, lambda wid: False)
    assert not agent.grounding_problems(claim, [], evidence + ' {"n":' + claim.split()[0] + '}', lambda wid: False)


def test_citation_beyond_list_cannot_hide_as_number():
    assert agent.grounding_problems("Chat laughed [140].", [], "140 chatters", lambda wid: True)


def test_repeated_unparseable_answers_move_a_model_last():
    # Wave 1: two bad replies in a row bench the model and put it last; an answer clears the streak
    # (Codex's "never bench, and a streak expires after OBSERVED_TTL_S" was not ported)
    now = [5.]
    nr = gateway.GatewayNarrator("synthetic-eval-only", clock=lambda: now[0])
    try:
        ids = ["gpt-6.2-sol", "gpt-6.1-sol"]
        nr._record_ok(ids[0], 900)
        nr._record_fail(ids[0], "bad_json", cooldown=False)
        assert nr._interactive_order(ids) == ids
        nr._record_fail(ids[0], "bad_json", cooldown=False)
        assert nr._interactive_order(ids) == ids[::-1]
        assert nr._interactive_order(ids[:1]) == ids[:1]
        nr._record_ok(ids[0], 850)
        assert nr._interactive_order(ids) == ids
        nr._record_fail(ids[0], "bad_json", cooldown=False)
        assert nr._interactive_order(ids) == ids
    finally:
        nr.close()


def test_broadcast_references_respect_selection_and_channel():
    from types import SimpleNamespace

    def stream(sid, channel="fakechan01"):
        return SimpleNamespace(stream_id=sid, channel=channel)

    new, other, old, oldest = stream("new"), stream("different", "fakechan02"), stream("old"), stream("first")
    page = SimpleNamespace(
        streams=lambda _: [new, other, old, oldest],
        now=lambda: None,
        window={"a": oldest, "b": other, "c": new}.get,
    )

    def resolve(question, refs=(), selected="new"):
        return agent._relative_stream(page, question, selected, [{"window_ids": refs}] if refs else [])

    assert resolve("Prior recording highlights?") == "old"
    assert resolve("Go back one stream", selected="old") == "first"
    # Explicitly unresolved must block tools on the open recording. None would use it.
    assert resolve("Previous broadcast", selected="first") == ""
    assert resolve("What else from that same VOD?", ["a"]) == "first"
    assert resolve("Stay on that older broadcast", ["a", "c"]) is None
    assert resolve("On that stream?", ["b"]) is None
    assert resolve("On that stream?", ["gone"]) is None
    assert resolve("On that stream?") is None
    assert resolve("Compare with the previous stream") is None
    assert resolve("Previous broadcast for fakechan02?") is None
