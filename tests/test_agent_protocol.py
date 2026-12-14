"""One step at a time, with scripted replies and a temporary made-up stream."""

import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import pagekit
from chatbrain import narrator
from chatbrain.ask import agent
from chatbrain.page.app import Page

TOOL = {"action": "tool", "tool": "get_stream_overview", "args": {}}
ANSWER = {"action": "answer", "answer": "The stream has stored Moments."}
FAILED = {"action": "tool", "tool": "read_window_chat", "args": {"window_id": "absent"}}


@pytest.fixture
def world(tmp_path):
    w = pagekit.build_world(tmp_path)
    try:
        w.page = Page(
            w.store, pagekit.SCHEME, w.models, imported_dir=tmp_path / "imported",
            clock=lambda: pagekit.NOW, review_ids=frozenset(), ask_mode="agent",
        )
        yield w
    finally:
        w.store.close()


def _run(world, *replies, **notes):
    reply = Mock(side_effect=replies)
    nr = SimpleNamespace(state=narrator.State, model="script", chat_json=reply)
    row = {"question": "Are there Moments here?", "thread_id": 1, "id": 1}
    stored = {"notes": {"stream_id": world.new, **notes}}
    result = agent.run_agent(world.page, nr, row, stored, threading.Event())
    return result, [call.args[0] for call in reply.call_args_list]


def test_a_failed_tool_result_reaches_the_model_as_json(world):
    result, calls = _run(world, FAILED, TOOL, ANSWER)
    assert result.status == "ok"
    [failed] = [m["content"] for m in calls[-1] if m["content"].startswith("Tool result (read_window_chat): ")]
    assert "error" in json.loads(failed.split(": ", 1)[1].split("\nBudget:", 1)[0])


def test_preloaded_range_can_answer_immediately(world):
    result, calls = _run(world, ANSWER, span=[0, 90])
    assert result.status == "ok" and result.tools_used == [agent.STRETCH_TOOL] and len(calls) == 1


@pytest.mark.parametrize("malformed", [
    {"action": "unsupported", "detail": "discard-me"},
    {"action": "answer", "answer": "  "},
    {"action": "tool", "args": {"query": "discard-me"}},
    TOOL | {"tool": "discard-me"},
    TOOL | {"tool": ["discard-me"]},
    TOOL | {"args": ["discard-me"]},
    TOOL | {"answer": "discard-me"},
])
def test_a_model_written_tool_name_is_never_logged_shown_or_listed(world, malformed, caplog):
    # A retry must not echo the raw reply. Unknown tool names stay out of the log and steps.
    caplog.set_level("INFO", logger=agent.log.name)
    result, _calls = _run(world, malformed, TOOL, ANSWER)
    assert result.status in ("ok", "fallback")
    assert "discard-me" not in caplog.text + str(result.steps) + str(result.tools_used)
    assert set(result.tools_used) <= agent.TOOL_NAMES | {"unknown"}


@pytest.mark.parametrize("blank", ["\x01", "\u200b", "\x01\u200b "])
def test_an_answer_with_nothing_visible_is_no_answer(world, blank):
    result, _calls = _run(world, TOOL, {"action": "answer", "answer": blank})
    assert result.status == "fallback" and result.answer is None


def test_a_refusal_with_nothing_visible_gets_the_stock_message(world):
    result, _calls = _run(world, {"action": "refuse", "reason": "identity", "message": "\x01\u200b"})
    assert result.status == "refused" and result.answer == agent.REFUSAL_MESSAGES["identity"]


def test_all_tools_failed_leaves_no_evidence_to_answer_from(world):
    plain = {"action": "answer", "answer": "Chat was lively the whole time."}
    result, calls = _run(world, *([FAILED] * agent.MAX_TOOL_CALLS), plain, plain)
    assert len(calls) == agent.MAX_TOOL_CALLS + 2
    assert "every tool call failed" in calls[-1][-1]["content"]
    assert result.status == "fallback" and result.reason == "ungrounded"
    assert result.answer is None and result.corrections == 1


def test_a_failed_tool_then_a_good_one_can_answer(world):
    result, _calls = _run(world, FAILED, TOOL, ANSWER)
    assert result.status == "ok" and result.answer == ANSWER["answer"]


def test_a_malformed_reply_never_turns_an_unverified_claim_into_an_answer(world):
    invented = {"action": "answer", "answer": "There are 87654 Moments."}
    result, _calls = _run(world, TOOL, {}, invented, invented)
    assert result.status == "fallback" and result.answer is None


def test_a_window_of_a_stream_neither_counted_nor_listed_still_reads(world, monkeypatch):
    # Codex's stream-time base called .start on _resolve_stream's None when the stream had no
    # activity row and wasn't listed: an AttributeError inside the tool
    wid = world.new_moments[0]
    counts = world.page.counts
    monkeypatch.setattr(world.page, "counts", lambda sid, now: (counts(sid, now)[0], None))
    monkeypatch.setattr(world.page, "streams", lambda now: [])
    res, used = agent._tool_read_window_chat(world.page, {"window_id": wid}, seen=[])
    assert "error" not in res and used == [wid]


def test_unrecognized_first_object_shares_the_single_format_retry(world):
    bad = {'action': 'unsupported', 'details': 'ignore-me'}
    result, calls = _run(world, bad, TOOL, ANSWER)
    assert result.status == 'ok' and len(calls) == 3
    assert 'ignore-me' not in str(calls[1])
    assert result.tools_used == ['get_stream_overview']
    result, calls = _run(world, bad, bad, TOOL, ANSWER)
    assert result.status == 'fallback' and len(calls) == 2


def test_one_format_retry_covers_both_unreadable_json_and_an_unusable_object(world):
    bad = {"action": "unsupported", "details": "ignore-me"}
    # The object spends the retry, so unreadable JSON next is the end.
    result, calls = _run(world, bad, narrator.StepFailed("bad_json"), TOOL, ANSWER)
    assert result.status == "fallback" and len(calls) == 2
    # And the other way round.
    result, calls = _run(world, narrator.StepFailed("bad_json"), bad, TOOL, ANSWER)
    assert result.status == "fallback" and len(calls) == 2


@pytest.mark.parametrize("empty", [None, "", "   ", 5])
def test_a_first_answer_with_no_text_gets_the_format_retry(world, empty):
    result, calls = _run(world, {"action": "answer", "answer": empty}, TOOL, ANSWER)
    assert result.status == "ok" and result.answer == ANSWER["answer"] and len(calls) == 3


@pytest.mark.parametrize("wrong", [
    {"answer": "discard-me", "citations": []},
    {"action": "answer", "text": "discard-me", "citations": []},
])
def test_selected_answer_retries_wrong_fields_without_accepting_them(world, wrong):
    result, calls = _run(world, wrong, ANSWER, span=[0, 90])
    assert result.status == "ok" and result.answer == ANSWER["answer"]
    assert len(calls) == 2 and "discard-me" not in str(calls[1])
    for reminder in (agent.STRETCH_NOTE, calls[1][-1]["content"]):
        assert '"action":"answer"' in reminder and '"window_ids"' in reminder
    failed, calls = _run(world, wrong, wrong, ANSWER, span=[0, 90])
    assert failed.status == "fallback" and failed.answer is None and len(calls) == 2
