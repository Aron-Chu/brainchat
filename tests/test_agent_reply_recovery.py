"""Offline reply handling with scripted replies and invented recordings."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import pagekit
from chatbrain import narrator, scheme
from chatbrain.ask import agent, agent_eval
from chatbrain.page.app import Page

QUESTION = "Give me the top 3 ReplayForge clip moments from this stream with timestamps and why chat reacted."
OVERVIEW = {"action": "tool", "tool": "get_stream_overview", "args": {}}


@pytest.fixture
def page(tmp_path):
    store, _ = agent_eval.build_synthetic_store(tmp_path, pagekit.NOW)
    try:
        yield Page(
            store, scheme.load(), tmp_path / "models", imported_dir=tmp_path / "imported",
            clock=lambda: pagekit.NOW, review_ids=frozenset(), ask_mode="agent",
        )
    finally:
        store.close()


def _run(page, nr, stop=None):
    row = {"question": QUESTION, "thread_id": 1, "id": 1}
    stored = {"notes": {"stream_id": agent_eval.SYNTHETIC_STREAM_ID}}
    return agent.run_agent(page, nr, row, stored, stop or threading.Event())


def test_an_invented_count_never_survives_a_bad_reply(page):
    # Wave 1 has no format retry: a reply that isn't JSON ends the run, and the rejected answer
    # before it never becomes the answer
    invented = {"action": "answer", "answer": "Chat cheered 98765 times."}
    reply = Mock(side_effect=[OVERVIEW, invented, narrator.StepFailed("bad_json"), invented])
    result = _run(page, SimpleNamespace(state=narrator.State, model="script", chat_json=reply))
    assert result.status == "fallback" and result.answer is None and result.gateway_error is None


@pytest.mark.parametrize("code", ["http_503", "too_long", "empty", "ignored_prompt"])
def test_other_provider_failures_do_not_trigger_a_format_retry(page, code):
    reply = Mock(side_effect=narrator.StepFailed(code))
    result = _run(page, SimpleNamespace(state=narrator.State, chat_json=reply))
    assert result.status == "fallback" and reply.call_count == 1
    assert result.gateway_error == (None if code == "too_long" else code)


@pytest.mark.parametrize("question", [
    "Top-three clips?", "Give me the 3 best moments", "Rank the clips",
    "What are the top 5 emotes?", "Top 3: which clips should I use?",
])
def test_explicit_rankings_keep_the_final_item(question):
    answer = "First [1]. Second [2]. Third [3]."
    assert agent.tidy_answer(answer, question) == answer


@pytest.mark.parametrize("question", ["What happened in the first 3 minutes?", "Was chat busy at 3:05?"])
def test_time_ranges_do_not_request_a_list(question):
    assert agent.tidy_answer("First. Second. Third.", question) == "First. Second."
