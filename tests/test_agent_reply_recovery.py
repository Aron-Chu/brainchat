"""Offline reply handling with scripted replies and invented recordings."""

import json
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
    # A format retry may spend another call, but cannot restore a rejected
    # answer or earn a second chance to invent a number.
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
    assert agent.tidy_answer("First. Second. Third.", question) == "First."
    qualified = "Chat laughed. Only part of the stream has chat."
    assert agent.tidy_answer(qualified, question) == qualified


@pytest.mark.parametrize("question", [
    "What else could they try besides that?", "Did anyone suggest anything else?",
    "Could we make a clip from there?", "What should they have chosen instead?",
    "What did chat say when that happened?", "How loud were they at that point?",
])
def test_followups_can_use_a_single_citation_in_the_current_thread(page, question):
    sid = agent_eval.SYNTHETIC_STREAM_ID
    wid = "tw999000222-m-00600"
    last = {"window_ids": [wid], "answer_excerpt": "A wrong pick [1]."}
    assert agent._prior_moment(page, question, [last], sid).window_id == wid
    assert not agent._prior_moment(page, question, [], sid)
    assert not agent._prior_moment(page, question, [last | {"answer_excerpt": ""}], sid)
    assert not agent._prior_moment(page, question, [last | {"window_ids": [wid, "other"]}], sid)
    assert not agent._prior_moment(page, question, [last], "no-such-stream")


@pytest.mark.parametrize("question", [
    "What else was worth clipping before that?", "Was anything else suggested in the previous VOD?",
    "What else is worth clipping this week?", "What about the previous stream instead?",
    "What about at 2:05 instead?", "Who won the game?", "What did chat mention first?",
    "Compare all of those.", "What else is happening today?", "What happened earlier there?",
])
def test_prior_citation_does_not_redirect_a_fresh_scope(page, question):
    last = {"window_ids": ["tw999000222-m-00600"], "answer_excerpt": "A wrong pick [1]."}
    assert agent._prior_moment(page, question, [last], agent_eval.SYNTHETIC_STREAM_ID) is None


def test_list_followup_reads_the_displayed_moment_and_keeps_later_tools_inside_it(page, monkeypatch):
    first, second = "tw999000111-m-00300", "tw999000111-m-01080"
    prior = [{"question": "Clip picks?", "answer_excerpt": "A cheer [2], then a laugh [1].",
              "window_ids": [first, second]}]
    monkeypatch.setattr(agent, "_thread_context", lambda *_: prior)
    reply = Mock(side_effect=[
        {"action": "tool", "tool": "top_emotes", "args": {"window_id": first}},
        {"action": "answer", "answer": "Chat celebrated [1].", "window_ids": [second]},
    ])
    row = {"question": "Which emote led for the first clip you mentioned?", "id": 2, "thread_id": 1}
    nr = SimpleNamespace(state=narrator.State, model="script", chat_json=reply)
    result = agent.run_agent(page, nr, row, {"notes": {"stream_id": agent_eval.SYNTHETIC_STREAM_ID}}, threading.Event())
    assert result.status == "ok" and result.cited == [second]
    assert result.tools_used == [agent.STRETCH_TOOL, "top_emotes"]
    assert second in result.evidence_text and first not in result.evidence_text
    assert json.loads(reply.call_args.args[0][1]["content"])["previously_cited_window_id"] == second


def test_failed_list_never_turns_a_hidden_keyword_hit_into_a_clip(page, monkeypatch):
    wid = "tw999000111-m-00300"
    prior = [{"question": "Show me some clips", "answer_excerpt": None, "window_ids": [wid]}]
    monkeypatch.setattr(agent, "_thread_context", lambda *_: prior)
    reply = Mock(side_effect=[OVERVIEW, {"action": "answer", "answer": "Which Moment did you mean?"}])
    row = {"question": "What happened in the second one you listed?", "id": 2, "thread_id": 1}
    nr = SimpleNamespace(state=narrator.State, model="script", chat_json=reply)
    result = agent.run_agent(page, nr, row, {"notes": {"stream_id": agent_eval.SYNTHETIC_STREAM_ID}}, threading.Event())
    assert wid not in result.evidence_text and wid not in json.dumps(reply.call_args.args[0])
    assert "reference_unresolved" in json.loads(reply.call_args.args[0][1]["content"])


def test_retry_after_last_read_does_not_offer_another_tool_call(page):
    calls = [OVERVIEW] * agent.MAX_TOOL_CALLS
    reply = Mock(side_effect=[*calls, narrator.StepFailed("bad_json"), {"action": "answer", "answer": "Chat cheered."}])
    result = _run(page, SimpleNamespace(state=narrator.State, model="script", chat_json=reply))
    assert result.status == "ok"
    reminder = reply.call_args.args[0][-1]["content"]
    assert '"action":"tool"' not in reminder
    assert "answer" in reminder and "refuse" in reminder and "JSON" in reminder
