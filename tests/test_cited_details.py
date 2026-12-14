"""Claims attached to an otherwise valid citation must have support in that read."""
import json

import pytest

from chatbrain.ask import agent
from test_ask_reliability import SID, WIN, _ask, page


def _reads():
    return [json.dumps({"windows": [
        {"window_id": "fake-a", "lines": "[0:10] s1: the purple glider got over the tower on try 8"},
        {"window_id": "fake-b", "lines": "[3:30] s1: yellow glider won the derby on try 5"},
    ]})]


@pytest.mark.parametrize("answer", [
    "The yellow glider cleared the tower [1].",
    "The purple glider cleared it and won the derby [1].",
    'Chat said “yellow glider” [1].',
    "The glider made it on attempt 5 [1].",
    "Yellow glider cleared the tower [1].",
    "The yellow glider cleared the tower. [1] One glider won the derby. [2]",
])
def test_another_read_cannot_supply_the_cited_detail(answer):
    assert agent._cited_detail_problems(answer, ["fake-a", "fake-b"], _reads())


@pytest.mark.parametrize("answer", [
    "The purple glider cleared the tower on attempt 8 [1].",
    "Chat didn't say they won the derby [1].",
    "The glider made it [1]. The yellow glider won the derby [2].",
    "One cleared the tower and the other won the derby [1] [2].",
    'Chat said “yellow glider” [2].',
    "It was a close call [1].",
    "One glider cleared the tower. [1] The yellow glider won the derby. [2]",
])
def test_paraphrases_and_multiple_citations(answer):
    assert not agent._cited_detail_problems(answer, ["fake-a", "fake-b"], _reads())


def test_search_results_and_nearby_lines_stay_with_their_window():
    parts = [json.dumps({"sample_lines": "[0:10 | fake-a] s1: red flag", "nearby_context": "[0:25 | fake-b] s2: blue flag"})]
    assert agent._cited_detail_problems('They saw a blue flag [1].', ["fake-a"], parts)
    assert not agent._cited_detail_problems('They saw a blue flag [1].', ["fake-b"], parts)


def test_valid_citation_with_a_new_prize_gets_one_correction(page):
    result, calls = _ask(
        page, "What did chat celebrate in this part?",
        {"action": "answer", "answer": "They beat her and won the championship [1].", "window_ids": [WIN]},
        {"action": "answer", "answer": "Chat celebrated beating her [1].", "window_ids": [WIN]},
        stream_id=SID, span=(1076, 1084),
    )
    assert len(calls) == 2 and calls[-1].startswith("Answer rejected")
    assert result.line == ["Chat celebrated beating her [1]."] and result.ids == [WIN]


def _one(line):
    return [json.dumps({"window_id": "fake-a", "lines": f"[1:00] s1: {line}"})]


@pytest.mark.parametrize(("line", "answer"), [
    ("his face and the chat KEKW", "His face went red and chat lost it [1]."),
    ("dead again in this redemption arc", "He died again in Red Dead Redemption 2 [1]."),
    ("this hell is brutal", "Chat panicked in Green Hell [1]."),
    ("this hell is brutal", "Green Hell had chat panicking [1]."),
    ("the grey car spun out", "The gray car spun out [1]."),
    ("GG", "He won the match and chat spammed GG [1]."),
    ("congrats!! gz", "A viewer won the giveaway [1]."),
    ("what a speech", "He was winning the crowd over [1]."),
    ("DUB", "They won the round [1]."),
    ("CHAMPIONS CHAMPIONS", "They won the championship [1]."),
])
def test_names_figures_of_speech_and_chat_s_own_win_words_pass(line, answer):
    assert not agent._cited_detail_problems(answer, ["fake-a"], _one(line))


@pytest.mark.parametrize(("line", "answer", "problem"), [
    ("the red car spun out", "The blue car spun out [1].", "never calls the car blue"),
    ("what a speech", "He won the match [1].", "shows no win"),
    ("GG", "They won the trophy [1].", "never mentions the trophy"),
])
def test_an_unsupported_colour_win_or_prize_names_what_to_fix(line, answer, problem):
    [got] = agent._cited_detail_problems(answer, ["fake-a"], _one(line))
    assert problem in got


def test_reads_this_check_cannot_parse_supply_nothing_and_never_fail_the_ask():
    parts = [
        '{"windows": [{"window_id": "fake-a"',  # cut off
        '{"windows": 5, "sample_lines": ["x"], "nearby_context": 7}',
        '{"windows": [5, {"window_id": "fake-a", "lines": 7}]}',
        '{"lines": null}',
        "[1, 2]",
    ]
    assert agent._cited_detail_problems("The yellow glider won the derby [1].", ["fake-a"], parts) == []
