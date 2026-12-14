"""Prompt contracts use the real handlers and the shipped files, independent of any hosted model."""

from __future__ import annotations

import ast
import inspect
import json
import re

from chatbrain import gateway, narrator, prompts, scheme
from chatbrain.ask import agent, agent_eval, query


def test_manual_lists_the_tools_and_arguments_the_engine_actually_reads():
    manual = prompts.SOURCE["tools.md"]
    entries = re.findall(r"^- (\w+)\(([^)]*)\)", manual, re.M)
    assert len(entries) == len(agent.TOOL_NAMES)
    assert {tool for tool, _ in entries} == agent.TOOL_NAMES
    assert f"up to {agent.MAX_TOOL_CALLS} calls" in manual
    dispatch = ast.parse(inspect.getsource(agent._run_agent))
    called = {
        node.func.id.removeprefix("_tool_")
        for node in ast.walk(dispatch)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.startswith("_tool_")
    }
    assert called == agent.TOOL_NAMES
    for tool, params in entries:
        tree = ast.parse(inspect.getsource(getattr(agent, f"_tool_{tool}")))
        reads = {
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "args" and node.func.attr == "get"
            and isinstance(node.args[0], ast.Constant)
        }
        args = params.split(", ")
        assert {name.rstrip("?") for name in args} == reads, tool
        assert {name for name in args if not name.endswith("?")} == {
            "read_window_chat": {"window_id"}, "run_sql": {"query"},
        }.get(tool, set())


def test_examples_are_distinct_fiction_with_valid_tools_and_no_eval_questions():
    examples = prompts.EXAMPLES
    assert 12 <= len(examples) <= 20
    assert {"reaction", "count", "game", "compare", "range", "Moment", "follow-up", "refusal", "unknown"} <= {
        ex["family"] for ex in examples
    }
    questions = {ex["question"].casefold() for ex in examples}
    assert len(questions) == len(examples)
    assert questions.isdisjoint(c.q.casefold() for c in agent_eval.load_bank())
    for ex in examples:
        assert ex["evidence"] and ex["why"] and ex["answer"]
        assert len(narrator.sentences(ex["answer"])) == 1
        assert not agent.has_raw_handle(ex["answer"])
        assert len(ex["tool_calls"]) <= agent.MAX_TOOL_CALLS
        assert bool(ex["tool_calls"]) == (ex["family"] != "refusal")
        for call in ex["tool_calls"]:
            assert call["tool"] in agent.TOOL_NAMES | {agent.STRETCH_TOOL}
            assert isinstance(call["args"], dict)
        if ex.get("show"):
            assert ex["answer"] in agent.AGENT_SYSTEM
        if "caption" in ex:
            assert ex["caption"] in narrator.CAPTION_SYSTEM
            assert not narrator.check_caption(ex["caption"], facts={"F1": "8:12"}, cause_note=None, cites=1)


def test_no_prompt_uses_a_stale_query_shape():
    blank = prompts.SOURCE["classic.md"].split("Blank query: ", 1)[1]
    assert json.loads(blank) == query.blank()
    for _, _, example in narrator.EXAMPLES:
        assert set(example) <= set(query.KEYS)


def test_one_shared_voice_and_rules_with_content_versions(monkeypatch):
    classic = narrator.read_system({}, scheme.load())
    for system in (agent.AGENT_SYSTEM, classic, narrator.CAPTION_SYSTEM):
        for key in prompts.SHARED:
            assert prompts.SOURCE[key].strip() in system
    assert prompts.SOURCE["hosted-read.md"].strip() in gateway._GATEWAY_READ_ADDENDUM
    for files, version in ((prompts.AGENT, agent.AGENT_PROMPT_VERSION), (prompts.CLASSIC, narrator.PROMPT_VERSION)):
        assert re.fullmatch("[0-9a-f]{12}", version) and version == prompts.version(files)
        for key in files:
            with monkeypatch.context() as m:
                m.setitem(prompts.SOURCE, key, prompts.SOURCE[key] + "\nA revision.")
                assert prompts.version(files) != version


def test_versions_cover_the_assembled_text_and_every_shipped_file(monkeypatch):
    # every file the loader reads is in a version, the suggest addendum included
    assert set(prompts.load()) == set(prompts.AGENT) | set(prompts.CLASSIC)
    assert "hosted-suggest.md" in prompts.CLASSIC
    built = prompts.systems()
    assert built["agent"] == agent.AGENT_SYSTEM and built["caption"] == narrator.CAPTION_SYSTEM
    assert built["classic"] == prompts.CLASSIC_SYSTEM
    # wording added in Python (the examples' header and their "q → a" lines) changes the version
    before = prompts.version(prompts.AGENT)
    with monkeypatch.context() as m:
        m.setattr(prompts, "ILLUSTRATIONS", prompts.ILLUSTRATIONS + " Changed.")
        changed = prompts.version(prompts.AGENT)
        assert re.fullmatch("[0-9a-f]{12}", changed) and changed != before
    for key, files in (("agent", prompts.AGENT), ("classic", prompts.CLASSIC), ("caption", prompts.CLASSIC)):
        before = prompts.version(files)
        with monkeypatch.context() as m:
            m.setattr(prompts, "systems", lambda key=key: built | {key: built[key] + "\nMore."})
            assert prompts.version(files) != before, key


def test_the_loader_drops_a_bom_and_skips_blank_jsonl_lines(tmp_path):
    for name, text in prompts.SOURCE.items():
        (tmp_path / name).write_bytes(("﻿" + text).replace("\n", "\r\n").encode("utf-8"))
    assert prompts.load(tmp_path) == prompts.SOURCE  # so a BOM or CRLF never changes a version
    for name in ("examples.jsonl", "classic-examples.jsonl"):
        with (tmp_path / name).open("a", encoding="utf-8", newline="") as f:
            f.write("\r\n\r\n  \r\n")
    loaded = prompts.load(tmp_path)
    assert prompts.jsonl(loaded["examples.jsonl"]) == prompts.EXAMPLES
    assert prompts.jsonl(loaded["classic-examples.jsonl"]) == prompts.CLASSIC_EXAMPLES


def test_citations_are_numbered_the_way_the_grounding_check_reads_them():
    # grounding_problems maps [n] to the answer's own window_ids[n-1], not to the order results came in
    assert "numbered by its position in your window_ids list" in agent.AGENT_SYSTEM
    assert "in order of unique window_ids returned" not in agent.AGENT_SYSTEM
    evidence = json.dumps({"windows": [{"window_id": w} for w in ("fake-a", "fake-b", "fake-c")]})
    assert agent.grounding_problems("Chat cheered [1].", ["fake-c"], evidence, lambda w: True) == []
    assert agent.grounding_problems("Chat cheered [3].", ["fake-c"], evidence, lambda w: True) == [
        "citation [3] has no window_id"
    ]


def test_the_manual_names_what_the_tools_take_and_return():
    manual = prompts.SOURCE["tools.md"]
    # the overview's rows carry distinct_posters and joining_posters, never a bare posters field
    assert not re.search(r"\bposters\b", manual) and "distinct_posters" in manual and "joining_posters" in manual
    # top_emotes reads no emote argument (checked against the code above), so a tag goes to search_chat
    assert "search_chat's emote" in agent.AGENT_SYSTEM and "or top_emotes" not in agent.AGENT_SYSTEM
