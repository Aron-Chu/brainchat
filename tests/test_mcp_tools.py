"""The private MCP server's tools and their output schemas, called without the server.

The answer tools' own checks are in ``test_mcp_ask.py``.

These run without the ``mcp`` extra; ``test_mcp_server.py`` drives the same tools through the server.
"""

from __future__ import annotations

import json
import os
import re
import sys

import httpx
import pytest
from mcpkit import NOW, leaks, marked_world

import brainchat_mcp
from brainchat_mcp import tools
from brainchat_mcp.tools import Env, ToolFailed
from chatbrain import cli, doctor, paths
from chatbrain.doctor import Probes, WindowsState
from chatbrain.store import Store

TIER0 = {"brainchat_status", "brainchat_doctor", "brainchat_demo_run", "brainchat_eval_run"}
ANSWERS = {"brainchat_ask", "brainchat_find"}  # the owner's decision of 9 Dec 2026: answers only
NEVER_OFFERED = {  # chat lines, SQL, export, import, and anything that deletes or trains
    "brainchat_search_chat", "brainchat_read_window_chat", "brainchat_run_sql", "brainchat_export",
    "brainchat_import", "brainchat_expire_run", "brainchat_deletions_apply", "brainchat_train_run",
}  # fmt: skip


def fake_probes() -> Probes:
    return Probes(
        windows=lambda drive: WindowsState(bitlocker=8, task_found=False),
        file_history_config=lambda: None,
        profile=lambda: None,
        ollama_version=lambda: None,
        env_values=lambda name: (None,),
        gateway_key_source=lambda: None,
        label_studio_up=lambda: False,
        disk_free_bytes=lambda drive: 50_000_000_000,
    )


@pytest.fixture
def world(tmp_path, monkeypatch):
    data = tmp_path / "fakedata"
    markers = marked_world(data)
    monkeypatch.setenv(paths.ENV_VAR, str(data))  # the server's data folder: made-up, under tmp_path
    return Env(data=data, clock=lambda: NOW, probes=fake_probes()), markers


# --- the tool set and its schemas ---------------------------------------------------------------------


def test_the_tool_set_is_tier_0_and_the_two_answer_tools():
    assert set(tools.BY_NAME) == TIER0 | ANSWERS and len(tools.TOOLS) == len(TIER0 | ANSWERS)
    assert not set(tools.BY_NAME) & NEVER_OFFERED
    for t in tools.TOOLS:
        assert t.name.startswith("brainchat_") and not t.destructive
        assert t.description and "\n" not in t.description
        for name in t.args.model_json_schema().get("properties", {}):
            assert not re.search(r"path|sql|query|window|file", name), (t.name, name)
            if t.name in TIER0:
                assert not re.search(r"question|stream|channel", name), (t.name, name)
    assert {t.name for t in tools.TOOLS if t.read_only} == {"brainchat_status", "brainchat_doctor", "brainchat_find"}
    assert [t.name for t in tools.TOOLS if t.uses_model] == ["brainchat_ask"]


def _walk(node, where="$"):
    if isinstance(node, dict):
        yield where, node
        for k, v in node.items():
            yield from _walk(v, f"{where}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, f"{where}[{i}]")


@pytest.mark.parametrize("name", sorted(TIER0 | ANSWERS))
def test_every_output_schema_is_closed_and_every_string_has_a_shape(name):
    schema = tools.BY_NAME[name].output.model_json_schema()
    objects = strings = 0
    for where, node in _walk(schema):
        if node.get("type") == "object":
            objects += 1
            assert node.get("additionalProperties") is False, where
        if node.get("type") == "string":
            strings += 1
            assert "pattern" in node or "enum" in node or "const" in node, where
            if "pattern" in node:
                assert node["pattern"].startswith("^") and node["pattern"].endswith("$"), where
    assert objects >= 1 and json.dumps(schema)


@pytest.mark.parametrize(
    "pattern, good, bad",
    [
        (tools.CODE_PATTERN, ["not_set", "stale", "s", "suspended", "cb_labels_2026_11_06_v1"],
         ["s12", "s1", "two words", "@s2", "Not_A_Code", "", "unset\n", "a" * 49]),
        (tools.VERSION_PATTERN, ["0.31.2", "0.31.2-rc1"], ["0.31", "v0.31.2", "0.31.2 extra"]),
        (tools.TIMESTAMP_PATTERN, ["2026-12-07T12:00:00Z", "2026-12-07T12:00:00.123456+01:00"],
         ["yesterday", "2026-12-07", "2026-12-07 12:00:00Z"]),
    ],
)  # fmt: skip
def test_the_string_shapes(pattern, good, bad):
    for s in good:
        assert re.search(pattern, s), s
    for s in bad:
        assert not re.fullmatch(pattern, s), s


def _status_reply(**changes):
    reply = {"scheme_version": "cb_labels_2026_11_06_v1", "checked_at": "2026-12-07T12:00:00Z", "store": "missing"}
    return {**reply, **changes}


def test_a_matching_reply_passes_whole():
    reply = _status_reply()
    assert tools.check(tools.BY_NAME["brainchat_status"], reply) is reply


@pytest.mark.parametrize(
    "changes",
    [
        {"extra": 1},  # an unknown key
        {"messages": True},  # a bool is not a count
        {"messages": "3"},
        {"messages": -1},
        {"store": "maybe"},
        {"scheme_version": "two words"},  # free text
        {"scheme_version": "s12"},  # a speaker tag
        {"checked_at": "yesterday"},
        {"suggestions": [{"code": "answers", "n": 1, "text": "x"}]},
        {"suggestions": [{"code": "@s1", "n": 1}]},
        {"labels_by_origin": {"aron": 1, "synthetic": 2, "s3": 1}},
        {"deletion_check": {"state": "fresh", "age_hours": float("nan")}},
    ],
)  # fmt: skip
def test_a_mismatch_fails_the_call_instead_of_stripping(changes):
    with pytest.raises(ToolFailed) as info:
        tools.check(tools.BY_NAME["brainchat_status"], _status_reply(**changes))
    assert info.value.code == "output_refused"


def test_a_doctor_reply_with_free_text_fails():
    reply = {"no": 0, "unknown": 0, "checks": [{"name": "bitlocker", "ok": True, "code": "on", "version": "on s1"}]}
    with pytest.raises(ToolFailed):
        tools.check(tools.BY_NAME["brainchat_doctor"], reply)


# --- every tool on a marked world ---------------------------------------------------------------------


def test_status_and_doctor_return_counts_and_no_chat(world):
    env, markers = world
    status = tools.call(env, "brainchat_status", {})
    assert status["store"] == "present" and status["windows"]["total"] == 80 and status["messages"] > 0
    assert status["streams"] >= 1
    assert status["labels_by_origin"] == {"aron": 0, "synthetic": status["windows"]["total"]}
    assert status["queue"]["assigned_blind"] + status["queue"]["assigned_suggested"] == 80
    assert status["queue"]["repeats_due"] > 0
    assert status["deletion_check"]["state"] == "fresh" and status["deletion_check"]["age_hours"] == 0.0
    assert status["held"]["inbox_files"] == 0  # the deletion check waits; it isn't an export
    checks = tools.call(env, "brainchat_doctor", {})
    assert len(checks["checks"]) == len(doctor.LABELS) and checks["unknown"] == 0
    assert checks["no"] == sum(c["ok"] is False for c in checks["checks"]) >= 3
    for reply in (status, checks):
        assert leaks(reply, markers) == []
        assert str(env.data) not in json.dumps(reply)


def test_the_world_fills_main_s_newer_tables(world):
    # So the leak checks cover them: emote counts (/4), watch_* and pick_*, each holding markers.
    env, markers = world
    with Store(env.data / cli.DB_NAME) as store, store.lock:
        n = {
            t: store.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # noqa: S608 (fixed names)
            for t in ("watch_channels", "watch_vods", "watch_runs", "watch_refetched", "pick_vods", "pick_channels",
                      "pick_flagged", "pick_outbox", "pick_link")
        }  # fmt: skip
        emotes, streams = store.conn.execute(
            "SELECT COUNT(emotes_json), COUNT(*) FROM stream_activity"
        ).fetchone()  # fmt: skip
    assert all(n.values()), n
    assert emotes == streams > 0
    assert {"zqtitle01", "ZqEmote01", "zqclip01", "zqwatchnote", "zqpickbody", "zqrunnote"} <= markers
    for name in ("brainchat_status", "brainchat_doctor"):
        assert leaks(tools.call(env, name, {}), markers) == []


def test_bad_arguments_fail_with_a_code_only(world):
    env, _ = world
    for name, args in (
        ("brainchat_status", {"path": "C:\\anything"}),
        ("brainchat_demo_run", {"seed": -1}),
        ("brainchat_demo_run", {"seed": "@s1 hello"}),
        ("brainchat_eval_run", {"provider": "modelgateway"}),  # no hosted provider here
        ("brainchat_eval_run", {"limit": 0}),
        ("brainchat_ask", {}),
        ("brainchat_ask", {"question": "x" * 301}),
        ("brainchat_find", {"phrase": "hype", "limit": 11}),
        ("brainchat_run_sql", {}),
    ):
        with pytest.raises(ToolFailed) as info:
            tools.call(env, name, args)
        assert info.value.code in {"invalid_arguments", "unknown_tool"}


def test_eval_keyword_path_on_made_up_questions(world):
    env, markers = world
    reply = tools.call(env, "brainchat_eval_run", {"limit": 10})
    assert reply["provider"] == "none" and reply["questions"] == 10
    assert reply["model"] is None and reply["bar_met"] is None
    assert 0 <= reply["keyword"]["filters"] <= reply["keyword"]["intent"] <= 10
    assert leaks(reply, markers) == []
    with pytest.raises(ToolFailed) as info:
        tools.call(env, "brainchat_eval_run", {"mode": "agent"})
    assert info.value.code == "agent_mode_needs_ollama"


def test_eval_with_ollama_down_says_unreachable(world, monkeypatch):
    env, _ = world

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(
        cli, "_ollama_client", lambda: httpx.Client(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(refuse))
    )  # fmt: skip
    for mode in ("classic", "agent"):
        reply = tools.call(env, "brainchat_eval_run", {"provider": "ollama", "mode": mode, "limit": 3})
        assert (reply["exit_code"], reply["problem"]) == (1, "unreachable")


def test_an_empty_data_folder_reads_as_missing(tmp_path):
    env = Env(data=tmp_path / "empty", clock=lambda: NOW)
    assert tools.call(env, "brainchat_status", {})["store"] == "missing"
    assert not (tmp_path / "empty").exists()


def test_the_demo_runs_in_a_scratch_folder_it_deletes(world, tmp_path, monkeypatch):
    env, markers = world
    made: list[str] = []
    real_mkdtemp = tools.tempfile.mkdtemp

    def mkdtemp(prefix: str) -> str:
        made.append(real_mkdtemp(prefix=prefix, dir=tmp_path))
        return made[-1]

    monkeypatch.setattr(tools.tempfile, "mkdtemp", mkdtemp)
    before = sorted(p.name for p in env.data.iterdir())
    reply = tools.call(env, "brainchat_demo_run", {"seed": 3})
    assert reply["ok"] and reply["windows"]["total"] > 0 and reply["model_rungs"] == [0, 1]
    assert reply["windows"]["expired"] > 0 and reply["labels"] > 0
    assert leaks(reply, markers) == []
    assert made and not any(os.path.exists(p) for p in made)
    assert sorted(p.name for p in env.data.iterdir()) == before  # the data folder is untouched


# --- chatbrain mcp without the extra ------------------------------------------------------------------


def test_chatbrain_mcp_says_how_to_install_the_extra(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mcp", None)  # as if the extra were not installed
    monkeypatch.delitem(sys.modules, "brainchat_mcp.server", raising=False)
    monkeypatch.delattr(brainchat_mcp, "server", raising=False)
    assert cli.main(["mcp"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "uv run --extra mcp chatbrain mcp" in captured.err
