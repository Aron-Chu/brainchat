"""The private MCP server end to end: the sentinel leak test and a stdio smoke test.

The world is made up (``mcpkit``): every chat line holds its window's marker and an ``@s<N>``
mention. Every tool is called through the server with many arguments, good and bad; no reply may
hold a marker, a speaker tag or ``@``. Skipped unless the ``mcp`` extra is installed
(``uv run --extra mcp pytest``).
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys

import anyio
import httpx
import pytest
from mcpkit import NOW, leaks, marked_world, places

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

from brainchat_mcp import server as srv  # noqa: E402
from brainchat_mcp import tools  # noqa: E402
from brainchat_mcp.tools import Env  # noqa: E402
from chatbrain import cli, paths  # noqa: E402
from chatbrain.doctor import Probes, WindowsState  # noqa: E402

ANSWERS = {"brainchat_ask", "brainchat_find"}
ALL = {t.name for t in tools.TOOLS}  # Tier 0 and the two answer tools
# Start the real server as ``chatbrain mcp``, with Credential Manager reads off as conftest has them.
LAUNCH = (
    "from chatbrain import keystore; keystore.read_secret = lambda *a, **k: None; "
    "from chatbrain import cli; raise SystemExit(cli.main(['mcp']))"
)


def fake_probes() -> Probes:
    return Probes(
        windows=lambda drive: WindowsState(bitlocker=1, task_found=True, task_result=0),
        file_history_config=lambda: None,
        profile=lambda: None,
        ollama_version=lambda: "0.31.2",
        env_values=lambda name: (None,),
        gateway_key_source=lambda: None,
        label_studio_up=lambda: False,
        disk_free_bytes=lambda drive: 50_000_000_000,
    )


def _ollama_down(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


def calls(marker: str) -> list[tuple[str, dict]]:
    """Every tool with good and bad arguments, chat-shaped ones included; then names never offered."""
    bad = f"{marker} @s1 s2"
    return [
        ("brainchat_status", {}), ("brainchat_status", {"path": bad}),
        ("brainchat_doctor", {}), ("brainchat_doctor", {"verbose": True}),
        ("brainchat_eval_run", {"limit": 5}), ("brainchat_eval_run", {"mode": "agent"}),
        ("brainchat_eval_run", {"provider": "ollama", "limit": 2}),
        ("brainchat_eval_run", {"provider": "ollama", "mode": "agent", "limit": 2}),
        ("brainchat_eval_run", {"provider": bad}), ("brainchat_eval_run", {"provider": "modelgateway"}),
        ("brainchat_eval_run", {"limit": 0}),
        ("brainchat_demo_run", {"seed": 2}), ("brainchat_demo_run", {"seed": -1}),
        ("brainchat_demo_run", {"seed": 2, "with_ollama": bad}),
        ("brainchat_ask", {"question": bad}), ("brainchat_ask", {"question": "what was the biggest moment"}),
        ("brainchat_ask", {"question": "hi", "stream_id": bad}), ("brainchat_find", {"phrase": bad}),
        ("brainchat_find", {"emote": bad}), ("brainchat_find", {}), ("brainchat_search_chat", {"q": bad}),
        ("brainchat_read_window_chat", {"window_id": bad}), ("brainchat_run_sql", {"sql": "SELECT text FROM messages"}),
        ("brainchat_export", {}), ("brainchat_train_run", {"rung": 0, "seed": 1}), (bad, {}),
    ]  # fmt: skip


@pytest.fixture
def world(tmp_path, monkeypatch):
    data = tmp_path / "fakedata"
    markers = marked_world(data)
    monkeypatch.setenv(paths.ENV_VAR, str(data))
    for var in ("MODELGATEWAY_API_KEY", "MODEL_GATEWAY_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    # Ollama is down in these tests, whatever runs on this PC.
    monkeypatch.setattr(
        cli, "_ollama_client",
        lambda: httpx.Client(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(_ollama_down)),
    )  # fmt: skip
    return Env(data=data, clock=lambda: NOW, probes=fake_probes()), markers


def run_session(env: Env, body):
    """``body(client)`` against the server on ``env``, in process."""

    async def main():
        async with Client(srv.build(env)) as client:
            return await body(client)

    return anyio.run(main)


def wire(result) -> dict:
    """A result as it goes over the wire (camelCase keys)."""
    return result.model_dump(mode="json", by_alias=True)


def test_no_reply_leaks_chat(world):
    env, markers = world
    marker = sorted(markers)[0]
    plan = calls(marker)

    async def body(client: Client):
        replies = [("list_tools", wire(await client.list_tools()))]
        replies.append(("list_prompts", wire(await client.list_prompts())))
        replies.append(("get_prompt", wire(await client.get_prompt("weekly_check"))))
        for name, args in plan:
            replies.append((name, wire(await client.call_tool(name, args))))
        return replies

    replies = run_session(env, body)
    named = places(env.data)
    for name, reply in replies:
        # the answer tools name channels and stream_ids, as the owner allowed; nothing else may show
        assert leaks(reply, markers, allowed=named if name in ANSWERS else ()) == [], name
        assert str(env.data) not in json.dumps(reply), name
    by_call = list(zip(plan, [r for _, r in replies[3:]], strict=True))
    assert {name for (name, _), r in by_call if not r["isError"]} == ALL  # every tool ran at least once
    for (name, _args), r in by_call:
        if r["isError"]:
            assert tools._CODE.fullmatch(r["content"][0]["text"]), (name, r["content"][0]["text"])
        else:
            assert r["structuredContent"] == json.loads(r["content"][0]["text"])
            tools.check(tools.BY_NAME[name], r["structuredContent"])
    codes = {r["content"][0]["text"] for _, r in by_call if r["isError"]}
    assert {"invalid_arguments", "unknown_tool", "agent_mode_needs_ollama", "give_phrase_or_emote"} <= codes
    ollama_runs = [r["structuredContent"] for (n, a), r in by_call if a.get("provider") == "ollama" and not r["isError"]]
    assert [(r["exit_code"], r["problem"]) for r in ollama_runs] == [(1, "unreachable")] * 2


def test_a_reply_that_breaks_its_schema_fails_the_call(world, monkeypatch):
    env, markers = world
    line = f"{sorted(markers)[0]} @s1"  # a chat line's tail where a code belongs
    tool = tools.BY_NAME["brainchat_status"]
    leaky = dataclasses.replace(tool, run=lambda e, a: {**tools.status(e, a), "scheme_version": line})
    monkeypatch.setitem(tools.BY_NAME, "brainchat_status", leaky)

    async def body(client: Client):
        return await client.call_tool("brainchat_status", {})

    r = run_session(env, body)
    assert r.is_error and r.content[0].text == "output_refused" and r.structured_content is None
    assert leaks(wire(r), markers) == []


def test_the_listed_tools_carry_schemas_and_annotations(world):
    env, _ = world

    async def body(client: Client):
        return (await client.list_tools()).tools, (await client.list_prompts()).prompts

    listed, prompts = run_session(env, body)
    assert {t.name for t in listed} == ALL
    for t in listed:
        spec = tools.BY_NAME[t.name]
        a = t.annotations
        assert (a.read_only_hint, a.destructive_hint, a.idempotent_hint, a.open_world_hint) == (
            spec.read_only, spec.destructive, spec.idempotent, spec.open_world,
        )  # fmt: skip
        assert t.input_schema["type"] == "object" and t.input_schema.get("additionalProperties") is False
        assert t.output_schema == spec.output.model_json_schema()
    assert [(p.name, p.title) for p in prompts] == [("weekly_check", "Weekly check")]


def _server_env(data) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in {paths.ENV_VAR, "MODELGATEWAY_API_KEY", "MODEL_GATEWAY_API_KEY"}}
    if data is not None:
        env[paths.ENV_VAR] = str(data)
    return env


def test_it_refuses_to_start_without_a_data_folder():
    done = subprocess.run(
        [sys.executable, "-c", LAUNCH], env=_server_env(None), capture_output=True, timeout=60,
        stdin=subprocess.DEVNULL, check=False,
    )  # fmt: skip
    assert done.returncode == 2 and b"refused to start: data folder not_set" in done.stderr
    assert done.stdout == b""


@pytest.mark.parametrize("mode", ["legacy", "auto"])  # the initialize handshake, and 2.x's own negotiation
def test_stdio_smoke_lists_the_tools_and_survives_printing(world, mode):
    env, markers = world
    params = StdioServerParameters(command=sys.executable, args=["-c", LAUNCH], env=_server_env(env.data))

    async def main():
        with anyio.fail_after(240):
            async with Client(params, mode=mode) as client:
                listed = await client.list_tools()
                prompts = await client.list_prompts()
                status = await client.call_tool("brainchat_status", {})
                demo = await client.call_tool("brainchat_demo_run", {"seed": 4})  # chatbrain prints a lot here
                return listed, prompts, status, demo

    listed, prompts, status, demo = anyio.run(main)
    assert {t.name for t in listed.tools} == ALL
    assert [p.name for p in prompts.prompts] == ["weekly_check"]
    assert not status.is_error and status.structured_content["store"] == "present"
    assert not demo.is_error and demo.structured_content["ok"] is True
    for r in (status, demo):
        assert leaks(wire(r), markers) == []
