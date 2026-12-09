"""BrainChat's private MCP server: MCPServer (MCP Python SDK 2) over stdio, Tier 0 only (7 Dec 2026).
See docs/mcp.md.

An MCP client is another hosted AI, and real chat may reach only ModelGateway, through BrainChat's own
commands. So this server answers with counts, status codes, versions, numbers and timestamps only:

- It refuses to start without a safe ``CHATBRAIN_DATA`` (``paths.resolve``).
- It lists four tools, each with its input and output JSON Schema. ``call_tool`` is the one way in:
  ``tools.call`` checks the arguments, runs the tool off the event loop (one at a time) and checks the
  reply against the tool's output model. Any failure reaches the client as a code alone, never an
  exception's text, which could echo an argument or name a path.
- One prompt, "Weekly check", asks the client to run doctor, status and eval and list what needs the
  owner.
- stdio belongs to the protocol alone: before serving, file descriptors 0 and 1 are moved to the
  protocol's own streams and pointed at the null device, so nothing ``chatbrain`` prints (or a child
  process inherits) can reach the client or corrupt a message.
"""

from __future__ import annotations

import io
import json
import os
import sys
import threading
from typing import Any

import anyio
from mcp import types
from mcp.server.mcpserver import MCPServer
from mcp.server.stdio import stdio_server

from chatbrain import doctor, paths

from . import tools as t

INSTRUCTIONS = (
    "BrainChat's private server, Tier 0: counts, status codes, versions, numbers and timestamps about the"
    " owner's BrainChat setup, plus runs on made-up chat. It never returns chat text, speakers, channels,"
    " names, window IDs or paths, and it can't ask chat questions, search chat, run SQL, delete or train."
)
WEEKLY_CHECK = (
    "Run BrainChat's weekly check. Call brainchat_doctor, then brainchat_status, then brainchat_eval_run"
    " with provider none. Then list what needs the owner, most urgent first: each doctor check that says"
    " no or unknown, a stale deletion check, files still held past their expiry, Label Studio deletions"
    " or compaction pending, repeats due, and an eval that failed or missed its bar. Quote the codes and"
    " counts as the tools give them. If nothing needs the owner, say so in one sentence."
)


class BrainChatServer(MCPServer):
    """MCPServer with its tool path replaced by the checked one (``list_tools``, ``call_tool``)."""

    def __init__(self, env: t.Env) -> None:
        super().__init__(name="brainchat", instructions=INSTRUCTIONS, log_level="WARNING")
        self.env = env
        self._run_lock = threading.Lock()
        self.prompt(
            name="weekly_check",
            title="Weekly check",
            description="Doctor, status and eval, then a list of what needs the owner.",
        )(weekly_check)

    async def list_tools(self) -> list[types.Tool]:
        return [
            types.Tool(
                name=tool.name,
                title=tool.title,
                description=tool.description,
                input_schema=tool.args.model_json_schema(),
                output_schema=tool.output.model_json_schema(),
                annotations=types.ToolAnnotations(
                    title=tool.title,
                    read_only_hint=tool.read_only,
                    destructive_hint=tool.destructive,
                    idempotent_hint=tool.idempotent,
                    open_world_hint=tool.open_world,
                ),
            )
            for tool in t.TOOLS
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> types.CallToolResult:
        try:
            reply = await anyio.to_thread.run_sync(self._call, name, arguments)
        except t.ToolFailed as exc:
            return _failed(exc.code)
        except Exception:
            return _failed("internal_error")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(reply))], structured_content=reply
        )

    def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self._run_lock:  # one tool at a time: they share the store and redirect stdout
            return t.call(self.env, name, arguments)


def _failed(code: str) -> types.CallToolResult:
    """A failed call: the code alone, never an exception's text."""
    return types.CallToolResult(content=[types.TextContent(type="text", text=code)], is_error=True)


def weekly_check() -> str:
    return WEEKLY_CHECK


def build(env: t.Env | None = None) -> BrainChatServer:
    """The server on ``env``, or on ``CHATBRAIN_DATA`` (``paths.UnsafeDataDir`` when that folder is
    unset or unsafe)."""
    return BrainChatServer(env if env is not None else t.Env(data=paths.resolve(os.environ)))


def _claim_stdio() -> tuple[io.BufferedReader, io.BufferedWriter]:
    """Move fds 0 and 1 to the protocol's own streams; point them, and ``sys.stdin``/``sys.stdout``,
    at the null device."""
    sys.stdout.flush()
    proto_in, proto_out = os.dup(0), os.dup(1)
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    os.close(null)
    sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115 (lives as long as the process)
    sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    return os.fdopen(proto_in, "rb"), os.fdopen(proto_out, "wb")


async def _serve(server: BrainChatServer, raw_in: io.BufferedReader, raw_out: io.BufferedWriter) -> None:
    stdin = anyio.wrap_file(io.TextIOWrapper(raw_in, encoding="utf-8", errors="replace"))
    stdout = anyio.wrap_file(io.TextIOWrapper(raw_out, encoding="utf-8", newline="\n", write_through=True))
    low = server._lowlevel_server
    async with stdio_server(stdin=stdin, stdout=stdout) as (read_stream, write_stream):
        await low.run(read_stream, write_stream, low.create_initialization_options())


def main() -> int:
    """``chatbrain mcp``: serve over stdio until the client closes it."""
    try:
        server = build()
    except paths.UnsafeDataDir as exc:
        print(f"chatbrain mcp: refused to start: data folder {doctor._refusal(str(exc))}", file=sys.stderr)
        return 2
    raw_in, raw_out = _claim_stdio()
    anyio.run(_serve, server, raw_in, raw_out)
    return 0
