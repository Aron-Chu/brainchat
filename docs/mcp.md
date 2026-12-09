# BrainChat's private MCP server (Tier 0)

`chatbrain mcp` lets an MCP client (Claude Code, Claude Desktop or any other agent) ask BrainChat
for **counts and status only**, and run BrainChat on made-up chat. It runs on this PC over stdio and
imports `chatbrain` directly. The README's "MCP server in Claude Code and Claude Desktop" section
adds it to both clients on the owner's PC.

## Why Tier 0 only

An MCP client is another hosted AI. Real chat may reach only ModelGateway, and only through
BrainChat's own commands (`AGENTS.md`). So the server's replies are counts, status codes, versions,
numbers and timestamps, the same things `chatbrain` prints for an agent today.

| Tier | What | State |
| --- | --- | --- |
| 0 | Counts and status, plus anything on made-up chat (this server) | built |
| 1 | Per-Moment aggregates | waits for the owner's decision M1; nothing built |
| 2 | Chat lines, speakers, Ask sentences | never offered |

There is no tier switch, no confirmation step and no tool that deletes or trains: with nothing
above Tier 0, there is nothing to gate. Those come with Tier 1, if M1 says yes.

## Tools

| Tool | Returns | Annotations |
| --- | --- | --- |
| `brainchat_status` | streams, windows (with text, expired, Moments, ordinary), messages, labels by origin and project, the labeling queue (assigned, unlabeled, repeats due, picked rare), suggestions, the deletion check (fresh or stale, and its age in hours), files still held, Label Studio, models | read-only, idempotent |
| `brainchat_doctor` | yes, no or unknown for each `chatbrain doctor` check | read-only, idempotent |
| `brainchat_demo_run` | the demo's counts, from a scratch folder outside the data folder, deleted after | writes to scratch only; made-up chat |
| `brainchat_eval_run` | the Ask evals on made-up questions: pass counts, failure codes, timings | made-up chat; provider `none` (the keyword path) or `ollama` |

`brainchat_eval_run` never reads a stored stream and never writes a report file. It uses no hosted
provider: ModelGateway waits for the guardrails in item 6 of the 7 Dec brainstorm.

Never offered: asking chat a question, searching or reading chat, reading a window, running SQL,
exporting, importing from a chosen path, expiry, deletion checks and training. Scheduled tasks and
the CLI already do those jobs.

## One prompt: Weekly check

`weekly_check` ("Weekly check") asks the client to call `brainchat_doctor`, `brainchat_status` and
`brainchat_eval_run` (provider `none`), then list what needs the owner, most urgent first: each check
that says no or unknown, a stale deletion check, files held past expiry, Label Studio work pending,
repeats due, and an eval that failed or missed its bar.

## The output schema is the firewall

Each tool lists an `outputSchema` (`src/brainchat_mcp/tools.py`, one pydantic model per tool):

- every object has `additionalProperties: false`;
- every string has an anchored `pattern` (a snake_case code, a version or a timestamp) or a fixed
  set of values; a code may not look like a speaker tag (`s` and a digit);
- counts are integers of 0 or more, and no number may be NaN or infinite.

The server checks each reply against its model (strict: no type coercion) before sending it. A
reply that doesn't match fails the whole call with `output_refused`; nothing is stripped and passed
on. Errors reach the client as a code alone (`invalid_arguments`, `unknown_tool`,
`agent_mode_needs_ollama`, `output_refused`, `internal_error`), never an exception's text.

What a pattern can't catch: a single lowercase word is code-shaped, so a pattern alone would let one
chat word through a code field. Every open code field (`scheme_version`, suggestion error codes,
doctor codes, eval failure codes) is therefore filled from BrainChat's own code, never from chat, and
the fields that can be fixed sets (states, origins, projects, check names, categories) are.

## Install and start it

The server needs the MCP Python SDK (2.x, `MCPServer`), declared as the optional extra `mcp` in
`pyproject.toml`, so the base `chatbrain` install doesn't pull it in. `uv run --extra mcp` installs it
on first use.

Start it like this. It refuses to start unless `CHATBRAIN_DATA` or `--data-dir` names a safe data
folder, the same guard as every `chatbrain` command:

```powershell
uv run --extra mcp chatbrain mcp
```

Without the extra, `chatbrain mcp` says so and prints that command.

## Add it to Claude Code and Claude Desktop

See the README, "MCP server in Claude Code and Claude Desktop": complete commands for a checkout at
`$env:USERPROFILE\brainchat` and the data folder in your user's `CHATBRAIN_DATA`. Claude Code takes the server
with `claude mcp add-json ... --scope user`, and Claude Desktop through `claude_desktop_config.json`.

## Tests

`tests/test_mcp_tools.py` checks the schemas (closed objects, a shape on every string), the string
shapes, that a mismatching reply fails instead of being stripped, and every tool on made-up chat. It
runs without the extra.

`tests/test_mcp_server.py` needs the extra (`uv run --extra mcp pytest -q`; skipped otherwise). It
builds a made-up store in which every chat line holds a marker and an `@s<N>` mention, calls every
tool through the server with many arguments (good and bad, chat-shaped ones included), and fails if
any marker, speaker tag, `@`, channel or ID reaches a reply. The store also fills the tables added
after the server (8 Dec): a `/4` export, so `stream_activity` has `emotes_json`, with markers in
stream titles, clip titles and emote names; and rows in every `watch_*` and `pick_*` table, with
markers in a watch note and a pick body. It plants a reply that breaks its schema and checks the
call fails with `output_refused`, then starts `chatbrain mcp` over real stdio and lists its tools,
once with the `initialize` handshake and once with the SDK's own version negotiation.
