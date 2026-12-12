# BrainChat's private MCP server

`chatbrain mcp` lets an MCP client (Claude Code, Claude Desktop or any other agent) get counts and
status from BrainChat, run BrainChat on made-up chat, and, since the owner's decision of 9 Dec 2026,
ask BrainChat questions and get its **answers only**. It runs on this PC over stdio and imports
`chatbrain` directly. The README's "MCP server in Claude Code and Claude Desktop" section adds it to
both clients on the owner's PC.

## What may leave: the tiers

An MCP client is another hosted AI, and real chat may reach only ModelGateway, only through
BrainChat's own commands (`AGENTS.md`). Asked on 9 Dec 2026 "Should other AI apps be able to ask
BrainChat questions through its connector?", the owner chose "Yes, answers only".

| Tier | What | State |
| --- | --- | --- |
| 0 | Counts and status, plus anything on made-up chat | built |
| Answers | BrainChat's answer sentence, counts, stream times, offsets, links to that second of the recording, the channel and stream ID, and the emote or phrase the asker named | built (9 Dec 2026): `brainchat_ask`, `brainchat_find` |
| 1 | Per-Moment aggregates beyond an answer | waits for the owner's decision M1; nothing built |
| 2 | Chat lines, speaker labels (`s1`…), viewer names, window IDs, paths | never offered |

There is no tool that deletes or trains, runs SQL, reads a window or exports.

## Tools

| Tool | Returns | Annotations |
| --- | --- | --- |
| `brainchat_status` | streams, windows (with text, expired, Moments, ordinary), messages, labels by origin and project, the labeling queue (assigned, unlabeled, repeats due, picked rare), suggestions, the deletion check (fresh or stale, and its age in hours), files still held, Label Studio, models | read-only, idempotent |
| `brainchat_doctor` | yes, no or unknown for each `chatbrain doctor` check | read-only, idempotent |
| `brainchat_demo_run` | the demo's counts, from a scratch folder outside the data folder, deleted after | writes to scratch only; made-up chat |
| `brainchat_eval_run` | the Ask evals on made-up questions: pass counts, failure codes, timings | made-up chat; provider `none` (the keyword path) or `ollama` |
| `brainchat_ask` | `question` (up to 300 characters), optional `stream_id`, optional `from_s`/`to_s` (seconds into that stream). Returns `answered`, `answer` (BrainChat's sentence, or one sentence saying why it can't answer), `refused` (a code), `written_by` (`keywords` or `modelgateway`), `withheld` (why a model sentence was swapped for the keyword answer), `matches`, `looked_at`, `unit`, and `times`: up to 10 of `{channel, stream_id, at_s, time, link}` | stores one ask while it runs (the engine's way) and deletes it once read, so it never joins Studio's list of the owner's questions; open-world only when started with `--provider modelgateway` |
| `brainchat_find` | `phrase` and/or `emote`, `order` (`first`, `last`, `biggest`), `limit` (1-10), optional `channel` or `stream_id`. Returns the same reply as `brainchat_ask`; never calls a model | read-only, idempotent |

`brainchat_ask` runs the page's own engine (`ask.submit`, then `ask.one` at stream times, as
Studio's `POST /api/v1/ask` does), so its sentence is the page's. `brainchat_find` builds the query
from fields (`query.from_tokens`, as a chip edit does). A `link` is
`https://www.twitch.tv/videos/<id>?t=<h>h<m>m<s>s` for a stream exported from a Twitch VOD
(`twvod-<id>`), else null.

What chat said (10 Dec 2026). A first mention, a "how many times" and a search are the engine's text
answers over every kept line: one short sentence with no link ("“zorblax quint” was first said on 27 Nov 2026
at 19:10, 1:41:01 into fakechan07's stream."), and the times in the answer's `hits` block. The
connector builds `times` from that block's rows (`at_s` is the row's `offset_s`, the second the line
was sent, and `link` the row's own Twitch link) and `matches` from its `total`; `unit` is `line`
(first mention, count) or `window` (search, each time a window's anchor). The block itself never
leaves: its `phrase`, window IDs and the page's local links stay on the PC. `brainchat_find` with a
phrase uses the same paths: `first` is the first mention, `last` the block's last time with a
sentence of its own ("“…” was last said on ..."), `biggest` the engine's search. An emote, with or
without a phrase, still finds Moments at their anchors, since the engine has no line-level path for
emotes; so does `biggest` for a phrase that leaves the search no word at all (a phrase of only common words, like "gg", is searched as given).

The engine reads a text answer over a channel's whole kept chat or its newest stream, and ignores a
`stream_id` or range otherwise. So with `stream_id` set to a channel's newest stream the connector
asks it for that stream; with an older stream or a `from_s`/`to_s` range it refuses with
`text_newest_stream_only` rather than answer from other streams.

Plain refusals: one sentence, `answered` false, no times, never an answer to a nearby question. The
codes: the engine's own (`identity`, `on_stream`, `off_topic` for "write me a poem", `streamer_said`
for what the streamer said, and the rest), and the connector's: `words_not_understood` (the keyword
path dropped words of the question), `chat_lines_not_shared` (asks for quotes, messages or what chat
said at a time: the engine would answer a nearby question), `not_chat` (what the streamer did or was
doing: the engine would describe a Moment), `no_moment_there`, `time_needs_range` (a time in the
question about a channel's older stream: send `from_s`/`to_s`; the engine drops it otherwise),
`text_newest_stream_only`, `would_repeat_chat`, `unknown_emote`, `unknown_channel`.

## ModelGateway: off unless the server starts with it

By default `brainchat_ask` answers locally using keywords. The connected client receives
the answer and allowed fields over stdio. `chatbrain mcp --provider modelgateway` attaches ModelGateway the way
`page --provider modelgateway` does: the agent sends the question and the chat lines it picks
(speakers `s1`…, never names) to `https://www.modelgateway.co`, and writes a sentence. The server
reads the key itself (Credential Manager or `MODELGATEWAY_API_KEY`) and says on stderr that chat
goes to ModelGateway. The client never sees the chat sent.

## No chat line in an answer, and where that stops

1. Only the answer's sentence and fields built here leave. The page's evidence lines, cards,
   chips, follow-ups and steps are dropped.
2. `guard.problem` (`src/brainchat_mcp/guard.py`) reads every sentence before it leaves: no `@`,
   no speaker label as a whole token (`s3`, `S12`; `CS2`, `PS5` pass), no path or URL, no window
   ID, no chat line of 3 words in scope, no 4 words in a row from a line in scope (the asker's own
   words aside). A model-written sentence also may hold no line in scope of 1 or 2 words (unless it
   is only emote names), no quotation and no word of 4+ letters from a chat line it was shown that
   turns up in only 1 or 2 windows of what the guard reads (a name or a one-off line), with emote
   names, channels and the question's words allowed. So no line the model was shown leaves word
   for word, whatever its length.
   A model sentence that fails is withheld and the keyword answer to the same ask is given, with
   `withheld` saying why; a keyword sentence that fails becomes the refusal `would_repeat_chat`.
3. The output schema refuses an `@`, a backslash, a line break or a speaker label as a whole token
   in the sentence, and every other string has a fixed shape (below).

The guard's scope (10 Dec 2026), so its cost doesn't grow with the store (60 days of chat for 57
channels is tens of millions of lines):

- A keyword sentence is BrainChat's templates plus the query's values, so it is read against the
  lines of the answer's first 50 windows: a phrase the query matched is in every one of them.
- A model can only repeat what it was sent. While an ask runs, the server notes every message it
  sends the model (the agent's tool results, and a caption's evidence lines) and picks the chat
  lines out of them: search_chat's and read_window_chat's framed lines, clip titles, and run_sql's
  `text`/`title` values (its other values count for 3-word lines and 4-word runs only). A model
  sentence is read against those and the answer's first 50 windows. For rare words it also counts
  the windows those lines came from (up to 100) and the newest 20,000 kept lines, so a common word
  isn't taken for a name.
- A window ID is found by looking up each ID-shaped token of the sentence, and each run of its parts
  split at `.`, `:` or `-`, by primary key. Window IDs have no fixed shape (`docs/export-format.md`
  allows 1–128 characters of `A-Z a-z 0-9 . _ : -`), so no pattern would do.
- No longer checked: a kept line the answer didn't draw from (another window, never sent to the
  model), and rarity across the whole store. On a made-up store of 1,156,616 lines the guard took
  23.6–29.6 s and 279 MB per sentence before and 0.07–0.19 s (keyword) and 0.42–0.56 s (model,
  most of it the 20,000-line rarity count) with under 4 MB after; on 144,577 lines it was about
  3.0 s before and the same as on the large store after.
- The store has a full-text index over kept chat text (`messages_fts`, `store.py`; it expires with
  the text). The guard doesn't use it yet. With it, the guard could read the whole store again at the
  cost of a few index lookups: a phrase query per 4-word run and per 3-word sentence span, and a
  distinct-window count per rare-word candidate, instead of the scope and the 20,000-line sample.

Where it stops: a paraphrase. On 9 Dec, ModelGateway wrote "surprise at how huge the boss was" for
the made-up line "that boss is huge", and it passed: no check on words can tell chat's meaning
retold in other words. A 1-word line that is also an ordinary word ("how", "no") makes the guard
withhold many model sentences, which then fall back to the keyword answer. Emote names and the
owner's cause notes (`Cause note: …`) can appear in the keyword path's sentences. A model sentence
may cite Moments as `[1]`, `[2]`…, which are `times[0]`, `times[1]`….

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
`agent_mode_needs_ollama`, `no_such_stream`, `range_needs_both_ends`, `range_needs_stream_id`,
`range_outside_stream`, `give_phrase_or_emote`, `not_asked`, `output_refused`, `internal_error`),
never an exception's text.

The answer tools' strings: `answer` (no `@`, backslash, line break or speaker label as a whole token,
at most 2,000 characters), `channel` (letters, digits, `_`), `stream_id`, `time` (`H:MM:SS` or `M:SS`) and `link`
(the Twitch pattern above).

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
uv run --extra mcp chatbrain mcp                              # local keyword answers to the client
uv run --extra mcp chatbrain mcp --provider modelgateway      # asks may send chat to ModelGateway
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

`tests/test_mcp_ask.py` runs the answer tools on a made-up world with Twitch-shaped stream IDs: the
four questions (a time, a first mention, the biggest Moment, the most used emote in a stretch) get a
time and a link; a sweep of 32 calls over both tools fails on any marker, speaker label, `@`,
window ID, path or 4 kept words in a row; each refusal is one sentence; a scripted ModelGateway
(`httpx.MockTransport`) that writes a chat line, 4 chat words, a quote, `s3`, `@s2` or a marker
word is withheld with the right code, and a clean sentence passes; and the default start, with
transports and sockets that fail the test if called, sends nothing. It also checks the guard's
scope (a line outside it is not read), that chat lines are found in every tool's shape (a cut-off
tool result included), that `CS2` and `PS5` pass guard and schema while `s3`, `S12` and `@s2`
fail both, and that connector asks leave no row in `asks` and nothing in Studio's history.
