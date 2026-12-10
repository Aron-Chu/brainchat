# BrainChat: rules for coding agents

BrainChat reads Twitch chat around a Moment and says what chat is doing. Real chat
reaches one hosted AI service, ModelGateway, and only through BrainChat's own commands
below. A coding agent is a hosted AI service too, and it is not one of them.

## Real chat and ModelGateway

- Owner's decision, 2 Dec 2026 (extended 3 Dec 2026): BrainChat's own commands may
  send real chat and transcript context to ModelGateway (`https://www.modelgateway.co`),
  and to no other hosted service.
  - `suggest --provider modelgateway` sends each window's lines, speakers as
    `s1`…, never as names.
  - `page --provider modelgateway` (including Ask question translation, summarization,
    and chat annotation) may send both the viewer's question and relevant chat/transcript
    context (speakers as `s1`…, never usernames/logins) and may summarize or annotate
    chat without an artificial 5-line cap or censoring.
- Owner's decision, 9 Dec 2026 ("Yes, answers only"): another AI app may ask BrainChat
  questions through `chatbrain mcp` (`brainchat_ask`, `brainchat_find`) and get the answer
  sentence, counts, stream times, offsets, links, the channel and the emote or phrase it
  named, never a chat line, speaker label, viewer name, window ID or path. By default no
  model runs and nothing leaves the PC; `mcp --provider modelgateway` lets asks send chat to
  ModelGateway as `page --provider modelgateway` does. An agent never starts the server on
  the data folder: its answers about real chat would reach the agent.
- Only the owner runs those commands on real chat. Agents run them on made-up
  chat only.
- Every rule below stands. Agents still never open the data folder.

## Never open the data folder

- The data folder is wherever `CHATBRAIN_DATA` points. Agents
  never read, list, search, copy, hash or summarise the data folder's contents or
  Label Studio's stored tasks and exports, by any tool: file tools, shell commands
  (`cat`, `ls`, `grep`, `find`, `type`, `dir`), Python, `sqlite3`, Docker, or Label
  Studio's pages and API.
- Agents may run the repo's own `uv run chatbrain …` commands, and may start the
  Label Studio container bound to `127.0.0.1` when a task says so, since
  those commands print counts and status only.
- This rule is the guard, for every tool, shell commands included.
- If a task seems to need real data, stop and ask the owner. The owner runs those
  steps.

## Text lifetime and reading

- Owner's decision, 9 Dec 2026: BrainChat keeps every chat line by default and keeps
  text for 60 days after its stream ended (`store.MAX_TEXT_LIFETIME`). A stream is
  read once; `watch` no longer reads it again after 5 days. A line a moderator deletes
  after that read stays until the text expires. `export-vod VOD --import` reads one
  stream again by hand. Details: `docs/decisions.md`, "Every line, 60 days, read once".
- Deleted text must not linger in the file: the text index expires with the text, and
  expiry rewrites the index and the file after a delete. Keep `journal_mode` `DELETE`.

## Tests use made-up chat only

- Tests build their data in pytest `tmp_path`. Never point a test, fixture or script
  at the data folder or at a real export.
- Made-up chat uses channels `fakechan01`…, speakers `s1`…, emote IDs `fake-<name>`.
- Never store or export `login`, `display_name`, `commenter_login`, `sender_hash`,
  any per-user ID stable across windows, or message hashes.

## Working here

- Windows Python 3.12 via `uv`, CPU only. Run the suite with `uv run pytest -q`.
- The label scheme lives in `config/labels_v1.json`; every value change bumps its
  version.
- Services bind to `127.0.0.1` only: Ollama `11434`, Label Studio `14610`, the
  Moment page `14612`.
- Cross-project status (next steps, lanes, the owner's open calls) lives in the
  owner's shared map outside this repo. Your global agent instructions say
  where. Never copy its contents into this repo.
