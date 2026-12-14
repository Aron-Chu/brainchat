# BrainChat

BrainChat is a small local model that says what Twitch chat is doing around a
StreamPulse Moment: what chat is doing, who it is aimed at, how chat feels and the
tone, or "not sure" with a reason.

BrainChat serves its pages on `127.0.0.1` only. With `page --no-model` or local Ollama,
BrainChat sends no question or chat to a hosted model. Pictures can still load from
external services. The requests below depend on the command, settings and configured
destinations. The code is under the Apache License 2.0 (see License below).

- Made-up data only: the tests and the demo build their own fake chat (channels
  `fakechanNN`, speakers `s<N>`, emote IDs `fake-<name>`). No real chat, labels,
  exports or models are included.
- Only the owner runs these commands on real chat. ModelGateway
  (`https://www.modelgateway.co`) is the only hosted AI service BrainChat may send
  chat to (owner decision, 2–3 Dec 2026).
  - `suggest --provider modelgateway`: sends each window's chat lines (speakers
    rewritten as `s1`…, never real names or IDs) and counts. `after-stream`, `scale-run`
    and `watch run` ask ModelGateway about Moments the same way.
  - `page --provider modelgateway`: asking sends your question and the chat lines
    BrainChat picks for it, with speakers as `s1`… and never usernames. In agent mode (the
    default with a hosted provider) the model may make up to 4 read-only tool calls per
    question. Tool replies have a 6,000-character budget, or 10,000 for a stream
    overview or comparison. The selected Moment or range can supply up to 120 lines
    in a separate block of up to 12,000 characters. The five-line limit applies only
    to captions in classic mode (`--ask-mode classic`).
  - Either way, ModelGateway passes each request to one of its marketplace sellers: its
    routing docs say apps "request a model, not a seller", and a weighted lottery among
    sellers picks the route. No ModelGateway privacy policy or terms page was found (its
    `/privacy` returned 404 on 6 Dec 2026).
  - `mcp`: by owner decision (9 Dec 2026, "Yes, answers only"), another AI app connected to
    BrainChat's MCP server gets BrainChat's answer sentence, counts, stream times, links,
    channels and stream IDs, never a chat line, speaker label, viewer name or window ID.
    By default BrainChat answers locally with keywords and gives the answer to the client.
    `mcp --provider modelgateway` lets asks send chat to ModelGateway as `page` does.
- Other requests depend on what you run.
  - `export-vod <VOD>`: reads public Twitch VOD metadata and chat from
    `https://gql.twitch.tv/gql` (plus optional 7TV/BTTV/FFZ emote catalogs unless
    `--no-third-party-emotes` is set; `--from-json` makes no network calls).
  - `fill-games`: reads the games played (Twitch's game-change chapters, broadcaster metadata
    only) for each stored Twitch stream that has none yet, from `https://gql.twitch.tv/gql`.
  - `mention <CHANNEL> <PHRASE>`: reads a channel's past broadcasts and their chat from
    `https://gql.twitch.tv/gql`, oldest first, and prints when the phrase first shows up,
    with a link to that second of the VOD. It stores nothing and needs no data folder.
  - At startup and hourly, `page` asks `https://gql.twitch.tv/gql` for picture links
    for eligible channel logins it hasn't looked up yet. `--no-pictures` disables
    that lookup. Studio can still load emote pictures from `static-cdn.jtvnw.net`,
    `cdn.7tv.app`, `cdn.betterttv.net` and `cdn.frankerfacez.com`, and channel pictures from
    `static-cdn.jtvnw.net`; no switch turns off the emote pictures. Made-up channels and
    emotes (the demo) have no pictures, so none of this happens on made-up chat.
  - `watch add --from-streampulse` reads channel names and viewer counts from
    StreamPulse's public hub. Watch looks up broadcasts on Twitch.
  - `picks send` checks VODs on Twitch and sends enabled picks to the configured
    ReplayForge address. With `CHATBRAIN_ACCOUNTS=1`, sign-ins can contact Twitch,
    Kick, the configured account broker and StreamPulse (see `docs/accounts.md`).
- Quick check: `uv sync`, then `uv run pytest -q` (CPU only; Ollama and Label Studio are
  faked in the tests).
- Tested on Windows.

Codes such as `C12`, `B7`, `R4` or `T1`, "Task n", "spec §n", "Slice 1", "P0", "Q10" or
"G-14", "DESIGN-BRIEF §n", design boards (such as "the dir-c board"), and mentions of the
engine, questions or data design notes, in code comments and in `docs/decisions.md` refer
to private design notes that are not part of this repo.

## Run

1. Install Windows Python 3.12 and `uv`, then from this folder:

   ```
   uv sync
   uv run pytest -q
   ```

2. Pick a data folder outside this repo, outside OneDrive and outside any git
   work tree, and set it as an absolute path:

   ```
   setx CHATBRAIN_DATA C:\brainchat-data
   ```

   `chatbrain.paths.data_dir()` refuses an unsafe folder and creates `inbox/`,
   `imported/`, `models/` and `labelstudio/` inside a safe one.

3. Put export files and deletion-check files in `<data>/inbox/`, then:

   ```
   uv run chatbrain export-vod <VOD_ID_OR_URL> [--out PATH | --import] [--no-full-chat] [--no-third-party-emotes]
   uv run chatbrain export-vod --from-json <VOD.json> [--out PATH | --import]
   uv run chatbrain import        # imports every export in the inbox, then deletes it
   uv run chatbrain window-list   # writes <data>/window-list.json for the server's check script
   uv run chatbrain deletions     # applies the check files in the inbox; shows the freshness gate
   uv run chatbrain expire        # deletes text whose time is up
   uv run chatbrain assign --seed S [--all-blind]   # blind 1 in 4 or suggested, once per window
   uv run chatbrain repeats --seed S                # 1 in 10 labeled windows, due 3-7 days later
   uv run chatbrain pick-rare WINDOW_ID...          # marks windows picked on purpose for rare values
   ```

   `export-vod` builds a strict `chatbrain-export/5` file from a public Twitch VOD (reading
   `https://gql.twitch.tv/gql` plus optional 7TV/BTTV/FFZ emote catalogs on `7tv.io`,
   `api.betterttv.net` and `api.frankerfacez.com`), or a `/2` file from a local VOD JSON
   (`--from-json`, no network calls) or with `--no-clips`. It strips commenter IDs, logins
   and display names per window (`s1`…, `@mentions` rewritten to `@s<N>` or `@user`) before
   writing. A `/5` file also carries the VOD's viewer clip titles (title, offset and view
   count only, every `@mention` as `@user`), which Ask's stream overview shows, and its
   emote counts per 10 s (how many people used an emote, and the emote most of them used),
   which Studio's stream graph draws, and the games played (which game or category Twitch had
   the stream under, from when to when), which Ask answers "what game was played" from. A `/2`
   file carries none of them; `uv run chatbrain fill-games` fetches the games for streams
   imported before them. Since 9 Dec 2026 it keeps
   every fetched line by default (the stretches between Moments as ordinary 2-minute windows), so Ask
   can find a word anywhere in kept chat; `--no-full-chat` keeps only the text around
   Moments. The default fetch cap is 1,000,000 comments. Chat text expires 60 days
   after the stream ended. `export-vod` refuses a VOD that ended 60 days ago or more.
   `export-vod VOD --import` reads the stream again by hand and applies a deletion
   check. `--data-dir PATH` overrides `CHATBRAIN_DATA`
   for one run; `expire --now ISO` sets the clock for checks on made-up data.

   The page runs expiry at startup and hourly. Commands such as `watch`, `import`
   and `expire` also run it. For cleanup while the page is closed, set up a daily
   run once (C27). From the main
   checkout, with `CHATBRAIN_DATA` set for your user (`setx CHATBRAIN_DATA <folder>`):

   ```
   powershell -ExecutionPolicy Bypass -File scripts\schedule-expiry.ps1 [-At 04:00] [-Remove]
   ```

   It registers a Task Scheduler task that runs `uv run chatbrain expire` from this folder
   every day and shows only what that prints; its Last Run Result `0x0` means expiry finished
   clean.

   To have BrainChat load each ended stream itself, name the channels once, then run
   `watch run` by hand or hourly:

   ```
   uv run chatbrain watch add <channel>... [--full-chat | --no-full-chat] [--history | --no-history]
   uv run chatbrain watch add --from-streampulse [--top 50]
   uv run chatbrain watch run [--max-vods 30] [--max-minutes 120] [--fetch-workers 1] [--top-moments 2] [--max-calls 300] [--daily-calls 1000]
   uv run chatbrain watch list
   powershell -ExecutionPolicy Bypass -File scripts\schedule-watch.ps1 [-DataDir PATH] [-DailyCalls N] [-Remove]
   ```

   `--from-streampulse` adds the live channels with the most viewers on StreamPulse right
   now (one read of its public hub: names and viewer counts only). Run it again later to add
   that moment's top channels. Chat never comes from StreamPulse: every channel's chat comes
   from Twitch's VOD replay. A channel's streams are imported with every line (the default
   since 9 Dec 2026); `--no-full-chat` switches a channel to only the text around Moments
   for streams imported from then on, and `--full-chat` switches it back. `--history` makes
   runs look back 60 days (as long as chat text is kept) for that channel's broadcasts not
   read yet, instead of 14. History is off by default. A backlog can take several
   runs to load and annotate. `--no-history` switches it
   back. `watch list` shows both settings per channel.

   Each run looks for streams that ended at least one hour and less than 14 days ago
   (60 for a channel with `--history`). It imports up to
   `--max-vods` of them, newest first. It fetches `--fetch-workers` VODs from Twitch at once
   (1 by default: Twitch caps how fast one machine reads chat, about 100,000 lines in 5
   minutes, and answers a burst with empty pages), ahead of the one being imported. An empty
   page before a stream's end is asked again after a wait, and a stream that still reads no
   chat counts as a failed import. A failed import stays eligible for retry while
   the VOD is listed and in range. After six unsuccessful attempts, automatic retries
   stop. Check availability and run `export-vod VOD --import` by hand if needed.
   As each stream is imported, BrainChat asks ModelGateway about that stream's `--top-moments`
   strongest Moments (the most people posting). Then it asks about the rest, newest stream
   first, while calls last, keeping `--top-moments` calls per watched channel of the day's
   `--daily-calls` for new streams. Last, it sends picks for channels whose picks are on.
   After `--max-minutes` (120 by default), a run stops starting new imports and
   further batches of lower-priority questions. Reads already in progress can finish,
   including their strongest Moments. Sending picks can also take more time. This
   leaves a margin before the scheduled task's three-hour limit.
   It looks at each channel's newest 50 past broadcasts (one request per channel), so a
   history channel with more than 50 in 60 days has its oldest ones out of reach. A stream is read once (the owner's decision,
   9 Dec 2026): runs no longer fetch streams again every 5 days, so a line a moderator
   deletes after that read can stay until the text expires.

   `watch list` shows the latest recorded run, the last clean run and the last
   failure, combining entries that refer to the same run. Failure notes contain
   reason codes and counts. The list shows retryable and abandoned imports separately.
   If a run is unfinished, check again later. If it stopped, use `watch run`.
   The daily limit counts recorded model calls. For interrupted runs, counts
   reflect measured progress and can omit work in flight at the last checkpoint.

   The hourly task prefers `uvw.exe`, which passes on the process exit code.
   Task Scheduler can show `0x0` for a clean run or a skipped attempt while another
   run holds the lock. A failure can return `0x1` or another nonzero result, including
   `0x2` for no watched channels. Neither a lock skip nor an empty channel list adds
   a run record. The older `conhost --headless` fallback can show `0x0` even on
   failure. Check `watch list` using the same data directory.

   Watch looks back 14 days by default and 60 with `--history`. A manual
   `export-vod VOD --import` can read an available broadcast that ended at least
   one hour and less than 60 days ago. The watch setting doesn't change expiry.
   Chat text expires 60 days after the stream ended. Picks stop after 14 days.
   Saved questions last up to 14 days and can expire sooner with their source text.

   Picks leave out raided and bot-heavy Moments (counted as `raid` and `bot_heavy`). To let
   one channel's back into its picks, or leave them out again:

   ```
   uv run chatbrain picks flagged <channel> on|off
   ```

4. Label Studio runs in Docker on `127.0.0.1:14610` only, with its files in
   `<data>/labelstudio`. Start Docker Desktop, then from this folder (with
   `CHATBRAIN_DATA` set):

   ```
   docker compose up -d
   ```

   Open http://127.0.0.1:14610, create the local account, enable a token type under
   Organization → Settings → Access Token Settings, and put the token in
   `<data>/.env`:

   ```
   LS_TOKEN=...
   LS_AUTH=pat        # pat (personal access token, the default) or legacy
   # LS_URL=http://127.0.0.1:14610   (loopback only; this is the default)
   ```

   Then:

   ```
   uv run chatbrain ls-setup                                   # the three projects: suggested, blind, repeat
   uv run chatbrain ls-push --kind blind --limit 20            # suggested | blind | repeat
   uv run chatbrain ls-pull                                    # your annotations become labels
   ```

   Label with `docs/LABELING_GUIDE.md` open; the same one-line definitions show as
   hints on every choice.

5. Teacher suggestions come from Ollama for Windows (0.31.2 or newer) on
   `127.0.0.1:11434`. Install it from ollama.com, run `ollama pull qwen3:8b`, and run it
   with `OLLAMA_NUM_PARALLEL=1`, never with `OLLAMA_DEBUG` (debug logging can write
   whole prompts, which hold chat, to Ollama's logs). Leave `OLLAMA_HOST` unset or on
   `127.0.0.1`. Then:

   ```
   uv run chatbrain assign --seed S                        # suggestions need suggested windows
   uv run chatbrain suggest --limit 20 [--model qwen3:8b]  # one row per window: answers or an error code
   uv run chatbrain suggest --provider modelgateway [--all-moments] --limit 20
   uv run chatbrain gateway-models [--probe]               # inspect ModelGateway recent-model health
   uv run chatbrain ls-push --kind suggested --limit 20    # suggested windows go out with their suggestion
   ```

   With `--provider modelgateway` (requires `MODELGATEWAY_API_KEY`, owner-only on real chat),
   `suggest` sends each window's anonymized chat lines (`s1: ...`, up to 200 sampled lines
   for very busy windows) and counts to `https://www.modelgateway.co` — never real names,
   logins, channel, stream ID or window ID. `suggest` prints how many rows it recorded, the
   time per window and the totals by error code. Time per window on this PC: not measured
   yet (first live run).

6. Train a rung from scratch on the labels still held:

   ```
   uv run chatbrain train --rung 0|1 [--origin aron|synthetic] --seed S [--emote-mode name|id]
   ```

   Labels carry an origin: `aron` is the owner's own labels (Label Studio and page fixes),
   `synthetic` the demo's made-up ones. `--origin` is needed only when both exist. The command
   applies waiting deletion checks, needs the freshness gate, writes
   `models/<model_id>/model.joblib` and `manifest.json`, retires the older model of the
   same rung and origin, and stores predictions for every window that still has text.
   It prints each question's threshold and test agreement beside how many windows were
   graded, the owner's repeat consistency, and which model now answers each question.

7. Look at the Moments on the local page:

   ```
   uv run chatbrain page          # serves http://127.0.0.1:14612 (Studio) until Ctrl+C
   ```

   `/page`, the older Moment page (`/` opens Studio when its bundle is built, below), opens
   on the newest stream: a status line, the activity line with a numbered
   chip per Moment in the lane under it, and the three busiest Moments as cards (the first
   three when the counts are off); "All N Moments" opens the whole list. A Moment opens in the right panel, or
   on its own at `/m/<window_id>`, with the counts, the four answers and where each came
   from, the cause note, messages per 5 s and the chat lines while the text lives
   (`?doing=<value>` on a Moment limits its previous and next arrows to Moments with that
   Doing value). Fix
   saves your label (`corrected-on-page`) for the next training run; picking the value
   already shown saves it too. Both writes refuse while the deletion check is stale.
   The page runs expiry and saves missing rung-0 predictions at start and then hourly.
   `config/review_emotes.json` lists the emote IDs whose windows show "needs review".

   The activity line shows people chatting per 10 s, counts only, from export `/2`. A
   hatched band marks time where the export recorded no chat. The numbered chips under
   the line match the Moment row numbers. Opening a Moment drops a guide at its time, and
   the Moment shows "N people chatting at the peak · X× the usual pace". The line draws,
   then the chips rise; with reduced motion everything shows at once. An export without
   counts (such as `/1`) shows "This stream's export has no activity counts." Activity
   counts expire 62 days after the stream started (UTC; 30 before 9 Dec 2026), so a stream
   stays usable as long as its text: the expiry run deletes the counts and keeps a marker,
   so the line stays gone and shows that the activity counts expired. Without counts, the
   rows show posters joining instead.

   Keys: J / K open the next and previous Moment; the arrow keys move between rows (one
   tab stop); Enter opens a row; F fixes the first answer; Esc closes Fix, then the
   Moment; / focuses Ask.

   Asking: the box under the list turns a question into chips, counts in SQL and shows
   the Moments at once. When Ollama runs on this PC with `qwen3:8b`, the local model then
   reads the question again (the chips may swap, marked "refined by the local model") and
   writes a short caption for one Moment, an emote's meaning or a vague question. Stop
   keeps the keyword answer. When the model isn't usable, an amber banner says how to fix it.

   ```
   uv run chatbrain page --no-model       # keyword answers only, no model calls (Twitch is still asked for channel pictures)
   uv run chatbrain page --no-model --no-pictures   # and no channel pictures either (Studio's emote pictures still load)
   uv run chatbrain page --model qwen3:14b --cpu-captions
   uv run chatbrain page --provider modelgateway [--no-show-suggestions]
   uv run chatbrain ask-eval [--provider modelgateway]    # how well the model reads the 60 test questions
   ```

   **What games did they play?** Ask reads the games Twitch had each stream under,
   from when to when (export `/5`, or `uv run chatbrain fill-games` for streams
   imported before it). It checks the selected recording, Moment or range first;
   a question that names a period or several streams reads those. A stream whose
   games were never looked up is unknown, even if its title mentions a game, and
   Ask says so instead of guessing. For a question like “Which games this week
   had the funniest Moments?”, each time goes with the Twitch category on that
   recording at that second. A category change belongs to the new game. A
   duration inside a picked part counts only the overlap with that part.

   **How many times did chat say KEKW?** Ask counts literal uses in retained
   text. One line can contain several uses. Specify “in this stream” to limit
   the search to the recording on screen or “in the last stream” for the newest.
   A selected Moment or range takes precedence. For overlapping phrases the
   result reports matching lines. The answer bar shows the scope used.

   **Checking a model on made-up streams.** The classic evaluation above
   measures how questions are translated. For answers, use the agent bank.
   Without `--stream` it builds a temporary fictional world. The report identifies
   category, rule and model answers. A green category check measures the lookup.
   To compare served models, the owner can use the same bank and a separate
   report path per model, with the exact configured model name in place of NAME.
   This example makes hosted requests and can consume provider credit.

   ```
   uv run chatbrain --data-dir ./scratch ask-eval --mode agent --provider modelgateway --model NAME --no-fallback --trials 3 --report-out ./agent.json
   uv run chatbrain --data-dir ./scratch ask-eval --mode classic --provider modelgateway --model NAME --no-fallback --trials 3 --report-out ./classic.json
   ```

   Each trial repeats the complete bank of 90 Agent questions or 60 Classic
   questions. An Agent answer has to pass its evidence checks. Classic measures
   how the question is read, including the requested filters. A local refusal
   or category answer can pass without any model call. Check the attempts and
   source before attributing a result to the model. During a provider cooldown
   the evaluator may pause between questions.

   **Model choice.** `gateway-models` shows the initial Ask order in each mode.
   Agent prefers DeepSeek Flash. Classic prefers Sol 6.1 to read a question
   and Flash to write an optional caption. A fast caption cannot change the
   reader preference. The measured order and token allowances live in
   `src/chatbrain/ask_models.json`. Game timings, gap totals and return
   visits come from the recorded categories, including inside a selection.
   Eligibility, price limits, cooldowns, recent failures and response times
   still apply. The page honors an explicit `--model`. A catalog's selected
   model is the starting choice for batch work.

   With `page --provider modelgateway` (store the key once with `uv run chatbrain key set`,
   or set `MODELGATEWAY_API_KEY`; owner-only on real chat), asking sends your question and
   the chat lines BrainChat picks for it to `https://www.modelgateway.co`, with speakers as
   `s1`… and never usernames. In agent mode, the default here, the model may make up to 4
   read-only tool calls per question that return more chat lines, and an ask about one Moment or a
   picked range sends up to 120 of its lines; only a classic caption (`--ask-mode classic`)
   is held to 5 lines. ModelGateway passes each
   request to one of its marketplace sellers. Stored teacher suggestions show on the page and in
   Studio where no owner label or local model exists, marked as a model's suggestion;
   `--no-show-suggestions` hides them.

   `http://127.0.0.1:14612/` opens Studio, the design lab's page, at `/studio`:
   your streams and Moments from the store, and Ask through `/api/v1/ask`. Its built bundle
   is committed in `src/chatbrain/page/studio/`, so it needs no Node; the lab refreshes it with
   `npm run build:engine -- --out <this checkout>`, and `studio/BUILD.json` names the lab commit.

8. Run the whole loop on made-up chat:

   ```
   uv run chatbrain demo --seed 7 [--with-ollama] [--with-label-studio]
   uv run chatbrain --data-dir "$env:CHATBRAIN_DATA\demo" page
   ```

   The demo works in `<data>/demo`, a data folder of its own that it empties first, on
   the real clock. It imports 480 made-up Moments and 120 ordinary windows plus one short
   showcase stream (the newest, so the page opens on it: a chant, repeated emotes, two
   critical turns), applies a made-up deletion check that drops 3 messages, assigns,
   labels every window from the generator's own answers (origin `synthetic`), asks the
   teacher about 3 windows (`--with-ollama`), trains rungs 0 and 1, pushes up to 10 tasks
   to each `BrainChat demo · ...` project (`--with-label-studio`, real data folder only),
   expires at now + 5 days, deletes its Label Studio tasks again and prints a summary.
   Made-up text lives 14 days after its stream ends, not 60 (`fake.TEXT_LIFETIME`, a shortened
   clock on purpose), so now + 5 days expires some of it and the sentinel search has
   something to look for.
   The page then says its answers come from made-up labels.

   It ends with a sentinel search: the marker lines of expired windows in every file
   under the data folder, of deleted tasks under `labelstudio/`, and of windows sent to
   Ollama in its `*.log` files (`%LOCALAPPDATA%\Ollama`). Each line prints counts only and
   should say `found in 0`. To search by hand (or when it says a folder was not found),
   write the expired windows' markers for that seed to a file, search, then delete it:

   ```
   uv run python -c "from datetime import datetime, timedelta, timezone as tz; from chatbrain import fake; from chatbrain.export_format import parse_export as p; n = datetime.now(tz.utc); print(*[fake.marker(w.window_id) for w in p(fake.make_export(7, 480, 120, n)).windows if w.text_expires_at <= n + timedelta(days=5) and len(w.messages) > 1], sep=chr(10))" > $env:TEMP\cb-sentinels.txt
   $m = Get-Content $env:TEMP\cb-sentinels.txt
   (Get-ChildItem -Recurse -File $env:CHATBRAIN_DATA | Select-String -SimpleMatch -Pattern $m -List).Count            # expect 0
   (Get-ChildItem -Recurse -File "$env:LOCALAPPDATA\Ollama" -Filter *.log | Select-String -SimpleMatch -Pattern $m -List).Count   # expect 0
   Remove-Item $env:TEMP\cb-sentinels.txt
   ```

   Before any real chat: BitLocker is on for the drive that holds the data folder, Ollama
   runs with `OLLAMA_NUM_PARALLEL=1` and never `OLLAMA_DEBUG`, and the daily expiry job
   (see `docs/decisions.md`) is set up.

Coding agents never open the data folder; see `AGENTS.md`.

## MCP server in Claude Code and Claude Desktop

`chatbrain mcp` is BrainChat's private MCP server. It runs on this PC over stdio. Four tools give
counts and status only: `brainchat_status`, `brainchat_doctor`, `brainchat_demo_run` and
`brainchat_eval_run` (both runs use made-up chat). Two give BrainChat's answers only (9 Dec 2026):
`brainchat_ask` and `brainchat_find` return the answer sentence, counts, channels, stream times and
Twitch links, never chat lines, speakers, names or window IDs, and their asks don't join the page's
history. It also has one prompt, Weekly
check. See `docs/mcp.md`.

The commands below expect the checkout at `$env:USERPROFILE\brainchat` and `CHATBRAIN_DATA`
set for your user to the data folder the server should report on.

1. Check the setup, then install the `mcp` extra once, so the first start doesn't wait on a
   download:

   ```powershell
   uv run --project "$env:USERPROFILE\brainchat" chatbrain --data-dir "$env:CHATBRAIN_DATA" doctor
   ```

   ```powershell
   uv run --project "$env:USERPROFILE\brainchat" --extra mcp python -c "import mcp"
   ```

2. Claude Code, for every project (`--scope user`). The command is `add-json` because the
   PowerShell `claude` shim drops a bare `--`:

   ```powershell
   $json = [ordered]@{ type = "stdio"; command = (Get-Command uv -CommandType Application | Select-Object -First 1).Source; args = @("run", "--project", "$env:USERPROFILE\brainchat", "--extra", "mcp", "chatbrain", "mcp"); env = [ordered]@{ CHATBRAIN_DATA = $env:CHATBRAIN_DATA } } | ConvertTo-Json -Compress; claude mcp add-json brainchat $json --scope user
   ```

   ```powershell
   claude mcp get brainchat
   ```

   The second command should say it's connected. In a new Claude Code session, run the weekly
   check with `/mcp__brainchat__weekly_check`.

3. Claude Desktop. The Microsoft Store build reads
   `%LOCALAPPDATA%\Claude-Data\claude_pzs8sxrjxfjjc\claude_desktop_config.json`.
   The command below adds the `brainchat` entry and keeps everything else in the file:

   ```powershell
   $cfg = "$env:LOCALAPPDATA\Claude-Data\claude_pzs8sxrjxfjjc\claude_desktop_config.json"; $c = Get-Content -Raw $cfg | ConvertFrom-Json -AsHashtable; if (-not $c.Contains("mcpServers")) { $c["mcpServers"] = [ordered]@{} }; $c["mcpServers"]["brainchat"] = [ordered]@{ command = (Get-Command uv -CommandType Application | Select-Object -First 1).Source; args = @("run", "--project", "$env:USERPROFILE\brainchat", "--extra", "mcp", "chatbrain", "mcp"); env = [ordered]@{ CHATBRAIN_DATA = $env:CHATBRAIN_DATA } }; $c | ConvertTo-Json -Depth 32 | Set-Content -Encoding utf8NoBOM $cfg
   ```

   Then quit Claude Desktop from its tray icon and open it again. Quitting also stops every
   Claude Code session running in the app, so wait until none is working. In a chat, the `+`
   menu lists Weekly check under brainchat.

To remove it later:

```powershell
claude mcp remove brainchat --scope user
```

```powershell
$cfg = "$env:LOCALAPPDATA\Claude-Data\claude_pzs8sxrjxfjjc\claude_desktop_config.json"; $c = Get-Content -Raw $cfg | ConvertFrom-Json -AsHashtable; $c["mcpServers"].Remove("brainchat"); $c | ConvertTo-Json -Depth 32 | Set-Content -Encoding utf8NoBOM $cfg
```

## Layout

- `config/labels_v1.json`: label scheme v1 (spec section 4) and guide version.
- `src/chatbrain/paths.py`: the data-folder guard.
- `src/chatbrain/scheme.py`: loads and checks the label scheme.
- `src/chatbrain/export_format.py`: the export, window-list and deletion-check formats; see `docs/export-format.md`.
- `src/chatbrain/store.py`: the SQLite store (windows, text while it lives, and everything that outlives it).
- `src/chatbrain/fake.py`: made-up exports, ground truth and deletion checks for tests and the demo.
- `src/chatbrain/spread.py`: counted spread and participation (`Counts`), kept after the text expires.
- `src/chatbrain/crowd.py`: a window's counted `bot_share` and `raid_suspect`, from its own lines, never stored; picks leave flagged Moments out.
- `src/chatbrain/ingest.py`: import, deletion checks, the window list and the freshness gate.
- `src/chatbrain/expiry.py`: text expiry in the store, the files and Label Studio (`TaskDeleter`).
- `src/chatbrain/assign.py`: blind or suggested assignment, delayed repeats and rare-value picks.
- `src/chatbrain/lstudio/config.py`: the Label Studio labeling view built from the scheme, and the guide's definitions.
- `src/chatbrain/lstudio/tasks.py`: one task's JSON (speaker and text per line, the counts line, a prelabel only in the suggested project).
- `src/chatbrain/lstudio/client.py`: the loopback-only Label Studio client (projects, imports, exports, deletes, compaction) and `.env` loading.
- `src/chatbrain/lstudio/sync.py`: push, pull with provenance, and adoption of tasks the store lost track of.
- `src/chatbrain/ollama.py`: the one gate in front of Ollama: a loopback-only client with no proxies or redirects, and the 0.31.2 version check.
- `src/chatbrain/prompts/` holds the shared voice, rules, worked examples and each reader’s instructions. The Run tab shows which reader ran and a hash of its prompt files. The version excludes chat and viewer questions.
- `src/chatbrain/gateway.py`: ModelGateway (`https://www.modelgateway.co` only) recent-model selector, live health ranker, probe and failover narrator (`--provider modelgateway`).
- `src/chatbrain/providers.py`: the hosted-provider registry. Each entry gives a name, label, base URL, allowed hosts, Credential Manager entry and optional status feed; `--provider` choices and `chatbrain key set [--provider NAME]` come from it. It ships with ModelGateway only.
- `src/chatbrain/vod_export.py`: privacy-hardened public Twitch VOD exporter (`https://gql.twitch.tv/gql` + optional 7TV/BTTV/FFZ emote catalogs, or `--from-json`) producing validated `chatbrain-export/4` files (`/2` offline or with `--no-clips`).
- `src/chatbrain/teacher.py`: teacher suggestions: the JSON schema, the prompt, reading the reply, and the batch over suggested windows.
- `src/chatbrain/features.py`: model inputs: counted numbers and emote-ID counts (rung 0), one document per window (rung 1).
- `src/chatbrain/metrics.py`: Wilson intervals, per-question reports, label reading and the owner's own repeat consistency.
- `src/chatbrain/train.py`: rungs 0-1: the dataset, grouped splits, one head per question, thresholds, reports and evidence.
- `src/chatbrain/manifest.py`: model files and manifests, retiring, which model answers each question, and stored predictions.
- `src/chatbrain/page/shown.py`: what the page shows per question: the owner's latest label, else the answering model's prediction at or over its threshold, else "not sure" with a reason; the rung-0 backfill.
- `src/chatbrain/page/api.py` serves Studio's World and Ask routes using stream offsets.
  While text is kept, `/api/v1/world` and `/api/v1/world/streams` preview up to six
  lines nearest each Moment's anchor. `/api/v1/world/previews` returns those previews
  for the requested Moments. `/api/v1/moments/<window_id>/lines` returns the first
  **2,000 lines** in chronological order (ties by message ID) and the full stored
  count in `total`. `/api/v1/world/index` omits Moments and lines.
  `/api/v1/world/streams?lines=0` omits lines. Lines carry per-window speakers
  (`s1`…), text and emote IDs. Message IDs, speaker logins, display names and
  cross-window speaker IDs aren't fields in the response.
  The written answer from `/api/v1/ask` can quote chat with per-window speakers.
- `src/chatbrain/page/studio.py`, `src/chatbrain/page/studio/`: Studio at `/studio`, from the design lab's built bundle committed here (`BUILD.json` names its lab commit), behind the page's Host check and headers.
- `src/chatbrain/accounts/`, `src/chatbrain/page/account_api.py`: Twitch and Kick sign-in and the StreamPulse link, off unless `CHATBRAIN_ACCOUNTS=1`; see `docs/accounts.md`.
- `src/chatbrain/page/app.py`: the local Moment page (FastAPI, Jinja), its two label writes, and `serve` (loopback only).
- `src/chatbrain/page/templates/`, `src/chatbrain/page/static/`: the page's HTML, CSS, script and self-hosted fonts.
- `config/review_emotes.json`: emote IDs whose windows show every answer as "not sure, needs review" (contested readings).
- `src/chatbrain/cli.py`: the `chatbrain` command (`export-vod`, `mention`, `import`, `deletions`, `window-list`, `expire`, `assign`, `repeats`, `pick-rare`, `ls-setup`, `ls-push`, `ls-pull`, `suggest`, `gateway-models`, `train`, `page`, `ask-eval`, `after-stream`, `scale-run`, `watch`, `demo`, `key`, `doctor`, `mcp`, `account`, `picks`).
- `scripts/schedule-expiry.ps1`: registers the daily `chatbrain expire` task (C27).
- `src/chatbrain/watch.py`: the channels `chatbrain watch` follows, each VOD's state, each run's counts, and the run lock.
- `src/chatbrain/streampulse_top.py`: StreamPulse's live channels by viewers, for `watch add --from-streampulse` (names only).
- `scripts/schedule-watch.ps1`: registers the hourly `chatbrain watch run` task.
- `compose.yaml`: Label Studio 1.23.2 (pinned by digest) on `127.0.0.1:14610`, telemetry off, every Linux capability dropped and `no-new-privileges`.
- `docs/LABELING_GUIDE.md`: the labeling guide (`cb_guide_2026_11_06_v1`); its definitions equal `labels_v1.json` `help`.
- `docs/decisions.md`: the builder's calls, one line per choice the spec leaves open.

## Builder calls

The decision log, one line per choice the spec leaves to the builder or the plan rules on, is in
[`docs/decisions.md`](docs/decisions.md).

## License

- Code: [Apache License 2.0](LICENSE).
- The Geist and Geist Mono fonts in `src/chatbrain/page/static/fonts/` keep their own SIL Open Font License 1.1 (`OFL-geist.txt`, `OFL-geist-mono.txt`).
- No chat datasets, labels or model weights ship in this repo. If any are released later, they get their own terms.
