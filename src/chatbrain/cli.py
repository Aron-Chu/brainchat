"""The ``chatbrain`` command: ``import``, ``deletions``, ``window-list``, ``expire``,
``assign``, ``repeats``, ``pick-rare``, ``ls-setup``, ``ls-push``, ``ls-pull``, ``suggest``,
``train``, ``page``, ``ask-eval``, ``demo``, ``doctor``, ``mcp``, ``account`` (sign-ins, off unless
``CHATBRAIN_ACCOUNTS=1``; see ``chatbrain.accounts.commands``), ``picks`` (the
ReplayForge pick bridge; see ``chatbrain.picks.commands``), ``after-stream`` (one ended
stream: ``export-vod --import``, ``suggest`` on its Moments, then ``picks``), ``scale-run``
(many ended streams: import, ask and a counts-only report of time, calls, failures and cost) and
``watch`` (channels BrainChat follows on its own: ``watch run`` does after-stream for each of
their newly ended streams, hourly from ``scripts/schedule-watch.ps1``).

``doctor`` prints yes or no for each setup check (``chatbrain.doctor``): the data-folder guard,
BitLocker on its drive, File History off for it, the expiry task's last result, Ollama's version,
``OLLAMA_NO_CLOUD`` and ``OLLAMA_DEBUG``, a ModelGateway key present (never the key), Label Studio
reachable, and free disk space. It opens no store and reads nothing inside the data folder, so it
runs no expiry; it exits 1 when any check says no.

``mcp`` serves BrainChat's private MCP server over stdio (``brainchat_mcp``, docs/mcp.md): counts and
status, and BrainChat's answers to questions (never chat lines or names). ``--provider modelgateway``
lets asks use ModelGateway as ``page`` does. By default asks use local keywords. It needs the ``mcp``
extra: ``uv run --extra mcp chatbrain mcp``.

Run as ``uv run chatbrain [--data-dir PATH] <command>``. ``--data-dir`` overrides
``CHATBRAIN_DATA`` for one run and is checked by ``paths.data_dir`` the same way
(ruling C17). The store is ``<data>/cb.db``.

Label Studio: the client comes from ``<data>/.env`` (``LS_TOKEN``, ``LS_AUTH``,
``LS_URL``) and only when the data folder is the real ``CHATBRAIN_DATA`` (C17), so a
``--data-dir`` run on made-up data never reaches the real Label Studio.

Store commands such as ``watch`` and ``import`` run ``expiry.run`` first, on ``<data>/imported`` and
``<data>/models``; when Label Studio tasks are due for deletion, expiry pulls every project's
annotations before it deletes them (B11). With a Label Studio client it first records every
task the store lost track of (``sync.adopt_untracked``, a push stopped between Label Studio's
import and its ``ls_tasks`` row), so expiry deletes that task's text too; that is best effort,
and a failure counts as a Label Studio error. A command that applies deletion checks runs expiry again after them,
also when a refused check file stops it, since the good ones were applied. ``expire --now``
sets the clock for that run only, for checks on made-up data; the other commands use
the real UTC time.

The expiry report also counts how many files in ``<data>/inbox`` were not imported
(export and unknown ``.json`` files: refused or never imported) and how many imported sources
could not be deleted yet, and how many of each are past their text expiry; they may still hold
chat text and nothing deletes them for the owner (B10). An export copy Label Studio's client could
not delete is counted too, and keeps a compaction due so the next expiry retries it.

``expire`` exits 1 while text that is due to go may still be held: a Label Studio error,
task deletions or compaction pending, a word-model file not deleted yet or missing, or an
inbox file or import source past its text expiry. The daily scheduled run (C27) then shows a
failed result instead of success.

``ls-push`` refuses while Label Studio deletions or compaction are pending, applies the
waiting deletion checks (and refuses on a refused check file), then needs the freshness
gate (C36) before it imports anything.

``suggest`` asks the local teacher (Ollama on ``127.0.0.1:11434``, ``teacher.run``) about
windows assigned ``suggested``. Like ``ls-push`` it applies the waiting deletion checks
first (a refused file stops it); ``teacher.run`` then needs the freshness gate and
``ollama.check`` (loopback, version 0.31.2 or newer) before any window is sent. It prints
how many rows it recorded, the time per window, and the totals by error code.

``train --rung {0,1} [--origin {aron,synthetic}] --seed S [--emote-mode {name,id}]``
retrains one rung from scratch on the labels still held. Like ``suggest`` it applies the
waiting deletion checks first (a refused file stops it; expiry then deletes the files of
word models those checks reached, C5), then needs the freshness gate. Then it fits,
calibrates, reports and writes the model and its manifest (``manifest.write``, which
retires the older models of the same rung and origin), and stores predictions for every
window that still has text. It prints, per question, the threshold and the test numbers
beside how many windows were graded, the owner's own repeat consistency (C28) and which model
now answers each question. scikit-learn loads only for this command.

``page [--host 127.0.0.1|localhost] [--port 14612] [--model NAME] [--cpu-captions]
[--no-model]`` serves the local Moment page (``page.app``) on this PC only, until Ctrl+C.
The page itself shows chat text while it lives, so it is for your own browser; the command
prints only its address, and Studio's (``/studio``, the design lab's page, ``page.studio``).
Asking uses the local model (``--model``, default qwen3:8b, through
Ollama on 127.0.0.1:11434) to read questions and caption answers, and falls back to the keyword
path when it can't run; ``--no-model`` keeps the keyword path alone, and ``--cpu-captions``
keeps captions on while the model runs on the CPU. Building the page asks Ollama nothing; the
model is preloaded once when the server starts.

``ask-eval [--model NAME] [--questions PATH]`` reads the 60 test questions with the local
model and with the keyword path, on a made-up world in a temporary folder, and prints the
exact-intent and exact-filter rates, the bar (90% intent, 75% filters) and the failure codes.
It never prints a question and reads no stored data, so it runs no expiry.

``demo --seed S [--with-ollama] [--with-label-studio]`` runs the whole loop on made-up chat
in ``<data>/demo``, its own data folder with its own store (checked by ``paths.data_dir``),
after this command's own expiry on ``<data>``. It starts clean: the last demo's store and
files are deleted first, once the Label Studio tasks that store still tracks are deleted
and compacted (without ``--with-label-studio`` it refuses while any are left). The clock
is the real UTC time (C17). Then, each step through the same code as its command:

1. import ``fake.make_export(S, 480, 120, now)`` and the showcase stream
   (``fake.make_showcase``, the newest stream: a chant, repeated emotes, critical turns);
2. apply a made-up deletion check that drops 3 messages (the import already counts as
   coverage, B7);
3. ``assign``; 4. a made-up label for every window from ``fake.truth`` (origin and
   provenance ``synthetic``, project = the window's exposure);
5. with ``--with-ollama``, ``suggest --limit 3`` (``teacher.run``: version check and gate);
6. ``train --rung 0`` and ``--rung 1 --origin synthetic --seed S``;
7. with ``--with-label-studio``, push up to 10 windows to each demo project (titled
   ``BrainChat demo · ...``, B20): suggested windows need a suggestion, and the 10 repeat
   windows get a ``repeats`` row due now, so they go in with no prediction and no earlier
   label (C18);
8. ``expire --now <now + 5 days>``, which expires the windows of streams that ended 9 or
   more days ago (some, never all);
9. delete every demo Label Studio task still there (pull first, then delete, then
   compact: B11), search for marker lines that should be gone (expired windows' in the
   whole data folder, deleted tasks' under Label Studio's folder, sent windows' in
   Ollama's ``*.log`` files), and print a summary and the command that opens the page.

``--with-label-studio`` needs the real data folder, like every Label Studio command (C17).

Output is counts and status only: never chat text and never window IDs, so an agent
may run these commands (see ``AGENTS.md``).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import getpass
import hashlib
import io
import json
import logging
import os
import random
import re
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from . import (
    assign, expiry, fake, gateway, ingest, keystore, narrator, ollama, paths, providers, streampulse_top, teacher,
    vod_export, watch,
)  # fmt: skip
from . import scheme as scheme_module
from .export_format import MAX_TEXT_LIFETIME, MIN_MESSAGE_AGE, ExportRejected, iso, parse_dt, parse_export
from .lstudio import client as lsclient
from .lstudio import config as lsconfig
from .lstudio import sync
from .picks import commands as picks_commands
from .picks import outbox as picks_outbox
from .picks import replayforge as picks_replayforge
from .store import Store

DB_NAME = "cb.db"
WINDOW_LIST_NAME = "window-list.json"
ENV_FILE = ".env"
COMPOSE_FILE = paths.REPO_ROOT / "compose.yaml"
NOT_CONFIGURED = "Label Studio is not configured: set LS_TOKEN in the data folder's .env (see README)"
PAGE_HOST = "127.0.0.1"  # = page.app.HOST; the page module (FastAPI, uvicorn) loads only for ``page``
PAGE_HOSTS = ("127.0.0.1", "localhost")
PAGE_PORT = 14612
ASK_QUESTIONS = paths.REPO_ROOT / "tests" / "data" / "ask_questions.json"
AGENT_PROMPT_BANK = paths.REPO_ROOT / "tests" / "data" / "agent_prompt_bank.json"
_AGENT_EVAL_CATEGORIES = (
    "overview", "clips", "emotes", "clipping", "search", "honesty", "edge_cases", "multi_stream", "selection",
    "guardrails",
)
DEMO_DIR = "demo"  # under the data folder
DEMO_MOMENTS, DEMO_ORDINARY = 480, 120
DEMO_DROPS = 3  # messages the made-up deletion check drops
DEMO_SUGGEST = 3  # windows the teacher is asked about
DEMO_PUSH = 10  # tasks per Label Studio project
DEMO_EXPIRE_AFTER = timedelta(days=5)

Command = Callable[[Store, Path, datetime, argparse.Namespace], int]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    now = args.now if getattr(args, "now", None) is not None else datetime.now(timezone.utc)
    if args.name == "gateway-models":
        return _gateway_models(now, args)
    if args.name == "key":
        return _key(args)
    if args.name == "doctor":
        return _doctor(args)
    if args.name == "mention":
        return _mention(args)
    if args.name == "mcp":
        return _mcp(args)
    if args.name == "account" and args.action == "kick-secret":
        from .accounts import commands as account_commands  # no store: like ``key``

        return account_commands.kick_secret(args.target)
    if (
        args.name == "export-vod"
        and not args.do_import
        and args.out is not None
        and args.data_dir is None
        and not os.environ.get(paths.ENV_VAR)
    ):
        return _export_vod_standalone(now, args)
    if (
        args.name == "ask-eval"
        and args.stream is None
        and not args.report
        and (args.provider != "ollama" or args.mode == "agent")
        and args.data_dir is None
        and not os.environ.get(paths.ENV_VAR)
    ):
        return _ask_eval_standalone(now, args)
    try:
        data = _data_dir(args.data_dir)
    except paths.UnsafeDataDir as exc:
        print(f"chatbrain: {exc}", file=sys.stderr)
        return 1
    args.ls = _label_studio(data)
    try:
        with Store(data / DB_NAME) as store:
            return args.command(store, data, now, args)
    finally:
        close = getattr(args.ls, "close", None)
        if close is not None:
            close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chatbrain",
        description=(
            "BrainChat: import, deletion checks, expiry, assignments, Label Studio, teacher suggestions,"
            " training and the local Moment page."
        ),
    )
    parser.add_argument("--data-dir", metavar="PATH", help="data folder for this run (default: CHATBRAIN_DATA)")
    sub = parser.add_subparsers(dest="name", required=True, metavar="COMMAND")
    hosted = providers.names()  # the hosted providers in ``providers.REGISTRY``
    model_providers = ("ollama", *hosted)
    hosted_or = " or ".join(hosted)
    hosted_labels = " or ".join(providers.get(n).label for n in hosted)

    p = sub.add_parser("import", help="import export files (default: every export in <data>/inbox), then delete them")
    p.add_argument("paths", nargs="*", metavar="PATH")
    p.set_defaults(command=_import)

    p = sub.add_parser("deletions", help="apply the deletion checks in <data>/inbox and show the freshness gate")
    p.set_defaults(command=_deletions)

    p = sub.add_parser("window-list", help="write the window list a deletion check answers")
    p.add_argument("--out", type=Path, metavar="PATH", help=f"where to write it (default: <data>/{WINDOW_LIST_NAME})")
    p.set_defaults(command=_window_list)

    p = sub.add_parser("expire", help="delete text whose time is up")
    p.add_argument("--now", type=_aware_datetime, metavar="ISO", help="clock for this run, with an explicit offset")
    p.set_defaults(command=_expire)

    p = sub.add_parser("assign", help="assign windows with text to blind (1 in 4) or suggested, once each")
    p.add_argument("--seed", required=True, type=_seed, help="the assignment seed, recorded with each row")
    p.add_argument("--all-blind", action="store_true", help="pilot mode: every window assigned now is blind")
    p.set_defaults(command=_assign)

    p = sub.add_parser("repeats", help="schedule 1 in 10 labeled windows for a repeat 3-7 days after the label")
    p.add_argument("--seed", required=True, type=_seed, help="the repeat seed")
    p.set_defaults(command=_repeats)

    p = sub.add_parser("pick-rare", help="mark windows picked on purpose for rare values")
    p.add_argument("window_ids", nargs="+", metavar="WINDOW_ID")
    p.set_defaults(command=_pick_rare)

    p = sub.add_parser("ls-setup", help="create or update the three Label Studio projects")
    p.set_defaults(command=_ls_setup)

    p = sub.add_parser("ls-push", help="import windows into one Label Studio project, one task each")
    p.add_argument("--kind", required=True, choices=lsclient.KINDS, help="the project")
    p.add_argument("--limit", required=True, type=_limit, metavar="N", help="at most this many windows")
    p.set_defaults(command=_ls_push)

    p = sub.add_parser("ls-pull", help="store your Label Studio annotations as labels")
    p.set_defaults(command=_ls_pull)

    p = sub.add_parser(
        "suggest", help=f"ask the teacher (Ollama or {hosted_labels}) to suggest answers for suggested windows"
    )
    p.add_argument("--limit", required=True, type=_limit, metavar="N", help="at most this many windows")
    p.add_argument(
        "--provider", default="ollama", choices=model_providers,
        help="teacher provider (default: ollama)",
    )  # fmt: skip
    p.add_argument(
        "--model", default=None, type=_model, metavar="NAME",
        help=f"model name (default: {teacher.DEFAULT_MODEL} for ollama, auto for {hosted_or})",
    )
    p.add_argument(
        "--no-fallback", action="store_true",
        help=f"with --provider {hosted_or}, pin to --model without automatic failover",
    )  # fmt: skip
    p.add_argument(
        "--all-moments", action="store_true",
        help=f"with --provider {hosted_or}, suggest for all unlabeled Moments without needing assign",
    )  # fmt: skip
    p.set_defaults(command=_suggest)

    p = sub.add_parser("train", help="retrain one rung from scratch, write its manifest and store predictions")
    p.add_argument("--rung", required=True, type=int, choices=(0, 1), help="0: counts, 1: TF-IDF over the words")
    p.add_argument("--origin", choices=("aron", "synthetic"), help="whose labels (needed when both exist)")
    p.add_argument("--seed", required=True, type=_int_seed, metavar="S", help="the split and classifier seed")
    p.add_argument(
        "--emote-mode", default="name", choices=("name", "id"), help="rung 1: emotes as names (default) or IDs"
    )
    p.set_defaults(command=_train)

    p = sub.add_parser("page", help="serve the local Moment page on 127.0.0.1:14612 until Ctrl+C")
    p.add_argument(
        "--host", default=PAGE_HOST, choices=PAGE_HOSTS, help=f"the address to listen on (default: {PAGE_HOST})"
    )
    p.add_argument("--port", default=PAGE_PORT, type=_port, metavar="N", help=f"default: {PAGE_PORT}")
    p.add_argument(
        "--provider", default="ollama", choices=model_providers,
        help="model provider for ask reading and captions (default: ollama)",
    )  # fmt: skip
    p.add_argument(
        "--model", default=None, type=_model, metavar="NAME",
        help=f"model name (default: {narrator.DEFAULT_MODEL} for ollama, auto for {hosted_or})",
    )  # fmt: skip
    p.add_argument(
        "--no-fallback", action="store_true",
        help=f"with --provider {hosted_or}, pin to --model without automatic failover",
    )  # fmt: skip
    p.add_argument("--cpu-captions", action="store_true", help="write captions even while the model runs on the CPU")
    p.add_argument(
        "--show-suggestions", action=argparse.BooleanOptionalAction, default=True,
        help=(
            f"show stored teacher/{hosted_labels} suggestions on Moments no person tagged, marked as a model's "
            "suggestion (default on since 10 Dec 2026; --no-show-suggestions hides them)"
        ),
    )  # fmt: skip
    p.add_argument(
        "--ask-mode", default="auto", choices=("auto", "agent", "classic"),
        help=f"ask engine: agent (open-ended streaming/ReplayForge analyst, default for {hosted_or}) or classic",
    )  # fmt: skip
    p.add_argument("--no-model", action="store_true", help="ask with the keyword path alone; never call a model")
    p.add_argument(
        "--no-pictures", action="store_true",
        help="never ask Twitch for channel pictures (Studio shows initials instead)",
    )  # fmt: skip
    p.set_defaults(command=_page)

    p = sub.add_parser("ask-eval", help="score the model on the classic 60-question set or the agent prompt bank (rates only)")
    p.add_argument(
        "--mode", default="classic", choices=("classic", "agent"),
        help="classic (60 fixed-intent questions) or agent (streaming/ReplayForge prompt database)",
    )  # fmt: skip
    p.add_argument(
        "--provider", default="ollama", choices=model_providers,
        help="model provider (default: ollama)",
    )  # fmt: skip
    p.add_argument(
        "--model", default=None, type=_model, metavar="NAME",
        help=f"model name (default: {narrator.DEFAULT_MODEL} for ollama, auto for {hosted_or})",
    )  # fmt: skip
    p.add_argument(
        "--no-fallback", action="store_true",
        help=f"with --provider {hosted_or}, pin to --model without automatic failover",
    )  # fmt: skip
    p.add_argument("--limit", type=_limit, default=None, metavar="N", help="evaluate only the first N questions")
    p.add_argument(
        "--questions", type=Path, default=None, metavar="PATH",
        help="the question file (default: ask_questions.json for classic, agent_prompt_bank.json for agent)",
    )  # fmt: skip
    p.add_argument(
        "--stream", default=None, metavar="STREAM_ID",
        help="with --mode agent, run stream-agnostic checks on a stored stream (or 'latest') instead of synthetic data",
    )  # fmt: skip
    p.add_argument(
        "--category", action="append", default=None, choices=_AGENT_EVAL_CATEGORIES,
        help="with --mode agent, evaluate only selected category(ies) (repeatable)",
    )  # fmt: skip
    p.add_argument(
        "--min-pass-rate", type=float, default=0.85, metavar="R",
        help="with --mode agent, minimum overall pass rate to exit 0 (default: 0.85)",
    )  # fmt: skip
    p.add_argument(
        "--report", action="store_true",
        help="write a JSON scorecard under <data>/evals/ (agent also writes HTML)",
    )  # fmt: skip
    p.add_argument(
        "--report-out", type=Path, default=None, metavar="PATH",
        help="write a JSON scorecard to PATH (agent also writes HTML, inside the data folder with --stream)",
    )  # fmt: skip
    p.add_argument(
        "--trials", type=_positive_int, default=1, metavar="N",
        help="ask every prompt N times (1-10)",
    )  # fmt: skip
    p.set_defaults(command=_ask_eval)

    p = sub.add_parser(
        "gateway-models",
        help="rank a hosted provider's recent/efficient models by live health and optionally probe them",
    )
    p.add_argument(
        "--provider", default=providers.DEFAULT, choices=hosted,
        help=f"the hosted provider (default: {providers.DEFAULT})",
    )  # fmt: skip
    p.add_argument("--all", action="store_true", help="also show excluded legacy, heavy, and superseded models")
    p.add_argument(
        "--probe", action="store_true",
        help="send one made-up BrainChat JSON check to the top runnable models",
    )  # fmt: skip
    p.add_argument(
        "--limit", type=_limit, default=3, metavar="N",
        help="how many top runnable models to probe with --probe (default: 3)",
    )  # fmt: skip
    p.add_argument(
        "--timeout", type=_positive_float, default=gateway.PROBE_CALL_TIMEOUT_S, metavar="S",
        help=f"per-model probe timeout in seconds (default: {gateway.PROBE_CALL_TIMEOUT_S:g})",
    )  # fmt: skip
    p.set_defaults(command=_gateway_models)

    p = sub.add_parser(
        "export-vod",
        help="export a Twitch VOD (or local VOD JSON) to a strict chatbrain-export/5 (or /2 offline) file",
    )
    p.add_argument("vod", nargs="?", default=None, metavar="VOD", help="Twitch VOD ID or URL")
    p.add_argument("--from-json", type=Path, default=None, metavar="PATH", help="convert a local VOD JSON file offline")
    p.add_argument("--out", type=Path, default=None, metavar="PATH", help="output path (default: <data>/inbox/vod-<id>.json)")
    p.add_argument("--import", dest="do_import", action="store_true", help="import the exported VOD into the store immediately")
    p.add_argument("--max-moments", type=_limit, default=20, metavar="N", help="maximum detected Moments (default: 20)")
    p.add_argument("--ordinary", type=_limit, default=5, metavar="N", help="calm ordinary windows (default: 5)")
    p.add_argument("--max-seconds", type=_limit, default=None, metavar="S", help="cap fetch to the first S seconds of the VOD")
    p.add_argument("--language", default=None, metavar="CODE", help="override language code (default: VOD metadata or en)")
    p.add_argument(
        "--no-third-party-emotes",
        action="store_true",
        help="skip best-effort 7TV/BTTV/FFZ emote tagging on live VOD exports",
    )
    p.add_argument(
        "--full-chat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep every line: tile the 2-minute stretches outside Moments as ordinary windows (the default"
        " since 9 Dec 2026); --no-full-chat keeps only the text around Moments",
    )
    p.add_argument(
        "--no-clips",
        action="store_true",
        help="skip reading the VOD's viewer clip titles (title, offset and views only) on live exports",
    )
    p.set_defaults(command=_export_vod)

    p = sub.add_parser(
        "fill-games",
        help="fetch the games played (which game ran from when to when) from Twitch for every stored stream"
        " that has none; one request per stream, its chat is not read again (counts only)",
    )
    p.set_defaults(command=_fill_games)

    p = sub.add_parser(
        "mention",
        help="the first time a phrase is in a channel's chat, across every past broadcast Twitch still has;"
        " reads chat from Twitch, stores nothing, prints the date and a link (no data folder needed)",
    )
    p.add_argument("channel", metavar="CHANNEL", help="Twitch channel name, e.g. fakechan01")
    p.add_argument("phrase", nargs="+", metavar="WORD", help="the phrase, quoted or not: lang scott")
    p.set_defaults(command=None)

    p = sub.add_parser(
        "after-stream",
        help="one ended stream, start to finish: export-vod --import, suggest for each of its Moments, then"
        f" picks send (picks preview while {picks_replayforge.API_ENV} is not set)",
    )
    p.add_argument("vod", metavar="VOD", help="Twitch VOD ID or URL")
    p.add_argument(
        "--provider", default=providers.DEFAULT, choices=hosted,
        help=f"who reads the Moments (default: {providers.DEFAULT})",
    )  # fmt: skip
    p.add_argument("--model", default=None, type=_model, metavar="NAME", help="model name (default: auto)")
    p.add_argument("--no-fallback", action="store_true", help="pin to --model without automatic failover")
    p.set_defaults(command=_after_stream)

    p = sub.add_parser(
        "scale-run",
        help="many ended streams at once: import each VOD, ask about their Moments, then a report of time, calls,"
        " failures and cost (counts only); no picks",
    )
    p.add_argument("vods", nargs="*", metavar="VOD", help="Twitch VOD IDs or URLs")
    p.add_argument("--file", type=Path, metavar="PATH", help="a text file of VOD IDs or URLs, one per line")
    p.add_argument(
        "--channel", action="append", default=[], metavar="NAME",
        help="add this channel's newest past broadcasts (repeat for more channels)",
    )  # fmt: skip
    p.add_argument(
        "--recent", type=_positive_int, default=SCALE_RECENT, metavar="N",
        help=f"how many of each --channel's newest VODs (default {SCALE_RECENT}, at most {vod_export.RECENT_MAX})",
    )  # fmt: skip
    p.add_argument(
        "--max-calls", type=_positive_int, default=SCALE_MAX_CALLS, metavar="N",
        help=f"stop asking once this many calls reached the hosted model (default {SCALE_MAX_CALLS})",
    )  # fmt: skip
    p.add_argument(
        "--dry-run", action="store_true",
        help="import and print the plan and a rough cost, then stop: nothing is sent to the hosted model",
    )  # fmt: skip
    p.add_argument(
        "--provider", default=providers.DEFAULT, choices=hosted,
        help=f"who reads the Moments (default: {providers.DEFAULT})",
    )  # fmt: skip
    p.add_argument("--model", default=None, type=_model, metavar="NAME", help="model name (default: auto)")
    p.add_argument("--no-fallback", action="store_true", help="pin to --model without automatic failover")
    p.set_defaults(command=_scale_run)

    p = sub.add_parser(
        "watch",
        help="channels BrainChat follows on its own: watch run imports each newly ended stream, asks about its"
        " Moments and sends picks (hourly from scripts/schedule-watch.ps1)",
    )
    wsub = p.add_subparsers(dest="action", required=True, metavar="ACTION")
    w = wsub.add_parser("add", help=f"follow these channels (their streams from the last {watch.LOOK_BACK.days} days,"
                        f" or {MAX_TEXT_LIFETIME.days} with --history, load on the next runs)")
    w.add_argument("channels", nargs="*", metavar="CHANNEL")
    w.add_argument(
        "--from-streampulse", action="store_true",
        help="also follow the live channels with the most viewers on StreamPulse now (it gives names only;"
        " chat still comes from Twitch's VOD replay). Run it again to add the top channels of the moment",
    )  # fmt: skip
    w.add_argument(
        "--top", type=_positive_int, default=None, metavar="N",
        help=f"with --from-streampulse: how many channels (default {WATCH_FROM_STREAMPULSE_TOP})",
    )  # fmt: skip
    w.add_argument(
        "--full-chat", action=argparse.BooleanOptionalAction, default=None,
        help="import these channels' streams with every line (the default since 9 Dec 2026);"
        " --no-full-chat keeps only the text around Moments for streams imported from then on",
    )  # fmt: skip
    w.add_argument(
        "--history", action=argparse.BooleanOptionalAction, default=None,
        help=f"look back {MAX_TEXT_LIFETIME.days} days (as long as chat text is kept) for these channels'"
        f" broadcasts not read yet, instead of {watch.LOOK_BACK.days}; --no-history goes back to"
        f" {watch.LOOK_BACK.days}. Off by default: the first run after it loads every line of each of"
        " those broadcasts and asks about their Moments",
    )  # fmt: skip
    w = wsub.add_parser("remove", help="stop following these channels (their imported chat stays until it expires)")
    w.add_argument("channels", nargs="+", metavar="CHANNEL")
    w = wsub.add_parser("list", help="the channels, what the last runs did, and the calls used in the last 24 hours")
    w.add_argument("--now", type=_aware_datetime, help=argparse.SUPPRESS)
    w = wsub.add_parser(
        "run",
        help="one pass: import newly ended streams (each is read once), ask about their Moments, send picks;"
        " watch list shows how the last run went",
    )
    w.add_argument(
        "--max-calls", type=_positive_int, default=WATCH_MAX_CALLS, metavar="N",
        help=f"calls to the hosted model in this run, at most (default {WATCH_MAX_CALLS})",
    )  # fmt: skip
    w.add_argument(
        "--daily-calls", type=_positive_int, default=WATCH_DAILY_CALLS, metavar="N",
        help=f"calls to the hosted model in any 24 hours, over every run (default {WATCH_DAILY_CALLS})",
    )  # fmt: skip
    w.add_argument(
        "--max-vods", type=_positive_int, default=WATCH_MAX_VODS, metavar="N",
        help=f"VODs to import in this run, newest first; the rest wait for the next run (default {WATCH_MAX_VODS})",
    )  # fmt: skip
    w.add_argument(
        "--fetch-workers", type=_fetch_workers, default=WATCH_FETCH_WORKERS, metavar="N",
        help=f"VODs fetched from Twitch at once, ahead of the one being imported and asked about"
        f" (1 to {WATCH_FETCH_WORKERS_MAX}, default {WATCH_FETCH_WORKERS})",
    )  # fmt: skip
    w.add_argument(
        "--max-minutes", type=_positive_int, default=WATCH_MAX_MINUTES, metavar="N",
        help=f"after N minutes no new stream is read from Twitch and no new stream is asked about; what is under"
        f" way finishes and the rest wait for the next run, so a long history load leaves room for new streams"
        f" and a run ends inside the scheduled task's 3 hours (default {WATCH_MAX_MINUTES})",
    )  # fmt: skip
    w.add_argument(
        "--top-moments", type=_positive_int, default=WATCH_TOP_MOMENTS, metavar="K",
        help=f"each stream's K strongest Moments (most people posting) are asked first; the rest follow, newest"
        f" stream first, while calls last, keeping K per watched channel of today's calls for new streams"
        f" (default {WATCH_TOP_MOMENTS})",
    )  # fmt: skip
    w.add_argument(
        "--provider", default=providers.DEFAULT, choices=hosted,
        help=f"who reads the Moments (default: {providers.DEFAULT})",
    )  # fmt: skip
    w.add_argument("--model", default=None, type=_model, metavar="NAME", help="model name (default: auto)")
    w.add_argument("--no-fallback", action="store_true", help="pin to --model without automatic failover")
    w.add_argument("--now", type=_aware_datetime, help=argparse.SUPPRESS)
    p.set_defaults(command=_watch)

    p = sub.add_parser("demo", help="run the whole loop on made-up chat in <data>/demo")
    p.add_argument("--seed", required=True, type=_int_seed, metavar="S", help="the made-up chat and every other seed")
    p.add_argument("--with-ollama", action="store_true", help="also ask the local teacher about 3 suggested windows")
    p.add_argument(
        "--with-label-studio", action="store_true",
        help="also push 10 windows to each demo Label Studio project, then delete them (real data folder only)",
    )  # fmt: skip
    p.set_defaults(command=_demo)

    p = sub.add_parser("key", help="store, check or remove a hosted provider's key in Windows Credential Manager")
    p.add_argument("action", choices=("set", "status", "clear"), help="set: type it in hidden; never printed")
    p.add_argument(
        "--provider", default=providers.DEFAULT, choices=hosted,
        help=f"whose key: each has its own entry (default: {providers.DEFAULT})",
    )  # fmt: skip

    p = sub.add_parser("doctor", help="yes or no for each setup check (counts and status only)")

    p = sub.add_parser(
        "mcp", help="serve the private MCP server over stdio (counts, status and answers; needs the mcp extra)"
    )
    p.add_argument(
        "--provider", default="none", choices=("none", *hosted),
        help=f"who may write ask answers: none (local keywords, the default) or {hosted_or}",
    )  # fmt: skip

    p = sub.add_parser(
        "account", help="sign in with Twitch or Kick, or link StreamPulse (off unless CHATBRAIN_ACCOUNTS=1)"
    )
    p.add_argument("action", choices=("status", "signin", "signout", "sync", "link", "kick-secret"))
    p.add_argument(
        "target", nargs="?", metavar="WHICH", help="twitch, kick or streampulse; for kick-secret: set or clear"
    )
    p.add_argument(
        "--twitch", action="store_true",
        help="with link: link through Twitch's own page (a StreamPulse account that signs in with Twitch only)",
    )  # fmt: skip
    p.set_defaults(command=_account)

    p = sub.add_parser(
        "picks",
        help="ReplayForge picks: preview, send, results, status, channel NAME on|off, channels,"
        " flagged NAME on|off (raided and bot-heavy Moments in), link, unlink"
        f" (send, results and link need {picks_replayforge.API_ENV})",
    )
    p.add_argument("action", choices=picks_commands.ACTIONS)
    p.add_argument("target", nargs="*", metavar="ARG", help="for channel and flagged: one or more channel logins, then on or off")
    p.add_argument("--vod", metavar="ID", help="preview: only this VOD")
    p.add_argument("--now", type=_aware_datetime, metavar="ISO", help="clock for this run, with an explicit offset")
    p.set_defaults(command=_picks)
    return parser


def _aware_datetime(value: str) -> datetime:
    try:
        return parse_dt(value, "--now")
    except ExportRejected:
        raise argparse.ArgumentTypeError(
            "must be RFC 3339 text with an explicit offset, like 2026-11-06T12:00:00Z"
        ) from None


def _limit(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number >= 0") from None
    if n < 0:
        raise argparse.ArgumentTypeError("must be a whole number >= 0")
    return n


def _positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number >= 1") from None
    if n < 1:
        raise argparse.ArgumentTypeError("must be a whole number >= 1")
    return n


def _fetch_workers(value: str) -> int:
    n = _positive_int(value)
    if n > WATCH_FETCH_WORKERS_MAX:
        raise argparse.ArgumentTypeError(f"must be {WATCH_FETCH_WORKERS_MAX} or less")
    return n


def _positive_float(value: str) -> float:
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive number") from None
    if x <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return x


_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,199}")


def _model(value: str) -> str:
    if not _MODEL.fullmatch(value):
        raise argparse.ArgumentTypeError("must be an Ollama model name such as qwen3:8b")
    return value


def _port(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("a port is a whole number from 1 to 65535")
    return port


def _seed(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def _int_seed(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number >= 0") from None
    if n < 0:
        raise argparse.ArgumentTypeError("must be a whole number >= 0")
    return n


def _command(args: argparse.Namespace, *words: str) -> str:
    """A complete ``uv run chatbrain`` command for a hint, with this run's ``--data-dir`` so it
    reaches the same store; nothing in it is left for the reader to fill in."""
    parts = ["uv", "run", "chatbrain"]
    if d := getattr(args, "data_dir", None):
        parts += ["--data-dir", f'"{d}"' if " " in d else d]
    return " ".join([*parts, *words])


def _picks_off_hint(args: argparse.Namespace, names: list[str]) -> str:
    return (f"picks are off for {', '.join(names)}. Switch {'it' if len(names) == 1 else 'them'} on only if your"
            f" ReplayForge workspace may clip {'it' if len(names) == 1 else 'them'}:"
            f" {_command(args, 'picks', 'channel', *names, 'on')}")  # fmt: skip


def _data_dir(override: str | None) -> Path:
    if override is None:
        return paths.data_dir(os.environ)
    return paths.data_dir({**os.environ, paths.ENV_VAR: override})


def _label_studio(data: Path) -> lsclient.LabelStudio | None:
    """The Label Studio client from ``<data>/.env``, only when ``data`` is the real data folder (C17).

    None when ``CHATBRAIN_DATA`` is unset or unsafe, when ``data`` is another folder
    (a ``--data-dir`` run), when ``.env`` or its ``LS_TOKEN`` is missing, or when its
    settings are unusable (the key is named on stderr, never its value). Without a
    client, expiry keeps Label Studio deletions pending and every command prints how
    many there are.
    """
    return _ls_client(data, lsclient.TITLES)


def _demo_label_studio(data: Path) -> lsclient.LabelStudio | None:
    """The demo's client: the same Label Studio and rules as ``_label_studio``, its own projects (B20).

    Tests replace this.
    """
    return _ls_client(data, lsclient.DEMO_TITLES)


def _ls_client(data: Path, titles: dict[str, str]) -> lsclient.LabelStudio | None:
    try:
        real = paths.resolve(os.environ)  # checked only: a --data-dir run creates nothing in the real folder
    except paths.UnsafeDataDir:
        return None
    if os.path.normcase(str(real)) != os.path.normcase(os.path.realpath(data)):
        return None
    try:
        return lsclient.from_env(real / ENV_FILE, data_dir=real, compose_file=COMPOSE_FILE, titles=titles)
    except lsclient.ConfigError as exc:
        print(f"chatbrain: Label Studio is not configured: {exc}", file=sys.stderr)
        return None


_LS_ERRORS = {
    "NotDeleted": "Label Studio: not deleted (it answered, but the task is still there)",
    "CompactionFailed": "Label Studio: compaction failed",
    "LabelStudioError": "Label Studio: refused the request",
}


def _run_expiry(
    store: Store,
    data: Path,
    now: datetime,
    ls: lsclient.LabelStudio | None,
    *,
    always: bool = False,
    show_held: bool = True,
) -> expiry.ExpiryResult:
    pulled: list[sync.SyncResult] = []

    def pull_first() -> None:  # B11: annotations are stored before their tasks go
        pulled.append(sync.pull(store, ls, scheme_module.load(), now))

    adopt_error = None
    if ls is not None:
        try:  # a task a stopped push never recorded must still go when its window's text does
            adopted = sync.adopt_untracked(store, ls)
        except Exception as exc:  # unreachable or refused: reported below like any Label Studio error
            adopt_error = type(exc).__name__
        else:
            _print_adopted(adopted.recorded, adopted.unknown)
        _export_copies(store, ls, now)  # a copy that export left keeps a compaction due: this run retries it
    r = expiry.run(
        store, now, data / "imported", ls, before_delete=pull_first if ls is not None else None,
        models_dir=data / "models", inbox=data / "inbox",
    )
    copies = _export_copies(store, ls, now) if ls is not None else 0
    if adopt_error is not None and r.ls_error is None:
        r = dataclasses.replace(r, ls_error=adopt_error)
    if copies:
        r = dataclasses.replace(r, ls_compaction_pending=True)
    if always or r.windows_expired or r.messages_deleted or r.files_deleted:
        print(
            f"expiry: {r.windows_expired} window(s) expired, {r.messages_deleted} message(s) deleted,"
            f" {r.files_deleted} file(s) deleted"
        )
    for p in pulled:
        if p.written or p.invalid:
            print(f"Label Studio: pulled {p.written} label(s) before deleting tasks, {len(p.invalid)} invalid")
    if r.ls_pull_error:
        line = f"Label Studio: labels were not pulled first ({r.ls_pull_error})"
        if r.ls_unsynced_deleted:
            line += (
                f"; {r.ls_unsynced_deleted} deleted task(s) had no stored label, so their annotations may be lost"
            )
        print(line)
    if r.ls_tasks_deleted:
        print(f"Label Studio: {r.ls_tasks_deleted} task(s) deleted")
    if r.ls_error:
        print(_LS_ERRORS.get(r.ls_error, f"Label Studio: unreachable ({r.ls_error})"))
    if copies:
        _print_export_copies(copies)
    if r.ls_tasks_pending:
        print(f"Label Studio: {r.ls_tasks_pending} task deletion(s) pending")
    if r.ls_compaction_pending:
        print("Label Studio: compaction pending")
    if r.models_deleted:
        print(f"models: {r.models_deleted} word model file(s) deleted")
    if r.models_pending:
        print(f"models: {r.models_pending} word model file(s) retired but not deleted yet; expiry retries them")
    if r.models_missing:
        print(
            f"models: {r.models_missing} word model(s) due for deletion have no file or manifest in this data"
            " folder's models/; nothing deleted for them (was the folder copied without models/?)"
        )
    if r.model_leftovers_deleted:
        print(f"models: {r.model_leftovers_deleted} leftover model file(s) of an unfinished write deleted")
    if show_held:
        _print_held(r)
    return r


def _print_held(h: expiry.ExpiryResult | expiry.HeldFiles) -> None:
    """Counts only: files that may still hold chat text, and how many are past their text expiry."""
    if h.inbox_files:
        print(
            f"inbox: {h.inbox_files} file(s) not imported may still hold chat text, {h.inbox_past} past its text"
            " expiry; import or delete them"
        )
    if h.sources_left:
        print(
            f"imported: {h.sources_left} source file(s) the import could not delete yet, {h.sources_left_past} past"
            " its text expiry; expiry retries them"
        )


def _export_copies(store: Store, ls: object, now: datetime) -> int:
    """Export copies the client could not delete (B13); while any is left a compaction stays due,
    so the next expiry empties the export folders again."""
    left = getattr(ls, "export_copies_left", 0)
    if left:
        with store.transaction() as conn:
            conn.execute("INSERT OR IGNORE INTO ls_compaction (id, due_at) VALUES (1, ?)", (iso(now),))
    return left


def _print_export_copies(n: int) -> None:
    print(f"Label Studio: {n} export copy file(s) could not be deleted yet; expiry retries them")


def _still_held(r: expiry.ExpiryResult) -> bool:
    """True while text that is due to go may still be held somewhere expiry could not reach."""
    return bool(
        r.ls_error or r.ls_tasks_pending or r.ls_compaction_pending or r.models_pending or r.models_missing
        or r.inbox_past or r.sources_left_past
    )  # fmt: skip


# --- commands ---------------------------------------------------------------------------------------


def _import(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls, show_held=False)  # said once, after the files below
    code = 0
    if args.paths:
        files = [Path(p) for p in args.paths]
        unknown: list[Path] = []
        waiting_checks = 0
    else:
        kinds = ingest.inbox_files(data / "inbox")
        files, unknown, waiting_checks = kinds["export"], kinds["unknown"], len(kinds["deletion-check"])
        if not files:
            print("no export files waiting")
    for path in files:
        try:
            r = ingest.import_export(store, path, data / "imported", now)
        except ExportRejected as exc:
            print(f"{path.name}: refused, left in place with its text: {exc}")
            code = 1
            continue
        except OSError as exc:
            print(f"{path.name}: could not be read ({type(exc).__name__})")
            code = 1
            continue
        line = (
            f"{path.name}: {r.windows_added} added, {r.windows_duplicate} duplicate,"
            f" {r.skipped_language} skipped (language), {r.skipped_expired} skipped (expired)"
        )
        if not r.source_deleted:
            line += "; the file could not be deleted yet, expiry retries it"
        print(line)
        n = r.streams_written  # counts only: never a stream ID, title or channel
        print(
            f"streams: {n} activity {'line' if n == 1 else 'lines'} stored,"
            f" {r.streams_expired_skipped} skipped (expired)"
        )
        if r.clips_written:
            print(f"clips: {r.clips_written} viewer clip title(s) stored")
        print(f"scrubbed at import: {r.scrubbed.line()}")  # counts only, never a name or a line
    for path in unknown:
        print(f"{path.name}: refused, not a BrainChat file")
        code = 1
    if waiting_checks:
        print(f"{waiting_checks} deletion check(s) waiting; run `chatbrain deletions`")
    _print_held(expiry.held_files(store, data / "inbox", now))
    return code


def _deletions(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls)
    r = ingest.apply_inbox_checks(store, data / "inbox", now=now)
    if r.checks_applied:
        print(
            f"applied {r.checks_applied} check(s), dropped {r.messages_dropped} message(s)"
            f" in {len(r.windows)} window(s)"
        )
        _run_expiry(store, data, now, args.ls, show_held=False)  # deletes or queues the changed windows' Label Studio tasks, then VACUUM
    else:
        print("no deletion checks waiting")
    for line in r.refused:
        print(f"refused, left in place: {line}")
    try:
        ingest.require_fresh_deletion_check(store, now, labelling=True)
        print("deletion check: fresh")
    except ingest.StaleDeletionCheck as exc:
        print(f"deletion check: stale ({exc})")
    return 1 if r.refused else 0


def _window_list(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls)
    out = args.out if args.out is not None else data / WINDOW_LIST_NAME
    n = ingest.write_window_list(store, out)
    print(f"wrote {n} window(s) to {out}")
    return 0


def _expire(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    r = _run_expiry(store, data, now, args.ls, always=True)
    if _still_held(r):  # C27: the scheduled run must show a failure, not success
        print("expire: not finished; text that is due to go may still be held (see above)")
        return 1
    return 0


def _assign(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls)
    n = assign.assign_new(store, args.seed, now, all_blind=args.all_blind)
    t = assign.totals(store)
    mode = " (all blind)" if args.all_blind else ""
    print(f"assigned {n} window(s){mode}; assignments now: {t['blind']} blind, {t['suggested']} suggested")
    return 0


def _repeats(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls)
    n = assign.schedule_repeats(store, args.seed, now)
    print(f"scheduled {n} repeat(s); repeats now: {assign.totals(store)['repeats']}")
    return 0


def _pick_rare(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls)
    try:
        n = assign.pick_rare(store, args.window_ids)
    except assign.UnknownWindows as exc:
        print(f"pick-rare: refused: {exc}")  # counts only: the IDs are never echoed
        return 1
    already = len(set(args.window_ids)) - n
    print(
        f"marked {n} window(s) picked for rare values ({already} already marked);"
        f" picked now: {assign.totals(store)['picked_rare']}"
    )
    return 0


def _ls_setup(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls)
    if args.ls is None:
        print(NOT_CONFIGURED)
        return 1
    view = lsconfig.label_config(scheme_module.load())
    try:
        for kind in lsclient.KINDS:
            args.ls.ensure_project(kind, view)
    except (httpx.HTTPError, lsclient.LabelStudioError) as exc:
        print(f"Label Studio: setup failed ({type(exc).__name__})")
        return 1
    print(f"Label Studio: {len(lsclient.KINDS)} project(s) ready")
    return 0


def _ls_blocked(r: expiry.ExpiryResult) -> bool:
    """True (and says why) while Label Studio still holds text that should be gone."""
    if r.ls_tasks_pending or r.ls_compaction_pending or r.ls_error:
        print("Label Studio: nothing pushed while deletions or compaction are pending; run `chatbrain expire`")
        return True
    return False


def _ls_push(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    r = _run_expiry(store, data, now, args.ls)
    if args.ls is None:
        print(NOT_CONFIGURED)
        return 1
    if _ls_blocked(r):
        return 1
    try:
        changed = ingest.apply_pending_checks(store, data / "inbox", now=now)
    except ExportRejected as exc:
        print(f"refused, left in place: {exc}")
        _run_expiry(store, data, now, args.ls, show_held=False)  # the good checks were applied: act on them now (C5)
        return 1
    if changed:
        print(f"applied deletion checks: {len(changed)} window(s) changed")
        if _ls_blocked(_run_expiry(store, data, now, args.ls, show_held=False)):
            return 1
    try:
        ingest.require_fresh_deletion_check(store, now, labelling=True)
    except ingest.StaleDeletionCheck as exc:
        print(f"deletion check: stale ({exc})")
        return 1
    try:
        p = sync.push(store, args.ls, scheme_module.load(), args.kind, args.limit, now)
    except (httpx.HTTPError, lsclient.LabelStudioError) as exc:
        print(f"Label Studio: push failed ({type(exc).__name__})")
        return 1
    line = f"pushed {p.pushed} task(s) to {args.kind}"
    if args.kind == "suggested":
        line += f" ({p.with_prediction} with a suggestion)"
    print(line)
    _print_adopted(p.adopted, p.unknown)
    copies = _export_copies(store, args.ls, now)
    if copies:
        _print_export_copies(copies)
    if p.error:
        print(f"Label Studio: push stopped ({p.error})")
        return 1
    return 0


def _ls_pull(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls)
    if args.ls is None:
        print(NOT_CONFIGURED)
        return 1
    try:
        adopted = sync.adopt_untracked(store, args.ls)
        r = sync.pull(store, args.ls, scheme_module.load(), now)
    except (httpx.HTTPError, lsclient.LabelStudioError) as exc:
        print(f"Label Studio: pull failed ({type(exc).__name__})")
        copies = _export_copies(store, args.ls, now)
        if copies:
            _print_export_copies(copies)
        return 1
    _print_adopted(adopted.recorded, adopted.unknown)
    copies = _export_copies(store, args.ls, now)
    if copies:
        _print_export_copies(copies)
    # Reasons name fields and rules only, never values, window IDs or chat text.
    print(f"written: {r.written}, invalid: {r.invalid}, cancelled: {r.skipped}")
    return 1 if r.invalid else 0


def _ollama_client() -> httpx.Client:
    """The loopback Ollama client (tests replace this)."""
    return ollama.make_client()


def _suggest(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls)
    try:
        changed = ingest.apply_pending_checks(store, data / "inbox", now=now)
    except ExportRejected as exc:
        print(f"refused, left in place: {exc}")
        _run_expiry(store, data, now, args.ls, show_held=False)  # the good checks were applied: act on them now (C5)
        return 1
    if changed:
        print(f"applied deletion checks: {len(changed)} window(s) changed")
        _run_expiry(store, data, now, args.ls, show_held=False)  # deletes or queues the changed windows' Label Studio tasks
    code = 0
    started = time.monotonic()
    gw_summary: dict[str, object] | None = None
    entry = _hosted(args)
    try:
        all_moments = bool(getattr(args, "all_moments", False))
        if entry is not None:
            gw = _hosted_narrator(entry, args)
            try:
                recorded = teacher.run_gateway(
                    store, scheme_module.load(), now, args.limit, gw, all_moments=all_moments,
                    stream_id=getattr(args, "stream", None),
                )  # fmt: skip
            finally:
                gw_summary = gw.stats_summary()
                gw.close()
        else:
            if all_moments:
                print(f"suggest: --all-moments is supported with --provider {' or '.join(providers.names())} only")
                return 1
            with _ollama_client() as client:
                recorded = teacher.run(
                    store, scheme_module.load(), now, args.limit, client, args.model or teacher.DEFAULT_MODEL
                )
    except ingest.StaleDeletionCheck as exc:
        print(f"deletion check: stale ({exc})")
        return 1
    except ollama.OllamaError as exc:
        print(f"Ollama: {exc}")
        code = 1
    except gateway.GatewayError as exc:
        print(f"{entry.label if entry is not None else 'Hosted model'}: {exc}")
        code = 1
    else:
        line = f"recorded {recorded} suggestion(s)"
        if recorded:
            elapsed = time.monotonic() - started
            line += f" in {elapsed:.0f} s ({elapsed / recorded:.1f} s per window)"
        print(line)
    if gw_summary is not None:
        from .ask import evaluate as eval_mod

        formatted = eval_mod._format_gateway_models(gw_summary)
        if formatted:
            failovers = gw_summary.get("failovers", 0)
            note = f"; failovers {failovers}" if failovers else ""
            print(f"models: {formatted}{note}")
    t = teacher.totals(store)
    answers = t.pop("answers", 0)
    errors = ", ".join(f"{name} {n}" for name, n in sorted(t.items())) or "none"
    print(f"suggestions now: {answers} with answers; errors: {errors}")
    return code


def _train(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    from . import manifest, metrics, train  # scikit-learn loads only for this command

    _run_expiry(store, data, now, args.ls)
    try:
        changed = ingest.apply_pending_checks(store, data / "inbox", now=now)
    except ExportRejected as exc:
        print(f"refused, left in place: {exc}")
        _run_expiry(store, data, now, args.ls, show_held=False)  # the good checks were applied: act on them now (C5)
        return 1
    if changed:
        print(f"applied deletion checks: {len(changed)} window(s) changed")
        _run_expiry(store, data, now, args.ls, show_held=False)  # deletes word-model files and Label Studio tasks they reach (C5)
    try:
        ingest.require_fresh_deletion_check(store, now, labelling=True)
    except ingest.StaleDeletionCheck as exc:
        print(f"deletion check: stale ({exc})")
        return 1

    scheme = scheme_module.load()
    try:
        ds = train.load_dataset(store, scheme, args.origin)
        if not ds.rows:
            print("train: refused: no labels to train on")
            return 1
        sp = train.split(ds, args.seed)
    except ValueError as exc:  # MixedOrigins, too few channels, a bad label row: rules and counts only
        print(f"train: refused: {exc}")
        return 1
    model = train.fit(args.rung, ds, sp, args.seed, args.emote_mode)
    thresholds = train.calibrate(model, ds, sp)
    report = train.report(model, ds, sp, thresholds)
    with store.lock:
        before = {
            r[0]
            for r in store.conn.execute(
                "SELECT model_id FROM manifests WHERE rung = ? AND origin = ? AND retired_at IS NULL",
                (args.rung, ds.origin),
            )
        }
    try:
        path = manifest.write(
            model, ds, sp, thresholds, report, seed=args.seed, store=store, models_dir=data / "models",
            versions=manifest.library_versions(), now=now,
        )
    except manifest.LabelsChanged as exc:
        print(f"train: {exc}")
        return 1
    model_id = path.parent.name
    saved = manifest.save_predictions(store, model, model_id, now=now)

    channels = {name: len({ds.rows[w].channel for w in getattr(sp, name)}) for name in ("train", "val", "test")}
    words = f", emotes as {args.emote_mode}s" if args.rung >= manifest.WORD_RUNG else ""
    print(f"train: rung {args.rung}, {ds.origin} labels, seed {args.seed}{words}")
    print(
        f"windows: {len(ds.rows)} labeled; {len(sp.train)} train, {len(sp.val)} validation, {len(sp.test)} test"
        f" (channels {channels['train']} / {channels['val']} / {channels['test']})"
    )
    print(f"model {model_id} written; {len(before - {model_id})} older rung-{args.rung} {ds.origin} model(s) retired")
    for q in scheme.questions:
        r = report[q.key]
        t = thresholds[q.key]
        if t is None:
            print(f"{q.key}: always not sure (no threshold reaches 80% on validation); {r.n_graded} graded on test")
            continue
        lo, hi = r.agreement_ci
        agreement = "none answered" if r.agreement is None else f"agreement {r.agreement:.2f} [{lo:.2f}, {hi:.2f}]"
        abstain = "" if r.abstain_rate is None else f", abstain {r.abstain_rate:.0%}"
        print(f"{q.key}: threshold {t:.2f}; test {agreement} on {r.answered} answered of {r.n_graded} graded{abstain}")
    consistency = [
        f"{q} {agree}/{compared}" + (f" [{lo:.2f}, {hi:.2f}]" if compared else "")
        for q, (agree, compared, lo, hi) in metrics.self_consistency(store, scheme).items()
    ]
    print("self-consistency (first vs repeat label): " + ", ".join(consistency))
    print(f"predictions: {saved.windows} window(s) with text, {saved.rows} row(s)")
    with store.lock:
        rungs = dict(store.conn.execute("SELECT model_id, rung FROM manifests").fetchall())
    active = manifest.active_per_question(store, models_dir=data / "models")
    print("answering now: " + (", ".join(f"{q} rung {rungs[m]}" for q, m in active.items()) or "no model"))
    return 0


def _print_adopted(recorded: int, unknown: int) -> None:
    if recorded:
        print(f"Label Studio: recorded {recorded} task(s) the store had lost track of")
    if unknown:
        print(f"Label Studio: {unknown} task(s) hold windows the store doesn't know; delete them in Label Studio")


def _gateway_transport() -> httpx.BaseTransport | None:
    """Optional httpx transport for the hosted provider (tests replace this with a MockTransport)."""
    return None


def _hosted(args: argparse.Namespace) -> providers.Provider | None:
    """The hosted provider ``--provider`` names, or None for the local model (Ollama)."""
    name = getattr(args, "provider", "ollama")
    return None if name == "ollama" else providers.get(name)


def _hosted_narrator(entry: providers.Provider, args: argparse.Namespace) -> gateway.GatewayNarrator:
    """A narrator on ``entry`` with its own key, ``--model`` (default auto) and ``--no-fallback``."""
    return gateway.GatewayNarrator(
        gateway.api_key(entry),
        provider=entry,
        model=args.model or "auto",
        allow_fallback=not getattr(args, "no_fallback", False),
        transport=_gateway_transport(),
    )


def _mention(args: argparse.Namespace) -> int:
    """``chatbrain mention``: reads Twitch only; opens no data folder and stores nothing."""
    from . import mention

    phrase = " ".join(args.phrase)
    try:
        search = mention.first_mention(args.channel, phrase, transport=_twitch_transport())
    except (ValueError, vod_export.VodExportError) as exc:
        print(f"mention: {exc}", file=sys.stderr)
        return 1
    for line in mention.report(search, phrase):
        print(line)
    return 0


def _twitch_transport() -> httpx.BaseTransport | None:
    """Optional httpx transport for Twitch GQL (tests replace this with a MockTransport)."""
    return None


def _emote_transport() -> httpx.BaseTransport | None:
    """Optional httpx transport for 7TV/BTTV/FFZ emotes (tests replace this with a MockTransport)."""
    return None


def _streampulse_transport() -> httpx.BaseTransport | None:
    """Optional httpx transport for StreamPulse's public hub (tests replace this with a MockTransport)."""
    return None


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to a sibling temp file and atomically replace ``path`` so failures leave no partial file."""
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=".export-",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _export_vod_standalone(now: datetime, args: argparse.Namespace) -> int:
    try:
        res = _fetch_vod(now, args)
    except (vod_export.VodExportError, ExportRejected) as exc:
        print(f"export-vod: {exc}")
        return 1
    out_path: Path = args.out
    try:
        _atomic_write_bytes(out_path, res.payload)
    except OSError as exc:
        print(f"export-vod: could not write output file ({type(exc).__name__})")
        return 1
    print(
        f"export-vod: {res.duration_s} s, {res.bins} bin(s), {res.comments_read} comment(s) read,"
        f" {res.moments} moment(s), {res.ordinary} ordinary window(s) -> {out_path}"
    )
    if res.clips:
        print(f"export-vod: {res.clips} viewer clip title(s)")  # a count only, never a title
    if res.games is not None:
        print(f"export-vod: {res.games} game(s) played")  # a count only
    print(f"export-vod: scrubbed {res.scrubbed.line()}")  # counts only, never a name or a line
    if res.truncated:
        print(f"export-vod: WARNING comment cap reached: {res.comments_read:,} line(s) read, the stream's later chat"
              " was not read (export-vod's cap, vod_export.MAX_COMMENTS)")  # fmt: skip
    return 0


def _fetch_vod(now: datetime, args: argparse.Namespace) -> vod_export.VodExportResult:
    """``export-vod``'s fetch and build: no store, no file and no output, so it may run in a thread."""
    return vod_export.export_vod(
        args.vod,
        from_json=args.from_json,
        now=now,
        max_moments=args.max_moments,
        ordinary=args.ordinary,
        max_seconds=args.max_seconds,
        language=args.language,
        transport=_twitch_transport(),
        third_party_emotes=(False if args.no_third_party_emotes else None),
        emote_transport=_emote_transport(),
        full_chat=bool(getattr(args, "full_chat", True)),
        viewer_clips=not getattr(args, "no_clips", False),
    )


Fetched = vod_export.VodExportResult | vod_export.VodExportError | ExportRejected  # a fetch, or why it failed


def _fetch_or_why(now: datetime, args: argparse.Namespace) -> Fetched:
    try:
        return _fetch_vod(now, args)
    except (vod_export.VodExportError, ExportRejected) as exc:
        return exc


def _export_vod(
    store: Store, data: Path, now: datetime, args: argparse.Namespace, report: dict[str, object] | None = None,
    fetched: Fetched | None = None,
) -> int:  # fmt: skip
    """``export-vod``; ``report``, when given, gets the counts it printed (``scale-run``). ``fetched``,
    when given, is the fetch done ahead in another thread (``watch run``)."""
    _run_expiry(store, data, now, args.ls)
    try:
        res = _fetch_vod(now, args) if fetched is None else fetched
        if isinstance(res, Exception):
            raise res
    except (vod_export.VodExportError, ExportRejected) as exc:
        print(f"export-vod: {exc}")
        if report is not None:
            report["gone"] = isinstance(exc, vod_export.VodGone)
        return 1
    out_path = args.out if args.out is not None else (data / "inbox" / f"vod-{res.vod_id}.json")
    try:
        _atomic_write_bytes(out_path, res.payload)
    except OSError as exc:
        print(f"export-vod: could not write output file ({type(exc).__name__})")
        return 1
    print(
        f"export-vod: {res.duration_s} s, {res.bins} bin(s), {res.comments_read} comment(s) read,"
        f" {res.moments} moment(s), {res.ordinary} ordinary window(s) -> {out_path}"
    )
    if res.clips:
        print(f"export-vod: {res.clips} viewer clip title(s)")  # a count only, never a title
    if res.games is not None:
        print(f"export-vod: {res.games} game(s) played")  # a count only
    print(f"export-vod: scrubbed {res.scrubbed.line()}")  # counts only, never a name or a line
    if res.truncated:
        print(f"export-vod: WARNING comment cap reached: {res.comments_read:,} line(s) read, the stream's later chat"
              " was not read (export-vod's cap, vod_export.MAX_COMMENTS)")  # fmt: skip
    if report is not None:
        report.update(channel=res.channel, comments=res.comments_read, truncated=res.truncated, moments=res.moments)
    if args.do_import:
        before = ingest.stream_windows_with_text(store, f"twvod-{res.vod_id}")
        try:
            imp = ingest.import_export(store, out_path, data / "imported", now)
        except ExportRejected as exc:
            print(f"export-vod: import refused, the file is left in place: {exc}")
            return 1
        print(
            f"import: {imp.windows_added} added, {imp.windows_duplicate} duplicate,"
            f" {imp.skipped_language} skipped (language), {imp.skipped_expired} skipped (expired)"
        )
        rechecked = dropped = 0
        if before and not res.comments_read:  # Twitch's push-back reads as no chat: that deletes nothing
            print("deletion check: skipped, this fetch read no chat; the stored chat stays")
        elif before:  # fetched before: what Twitch no longer has goes, and the windows count as checked
            fresh = parse_export(res.payload)
            rechecked, applied = ingest.recheck_windows(store, before, fresh.windows, min(fresh.exported_at, now))
            dropped = applied.messages_dropped
            print(f"deletion check: {rechecked} window(s) already here checked against this fetch;"
                  f" {dropped} message(s) deleted on Twitch since were dropped")  # fmt: skip
        if report is not None:
            report.update(added=imp.windows_added, duplicate=imp.windows_duplicate,
                          skipped=imp.skipped_language + imp.skipped_expired,
                          rechecked=rechecked, dropped=dropped)  # fmt: skip
    return 0


_TWITCH_STREAM = re.compile(r"twvod-([0-9]{4,20})")


def _fill_games(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    """``fill-games``: the games played, from Twitch, for each stored Twitch stream with live counts
    and no games yet (a stream exported before format /5). One GQL request per stream, broadcaster
    metadata only: no chat is read. Safe to run again: a filled stream is skipped. Counts only."""
    todo = [(sid, m.group(1), span) for sid, span in store.streams_without_games(now) if (m := _TWITCH_STREAM.fullmatch(sid))]
    filled = parts = 0
    if todo:
        with vod_export.make_gql_client(transport=_twitch_transport()) as client:
            for sid, vod_id, span in todo:
                games = vod_export.fetch_vod_games(client, vod_id, duration_s=span)
                if games is not None and store.put_stream_games(sid, games, now):
                    filled += 1
                    parts += len(games)
    missed = len(todo) - filled
    print(f"fill-games: {len(todo)} Twitch stream(s) had no games; {filled} filled ({parts} part(s)),"
          f" {missed} not (the VOD is gone from Twitch, or Twitch didn't answer: run it again later)")  # fmt: skip
    return 0


AFTER_STREAM_SUGGEST = 100  # above export-vod's Moment cap, so each of the stream's Moments is read


def _after_stream(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    """One ended stream, start to finish, as the existing commands do it, in order.

    1. ``export-vod VOD --import``;
    2. ``suggest --all-moments`` on this stream's Moments only;
    3. ``picks send``, or ``picks preview --vod`` while ReplayForge isn't set up.

    Safe to run again: the import counts duplicates, a Moment with a suggestion isn't asked
    about twice, and a pick's ``pick_id`` makes a repeat send a no-op. Counts and status only.
    """
    try:
        vod_id = vod_export.parse_vod_id(args.vod)
    except vod_export.VodExportError as exc:
        print(f"after-stream: {exc}")
        return 2
    parser = _parser()

    def step(argv: list[str], **extra: object) -> argparse.Namespace:
        ns = parser.parse_args(argv)
        ns.ls = args.ls
        for k, v in extra.items():
            setattr(ns, k, v)
        return ns

    print("after-stream 1/3: export-vod --import")
    rc = _export_vod(store, data, now, step(["export-vod", vod_id, "--import"]))
    if rc != 0:
        return rc
    stream_id = f"twvod-{vod_id}"
    with store.lock:
        channel = store.conn.execute("SELECT MIN(channel) FROM windows WHERE stream_id = ?", (stream_id,)).fetchone()[0]
    if channel is None:
        print("after-stream: this VOD gave no windows (language or expiry); nothing to read or pick")
        return 1

    print(f"after-stream 2/3: suggest for this stream's Moments ({args.provider})")
    argv = ["suggest", "--provider", args.provider, "--all-moments", "--limit", str(AFTER_STREAM_SUGGEST)]
    if args.model:
        argv += ["--model", args.model]
    if args.no_fallback:
        argv.append("--no-fallback")
    rc = _suggest(store, data, now, step(argv, stream=stream_id))
    if rc != 0:
        print("after-stream: stopped before picks; run it again to finish (done steps aren't repeated)")
        return rc

    print("after-stream 3/3: picks")
    picks_outbox.ensure(store)
    if not any(ch.on for ch in picks_outbox.channels(store) if ch.name == channel):
        print(f"after-stream: {_picks_off_hint(args, [channel])}")
        return 0
    if os.environ.get(picks_replayforge.API_ENV, "").strip():
        return picks_commands.run(store, data, now, step(["picks", "send"]))
    print(f"after-stream: {picks_replayforge.API_ENV} is not set, so this is a preview; nothing is sent")
    return picks_commands.run(store, data, now, step(["picks", "preview", "--vod", vod_id]))


SCALE_MAX_VODS = 50  # one run's VODs; Twitch serves each VOD's chat page by page
SCALE_RECENT = 5  # --recent's default
SCALE_MAX_CALLS = 500  # --max-calls's default: above 20 VODs at export-vod's 20 Moments each
SCALE_STOP_AFTER = 3  # streams in a row stopped by the hosted model end the run


def _scale_vods(args: argparse.Namespace) -> list[str] | None:
    """The run's VOD IDs in order, without repeats; None (after saying why) when one is bad."""
    specs: list[str] = list(args.vods)
    if args.file is not None:
        try:
            lines = args.file.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            print(f"scale-run: could not read --file ({type(exc).__name__})")
            return None
        specs += [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    ids: list[str] = []
    try:
        for spec in specs:
            ids.append(vod_export.parse_vod_id(spec))
        for channel in args.channel:
            found = vod_export.recent_vods(channel, args.recent, transport=_twitch_transport())
            print(f"scale-run: {channel}: {len(found)} recent VOD(s)")
            ids += found
    except vod_export.VodExportError as exc:
        print(f"scale-run: {exc}")
        return None
    ids = list(dict.fromkeys(ids))
    if not ids:
        print("scale-run: no VODs; give VOD URLs, --file or --channel")
        return None
    if len(ids) > SCALE_MAX_VODS:
        print(f"scale-run: {len(ids)} VODs is more than {SCALE_MAX_VODS} in one run; split them")
        return None
    return ids


def _dur(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 60}m {s % 60:02d}s" if s >= 60 else f"{seconds:.1f} s"


def _batch_time(store: Store, stream_id: str, at: datetime) -> datetime:
    """``at``, or just after ``stream_id``'s latest batch when that is not earlier.

    ``_batch_results`` tells a stream's batches apart by the time they started. A watch run asks
    a stream twice (its strongest Moments, then the rest), each from the run's ``now``; on
    Windows ``time.monotonic`` moves in steps of about 15 ms, so with no wait between them both
    batches got the same time and the second one's line counted the first one's asks too.
    """
    with store.lock:
        (last,) = store.conn.execute(
            "SELECT MAX(s.created_at) FROM suggestions s JOIN windows w ON w.window_id = s.window_id"
            " WHERE w.stream_id = ?",
            (stream_id,),
        ).fetchone()
    if last is not None and last >= iso(at):
        return parse_dt(last, "created_at") + timedelta(microseconds=1)
    return at


def _batch_results(store: Store, stream_id: str, created_s: str) -> tuple[int, Counter[str]]:
    """Answers, and errors by code, that one ``run_gateway`` batch wrote for ``stream_id``."""
    with store.lock:
        rows = store.conn.execute(
            "SELECT s.error, COUNT(*) FROM suggestions s JOIN windows w ON w.window_id = s.window_id"
            " WHERE w.stream_id = ? AND s.created_at = ? GROUP BY s.error",
            (stream_id, created_s),
        ).fetchall()
    errors = Counter({code: n for code, n in rows if code is not None})
    return sum(n for code, n in rows if code is None), errors


def _codes(c: Counter[str]) -> str:
    return ", ".join(f"{code} {n}" for code, n in sorted(c.items()) if n) or "none"


def _scale_run(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    """Many ended streams at once, to see how BrainChat and the hosted model hold up at scale.

    1. ``export-vod --import`` for each VOD, one line each;
    2. the plan: the Moments to ask, the call cap and a rough cost. ``--dry-run`` stops here,
       having sent nothing to the hosted model;
    3. ``suggest --all-moments`` on each stream's Moments, until ``--max-calls`` calls;
    4. a report: time per step, calls, failures, call times, tokens and cost.

    Counts and timings only: never a chat line, a chatter's name or a title. No picks
    (``after-stream`` or ``picks send`` do those). Safe to run again: chat is fetched again
    (that re-checks deleted messages), a Moment with an answer isn't asked again, a failed one is.
    """
    vods = _scale_vods(args)
    if vods is None:
        return 2
    entry = providers.get(args.provider)
    n = len(vods)
    print(f"scale-run: {n} VOD(s); importing (Twitch serves chat page by page, so a long stream takes minutes)")

    streams: list[tuple[str, str]] = []  # (vod_id, stream_id) of each VOD that imported
    channels: set[str] = set()
    failed = capped = comments = added = 0
    t_import = 0.0
    for i, vod_id in enumerate(vods, 1):
        rc, rep, took, why = _quiet_import(store, data, now, args, vod_id)
        t_import += took
        head = f"import {i}/{n}: VOD {vod_id}"
        if rc != 0 or "added" not in rep:
            failed += 1
            print(f"{head}: {why}")
            continue
        channels.add(str(rep["channel"]))
        comments += int(rep["comments"])  # type: ignore[call-overload]
        added += int(rep["added"])  # type: ignore[call-overload]
        capped += bool(rep["truncated"])
        notes = []
        if rep["duplicate"]:
            notes.append(f"{rep['duplicate']} already here")
        if rep.get("dropped"):
            notes.append(f"{rep['dropped']} message(s) deleted on Twitch since were dropped")
        if rep["skipped"]:
            notes.append(f"{rep['skipped']} skipped (language or expiry)")
        if rep["truncated"]:
            notes.append(f"comment cap reached at {int(rep['comments']):,} line(s), later chat not read")  # type: ignore[call-overload]
        note = f"; {', '.join(notes)}" if notes else ""
        print(f"{head} ({rep['channel']}): {int(rep['comments']):,} comments in {_dur(took)},"  # type: ignore[call-overload]
              f" {rep['moments']} Moment(s), {rep['added']} window(s) added{note}")  # fmt: skip
        streams.append((vod_id, f"twvod-{vod_id}"))

    todo = {sid: teacher.moments_to_ask(store, now, sid) for _, sid in streams}
    total = sum(todo.values())
    print(f"plan: {total} Moment(s) to ask across {len(streams)} stream(s) from {len(channels)} channel(s);"
          f" at most {args.max_calls} call(s) to {entry.label}")  # fmt: skip

    gw = _hosted_narrator(entry, args)
    try:
        try:
            gw.check()
        except gateway.GatewayError as exc:
            if args.dry_run:
                print(f"cost estimate: none ({exc})")
                print(f"dry run: nothing was sent to {entry.label}")
                return 1 if failed else 0
            print(f"{entry.label}: {exc}")
            return 1
        top = next((r for r in gw.ranked_models() if r.runnable), None)
        if top is not None and top.pricing is not None and total:
            asks = min(total, args.max_calls)
            usd = top.pricing.est_usd_per_1k_asks(cached=False) * asks / 1000
            print(f"cost estimate: about ${usd:.2f} for {asks} ask(s) at {top.model_id}'s catalog price"
                  " (rough: 1,800 tokens in and 140 out per ask; the report gives the real count)")  # fmt: skip
        if args.dry_run:
            print(f"dry run: nothing was sent to {entry.label}; run it again without --dry-run to ask")
            return 1 if failed else 0
        if not total:
            print("scale-run: nothing to ask")
            return 1 if failed else 0
        code, asked, answered, errors, t_ask, waited = _scale_ask(store, now, args, gw, streams, todo)
        summary = gw.stats_summary()
    finally:
        gw.close()

    left = sum(teacher.moments_to_ask(store, now, sid) for _, sid in streams)
    models = list(summary["models"].values())
    ok = sum(m["ok"] for m in models)
    call_fails: Counter[str] = Counter()
    for m in models:
        call_fails.update(m["failed"])
    calls = ok + sum(call_fails.values())
    lat = sorted(ms / 1000 for m in models for ms in m["latencies_ms"])
    print("report (counts and timings only):")
    print(f"  VODs: {n} given, {len(streams)} imported, {failed} failed; {len(channels)} channel(s)")
    print(f"  import: {comments:,} comments read in {_dur(t_import)} ({_dur(t_import / n)} per VOD);"
          f" {added} window(s) added; {capped} VOD(s) hit the comment cap")  # fmt: skip
    print(f"  asks: {asked} Moment(s) asked, {answered} answered; errors: {_codes(errors)};"
          f" {left} still without an answer (run again to ask them)")  # fmt: skip
    print(f"  calls: {calls} to {entry.label}, {ok} ok, {summary['failovers']} failover(s); failed: {_codes(call_fails)}")
    if lat:
        p95 = lat[max(0, -(-len(lat) * 95 // 100) - 1)]
        print(f"  call time (ok calls): median {lat[len(lat) // 2]:.1f} s, 95th percentile {p95:.1f} s,"
              f" slowest {lat[-1]:.1f} s")  # fmt: skip
    per = f", {t_ask / asked:.1f} s per Moment" if asked else ""
    wait_note = f" ({_dur(waited)} of it waiting for models to cool down)" if waited else ""
    print(f"  asking took {_dur(t_ask)}{wait_note}{per}")
    billed = sum(m["billed"] for m in models)
    if billed:
        pt = sum(m["prompt_tokens"] for m in models)
        ct = sum(m["completion_tokens"] for m in models)
        line = f"  tokens: {pt:,} in, {ct:,} out over {billed} replies ({pt // billed:,} in, {ct // billed:,} out each)"
        costs = [m["usd"] for m in models if m["billed"]]
        if all(c is not None for c in costs):
            line += f"; about ${sum(costs):.2f} at catalog prices"
        else:
            line += "; a model has no catalog price, so no total cost"
        print(line)
    else:
        print(f"  tokens: {entry.label} reported none, so no cost")
    from .ask import evaluate as eval_mod

    formatted = eval_mod._format_gateway_models(summary)
    if formatted:
        print(f"  models: {formatted}")
    return 1 if (failed or code) else 0


def _scale_ask(
    store: Store,
    now: datetime,
    args: argparse.Namespace,
    gw: gateway.GatewayNarrator,
    streams: list[tuple[str, str]],
    todo: dict[str, int],
    *,
    max_calls: int | None = None,
    cap_name: str | None = None,
    failed: set[str] | None = None,
    stopped: set[str] | None = None,
    strongest: bool = False,
    label: str = "ask",
) -> tuple[int, int, int, Counter[str], float, float]:
    """Ask about each stream's Moments in turn, until ``max_calls`` calls (``--max-calls``).

    ``strongest`` asks each stream's Moments most posters first (``watch run``); ``label``
    begins each line.

    ``failed``, when given, gets each stream whose asking stopped or had errors, and ``stopped``
    each stream whose asking stopped. Returns (code, asked, answered, errors, seconds, seconds of them spent waiting). Before each
    stream it waits while every model is cooling down after failures, since ``run_gateway``'s
    first check refuses then.
    """
    limit = args.max_calls if max_calls is None else max_calls
    cap = cap_name or f"--max-calls {limit}"

    def capped() -> bool:
        return _calls(gw) >= limit

    scheme = scheme_module.load()
    code = asked = answered = in_a_row = 0
    waited = 0.0
    errors: Counter[str] = Counter()
    started = time.monotonic()
    n = len(streams)
    for i, (vod_id, sid) in enumerate(streams, 1):
        head = f"{label} {i}/{n}: VOD {vod_id}" if n > 1 else f"{label}: VOD {vod_id}"
        if not todo[sid]:
            print(f"{head}: nothing to ask")
            continue
        if capped():
            print(f"{head}: not asked, {cap} reached")
            continue
        wait = gw.cooldown_wait_s()
        if wait > 0:
            print(f"{head}: every model is cooling down after failures; waiting {wait:.0f} s")
            time.sleep(wait + 0.1)
            waited += wait + 0.1
        t0 = time.monotonic()
        at = _batch_time(store, sid, now + timedelta(seconds=t0 - started))
        why: str | None = None
        try:
            teacher.run_gateway(store, scheme, at, todo[sid], gw, all_moments=True, stream_id=sid, stop_when=capped,
                                strongest=strongest)  # fmt: skip
        except ingest.StaleDeletionCheck as exc:
            print(f"deletion check: stale ({exc})")
            return 1, asked, answered, errors, time.monotonic() - started, waited
        except gateway.GatewayError as exc:
            why = str(exc)
        got, errs = _batch_results(store, sid, iso(at))
        n_asked = got + sum(errs.values())
        asked += n_asked
        answered += got
        errors.update(errs)
        took = time.monotonic() - t0
        per = f" ({took / n_asked:.1f} s per Moment)" if n_asked else ""
        err = f", errors: {_codes(errs)}" if errs else ""
        if failed is not None and (why is not None or errs):
            failed.add(sid)
        if why is None:
            cut = f"; {cap} reached" if n_asked < todo[sid] and capped() else ""
            print(f"{head}: {n_asked} asked, {got} answered{err} in {_dur(took)}{per}{cut}")
            in_a_row = 0
            continue
        code = 1
        in_a_row += 1
        if stopped is not None:
            stopped.add(sid)
        print(f"{head}: {n_asked} asked, {got} answered{err}, then stopped: {why}")
        if in_a_row >= SCALE_STOP_AFTER:
            print(f"ask: {SCALE_STOP_AFTER} streams in a row stopped on {gw.label}; stopping")
            break
    return code, asked, answered, errors, time.monotonic() - started, waited


def _calls(gw: gateway.GatewayNarrator) -> int:
    """Calls this narrator made to the hosted model, ok or failed."""
    return sum(m["ok"] + sum(m["failed"].values()) for m in gw.stats_summary()["models"].values())


def _export_ns(args: argparse.Namespace, vod_id: str, full_chat: bool = True) -> argparse.Namespace:
    """The namespace of ``export-vod VOD --import --full-chat`` (or ``--no-full-chat``)."""
    ns = _parser().parse_args(["export-vod", vod_id, "--import", "--full-chat" if full_chat else "--no-full-chat"])
    ns.ls = args.ls
    return ns


Ahead = tuple[argparse.Namespace, Fetched, float]  # _prefetch's item: namespace, fetch, its seconds


def _quiet_import(
    store: Store, data: Path, now: datetime, args: argparse.Namespace, vod_id: str, *,
    full_chat: bool = True, ahead: Ahead | None = None,
) -> tuple[int, dict[str, object], float, str]:  # fmt: skip
    """``export-vod VOD --import`` with its lines held back; ``ahead`` is ``_prefetch``'s item.

    Returns (code, the counts it reported, seconds, its last ``export-vod:`` line: the reason
    when it failed, since an earlier one may be the fetch summary). The seconds count the fetch.
    """
    if ahead is None:
        ns, fetched, fetch_s = _export_ns(args, vod_id, full_chat), None, 0.0
    else:
        ns, fetched, fetch_s = ahead
    rep: dict[str, object] = {}
    out = io.StringIO()
    t0 = time.monotonic()
    with contextlib.redirect_stdout(out):
        rc = _export_vod(store, data, now, ns, report=rep, fetched=fetched)
    said = [ln for ln in out.getvalue().splitlines() if ln.strip()]
    why = next((ln for ln in reversed(said) if ln.startswith("export-vod:")), said[-1] if said else "failed")
    return rc, rep, fetch_s + time.monotonic() - t0, why


def _prefetch(
    args: argparse.Namespace, now: datetime, items: list[tuple[str, bool]], workers: int, *,
    until: float | None = None,
) -> Iterator[Ahead]:  # fmt: skip
    """For each (VOD, full chat) in turn: its ``export-vod`` namespace, its fetch (or why it
    failed) and the fetch's seconds. While the caller imports and asks about one, the next
    ``workers`` VODs are fetched at the same time; at most ``workers`` + 1 fetches are held.

    From ``until`` on (``_watch_clock``'s seconds) no fetch starts: the ones under way are still
    given, and the items not started are not, so the caller learns how far it got by counting."""

    def fetch(ns: argparse.Namespace) -> tuple[Fetched, float]:
        t0 = time.monotonic()
        got = _fetch_or_why(now, ns)
        return got, time.monotonic() - t0

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="watch-fetch")
    try:
        pending: deque[tuple[argparse.Namespace, Future[tuple[Fetched, float]]]] = deque()
        rest = iter(items)

        def submit() -> None:
            if until is not None and _watch_clock() >= until:
                return  # out of time: what isn't fetched yet waits for the next run
            for vod_id, full in rest:
                ns = _export_ns(args, vod_id, full)
                pending.append((ns, pool.submit(fetch, ns)))
                return

        for _ in range(workers):
            submit()
        while pending:
            ns, fut = pending.popleft()
            submit()
            got, took = fut.result()
            yield ns, got, took
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


WATCH_RECENT = 50  # past broadcasts looked up per channel and run, in one request (Twitch's most per page):
# a history channel's 60 days for up to 50 broadcasts in that time; a busier channel's older ones are out of reach
WATCH_MAX_VODS = 30  # --max-vods's default
WATCH_MAX_MINUTES = 120  # --max-minutes's default: scripts/schedule-watch.ps1 gives a run 3 hours, and past
# them Windows ends only the task's console window, so the run goes on where the scheduler can't see it and
# every channel's new streams wait behind it (10 Dec 2026: a 60-day history load). The hour left covers the
# read under way (about 100,000 lines per 5 minutes, so a 1,000,000-line stream is under an hour), its
# import and its asks


def _watch_clock() -> float:
    """Seconds on a clock that only goes forward, for ``watch run --max-minutes`` (tests move it)."""
    return time.monotonic()
WATCH_FETCH_WORKERS = 1  # --fetch-workers's default: Twitch caps chat reads per machine, so more draws push-back
WATCH_FETCH_WORKERS_MAX = 8
WATCH_TOP_MOMENTS = 2  # --top-moments's default: each stream's strongest Moments, asked first
WATCH_FROM_STREAMPULSE_TOP = 50  # watch add --from-streampulse --top's default
WATCH_LOOKUP_WORKERS = 4  # watch add: channels looked up on Twitch at once
WATCH_MAX_CALLS = 300  # --max-calls's default for one run
WATCH_DAILY_CALLS = 1000  # --daily-calls's default, over every run in 24 hours


def _watch(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    """``watch add|remove|list|run``: the channels BrainChat follows on its own, and one run."""
    _run_expiry(store, data, now, args.ls)
    watch.ensure(store)
    picks_outbox.ensure(store)
    if args.action in ("add", "remove"):
        names = [str(c).strip().lower() for c in args.channels]
        bad = [c for c in names if not re.fullmatch(r"[a-z0-9_]{1,25}", c)]
        if bad:
            print(f"watch: not a Twitch channel name (letters, digits, _): {', '.join(bad)}")
            return 2
        return _watch_add(store, now, names, args) if args.action == "add" else _watch_remove(store, names)
    if args.action == "list":
        return _watch_list(store, now, args)
    chans = watch.channels(store)
    if not chans:
        print(f"watch: no channels; add StreamPulse's top live ones: {_command(args, 'watch', 'add', '--from-streampulse')}")
        return 2
    with watch.run_lock(data / "watch.lock") as mine:
        if not mine:
            print("watch: another watch run is going; this one stops")
            return 0
        started = time.monotonic()
        run = watch.RunProgress(watch.start_run(store, now))
        code = 1
        try:
            code = _watch_run(store, data, now, args, chans, run)
            return code
        except BaseException:
            run.reasons["interrupted"] = 1
            raise
        finally:
            finished = now + timedelta(seconds=time.monotonic() - started)
            watch.finish_run(store, run.run_id, finished, imported=run.imported, done=run.done, failed=run.failed,
                             calls=run.calls, code=code, reasons=run.reasons)  # fmt: skip


def _watch_add(store: Store, now: datetime, names: list[str], args: argparse.Namespace) -> int:
    """``watch add``: the channels named, and with ``--from-streampulse`` StreamPulse's live
    channels with the most viewers now. StreamPulse gives names only."""
    if not names and not args.from_streampulse:
        print("watch: name a channel, or add StreamPulse's top channels: uv run chatbrain watch add --from-streampulse")
        return 2
    if args.top is not None and not args.from_streampulse:
        print("watch: --top goes with --from-streampulse")
        return 2
    if args.full_chat is not None and not names:
        print("watch: --full-chat is for channels you name, not for StreamPulse's list")
        return 2
    if args.history is not None and not names:
        print("watch: --history is for channels you name, not for StreamPulse's list")
        return 2
    named = list(dict.fromkeys(names))
    code = 0
    picked: list[str] = []  # StreamPulse's top channels, less those named
    if args.from_streampulse:
        try:
            ranked, live = streampulse_top.top_channels(
                args.top or WATCH_FROM_STREAMPULSE_TOP, transport=_streampulse_transport()
            )
        except streampulse_top.StreamPulseUnavailable as exc:
            print(f"watch: StreamPulse's live channels could not be read: {exc}")
            if not named:
                return 1
            code = 1
        else:
            print(f"watch: StreamPulse lists {live} live channel(s); taking its top {len(ranked)} by viewers")
            picked = [c for c in ranked if c not in named]

    def look_up(name: str) -> list[vod_export.ChannelVod] | vod_export.VodExportError:
        try:
            return vod_export.channel_vods(name, WATCH_RECENT, transport=_twitch_transport())
        except vod_export.VodExportError as exc:
            return exc

    def to_load(listed: list[vod_export.ChannelVod], back: timedelta) -> int:
        known = watch.vods(store)  # a stream read before is not read again (owner, 9 Dec 2026)
        return sum(
            1 for v in listed
            if v.ended_at is not None and now - back < v.ended_at <= now - MIN_MESSAGE_AGE
            and (v.vod_id not in known or known[v.vod_id].state == "failed")
        )  # fmt: skip

    with ThreadPoolExecutor(max_workers=WATCH_LOOKUP_WORKERS, thread_name_prefix="watch-lookup") as pool:
        found = dict(zip(named + picked, pool.map(look_up, named + picked), strict=True))
    on = {ch.name for ch in picks_outbox.channels(store) if ch.on}
    for name in named:
        listed = found[name]
        if isinstance(listed, vod_export.ChannelUnknown):
            print(f"watch: {listed}; not added")
            code = 1
            continue
        if isinstance(listed, vod_export.VodExportError):
            print(f"watch: could not look {name} up on Twitch ({listed}); adding it anyway")
        new = watch.add_channel(store, name, now)
        if args.history is not None:
            watch.set_history(store, name, args.history)
        back = watch.look_back(name, watch.history_channels(store))
        line = f"watch: {name} {'added' if new else 'was already followed'}"
        if isinstance(listed, list):
            line += f"; {to_load(listed, back)} past broadcast(s) from the last {back.days} days load on the next run"
        if args.history is not None:
            line += f"; history {'on' if args.history else 'off'}: runs look back {back.days} days"
        if args.full_chat is not None:
            watch.set_full_chat(store, name, args.full_chat)
            line += f"; its streams import {'every line' if args.full_chat else 'the text around Moments'}"
        print(line)
    if off := [n for n in named if n not in on and not isinstance(found[n], vod_export.ChannelUnknown)]:
        print(f"watch: {_picks_off_hint(args, off)}")
    if picked:
        added: list[str] = []
        had = unknown = unlooked = loads = 0
        for name in picked:
            listed = found[name]
            if isinstance(listed, vod_export.ChannelUnknown):
                unknown += 1
                continue
            unlooked += isinstance(listed, vod_export.VodExportError)
            if not watch.add_channel(store, name, now):
                had += 1
                continue
            added.append(name)
            loads += to_load(listed, watch.LOOK_BACK) if isinstance(listed, list) else 0
        line = f"watch: from StreamPulse, {len(added)} added, {had} already followed"
        if unknown:
            line += f", {unknown} not on Twitch (not added)"
        if unlooked:
            line += f", {unlooked} not looked up on Twitch (added anyway)"
        print(f"{line}; {loads} past broadcast(s) from the last {watch.LOOK_BACK.days} days load over the next runs")
        if added:
            print(f"watch: added {', '.join(added)}")
            if off := [c for c in added if c not in on]:
                print(f"watch: {_picks_off_hint(args, off)}")
    return code


def _watch_remove(store: Store, names: list[str]) -> int:
    for name in dict.fromkeys(names):
        if watch.remove_channel(store, name):
            print(f"watch: {name} removed; its imported chat stays until it expires")
        else:
            print(f"watch: {name} was not followed")
    return 0


def _watch_list(store: Store, now: datetime, args: argparse.Namespace) -> int:
    for line in _watch_status(store):
        print(line)
    chans = watch.channels(store)
    if not chans:
        print(f"watch: no channels; add StreamPulse's top live ones: {_command(args, 'watch', 'add', '--from-streampulse')}")
        return 0
    on = {ch.name for ch in picks_outbox.channels(store) if ch.on}
    full = watch.full_chat_channels(store)
    history = watch.history_channels(store)
    by: dict[str, Counter[str]] = {c: Counter() for c in chans}
    for row in watch.vods(store).values():
        by.setdefault(row.channel, Counter())[row.state] += 1
    moments = teacher.moments_by_channel(store, now)
    print(f"watch: {len(chans)} channel(s)")
    for c in chans:
        k = by[c]
        stored, answered, askable = moments.get(c, (0, 0, 0))
        print(f"  {c}: {k['done']} VOD(s) done, {k['imported']} still asking, {k['failed']} failed,"
              f" {k['gave_up']} given up; Moments: {stored} stored, {answered} answered, {askable} to ask;"
              f" picks {'on' if c in on else 'off'}{'' if c in full else '; text around Moments only'}"
              f"{f'; history on ({MAX_TEXT_LIFETIME.days} days)' if c in history else ''}")  # fmt: skip
    print(f"calls in the last 24 hours: {watch.calls_since(store, now - timedelta(hours=24))}"
          f" (watch run --daily-calls, {WATCH_DAILY_CALLS} by default)")  # fmt: skip
    runs = watch.recent_runs(store)
    if not runs:
        print("runs: none yet (uv run chatbrain watch run, or hourly: scripts/schedule-watch.ps1)")
    for started, finished, imported, done, failed, calls, code, note in runs:
        recorded = f"{imported} imported, {done} done, {failed} failed, {calls} call(s)"
        if finished is None:
            print(f"  {started}: unfinished, final totals unknown. Recorded so far: {recorded}")
            continue
        took = _dur((parse_dt(finished) - parse_dt(started)).total_seconds())
        if "interrupted" in watch.reason_counts(note):
            recorded = f"final totals unknown. Recorded so far: {recorded}"
        print(f"  {started}: {recorded}, in {took};"
              f" {'ok' if code == 0 else f'exit {code}'}")  # fmt: skip
    return 0


def _watch_status(store: Store) -> list[str]:
    """How the last run went, the last clean run and the last failure with its reason: what
    ``watch list`` prints first, since the hourly task may show no result of its own."""
    last, clean, failure = watch.run_status(store)
    if last is None:
        return []

    def said(r: watch.RunRow) -> str:
        if r.finished_at is None:
            return "did not finish, final totals unknown. Check later runs for recovery"
        return f"failed (exit {r.code}): {watch.describe_failure(r.note)}"

    if last.finished_at is None:
        out = [f"last run: {last.started_at}, still going or stopped, final totals unknown. "
               "Check again after the run. If it stopped, use watch run"]
    elif last.finished_at is not None and last.code == 0:
        out = [f"last run: {last.started_at}, ok"]
    else:
        out = [f"last run: {last.started_at}, {said(last)}"]
    if clean is not last:
        out.append(f"last clean run: {clean.started_at if clean is not None else f'none in the last {watch.KEEP.days} days'}")
    if failure is not None and failure is not last:
        out.append(f"last failure: {failure.started_at}, {said(failure)}")
    return out


def _watch_run(
    store: Store, data: Path, now: datetime, args: argparse.Namespace, chans: list[str], run: watch.RunProgress
) -> int:
    """One pass over the watched channels. Save reason codes and counts for ``watch list``.

    1. A stream is read once (owner, 9 Dec 2026): no run fetches it again on a schedule, so a line
       a moderator deletes after that read stays until its text expires. The one exception is
       the first run after 8 Dec's chat fetch fix, which fetches every stream again once (that
       fetch could stop early); a stream that gains Moments then is asked again. To read one
       stream again by hand: ``export-vod VOD --import``.
    2. Ask about the Moments of streams an earlier run imported but didn't finish asking.
    3. Look up each channel's newest past broadcasts; import those that ended over an hour ago
       and under ``watch.LOOK_BACK`` (14 days) ago, or ``MAX_TEXT_LIFETIME`` (60 days) for a channel with
       history on (``watch add --history``), and aren't done (``--max-vods``, newest first), and ask about each
       one's strongest ``--top-moments`` as soon as it is imported, so answers don't wait for
       the last import. ``--fetch-workers`` VODs are fetched from Twitch at once, ahead of the
       one being imported, here and in step 1. Steps 2 and 3 ask only the strongest.
    4. Ask about the rest of every imported stream's Moments, newest stream first, keeping
       ``--top-moments`` per watched channel of today's calls for new streams. All asking stays
       within ``--max-calls`` and ``--daily-calls``.
    5. ``picks send`` when ReplayForge is set up and a watched channel's picks are on.

    After ``--max-minutes`` no fetch in step 3 starts and no stream is asked about in step 4;
    the fetch under way is still imported and asked about, and step 5 still runs. This leaves
    a margin before the scheduled task's 3-hour limit.
    """
    started = time.monotonic()
    until = _watch_clock() + args.max_minutes * 60
    watch.prune(store, now)
    entry = providers.get(args.provider)
    used = watch.calls_since(store, now - timedelta(hours=24))
    budget = max(0, min(args.max_calls, args.daily_calls - used))
    top_k = args.top_moments
    reserve = top_k * len(chans)  # today's calls kept for new streams' strongest Moments
    rest_cap = max(0, min(budget, args.daily_calls - used - reserve))  # calls this run, the rest's pass included
    full = watch.full_chat_channels(store)
    history = watch.history_channels(store)
    print(f"watch: {len(chans)} channel(s); {used} of {args.daily_calls} call(s) for today used, {budget} for this run")
    code = 0

    refetch = not watch.refetched(store)  # chat fetched before 8 Dec's fix could stop early
    stale = watch.streams_to_recheck(store, now, timedelta(0)) if refetch else []
    failed_rc = 0
    if stale:
        fetched = gone = dropped = 0
        rows = watch.vods(store)
        items = []
        for sid in stale:
            row = rows.get(sid.removeprefix("twvod-"))
            items.append((sid.removeprefix("twvod-"), row is not None and row.channel in full))
        with contextlib.closing(_prefetch(args, now, items, args.fetch_workers)) as ahead_all:
            for sid, (vod_id, _), ahead in zip(stale, items, ahead_all, strict=True):
                rc, rep, _, why = _quiet_import(store, data, now, args, vod_id, ahead=ahead)
                if rc == 0 and not int(rep.get("comments", 0)):  # type: ignore[call-overload]
                    failed_rc += 1  # the stored chat stayed (export-vod's deletion check skips such a fetch)
                    code = 1
                    print(f"re-check: VOD {vod_id}: Twitch sent no chat; checked again next run")
                elif rc == 0:
                    fetched += 1
                    dropped += int(rep.get("dropped", 0))  # type: ignore[call-overload]
                    row = rows.get(vod_id)
                    if row is not None and row.state == "done" and int(rep.get("added", 0)):  # type: ignore[call-overload]
                        watch.put_vod(store, vod_id, row.channel, parse_dt(row.ended_at), "imported", now)  # new Moments
                elif rep.get("gone"):
                    gone += 1
                    _, applied = ingest.recheck_windows(store, ingest.stream_windows_with_text(store, sid), (), now)
                    dropped += applied.messages_dropped
                else:
                    failed_rc += 1
                    code = 1
                    print(f"re-check: VOD {vod_id}: {why}")
        why_now = "imported before 8 Dec's chat fetch fix (that fetch could stop early)"
        print(f"re-check: {len(stale)} stream(s) {why_now}: {fetched}"
              f" fetched again, {gone} gone from Twitch (text dropped), {failed_rc} failed;"
              f" {dropped} message(s) deleted on Twitch were dropped")  # fmt: skip
    if refetch and failed_rc == 0:
        watch.mark_refetched(store)
    if failed_rc:
        run.reasons["refetch"] = failed_rc

    known = watch.vods(store)
    todo: list[tuple[str, str, datetime]] = []

    def look_up(ch: str) -> list[vod_export.ChannelVod] | vod_export.VodExportError:
        try:
            return vod_export.channel_vods(ch, WATCH_RECENT, transport=_twitch_transport())
        except vod_export.VodExportError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=WATCH_LOOKUP_WORKERS, thread_name_prefix="watch-lookup") as pool:
        lookups = list(pool.map(look_up, chans))
    for ch, listed in zip(chans, lookups, strict=True):
        if isinstance(listed, vod_export.VodExportError):
            print(f"{ch}: channel lookup failed on Twitch")
            code = 1
            run.reasons["lookup"] += 1
            continue
        new = waiting = finished = 0
        back = watch.look_back(ch, history)
        for v in listed:
            end = v.ended_at
            if end is None or end + back <= now:
                continue
            if end > now - MIN_MESSAGE_AGE:
                waiting += 1
                continue
            row = known.get(v.vod_id)
            if row is not None and row.state != "failed":
                finished += row.state in ("done", "gave_up")
                continue
            todo.append((v.vod_id, ch, end))
            new += 1
        print(f"{ch}: {new} ended stream(s) to import, {waiting} live or ended under an hour ago, {finished} done before")
    todo.sort(key=lambda t: t[2], reverse=True)
    if len(todo) > args.max_vods:
        print(f"watch: importing the newest {args.max_vods}; {len(todo) - args.max_vods} wait for the next run")
        todo = todo[: args.max_vods]

    failed_asks: set[str] = set()  # streams whose asking stopped or had errors in this run
    stopped_asks: set[str] = set()  # streams whose asking stopped
    gw: gateway.GatewayNarrator | None = None
    no_more = False  # the model is down, or SCALE_STOP_AFTER streams in a row stopped
    in_a_row = 0
    out_of_time = False  # --max-minutes ran out before every stream was asked about

    def ask(vod_id: str, *, rest: bool = False) -> None:
        """Ask about one imported stream's strongest Moments not yet answered, up to ``--top-moments``
        answered in all; with ``rest``, about the others. Within this run's calls and, for ``rest``,
        its ``--max-minutes``."""
        nonlocal gw, no_more, in_a_row, code, out_of_time
        sid = f"twvod-{vod_id}"
        left = teacher.moments_to_ask(store, now, sid)
        if not rest:
            left = min(left, max(0, top_k - teacher.moments_asked(store, sid)))
        limit = rest_cap if rest else budget
        if not left or no_more or limit <= 0 or (gw is not None and _calls(gw) >= limit):
            return
        if rest and _watch_clock() >= until:
            out_of_time = True
            return
        if gw is None:
            gw = _hosted_narrator(entry, args)
            try:
                gw.check()
            except gateway.GatewayError:
                print(f"ask: {entry.label}: model check failed")
                code, no_more = 1, True
                run.reasons["gateway"] = 1
                return
        cap = f"this run's {budget} call(s)"
        if rest and rest_cap < budget:
            cap = f"today's calls less the {reserve} kept for new streams' top {top_k}"
        before = _calls(gw)
        c, *_ = _scale_ask(store, now, args, gw, [(vod_id, sid)], {sid: left}, max_calls=limit, cap_name=cap,
                           failed=failed_asks, stopped=stopped_asks, strongest=True,
                           label="ask (rest)" if rest else "ask")  # fmt: skip
        run.calls = _calls(gw)
        run.checkpoint(store)
        if c and sid not in stopped_asks:
            run.reasons["freshness"] = 1
        code = code or c
        if sid in stopped_asks:
            in_a_row += 1
            if in_a_row >= SCALE_STOP_AFTER:
                print(f"ask: {SCALE_STOP_AFTER} streams in a row stopped on {gw.label}; stopping")
                no_more = True
        elif run.calls > before:
            in_a_row = 0

    def unfinished() -> list[watch.VodRow]:
        """Imported streams with Moments still to ask, newest first."""
        rows = (r for r in watch.vods(store).values() if r.state == "imported")
        return sorted(rows, key=lambda r: r.ended_at, reverse=True)

    reached = 0
    try:
        for r in unfinished():  # the strongest Moments of streams an earlier run imported, then each new one's
            ask(r.vod_id)
        items = [(vod_id, ch in full) for vod_id, ch, _ in todo]
        with contextlib.closing(_prefetch(args, now, items, args.fetch_workers, until=until)) as ahead_all:
            # past --max-minutes ahead_all ends early: the streams not fetched yet wait for the next run
            for i, ((vod_id, ch, end), ahead) in enumerate(zip(todo, ahead_all, strict=False), 1):
                reached = i
                rc, rep, took, _ = _quiet_import(store, data, now, args, vod_id, ahead=ahead)
                head = f"import {i}/{len(todo)}: VOD {vod_id} ({ch})"
                empty = rc == 0 and "added" in rep and not int(rep.get("comments", 0))  # type: ignore[call-overload]
                if rc != 0 or "added" not in rep or empty:
                    code = 1
                    state = watch.put_vod(store, vod_id, ch, end, "failed", now, tried=True, no_chat=empty)
                    run.failed += 1
                    run.reasons["import_gave_up" if state == "gave_up" else "import_retry"] += 1
                    run.checkpoint(store)
                    why = "Twitch sent no chat" if empty else "export-vod: import failed"
                    action = f"given up after {watch.MAX_TRIES} tries" if state == "gave_up" else "eligible for retry"
                    print(f"{head}: {why}; {action}")
                    continue
                run.imported += 1
                watch.put_vod(store, vod_id, ch, end, "imported", now)
                run.checkpoint(store)
                cap = (f"; comment cap reached at {int(rep['comments']):,} line(s), later chat not read"  # type: ignore[call-overload]
                       if rep.get("truncated") else "")
                print(f"{head}: {int(rep['comments']):,} comments in {_dur(took)}, {rep['moments']} Moment(s),"  # type: ignore[call-overload]
                      f" {rep['added']} window(s) added{cap}")  # fmt: skip
                ask(vod_id)
        if late := len(todo) - reached:
            print(f"watch: {late} stream(s) not read: this run's {args.max_minutes} minutes are up;"
                  f" they wait for the next run")  # fmt: skip
        for r in unfinished():  # then the rest of every stream's Moments, newest stream first
            ask(r.vod_id, rest=True)
    finally:
        if gw is not None:
            try:
                run.calls = _calls(gw)  # includes calls made before a batch raised
            finally:
                gw.close()
    if failed_asks:
        run.reasons["ask"] = len(failed_asks)

    asking = unfinished()
    waiting = sum(teacher.moments_to_ask(store, now, f"twvod-{r.vod_id}") for r in asking)
    if waiting and not no_more:
        if out_of_time:
            print(f"ask: {waiting} Moment(s) wait for the next run: this run's {args.max_minutes} minutes are up")
        elif budget <= 0:
            print(f"ask: {waiting} Moment(s) wait: the {args.daily_calls} calls for today are used up")
        elif run.calls >= budget:
            print(f"ask: {waiting} Moment(s) wait for the next run: this run's {budget} call(s) are used up")
        elif run.calls >= rest_cap:
            print(f"ask: {waiting} Moment(s) wait: {reserve} of today's calls are kept for new streams' top {top_k}"
                  f" ({top_k} per watched channel)")  # fmt: skip

    for r in asking:
        sid = f"twvod-{r.vod_id}"
        left = teacher.moments_to_ask(store, now, sid)
        if left == 0:
            watch.put_vod(store, r.vod_id, r.channel, parse_dt(r.ended_at), "done", now)
            run.done += 1
            continue
        state = watch.put_vod(store, r.vod_id, r.channel, parse_dt(r.ended_at), "imported", now,
                              tried=sid in failed_asks, remaining=left)  # fmt: skip
        if state == "gave_up":
            code = 1
            run.reasons["ask_gave_up"] += 1
            print(f"ask: VOD {r.vod_id}: given up after {watch.MAX_TRIES} runs with failures; {left} Moment(s) unasked")

    run.checkpoint(store)
    on = [c for c in chans if c in {ch.name for ch in picks_outbox.channels(store) if ch.on}]
    if not on:
        print(f"picks: off for every watched channel. Switch on only channels your ReplayForge workspace may clip,"
              f" naming each, e.g.: {_command(args, 'picks', 'channel', chans[0], 'on')}")  # fmt: skip
    elif not os.environ.get(picks_replayforge.API_ENV, "").strip():
        print(f"picks: {picks_replayforge.API_ENV} is not set, so nothing was sent; uv run chatbrain picks preview"
              " shows them")  # fmt: skip
    else:
        ns = _parser().parse_args(["picks", "send"])
        ns.ls = args.ls
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = picks_commands.run(store, data, now, ns)
        for ln in out.getvalue().splitlines():
            if ln.strip():
                print(ln if ln.startswith("picks") else f"picks: {ln.strip()}")
        code = code or rc
        if rc:
            run.reasons["picks"] = 1

    took = time.monotonic() - started
    print(f"watch: {run.imported} imported, {run.done} done, {run.failed} failed; "
          f"{run.calls} call(s) to {entry.label} in {_dur(took)}")
    return code


# What the page prints for each ask while it runs: the ask, the agent's steps and each model call
# (which model, ok or timeout, how long). These lines carry codes, counts and times, never chat.
PAGE_LOGGERS = ("chatbrain.ask", "chatbrain.gateway", "chatbrain.narrator")


def _log_model_steps() -> None:
    """Print the page's ask and model lines to the terminal, once per process."""
    for name in PAGE_LOGGERS:
        lg = logging.getLogger(name)
        if any(getattr(h, "_brainchat_page", False) for h in lg.handlers):
            continue
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s", "%H:%M:%S"))
        h._brainchat_page = True  # type: ignore[attr-defined]
        lg.addHandler(h)
        lg.setLevel(logging.INFO)


def _page(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    from .page import app as page_app  # FastAPI, Jinja and uvicorn load only for this command

    _run_expiry(store, data, now, args.ls)  # with Label Studio, so its annotations are pulled first (B11)
    gw: gateway.GatewayNarrator | None = None
    entry = _hosted(args)
    if args.no_model:
        nr = None
    elif entry is not None:
        gw = _hosted_narrator(entry, args)
        nr = gw
    else:
        model_name = args.model or narrator.DEFAULT_MODEL
        nr = narrator.Narrator(_ollama_client(), model=model_name)  # asks nothing yet
    if nr is not None:
        _log_model_steps()
    show_sug = bool(getattr(args, "show_suggestions", True))
    raw_mode = getattr(args, "ask_mode", "auto")
    if raw_mode == "auto":
        ask_mode = "agent" if (nr is not None and entry is not None) else "classic"
    else:
        ask_mode = raw_mode if nr is not None else "classic"
    from .page import pictures as page_pictures

    pics = page_pictures.Pictures(None if getattr(args, "no_pictures", False) else page_pictures.fetch_twitch)
    app = page_app.create_app(
        store, scheme_module.load(), data / "models", imported_dir=data / "imported", narrator=nr,
        cpu_captions=args.cpu_captions, show_suggestions=show_sug, ask_mode=ask_mode, pictures=pics,
    )  # fmt: skip
    from .page import studio as page_studio

    if page_studio.built():
        print(f"page: http://{args.host}:{args.port}/ opens Studio (Ctrl+C stops it)")
        print(f"page: the older Moment page is at http://{args.host}:{args.port}/page")
    else:
        print(f"page: http://{args.host}:{args.port}/ (Ctrl+C stops it)")
    if not show_sug:
        with store.lock:
            n_sug = store.conn.execute("SELECT COUNT(*) FROM suggestions WHERE error IS NULL").fetchone()[0]
            n_lab = store.conn.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
            n_mod = store.conn.execute(
                "SELECT COUNT(*) FROM manifests WHERE retired_at IS NULL AND file_deleted_at IS NULL"
            ).fetchone()[0]
        if n_sug and not n_lab and not n_mod:
            print(
                f"page: {n_sug} model suggestion(s) stored and hidden by --no-show-suggestions; "
                "leave it out to show them, marked as a model's suggestion"
            )
    try:
        page_app.serve(app, host=args.host, port=args.port)
    finally:
        if gw is not None:
            gw.close()
    return 0


def _run_ask_eval(
    now: datetime,
    args: argparse.Namespace,
    *,
    store: Store | None = None,
    data: Path | None = None,
) -> int:
    from .ask import agent_eval, evaluate  # the ask package loads the page module (FastAPI, Jinja)

    mode = getattr(args, "mode", "classic")
    if mode == "classic" and getattr(args, "stream", None) is not None:
        print("ask-eval: --stream requires --mode agent")
        return 1

    report_path: Path | None = getattr(args, "report_out", None)
    if report_path is not None and getattr(args, "stream", None) is not None:
        # A stored-stream scorecard holds answers about real chat, so it stays in the data folder.
        inside = False
        if data is not None:
            try:
                report_path.resolve().relative_to(data.resolve())
                inside = True
            except ValueError:
                inside = False
        if not inside:
            print(
                "ask-eval: with --stream the scorecard holds answers about real chat; "
                "--report-out must be inside the data folder (or use --report)"
            )
            return 1
    if report_path is None and getattr(args, "report", False):
        if data is None:
            print("ask-eval: --report needs a data folder (or pass --report-out PATH)")
            return 1
        suffix = "html" if mode == "agent" else "json"
        report_path = data / "evals" / f"{mode}-eval-{now:%Y%m%d-%H%M%S}.{suffix}"

    def _invoke(nr: object) -> int:
        if mode == "agent":
            bank = args.questions if args.questions is not None else AGENT_PROMPT_BANK
            use_store = store if getattr(args, "stream", None) is not None else None
            return agent_eval.run(
                nr,
                scheme_module.load(),
                bank,
                now,
                print,
                store=use_store,
                data_dir=data if use_store is not None else None,
                stream_id=getattr(args, "stream", None),
                categories=getattr(args, "category", None),
                limit=args.limit,
                min_pass_rate=getattr(args, "min_pass_rate", agent_eval.DEFAULT_MIN_PASS_RATE),
                report_path=report_path,
                trials=getattr(args, "trials", 1),
            )
        questions = args.questions if args.questions is not None else ASK_QUESTIONS
        return evaluate.run(
            nr, scheme_module.load(), questions, now, print, limit=args.limit, report_path=report_path,
            trials=getattr(args, "trials", 1),
        )

    entry = _hosted(args)
    if entry is not None:
        nr = _hosted_narrator(entry, args)
        try:
            return _invoke(nr)
        finally:
            nr.close()
    client = _ollama_client()
    model_name = args.model or narrator.DEFAULT_MODEL
    try:
        return _invoke(narrator.Narrator(client, model=model_name))
    finally:
        client.close()


def _ask_eval_standalone(now: datetime, args: argparse.Namespace) -> int:
    return _run_ask_eval(now, args)


def _ask_eval(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    return _run_ask_eval(now, args, store=store, data=data)


def _fmt_health_row(item: gateway.RankedModel, label: str | None = None) -> str:
    h = item.health
    p = item.pricing
    state = label or (item.state if item.runnable else f"{item.state}:{item.reason}")
    price_part = ""
    if p is not None:
        cch_1k = p.est_usd_per_1k_asks(cached=True)
        price_part = f"  cch=${cch_1k:.2f}/1k (${p.prompt_per_m:g}/${p.completion_per_m:g})"
    if h is None:
        return f"  {item.model_id:<22} {state:<20} health=-         24h=-      lat=-       tps=-{price_part}"
    ok_pct = f"{h.success_pct:.1f}%" if h.success_pct is not None else "-"
    lat = f"{h.latency_ms / 1000:.1f}s" if h.latency_ms is not None else "-"
    tps = f"{h.tokens_per_second:.0f}" if h.tokens_per_second is not None else "-"
    errs = [f"{e:.0f}%" for e in h.recent_error_pct if e is not None and e > 0]
    err = f" err={','.join(errs)}" if errs else ""
    return (
        f"  {item.model_id:<22} {state:<20} {h.status}({h.green_bars}/3)"
        f"  24h={ok_pct:<6}  lat={lat:<5}  tps={tps:<4}{price_part}{err}"
    )


def _picks(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls)
    return picks_commands.run(store, data, now, args)


def _account(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    """``chatbrain account``: the sign-ins (``chatbrain.accounts``). Status and counts only."""
    from .accounts import commands as account_commands

    _run_expiry(store, data, now, args.ls)
    return account_commands.run(store, args.action, args.target, twitch=args.twitch)


def _doctor(args: argparse.Namespace) -> int:
    """``chatbrain doctor``: yes or no per setup check, codes and numbers only. It opens no store."""
    from . import doctor

    env = os.environ if args.data_dir is None else {**os.environ, paths.ENV_VAR: args.data_dir}
    checks = doctor.run(env)
    for c in checks:
        print(doctor.format_line(c))
    return 1 if any(c.ok is False for c in checks) else 0


def _mcp(args: argparse.Namespace) -> int:
    """``chatbrain mcp``: the private MCP server over stdio, on ``--data-dir`` or ``CHATBRAIN_DATA``."""
    try:
        from brainchat_mcp import server
    except ModuleNotFoundError as exc:
        if exc.name is None or exc.name.split(".")[0] != "mcp":
            raise
        print(
            "chatbrain mcp: the mcp extra is not installed. Start it with: uv run --extra mcp chatbrain mcp",
            file=sys.stderr,
        )
        return 2
    if args.data_dir is not None:
        os.environ[paths.ENV_VAR] = args.data_dir
    return server.main(provider=args.provider)


def _key(args: argparse.Namespace) -> int:
    """``chatbrain key``: a hosted provider's key in Windows Credential Manager, under that provider's
    own entry. It is never printed."""
    entry = providers.get(args.provider)
    name = entry.label
    try:
        if args.action == "status":
            src = gateway.key_source(entry)
            print(f"{name} key: from {src}" if src else f"{name} key: not set. Run: {entry.key_command()}")
            return 0
        if args.action == "clear":
            gone = keystore.delete(entry.key_target)
            print(f"{name} key: removed from Windows Credential Manager" if gone else f"{name} key: none stored")
            if var := gateway._env_var(entry):
                print(f"{var} is still set in this environment, and BrainChat still uses it.")
            return 0
        key = getpass.getpass(f"{name} key (typed in hidden; Enter stores it): ")
        keystore.write(entry.key_target, key, name)
    except (ValueError, OSError) as exc:
        print(f"key: {exc}")
        return 1
    print(f"{name} key: stored in Windows Credential Manager ({entry.key_target}).")
    print("The page and BrainChat's own commands read it from there; restart a running page to use it.")
    if var := gateway._env_var(entry):
        print(f"{var} is also set in this environment, and it wins while it is.")
    return 0


def _gateway_models(now: datetime, args: argparse.Namespace) -> int:
    entry = providers.get(getattr(args, "provider", providers.DEFAULT))
    name = entry.label
    api_key = gateway.api_key(entry)
    transport = _gateway_transport()
    try:
        ranked, catalog_from_key, health_ok = gateway.inspect_gateway_models(
            api_key=api_key,
            provider=entry,
            transport=transport,
        )
    except gateway.GatewayError as exc:
        print(f"{name}: {exc}")
        return 1
    runnable = [r for r in ranked if r.runnable]
    excluded = [r for r in ranked if not r.runnable]
    src_parts = ["v1/models" if catalog_from_key else "public-status-only"]
    src_parts.append("24h-metrics" if health_ok else "no-metrics")
    print(f"{name} ({', '.join(src_parts)}): {len(runnable)} recent runnable, {len(excluded)} excluded")
    shown = ranked if args.all else runnable
    # On ModelGateway each use has its own first model (below), so no row is "selected" for all of them.
    own_orders = entry == gateway.MODELGATEWAY
    if not shown:
        print("  (no runnable recent models found)")
    else:
        for item in shown:
            print(_fmt_health_row(item, "runnable" if own_orders and item.state in ("selected", "fallback") else None))
    if runnable and own_orders:
        print("  Each use starts with its first model, then tries the next (cold start):")
        for use, order in (
            ("Ask agent", gateway.ask_order(ranked, "agent")),
            ("Ask classic", gateway.ask_order(ranked, "classic")),
            ("suggest/watch", [r.model_id for r in runnable]),
        ):
            print(f"    {use:<13}  " + " -> ".join(order))
    if not args.probe:
        return 0
    if not api_key:
        print(f"{name}: no key; run {entry.key_command()} to run --probe")
        return 1
    try:
        results = gateway.probe_recent_models(
            api_key=api_key,
            scheme=scheme_module.load(),
            questions_path=ASK_QUESTIONS,
            now=now,
            limit=args.limit,
            timeout_s=args.timeout,
            provider=entry,
            transport=transport,
        )
    except gateway.GatewayError as exc:
        print(f"{name}: {exc}")
        return 1
    print(f"probe (top {len(results)} runnable, 1 made-up BrainChat check):")
    if not results:
        print("  (no models probed)")
        return 1
    any_ok = False
    for res in results:
        status = "OK" if res.ok else f"FAIL ({res.status})"
        any_ok = any_ok or res.ok
        print(
            f"  {res.model_id:<26} {status:<20} {res.latency_ms:>5}ms"
            f"  intent={'ok' if res.exact_intent else 'no'}  filters={'ok' if res.exact_filters else 'no'}"
        )
    return 0 if any_ok else 1


# --- demo -------------------------------------------------------------------------------------------


def _ollama_log_dir() -> Path | None:
    """Ollama for Windows' log folder, ``%LOCALAPPDATA%\\Ollama`` (tests replace this)."""
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "Ollama" if base else None


def _demo(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    _run_expiry(store, data, now, args.ls)  # like every command: the data folder's own store first
    ls = None
    if args.with_label_studio:
        ls = _demo_label_studio(data)
        if ls is None:
            print(NOT_CONFIGURED)
            print("demo: --with-label-studio needs the real data folder (CHATBRAIN_DATA), not another --data-dir")
            return 1
    try:
        return _demo_run(data, now, args, ls)
    finally:
        if ls is not None:
            ls.close()


def _demo_run(data: Path, now: datetime, args: argparse.Namespace, ls: lsclient.LabelStudio | None) -> int:
    try:
        demo = paths.data_dir({**os.environ, paths.ENV_VAR: str(data / DEMO_DIR)})
    except paths.UnsafeDataDir as exc:
        print(f"demo: {exc}")
        return 1
    if not _demo_reset(demo, now, ls):
        return 1
    seed, later = args.seed, now + DEMO_EXPIRE_AFTER
    scheme = scheme_module.load()
    code = 0
    with Store(demo / DB_NAME) as ds:
        print(f"demo 1/9: import made-up chat (seed {seed}) into {demo}")
        main_raw = fake.make_export(seed, DEMO_MOMENTS, DEMO_ORDINARY, now)
        show_raw = fake.make_showcase(seed, now)
        (demo / "inbox" / "demo-export.json").write_bytes(main_raw)
        (demo / "inbox" / "demo-showcase.json").write_bytes(show_raw)
        if _import(ds, demo, now, _ns(ls, paths=[])):
            return 1

        print(f"demo 2/9: a made-up deletion check that drops {DEMO_DROPS} messages")
        check = fake.make_deletion_check(main_raw, _demo_drops(main_raw, seed), now)
        (demo / "inbox" / "demo-deletion-check.json").write_bytes(check)
        if _deletions(ds, demo, now, _ns(ls)):
            return 1

        print("demo 3/9: assign")
        _assign(ds, demo, now, _ns(ls, seed=f"demo-{seed}", all_blind=False))

        print("demo 4/9: made-up labels from the generator's own answers")
        truth = {**fake.truth(main_raw), **fake.truth(show_raw)}
        print(f"labeled {_demo_labels(ds, scheme, truth, now)} window(s) (origin synthetic, project = exposure)")

        print(f"demo 5/9: suggest --limit {DEMO_SUGGEST}")
        if args.with_ollama:
            if _suggest(ds, demo, now, _ns(ls, limit=DEMO_SUGGEST, model=teacher.DEFAULT_MODEL)):
                code = 1  # the rest of the loop doesn't need suggestions
        else:
            print("suggest: skipped (no --with-ollama)")

        for rung in (0, 1):
            print(f"demo 6/9: train --rung {rung} --origin synthetic --seed {seed}")
            if _train(ds, demo, now, _ns(ls, rung=rung, origin="synthetic", seed=seed, emote_mode="name")):
                return 1

        print(f"demo 7/9: push up to {DEMO_PUSH} windows to each demo Label Studio project")
        if ls is not None:
            print(f"repeats: {_demo_repeats(ds, seed, now)} window(s) made due now for the repeat project")
            for kind in lsclient.KINDS:
                if _ls_push(ds, demo, now, _ns(ls, kind=kind, limit=DEMO_PUSH)):
                    code = 1
                    break
            else:
                print("Label Studio: the repeat tasks went in directly, with no predictions and no earlier labels")
        else:
            print("Label Studio: skipped (no --with-label-studio)")
        with ds.lock:
            pushed = Counter(dict(ds.conn.execute("SELECT project_kind, COUNT(*) FROM ls_tasks GROUP BY project_kind")))
            pushed_ids = {r[0] for r in ds.conn.execute("SELECT window_id FROM ls_tasks")}

        print(f"demo 8/9: expire --now {iso(later)}")
        _expire(ds, demo, later, _ns(ls))

        print("demo 9/9: clean up, check and sum up")
        ls_clean = ls is None or _demo_delete_tasks(ds, demo, later, ls)
        if not ls_clean:
            code = 1
        with ds.lock:
            conn = ds.conn
            states = dict(conn.execute("SELECT text_state, COUNT(*) FROM windows GROUP BY text_state").fetchall())
            kinds = dict(conn.execute("SELECT anchor_kind, COUNT(*) FROM windows GROUP BY anchor_kind").fetchall())
            expired_ids = [r[0] for r in conn.execute("SELECT window_id FROM windows WHERE text_state = 'expired'")]
            sent_ids = [r[0] for r in conn.execute("SELECT DISTINCT window_id FROM suggestions")]
            labels = conn.execute("SELECT COUNT(*) FROM labels WHERE origin = 'synthetic'").fetchone()[0]
            models = conn.execute(
                "SELECT rung FROM manifests WHERE retired_at IS NULL AND file_deleted_at IS NULL ORDER BY rung"
            ).fetchall()
            newest = conn.execute(
                "SELECT stream_id FROM windows GROUP BY stream_id ORDER BY MAX(end_at) DESC, stream_id LIMIT 1"
            ).fetchone()
            spreads = Counter(
                json.loads(r[0]).get("spread") for r in conn.execute(
                    "SELECT f.json FROM windows w JOIN features f ON f.window_id = w.window_id"
                    " WHERE w.stream_id = ? AND w.anchor_kind = 'moment'", (newest[0] if newest else "",),
                )
            )  # fmt: skip

        demo_vods = _demo_picks(ds, seed, now)

    # the stores' files are closed or flushed: search them
    if not _demo_sentinels(data, ls, expired_ids, pushed_ids, sent_ids if args.with_ollama else None):
        code = 1

    print("demo summary:")
    print(
        f"  windows: {sum(states.values())} ({kinds.get('moment', 0)} Moments, {kinds.get('ordinary', 0)} ordinary);"
        f" {states.get('expired', 0)} expired at now + 5 days, {states.get('present', 0)} still have text"
    )
    print(f"  labels: {labels} made-up (synthetic); suggestions: {len(sent_ids)}")
    print(
        f"  models: {len(models)} active (rungs {', '.join(str(r[0]) for r in models) or 'none'}),"
        " trained on made-up labels; the page says so"
    )
    if ls is not None:
        print(
            "  Label Studio: "
            + ", ".join(f"{pushed.get(k, 0)} {k}" for k in lsclient.KINDS)
            + " task(s) pushed"
            + (", all deleted again and compacted" if ls_clean else ", NOT all deleted yet (run the demo again)")
            + "; the repeat tasks had no predictions and no earlier labels"
        )
    shown = ", ".join(f"{n} {v}" for v, n in sorted(spreads.items(), key=lambda kv: (-kv[1], str(kv[0]))))
    print(f"  the newest stream (the showcase): {sum(spreads.values())} Moments: {shown}")
    print(f"  picks: {demo_vods} made-up VOD(s) recorded, the showcase's channel switched on; nothing sent")
    print(f'  next: uv run chatbrain --data-dir "{demo}" page, then open http://{PAGE_HOST}:{PAGE_PORT}/')
    print(f'  picks: uv run chatbrain --data-dir "{demo}" picks preview')
    return code


DEMO_MUTED_AT = 70  # the showcase Moment (minutes in) whose span a made-up muted range covers


def _demo_picks(store: Store, seed: int, now: datetime) -> int:
    """Record a made-up VOD for every demo stream and switch picks on for the showcase's channel only.

    The showcase VOD gets one made-up muted range over one Moment, so ``picks preview`` shows a
    Moment left out for it. Nothing is sent: the demo never links ReplayForge."""
    picks_outbox.ensure(store)
    with store.lock:
        streams = store.conn.execute(
            "SELECT stream_id, MIN(channel) FROM windows GROUP BY stream_id ORDER BY stream_id"
        ).fetchall()
    show_end = now.replace(second=0, microsecond=0) - fake.SHOWCASE_END_BEFORE_NOW
    n = 0
    for stream_id, channel in streams:
        vod_id = str(int(hashlib.sha256(f"demo-vod|{seed}|{stream_id}".encode()).hexdigest()[:12], 16))
        a = store.stream_activity(stream_id, now=now)
        if a is not None:
            start, end, muted = a.started_at, a.ended_at, ()
        elif channel == fake.SHOWCASE_CHANNEL:
            start, end = show_end - timedelta(minutes=fake.SHOWCASE_MINUTES), show_end
            muted = ((DEMO_MUTED_AT * 60 - 30.0, 120.0),)  # that Moment's whole window
        else:
            continue
        n += picks_outbox.put_vod(
            store, vod_id=vod_id, stream_id=stream_id, channel=channel, origin="demo", start_at=start,
            length_s=int((end - start).total_seconds()), appeared_at=end, muted=muted,
        )  # fmt: skip
    picks_outbox.set_channel(store, fake.SHOWCASE_CHANNEL, True, now)
    return n


def _ns(ls: lsclient.LabelStudio | None, **values: object) -> argparse.Namespace:
    """The arguments one command step of the demo gets."""
    return argparse.Namespace(ls=ls, **values)


def _demo_reset(demo: Path, now: datetime, ls: lsclient.LabelStudio | None) -> bool:
    """Delete the last demo's store and files, once Label Studio holds none of its tasks.

    A task the last demo's store still lists, or a delete not compacted yet, would lose its
    only record with that store, so it is finished first (or the demo refuses without
    ``--with-label-studio``).
    """
    db = demo / DB_NAME
    if db.exists():
        with Store(db) as old:
            with old.lock:
                left = old.conn.execute("SELECT COUNT(*) FROM ls_tasks").fetchone()[0]
                compaction = old.conn.execute("SELECT 1 FROM ls_compaction").fetchone() is not None
            if (left or compaction) and ls is None:
                what = f"{left} Label Studio task(s) from the last demo are still listed" if left else (
                    "the last demo's Label Studio deletes are not compacted yet"
                )
                print(f"demo: {what}; run the demo with --with-label-studio so it finishes them first")
                return False
            if (left or compaction) and not _demo_delete_tasks(old, demo, now, ls):
                return False
    for name in (DB_NAME, f"{DB_NAME}-journal", f"{DB_NAME}-wal", f"{DB_NAME}-shm"):
        if not ingest.remove_file(demo / name):
            print(f"demo: the last demo's {name} can't be deleted (is `chatbrain page` running on it?); stop it first")
            return False
    for sub in paths.SUBDIRS:
        expiry.empty_folder(demo / sub)
    return True


def _demo_drops(raw: bytes, seed: int) -> set[str]:
    """``DEMO_DROPS`` message IDs, each from another window, never a marker line."""
    windows = [w for w in parse_export(raw).windows if len(w.messages) >= 3]
    rng = random.Random(f"demo-drops:{seed}")
    picked = rng.sample(windows, DEMO_DROPS)
    return {rng.choice([m for m in w.messages if m.text != fake.marker(w.window_id)]).message_id for w in picked}


def _demo_labels(store: Store, scheme: scheme_module.Scheme, truth: dict[str, dict], now: datetime) -> int:
    """One synthetic label per assigned window: the made-up answers, project = its exposure."""
    for answers in truth.values():
        scheme_module.validate_answers(scheme, answers, {})
    with store.transaction() as conn:
        exposure = dict(conn.execute("SELECT window_id, exposure FROM assignments").fetchall())
        rows = [
            (wid, exposure[wid], scheme.version, scheme.guide_version, json.dumps(answers), iso(now))
            for wid, answers in sorted(truth.items())
            if wid in exposure
        ]
        conn.executemany(
            "INSERT INTO labels (window_id, project, origin, provenance, labels_version, guide_version,"
            " answers_json, not_sure_json, created_at) VALUES (?, ?, 'synthetic', 'synthetic', ?, ?, ?, '{}', ?)",
            rows,
        )
    return len(rows)


def _demo_repeats(store: Store, seed: int, now: datetime) -> int:
    """Make ``DEMO_PUSH`` windows with chat due for a repeat now (C18: ``schedule_repeats`` is unchanged)."""
    now_s = iso(now)
    with store.transaction() as conn:
        ids = [
            r[0] for r in conn.execute(
                "SELECT w.window_id FROM windows w WHERE w.text_state = 'present' AND w.text_expires_at > ?"
                " AND NOT EXISTS (SELECT 1 FROM repeats r WHERE r.window_id = w.window_id)"
                " AND (SELECT COUNT(*) FROM messages m WHERE m.window_id = w.window_id) >= 2 ORDER BY w.window_id",
                (now_s,),
            )
        ]  # fmt: skip
        picked = sorted(random.Random(f"demo-repeats:{seed}").sample(ids, min(DEMO_PUSH, len(ids))))
        conn.executemany("INSERT INTO repeats (window_id, due_at) VALUES (?, ?)", [(w, now_s) for w in picked])
    return len(picked)


def _demo_delete_tasks(store: Store, demo: Path, now: datetime, ls: lsclient.LabelStudio) -> bool:
    """Delete every Label Studio task ``store`` tracks, the way expiry does (B11): pull, delete, compact."""
    with store.transaction() as conn:
        queued = conn.execute("INSERT OR IGNORE INTO ls_deletions (task_id) SELECT task_id FROM ls_tasks").rowcount
    r = _run_expiry(store, demo, now, ls)
    if r.ls_tasks_pending or r.ls_compaction_pending or r.ls_error:
        print("demo: Label Studio still holds demo tasks; run the demo again with --with-label-studio")
        return False
    print(f"Label Studio: the demo's {queued} remaining task(s) deleted, then compacted")
    return True


def _demo_sentinels(
    data: Path, ls: lsclient.LabelStudio | None, expired: list[str], pushed: set[str], sent: list[str] | None
) -> bool:
    """Search for marker lines that should be gone (B15/B16); print counts only. True when none is found.

    Expired windows' markers are searched in every file under the data folder, deleted
    Label Studio tasks' under Label Studio's folder, and the markers of windows sent to
    Ollama in its ``*.log`` files. A folder that isn't there is named, never guessed.
    """
    clean = True
    searches = [("expired windows' marker lines", data, expired, "file(s) under the data folder", "")]
    if ls is not None:
        searches.append(
            ("deleted Label Studio tasks' marker lines", Path(ls.data_dir) / "labelstudio", sorted(pushed),
             "file(s) under Label Studio's folder", "")
        )  # fmt: skip
    if sent is not None:
        searches.append(("marker lines of windows sent to Ollama", _ollama_log_dir(), sent, "log file(s)", ".log"))
    for what, root, ids, where, suffix in searches:
        if root is None or not root.is_dir():
            print(f"sentinel search: {what}: the folder was not found, so nothing was searched; search by hand (README)")
            continue
        scanned, hits, unreadable = _sentinel_search(root, {fake.marker(w) for w in ids}, suffix)
        line = f"sentinel search: {what} found in {hits} of {scanned} {where}"
        if unreadable:
            line += f"; {unreadable} could not be read"
        print(line)
        clean = clean and hits == 0 and unreadable == 0
    if not clean:
        print("demo: a marker line that should be gone was found, or a file could not be searched (no names printed)")
    return clean


_MARKER_SHAPE = re.compile(rb"zq[0-9a-f]{12}")  # fake.marker's lines
_MARKER_TAIL = 13  # bytes kept between reads, so a marker split across two reads is still seen


def _sentinel_search(root: Path, markers: set[str], suffix: str = "") -> tuple[int, int, int]:
    """(files read, files holding one of ``markers``, files that couldn't be read) under ``root``.

    Links are never followed. Files are read in 1 MiB pieces and searched for anything shaped
    like a marker, so a large file costs one pass whatever the number of markers.
    """
    wanted = {m.encode("ascii") for m in markers}
    scanned = hits = unreadable = 0
    stack = [root]
    while stack:
        folder = stack.pop()
        try:
            with os.scandir(folder) as it:
                entries = list(it)
        except OSError:
            unreadable += 1
            continue
        for entry in entries:
            if entry.is_symlink() or entry.is_junction():
                continue
            if entry.is_dir(follow_symlinks=False):
                stack.append(Path(entry.path))
            elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(suffix):
                try:
                    found = _holds_marker(Path(entry.path), wanted)
                except OSError:
                    unreadable += 1
                    continue
                scanned += 1
                hits += found
    return scanned, hits, unreadable


def _holds_marker(path: Path, wanted: set[bytes]) -> bool:
    if not wanted:
        return False
    tail = b""
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            buf = tail + chunk
            if any(m in wanted for m in _MARKER_SHAPE.findall(buf)):
                return True
            tail = buf[-_MARKER_TAIL:]
    return False


if __name__ == "__main__":
    sys.exit(main())
