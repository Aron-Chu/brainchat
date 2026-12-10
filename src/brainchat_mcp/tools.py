"""The private MCP server's tools: four Tier 0 tools (counts, status, codes and numbers only, 7 Dec
2026) and, since the owner's decision of 9 Dec 2026, ``brainchat_ask`` and ``brainchat_find``
(``answers.py``: BrainChat's answer sentences, times and links, never chat lines or names).

Each tool is a plain function ``run(env, args) -> dict`` with an argument model and an output model.
Nothing here imports ``mcp``: the server (``server.py``) lists these tools with both models as JSON
Schema and sends each call through ``call``.

The output model is the firewall. Every object in it forbids unknown keys (``additionalProperties:
false``), and every string has a ``pattern`` (a code, a version or a timestamp) or a fixed set of
values. ``check`` validates each reply against its model before it is sent; a mismatch fails the
whole call with ``output_refused``, and nothing is stripped and passed on.

What is never offered: reading chat lines, running SQL, exporting, importing from a chosen path, and
anything that deletes or trains. ``eval_run`` uses no hosted provider.

The ``chatbrain`` code these tools call prints as it goes, sometimes with paths; that output is
dropped (``_quiet``), never returned.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from chatbrain import cli, doctor, expiry, ingest, paths
from chatbrain import scheme as scheme_module
from chatbrain.export_format import iso
from chatbrain.store import Store

# Every string in a reply has one of these shapes. They are anchored and use no lookaround, so a
# client's JSON Schema check and this module's pydantic check read them alike. A code may not start
# with "s" and a digit: that is a speaker tag's shape (s1, s2, ...).
CODE_PATTERN = r"^(?:[a-rt-z][a-z0-9_]{0,47}|s(?:[a-z_][a-z0-9_]{0,46})?)$"
VERSION_PATTERN = r"^[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}(?:-[0-9A-Za-z.]{1,32})?$"
TIMESTAMP_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})$"

_CODE = re.compile(CODE_PATTERN)
Code = Annotated[str, StringConstraints(pattern=CODE_PATTERN)]
Version = Annotated[str, StringConstraints(pattern=VERSION_PATTERN)]
Timestamp = Annotated[str, StringConstraints(pattern=TIMESTAMP_PATTERN)]
Count = Annotated[int, Field(ge=0)]


class ToolFailed(Exception):
    """A tool stopped for a known reason. ``code`` (snake_case) is all the client sees."""

    def __init__(self, code: str) -> None:
        self.code = code if _CODE.fullmatch(code) else "failed"
        super().__init__(self.code)


@dataclass
class Env:
    """What every tool gets: the checked data folder and replaceable outside calls."""

    data: Path
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(timezone.utc))
    probes: doctor.Probes | None = None  # None: the real ones
    provider: str = "none"  # who may write ask answers: "none" (the keyword path) or "modelgateway"
    narrator: Any = None  # tests: the model to use instead of the provider's own
    page: Any = field(default=None, repr=False)  # the engine's page, built on the first ask (answers.page_of)
    shown: Any = field(default=None, repr=False)  # what the running ask sent the model (guard.Shown)


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(_Args):
    pass


class Out(BaseModel):
    """A reply's shape: unknown keys, coerced types and NaN or infinity all fail."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class CodeCount(Out):
    code: Code
    n: Count


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    description: str
    args: type[BaseModel]
    output: type[Out]
    run: Callable[[Env, Any], dict[str, Any]]
    read_only: bool
    destructive: bool
    idempotent: bool
    open_world: bool
    uses_model: bool = False  # open world too when the server was started with a hosted provider


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Drop what ``chatbrain`` prints: it may name paths, and a reply is codes and numbers only."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def _drop(_line: str) -> None:
    pass


def _with_zeros(model: type[Out], counts: dict[str, int]) -> dict[str, int]:
    """Every field of ``model`` at 0, then ``counts``: a value the model doesn't know fails the call."""
    return {**dict.fromkeys(model.model_fields, 0), **counts}


def _counts(d: dict[str, int]) -> list[dict[str, Any]]:
    return [{"code": k, "n": v} for k, v in sorted(d.items())]


def _count(store: Store, sql: str, *params: object) -> int:
    with store.lock:
        return int(store.conn.execute(sql, params).fetchone()[0])


def _grouped(store: Store, sql: str, *params: object) -> dict[str, int]:
    with store.lock:
        return {str(k): int(v) for k, v in store.conn.execute(sql, params).fetchall()}


# --- brainchat_status ---------------------------------------------------------------------------------


class Windows(Out):
    total: Count
    present: Count
    expired: Count
    moments: Count
    ordinary: Count


class LabelsByOrigin(Out):
    aron: Count = 0
    synthetic: Count = 0


class LabelsByProject(Out):
    blind: Count = 0
    suggested: Count = 0
    repeat: Count = 0
    page: Count = 0


class Queue(Out):
    assigned_blind: Count
    assigned_suggested: Count
    unlabeled_blind: Count
    unlabeled_suggested: Count
    repeats: Count
    repeats_due: Count
    picked_rare: Count


class DeletionCheck(Out):
    state: Literal["fresh", "stale"]
    age_hours: float | None  # since the newest check or export coverage; None: never


class Held(Out):
    inbox_files: Count
    inbox_past: Count
    sources_left: Count
    sources_left_past: Count


class LabelStudio(Out):
    tasks: Count
    deletions_pending: Count
    compaction_pending: bool


class Models(Out):
    active: Count
    retired: Count


class Status(Out):
    scheme_version: Code
    checked_at: Timestamp
    store: Literal["present", "missing"]
    streams: Count | None = None
    windows: Windows | None = None
    messages: Count | None = None
    labels_by_origin: LabelsByOrigin | None = None
    labels_by_project: LabelsByProject | None = None
    queue: Queue | None = None
    suggestions: list[CodeCount] | None = None  # "answers" plus a count per error code
    deletion_check: DeletionCheck | None = None
    held: Held | None = None
    label_studio: LabelStudio | None = None
    models: Models | None = None


def _windows(store: Store) -> dict[str, int]:
    states = _grouped(store, "SELECT text_state, COUNT(*) FROM windows GROUP BY 1")
    kinds = _grouped(store, "SELECT anchor_kind, COUNT(*) FROM windows GROUP BY 1")
    return {
        "total": sum(states.values()), "present": states.get("present", 0), "expired": states.get("expired", 0),
        "moments": kinds.get("moment", 0), "ordinary": kinds.get("ordinary", 0),
    }  # fmt: skip


def _deletion_check(store: Store, now: datetime) -> dict[str, Any]:
    try:
        ingest.require_fresh_deletion_check(store, now)
        state = "fresh"
    except ingest.StaleDeletionCheck:
        state = "stale"
    with store.lock:
        stamps = [
            store.conn.execute("SELECT MAX(checked_at) FROM deletion_checks").fetchone()[0],
            store.conn.execute("SELECT MAX(checked_at) FROM checked_windows").fetchone()[0],
        ]
    newest = max((datetime.fromisoformat(s) for s in stamps if s), default=None)
    age = None if newest is None else round((now - newest).total_seconds() / 3600, 1)
    return {"state": state, "age_hours": age}


def _queue(store: Store, now: datetime) -> dict[str, int]:
    with store.lock:
        assigned = dict(store.conn.execute("SELECT exposure, COUNT(*) FROM assignments GROUP BY 1").fetchall())
    unlabeled = _grouped(
        store,
        "SELECT a.exposure, COUNT(*) FROM assignments a JOIN windows w ON w.window_id = a.window_id"
        " WHERE w.text_state = 'present' AND NOT EXISTS"
        " (SELECT 1 FROM labels l WHERE l.window_id = a.window_id AND l.project = a.exposure) GROUP BY 1",
    )
    return {
        "assigned_blind": assigned.get("blind", 0), "assigned_suggested": assigned.get("suggested", 0),
        "unlabeled_blind": unlabeled.get("blind", 0), "unlabeled_suggested": unlabeled.get("suggested", 0),
        "repeats": _count(store, "SELECT COUNT(*) FROM repeats"),
        "repeats_due": _count(store, "SELECT COUNT(*) FROM repeats WHERE due_at <= ?", iso(now)),
        "picked_rare": _count(store, "SELECT COUNT(*) FROM windows WHERE picked_rare = 1"),
    }  # fmt: skip


def status(env: Env, _args: NoArgs) -> dict[str, Any]:
    now = env.clock()
    out: dict[str, Any] = {"scheme_version": scheme_module.load().version, "checked_at": iso(now)}
    db = env.data / cli.DB_NAME
    if not db.is_file():
        return {**out, "store": "missing"}
    with Store(db) as store:
        held = expiry.held_files(store, env.data / "inbox", now)
        out.update(
            store="present",
            streams=_count(store, "SELECT COUNT(DISTINCT stream_id) FROM windows"),
            windows=_windows(store),
            messages=_count(store, "SELECT COUNT(*) FROM messages"),
            labels_by_origin=_with_zeros(LabelsByOrigin, _grouped(store, "SELECT origin, COUNT(*) FROM labels GROUP BY 1")),
            labels_by_project=_with_zeros(
                LabelsByProject, _grouped(store, "SELECT project, COUNT(*) FROM labels GROUP BY 1")
            ),
            queue=_queue(store, now),
            suggestions=_counts(_grouped(
                store, "SELECT CASE WHEN error IS NULL THEN 'answers' ELSE error END, COUNT(*) FROM suggestions GROUP BY 1"
            )),  # fmt: skip
            deletion_check=_deletion_check(store, now),
            held=dataclasses.asdict(held),
            label_studio={
                "tasks": _count(store, "SELECT COUNT(*) FROM ls_tasks"),
                "deletions_pending": _count(store, "SELECT COUNT(*) FROM ls_deletions"),
                "compaction_pending": _count(store, "SELECT COUNT(*) FROM ls_compaction") > 0,
            },
            models={
                "active": _count(
                    store, "SELECT COUNT(*) FROM manifests WHERE retired_at IS NULL AND file_deleted_at IS NULL"
                ),
                "retired": _count(store, "SELECT COUNT(*) FROM manifests WHERE retired_at IS NOT NULL"),
            },
        )
    return out


# --- brainchat_doctor ---------------------------------------------------------------------------------


class CheckOut(Out):
    name: Literal[tuple(doctor.LABELS)]  # type: ignore[valid-type]
    ok: bool | None  # None: could not be told
    code: Code
    value: float | None = None
    version: Version | None = None
    at: Timestamp | None = None


class Doctor(Out):
    no: Count
    unknown: Count
    checks: list[CheckOut]


def doctor_run(env: Env, _args: NoArgs) -> dict[str, Any]:
    checks = doctor.run({**os.environ, paths.ENV_VAR: str(env.data)}, env.probes)
    return {
        "no": sum(c.ok is False for c in checks),
        "unknown": sum(c.ok is None for c in checks),
        "checks": [dataclasses.asdict(c) for c in checks],
    }


# --- brainchat_demo_run -------------------------------------------------------------------------------


class DemoArgs(_Args):
    seed: int = Field(default=1, ge=0, le=2**31 - 1, description="seed for the made-up chat and every step")
    with_ollama: bool = Field(default=False, description="also ask the local teacher (Ollama) about 3 made-up windows")


class Demo(Out):
    exit_code: int
    ok: bool
    seed: Count
    with_ollama: bool
    seconds: float
    windows: Windows
    labels: Count
    suggestions: Count
    models_active: Count
    model_rungs: list[Count]


def demo_run(env: Env, args: DemoArgs) -> dict[str, Any]:
    """The whole loop on made-up chat in a scratch folder outside the data folder, deleted after."""
    started = time.monotonic()
    scratch = Path(tempfile.mkdtemp(prefix="brainchat-mcp-demo-"))
    try:
        ns = argparse.Namespace(seed=args.seed, with_ollama=args.with_ollama, with_label_studio=False)
        with _quiet():
            code = cli._demo_run(scratch, env.clock(), ns, None)
        db = scratch / cli.DEMO_DIR / cli.DB_NAME
        if not db.is_file():
            raise ToolFailed("demo_failed")
        with Store(db) as ds:
            windows = _windows(ds)
            labels = _count(ds, "SELECT COUNT(*) FROM labels WHERE origin = 'synthetic'")
            sent = _count(ds, "SELECT COUNT(DISTINCT window_id) FROM suggestions")
            with ds.lock:
                rungs = [
                    int(r[0])
                    for r in ds.conn.execute(
                        "SELECT rung FROM manifests WHERE retired_at IS NULL AND file_deleted_at IS NULL ORDER BY rung"
                    )
                ]
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {
        "exit_code": code, "ok": code == 0, "seed": args.seed, "with_ollama": args.with_ollama,
        "seconds": round(time.monotonic() - started, 1), "windows": windows,
        "labels": labels, "suggestions": sent, "models_active": len(rungs), "model_rungs": rungs,
    }  # fmt: skip


# --- brainchat_eval_run -------------------------------------------------------------------------------


class EvalArgs(_Args):
    provider: Literal["none", "ollama"] = Field(
        default="none", description="none: the keyword path alone; ollama: the local model as well"
    )
    mode: Literal["classic", "agent"] = Field(
        default="classic", description="classic: the 60 test questions; agent: the Ask agent's prompt bank (ollama)"
    )
    limit: int | None = Field(default=None, ge=1, le=300, description="run only the first N questions or prompts")


class Pair(Out):
    intent: Count
    filters: Count


class CategoryScore(Out):
    category: Literal[cli._AGENT_EVAL_CATEGORIES]  # type: ignore[valid-type]
    passed: Count
    total: Count


class Eval(Out):
    provider: Literal["none", "ollama"]
    mode: Literal["classic", "agent"]
    exit_code: int
    seconds: float
    problem: Code | None = None  # the model could not be reached or used
    bar_met: bool | None = None
    # classic: exact intent and filters out of ``questions``, keyword path and model
    questions: Count | None = None
    keyword: Pair | None = None
    model: Pair | None = None
    failed: list[CodeCount] | None = None
    # agent: ``passed`` out of ``total``, timings in milliseconds
    total: Count | None = None
    passed: Count | None = None
    reached: Count | None = None
    categories: list[CategoryScore] | None = None
    failure_codes: list[CodeCount] | None = None
    median_ms: Count | None = None
    p95_ms: Count | None = None
    max_ms: Count | None = None
    tool_calls: Count | None = None
    reasks: Count | None = None
    guardrails_ok: bool | None = None


def eval_run(env: Env, args: EvalArgs) -> dict[str, Any]:
    """The Ask evals on made-up data only: never ``--stream`` (a stored stream) and never a report file."""
    from chatbrain import narrator
    from chatbrain.ask import agent_eval, evaluate  # loads the page module

    if args.mode == "agent" and args.provider == "none":
        raise ToolFailed("agent_mode_needs_ollama")
    started = time.monotonic()
    now = env.clock()
    scheme = scheme_module.load()
    client = cli._ollama_client() if args.provider == "ollama" else None
    nr = None if client is None else narrator.Narrator(client, model=narrator.DEFAULT_MODEL)
    summary: dict[str, Any] = {}
    try:
        with _quiet():
            if args.mode == "agent":
                code = agent_eval.run(
                    nr, scheme, cli.AGENT_PROMPT_BANK, now, _drop, limit=args.limit, report_path=None, summary=summary
                )
            else:
                code = evaluate.run(nr, scheme, cli.ASK_QUESTIONS, now, _drop, limit=args.limit, summary=summary)
    finally:
        if client is not None:
            client.close()
    for key in ("failed", "failure_codes"):
        if key in summary:
            summary[key] = _counts(summary[key])
    if "categories" in summary:
        summary["categories"] = [{"category": c, **v} for c, v in sorted(summary["categories"].items())]
    return {
        "provider": args.provider, "mode": args.mode, "exit_code": code,
        "seconds": round(time.monotonic() - started, 1), **summary,
    }  # fmt: skip


# --- the tool set -------------------------------------------------------------------------------------

TIER0: tuple[Tool, ...] = (
    Tool(
        "brainchat_status", "BrainChat status",
        "Counts and status of the BrainChat store: streams, windows with text and expired, messages, labels by"
        " origin and project, the labeling queue, suggestions, deletion-check freshness and age, files still"
        " held, Label Studio and models. Never chat text, window IDs, channels or names.",
        NoArgs, Status, status, read_only=True, destructive=False, idempotent=True, open_world=False,
    ),
    Tool(
        "brainchat_doctor", "BrainChat doctor",
        "Yes/no setup checks: data-folder guard, BitLocker, File History, the expiry task's last result, Ollama"
        " version, OLLAMA_NO_CLOUD and OLLAMA_DEBUG, a ModelGateway key present (never the key), Label Studio"
        " reachable, free disk space.",
        NoArgs, Doctor, doctor_run, read_only=True, destructive=False, idempotent=True, open_world=False,
    ),
    Tool(
        "brainchat_demo_run", "BrainChat demo on made-up chat",
        "Runs the whole BrainChat loop on made-up chat in a scratch folder outside the data folder (import,"
        " deletion check, assign, labels, train, expire), then deletes the folder. Returns counts.",
        DemoArgs, Demo, demo_run, read_only=False, destructive=False, idempotent=True, open_world=False,
    ),
    Tool(
        "brainchat_eval_run", "BrainChat Ask eval on made-up chat",
        "Scores how the Ask path reads test questions on a made-up world, with the keyword path alone (provider"
        " none) or the local model (provider ollama). Returns pass counts, failure codes and timings.",
        EvalArgs, Eval, eval_run, read_only=False, destructive=False, idempotent=False, open_world=False,
    ),
)

from . import answers  # noqa: E402  (builds on the models above)

TOOLS: tuple[Tool, ...] = (*TIER0, *answers.TOOLS)
BY_NAME = {t.name: t for t in TOOLS}


def check(tool: Tool, reply: dict[str, Any]) -> dict[str, Any]:
    """``reply`` if it matches the tool's output model, else ``ToolFailed("output_refused")``."""
    try:
        tool.output.model_validate(reply)
    except ValueError:
        raise ToolFailed("output_refused") from None
    return reply


def call(env: Env, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Run tool ``name``: checked arguments in, checked reply out. The server's one way in."""
    tool = BY_NAME.get(name)
    if tool is None:
        raise ToolFailed("unknown_tool")
    try:
        args = tool.args.model_validate(arguments or {})
    except ValueError:
        raise ToolFailed("invalid_arguments") from None
    return check(tool, tool.run(env, args))
