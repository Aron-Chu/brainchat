"""``chatbrain ask-eval``: how well a model reads the 60 test questions (Task 10c).

Step 1 (``Narrator.interpret``, then ``query.check``) reads every question in
``tests/data/ask_questions.json`` against a made-up three-channel world built in a temporary
folder, and so does the keyword path. A question counts for "exact intent" when the intent
matches, and for "exact filters" when the intent and every filter the entry names match
(``same``). The bar is 90% intent and 75% filters for the model.

The output is rates and failure codes only: never a question, a prompt or model output. It asks
Ollama nothing before ``ollama.check`` passes and never preloads the model (each question loads
it as needed, with keep_alive 30 minutes).
"""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
import statistics
import tempfile
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import fake, gateway, ingest, narrator, ollama
from ..scheme import Scheme
from ..store import Store
from . import keywords
from .model import READ_TIMEOUT_S
from . import query as q_mod

MAX_TRIALS = 10
MAX_COOLDOWN_WAIT_S = 65.0
BAR_INTENT = 0.9
BAR_FILTERS = 0.75
LIST_KEYS = ("doing", "aimed", "feels", "tone", "spread", "is", "emote", "channel")
SCALAR_KEYS = ("phrase", "at", "min_posters", "reason")
OPTIONAL_KEYS = ("time", "sort", "about", "by", "limit")
PROBLEM = {
    "off": "Ollama is not running; start it with ollama serve",
    "old": "Ollama 0.31.2 or newer is needed",
    "missing": "the model is missing; get it with ollama pull",
    "not_loopback": "BrainChat uses Ollama only on this PC (127.0.0.1)",
    "no_key": "No ModelGateway key: run uv run chatbrain key set (or set MODELGATEWAY_API_KEY)",
}


def same(query: dict[str, Any], expect: dict[str, Any]) -> list[str]:
    """The keys where ``query`` differs from ``expect`` (lists default to empty, scalars to None)."""
    bad = [k for k in LIST_KEYS if query[k] != expect.get(k, [])]
    bad += [k for k in SCALAR_KEYS if query[k] != expect.get(k)]
    bad += [k for k in OPTIONAL_KEYS if k in expect and query[k] != expect[k]]
    return bad


def _rate(k: int, n: int) -> str:
    return f"{k}/{n} = {k / n:.0%}" if n else "0/0"


def _format_gateway_models(summary: dict[str, Any]) -> str:
    models = summary.get("models") or {}
    parts = []
    for model_id, info in models.items():
        ok = info["ok"]
        fail_total = sum(info["failed"].values())
        total = ok + fail_total
        lats = info["latencies_ms"]
        med = round(statistics.median(lats)) if lats else None
        ms_part = f" {med}ms" if med is not None else ""
        codes = ", ".join(f"{code} {n}" for code, n in sorted(info["failed"].items()) if n)
        fail_part = f" (failed: {codes})" if codes else ""
        parts.append(f"{model_id} {ok}/{total} ok{ms_part}{fail_part}")
    return ", ".join(parts)


def wait_for_model(nr: gateway.GatewayNarrator, sleep: Callable[[float], None]) -> float:
    """Wait out a bench between questions. A cooldown is outside the question's time budget."""
    waited = 0.0
    while waited < MAX_COOLDOWN_WAIT_S:
        left = nr.cooldown_wait_s()
        if left <= 0:
            # A pin can disappear from the live ranking for a minute. Don't score the rest
            # of the bank from that single cached outage or hammer the provider's catalog.
            if nr.spec == "auto" or nr.state().problem not in ("missing", "off"):
                break
            pause = min(gateway.CATALOG_TTL_S, MAX_COOLDOWN_WAIT_S - waited)
            sleep(pause)
            waited += pause
            nr.state(fresh=True)
            break
        pause = min(left + 0.5, MAX_COOLDOWN_WAIT_S - waited)
        sleep(pause)
        waited += pause
    return waited


def usage_delta(nr: gateway.GatewayNarrator, before: dict[str, Any]) -> dict[str, Any]:
    """Serial evaluator only. Report catalog estimates for replies with usage, never impute missing cost."""
    usage = {"billed": 0, "prompt_tokens": 0, "completion_tokens": 0}
    usd = 0.0
    priced = True
    for model, current in nr.stats_summary()["models"].items():
        old = before["models"].get(model, {})
        if current["billed"] == old.get("billed", 0):
            continue
        for key in usage:
            usage[key] += current[key] - old.get(key, 0)
        if current["usd"] is None:
            priced = False
        else:
            usd += current["usd"] - (old.get("usd") or 0)
    return {**usage, "usd": round(usd, 10) if priced and usage["billed"] else None}


def _read(
    nr: Any, entry: dict[str, Any], scheme: Scheme, held: Any, schema: dict[str, Any], hosted: bool
) -> dict[str, Any]:
    # Classic reads a query, not a prose answer. Expose only validation, mismatched keys and codes.
    # The page's step 1 budget (``ask.model.READ_TIMEOUT_S``), so the eval measures what the page runs.
    try:
        raw = nr.interpret(
            entry["q"], schema=schema, previous=None, previous_rows=[], scheme=scheme, timeout_s=READ_TIMEOUT_S,
        )
    except narrator.StepTimeout:
        return {"error": "timeout"}
    except narrator.StepFailed as exc:
        return {"error": exc.code}
    except (ollama.OllamaError, gateway.GatewayError):
        return {"error": "gateway" if hosted else "ollama"}
    checked = q_mod.check(raw, scheme, held, question=entry["q"])
    if "unusable" in checked.codes:
        return {"error": "unusable"}
    intent = checked.query["intent"] == entry["expect"]["intent"]
    mismatches = same(checked.query, entry["expect"])
    return {"intent": intent, "passed": intent and not mismatches, "mismatches": mismatches}


def run(
    nr: Any,
    scheme: Scheme,
    questions: Path,
    now: datetime,
    out: Callable[[str], None],
    *,
    limit: int | None = None,
    summary: dict[str, Any] | None = None,
    trials: int = 1,
    report_path: Path | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """``nr`` None reads the keyword path alone. ``summary``, when given, is filled with the same
    numbers as the output (counts, rates' parts and codes only), for the private MCP server."""
    if not 1 <= trials <= MAX_TRIALS:
        out(f"ask-eval: trials must be 1 to {MAX_TRIALS}")
        return 1
    entries = json.loads(Path(questions).read_text(encoding="utf-8"))
    if limit is not None:
        entries = entries[:limit]
    is_gateway = isinstance(nr, gateway.GatewayNarrator)
    provider = nr.label if is_gateway else "Ollama"
    if nr is not None:
        try:
            nr.check()
        except (ollama.OllamaError, gateway.GatewayError) as exc:
            out(f"{provider}: {exc}")
            if summary is not None:
                summary["problem"] = "unreachable"
            return 1
        st = nr.state(fresh=True)
        if not st.ok:
            out(f"{provider}: {PROBLEM.get(st.problem or '', st.problem)}")
            if summary is not None:
                summary["problem"] = st.problem or "unknown"
            return 1
    n = len(entries) * trials
    rows: list[dict[str, Any]] = []
    m_intent = m_filters = k_intent = k_filters = 0
    failed: Counter[str] = Counter()
    with tempfile.TemporaryDirectory(prefix="chatbrain-ask-eval-") as tmp:
        folder = Path(tmp)
        (folder / "e3.json").write_bytes(fake.make_export(3, 12, 16, now, channels=3))
        with Store(folder / "cb.db") as store:
            ingest.import_export(store, folder / "e3.json", folder / "imported", now)
            held = q_mod.held(store)
            schema = q_mod.schema(store, scheme, held)
            for trial in range(1, trials + 1):
                for index, e in enumerate(entries, 1):
                    expect = e["expect"]
                    got = keywords.parse(e["q"], scheme, held).query
                    if got["intent"] == expect["intent"]:
                        k_intent += 1
                        k_filters += same(got, expect) == []
                    if nr is None:
                        continue
                    waited = wait_for_model(nr, sleep) if is_gateway else 0.0
                    before = nr.stats_summary() if is_gateway and report_path else None
                    started = time.monotonic()
                    with nr.attempt_log() if is_gateway else nullcontext([]) as attempts:
                        result = _read(nr, e, scheme, held, schema, is_gateway)
                    elapsed = round((time.monotonic() - started) * 1000)
                    if "error" in result:
                        failed[result["error"]] += 1
                    m_intent += int(result.get("intent", False))
                    m_filters += int(result.get("passed", False))
                    if report_path:
                        rows.append({
                            "id": index, "trial": trial, "passed": False, "intent": False, **result,
                            "valid_query": "error" not in result, "wall_ms": elapsed, "attempts": attempts,
                            "cooldown_ms": round(waited * 1000),
                            "usage": usage_delta(nr, before) if before is not None else None,
                        })
                        if len(rows) % 10 == 0:
                            out(f"classic: {len(rows)}/{n} checked, {m_filters} exact, {dict(failed)}")
    if report_path and nr is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "chatbrain-classic-eval-report/1", "generated_at": now.isoformat(),
            "provider": provider, "model": nr.spec if is_gateway else nr.model,
            "prompt_version": narrator.PROMPT_VERSION, "trials": trials, "total": n,
            "passed": m_filters, "intent": m_intent, "failed": dict(failed),
            "models": nr.stats_summary() if is_gateway else None, "results": rows,
        }
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        out(f"Classic scorecard written to {report_path}")
    met = n and m_intent / n >= BAR_INTENT and m_filters / n >= BAR_FILTERS
    if summary is not None:
        summary.update(
            questions=n,
            keyword={"intent": k_intent, "filters": k_filters},
            model=None if nr is None else {"intent": m_intent, "filters": m_filters},
            bar_met=None if nr is None else bool(met),
            failed=dict(failed),
        )
    if nr is None:
        pass
    elif is_gateway:
        out(
            f"gateway model ({nr.spec}): exact intent {_rate(m_intent, n)}, exact filters {_rate(m_filters, n)}"
            f" (prompt {narrator.PROMPT_VERSION})"
        )
        summary = nr.stats_summary()
        formatted = _format_gateway_models(summary)
        if formatted:
            failovers = summary.get("failovers", 0)
            failover_note = f"; failovers {failovers}" if failovers else ""
            out(f"models: {formatted}{failover_note}")
    else:
        out(f"local model {nr.model}: exact intent {_rate(m_intent, n)}, exact filters {_rate(m_filters, n)}"
            f" (prompt {narrator.PROMPT_VERSION})")  # fmt: skip
    out(f"keyword path: exact intent {_rate(k_intent, n)}, exact filters {_rate(k_filters, n)}")
    if nr is not None:
        out(f"bar: {BAR_INTENT:.0%} intent, {BAR_FILTERS:.0%} filters: {'met' if met else 'not met'}")
    out("failed: " + (", ".join(f"{code} {k}" for code, k in sorted(failed.items())) or "none"))
    return 0
