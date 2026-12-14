"""Hosted-model recent-model selector, availability probe, and failover narrator.

Works with any OpenAI-compatible provider in ``providers.REGISTRY`` (shipped: ModelGateway only).
Selects recent, efficient chat models from the provider's ``v1/models`` using, where the provider
has one, its live 24h health/latency/error-rate feed (ModelGateway's
``https://www.modelgateway.co/api/perf-metrics/summary``), automatically skips old or heavy models
and unhealthy endpoints, and fails over cleanly across healthy recent candidates when a model
returns 404/429/5xx, times out, or emits invalid JSON.

Security and privacy invariants:
- Only https URLs on the provider entry's ``allowed_hosts`` are permitted.
- ``trust_env=False`` and ``follow_redirects=False`` on all HTTP clients.
- API keys, user questions, prompts, chat text, and raw response bodies are never logged
  or included in exception messages.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import httpx

from . import fake, ingest, keystore, narrator, prompts
from .providers import MODELGATEWAY, Provider, url_ok
from .scheme import Scheme
from .store import Store

MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,127}\Z")
_FENCE = re.compile(r"```(?:json)?\s*([\s\S]+?)\s*```")

DEFAULT_TIMEOUT_S = 20.0
PROBE_TIMEOUT_S = 5.0
PROBE_CALL_TIMEOUT_S = 12.0
CATALOG_TTL_S = 60.0
COOLDOWN_S = 60.0
TIMEOUT_COOLDOWN_S = 15.0  # a timeout benches a model for this long at most
# A person waiting on an ask: models are tried in the order this process has just seen them work
# (see ``GatewayNarrator._interactive_order``). Results older than this are forgotten, since which
# model is healthy changes hour to hour; a model then goes back to the provider's ranking.
OBSERVED_TTL_S = 30 * 60.0
OBSERVED_KEEP = 5  # recent results kept per model
# In a person's ask a failover, or a late step, gets only what is left of the ask's deadline. Running
# out of a slice shorter than this says little about the model, so that timeout neither benches it
# nor moves it back (live, 9 Dec 2026: such slices of 4 s pushed every healthy model to the back).
OBSERVED_TIMEOUT_MIN_S = 8.0
# A person's ask gives each model but the last a third of the call's budget, never less than this.
# Of 35 answered calls measured on 9 Dec 2026 the longest took 8.1 s and 90% came within 7.3 s, so a
# 20 s step gives each 8 s. On 10 Dec 2026 two models ran out of 8 s each on an agent call that
# carried 8.4k characters of chat (a dragged part of the stream) and the third had too little left;
# an agent run now has 60 s (``ask.agent.AGENT_TIMEOUT_S``). A third of that is 20 s, too long for a
# person to wait on one model that has stalled, so a try gets at most INTERACTIVE_SLICE_MAX_S (11 Dec
# 2026; the agent eval with --trials is how to check it). The last try still gets all that is left.
# Batch callers keep the longer slice.
INTERACTIVE_SLICE_S = 8.0
INTERACTIVE_SLICE_MAX_S = 12.0
# A blank completion (including an optional caption) does not establish an outage.
# ``cut_off`` is JSON that stopped at ``max_tokens``.
CONTENT_FAILS = frozenset({"bad_json", "too_long", "cut_off", "empty"})
# One bad reply says nothing about the model, but this many in a row says it can't keep to the format:
# it is benched for COOLDOWN_S and tried last, like a model that failed (until 11 Dec 2026 such a model
# was tried first on every call).
CONTENT_FAIL_LIMIT = 2
ATTEMPTS_LOGGED = 12  # model tries one ``attempt_log`` keeps
# A call that can be stopped checks this often whether it was: Stop ends the wait for a model that is
# still thinking, rather than after it answers (until 11 Dec 2026 Stop waited up to a whole slice).
STOP_POLL_S = 0.1
# A model whose reply says it read a sliver of the prompt answered something else (seen 9 Dec 2026:
# three models sent a canned one-liner for every ask): bench it long enough for the run to move on.
IGNORED_PROMPT_COOLDOWN_S = 15 * 60.0
IGNORED_PROMPT_CHARS_PER_TOKEN = 20  # no tokenizer packs 20 characters into a token
MAX_FAILOVER_ATTEMPTS = 3
MAX_PROMPT_PER_M = 3.0
MAX_COMPLETION_PER_M = 15.0

HealthStatus = Literal["healthy", "degraded", "down", "unknown"]
RankState = Literal["selected", "fallback", "degraded", "down", "cooldown", "excluded"]

log = logging.getLogger("chatbrain.gateway")

# Tier 1: empirically proven recent, fast, Pareto-optimal workhorses (normalized with "-" for ".").
# Measured on the agent eval (5 Dec 2026): gpt-6.2-sol fastest, gpt-6.1-sol steadiest; this order
# outranks price and the public latency figure among models equally healthy. For a person's ask it
# is only a first guess: what this process has just seen each model do comes first there
# (``GatewayNarrator._interactive_order``), so a model that times out stops being tried first.
# Ranking looks only at the live catalog, so an entry the provider no longer lists is ignored
# (claude-haiku-5-5 left ModelGateway's catalog by 6 Dec 2026 and was dropped; it would still rank
# as tier 2 "recent").
_TIER1_ORDER: tuple[str, ...] = (
    "gpt-6-2-sol",
    "gpt-6-1-sol",
    "gpt-6-1-terra",
    "gemini-3-8-flash",
    "deepseek-v4-pro",
    "gemini-4-hydrogen",
    "claude-sonnet-5-5",
)
_TIER1_INDEX: dict[str, int] = {name: i for i, name in enumerate(_TIER1_ORDER)}

# General Step 1 clarifications for hosted OpenAI-compatible models that don't use Ollama's
# grammar-constrained `format=schema` decoding (zero overlap with eval questions).
_GATEWAY_READ_ADDENDUM = "\n" + prompts.SOURCE["hosted-read.md"].strip()
_GATEWAY_SUGGEST_ADDENDUM = "\n" + prompts.SOURCE["hosted-suggest.md"].strip()

_LEGACY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^gpt-(?:3|4o?|5)(?:$|[.-])"),
    re.compile(r"^claude-(?:3|.*-4)(?:$|[.-])"),
    re.compile(r"^gemini-(?:1|2|3-5|3-6)(?:$|[.-])"),
    re.compile(r"^deepseek-v(?:2|3)(?:$|[.-])"),
    re.compile(r"^qwen-?2(?:$|[.-])"),
    re.compile(r"^llama-?3(?:$|[.-])"),
)

_HEAVY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|-)opus(?:$|\b|-)"),
    re.compile(r"(?:^|-)fable(?:$|\b|-)"),
    re.compile(r"(?:^|-)astra(?:$|\b|-)"),
    re.compile(r"(?:^|-)(?:120b|405b)(?:$|\b|-)"),
    re.compile(r"(?:^|-)(?:r1|o1|o3)(?:$|\b|-)"),
)

_RECENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^gpt-(?:6|7|8)(?:$|[.-])"),
    re.compile(r"^gemini-(?:3-[89]|4|5)(?:$|[.-])"),
    re.compile(r"^claude-(?:haiku|sonnet)-(?:5-[5-9]|[6-9])(?:$|[.-])"),
    re.compile(r"^claude-(?:haiku|sonnet)-5$"),
    re.compile(r"^deepseek-v(?:4|5)(?:$|[.-])"),
    re.compile(r"^qwen-?(?:3|4)(?:$|[.-])"),
)


class GatewayError(RuntimeError):
    """The hosted provider cannot serve a request (auth, unreachable, bad host, or no candidates)."""


@dataclass(frozen=True)
class ModelHealth:
    requests: int
    success_pct: float | None
    latency_ms: float | None
    tokens_per_second: float | None
    recent_error_pct: tuple[float | None, float | None, float | None]
    status: HealthStatus
    green_bars: int


@dataclass(frozen=True)
class ModelPricing:
    prompt_per_m: float
    completion_per_m: float
    cache_read_per_m: float | None = None

    def est_usd_per_1k_asks(
        self,
        *,
        cached: bool = True,
        prompt_tokens: int = 1800,
        uncached_tokens: int = 180,
        completion_tokens: int = 140,
    ) -> float:
        if cached and self.cache_read_per_m is not None:
            in_cost = (
                max(0, prompt_tokens - uncached_tokens) * self.cache_read_per_m
                + min(prompt_tokens, uncached_tokens) * self.prompt_per_m
            ) / 1_000_000.0
        else:
            in_cost = (prompt_tokens * self.prompt_per_m) / 1_000_000.0
        out_cost = (completion_tokens * self.completion_per_m) / 1_000_000.0
        return round((in_cost + out_cost) * 1000.0, 2)


@dataclass(frozen=True)
class CatalogModel:
    model_id: str
    pricing: ModelPricing | None = None
    supports_low_effort: bool = False


@dataclass(frozen=True)
class RankedModel:
    model_id: str
    tier: int
    runnable: bool
    state: RankState
    reason: str
    health: ModelHealth | None
    pricing: ModelPricing | None = None


@dataclass(frozen=True)
class ProbeResult:
    model_id: str
    status: str
    ok: bool
    exact_intent: bool
    exact_filters: bool
    latency_ms: int
    health_status: str
    detail: str = ""


@dataclass
class _ModelStats:
    ok: int = 0
    failed: Counter[str] = field(default_factory=Counter)
    latencies_ms: list[int] = field(default_factory=list)
    billed: int = 0  # replies that reported token usage (any 200 reply, a bad one too)
    prompt_tokens: int = 0
    completion_tokens: int = 0


# --- URL & key helpers -------------------------------------------------------------------------


def require_gateway_url(url: str, provider: Provider = MODELGATEWAY) -> str:
    """Validate that ``url`` is https on one of ``provider``'s allowed hosts, with no credentials,
    query, or fragment."""
    if not url_ok(url, provider.allowed_hosts):
        raise GatewayError(f"{provider.label} URL must use https on {provider.site} with no query or credentials")
    return url


def _env_var(provider: Provider = MODELGATEWAY) -> str | None:
    """The first of ``provider``'s key variables that is set in this environment, or None."""
    return next((v for v in provider.key_env if (os.environ.get(v) or "").strip()), None)


def _env_key(provider: Provider = MODELGATEWAY) -> str | None:
    var = _env_var(provider)
    return os.environ[var].strip() if var else None


def api_key(provider: Provider = MODELGATEWAY) -> str | None:
    """``provider``'s API key: its environment variable when set (MODELGATEWAY_API_KEY for
    ModelGateway), else the one ``chatbrain key set`` stored in Windows Credential Manager under
    the provider's own entry (``keystore``), else None."""
    return _env_key(provider) or keystore.read(provider.key_target)


def key_source(provider: Provider = MODELGATEWAY) -> str | None:
    """Where ``api_key`` finds the key, in words, or None. Never the key itself."""
    var = _env_var(provider)
    if var:
        return f"the {var} environment variable"
    if keystore.read(provider.key_target):
        return "Windows Credential Manager"
    return None


def make_client(
    api_key: str | None = None,
    *,
    provider: Provider = MODELGATEWAY,
    base_url: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """Build a hardened sync httpx.Client for ``provider`` (its own base URL unless one is given)."""
    url = require_gateway_url(base_url or provider.base_url, provider)
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return httpx.Client(
        base_url=url,
        headers=headers,
        transport=transport,
        trust_env=False,
        follow_redirects=False,
    )


# --- Public health metrics ---------------------------------------------------------------------


def _valid_metric(value: Any, *, percentage: bool = False) -> float | None:
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    val = float(value)
    if percentage:
        return val if 0.0 <= val <= 100.0 else None
    return val if val > 0.0 else None


def _recent_errors(row: Mapping[str, Any]) -> tuple[float | None, float | None, float | None]:
    rates = row.get("recent_error_rates")
    samples: list[float | None] = []
    if isinstance(rates, list) and rates:
        samples = [_valid_metric(r, percentage=True) for r in rates[-3:]]
    else:
        succ = row.get("recent_success_rates")
        if isinstance(succ, list):
            for r in succ[-3:]:
                s = _valid_metric(r, percentage=True)
                samples.append(None if s is None else round(100.0 - s, 2))
    padded: list[float | None] = [None] * max(0, 3 - len(samples)) + samples[-3:]
    return (padded[0], padded[1], padded[2])


def parse_public_status(payload: Any) -> dict[str, ModelHealth]:
    """Parse ``https://www.modelgateway.co/api/perf-metrics/summary`` into a model -> ModelHealth map."""
    if not isinstance(payload, dict):
        return {}
    data = payload.get("data")
    windows = data.get("windows") if isinstance(data, dict) else None
    w24 = windows.get("24h") if isinstance(windows, dict) else None
    rows = w24.get("models") if isinstance(w24, dict) else None
    if not isinstance(rows, list):
        return {}

    out: dict[str, ModelHealth] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("model_name")
        reqs = row.get("request_count")
        if not isinstance(name, str) or not MODEL_ID.fullmatch(name):
            continue
        if type(reqs) is not int or reqs <= 0:
            continue
        success_pct = _valid_metric(row.get("success_rate"), percentage=True)
        latency_ms = _valid_metric(row.get("avg_latency_ms"))
        tps = _valid_metric(row.get("avg_tps"))
        recent = _recent_errors(row)
        non_null = [r for r in recent if r is not None]
        green_bars = sum(1 for r in non_null if r < 25.0)
        latest_err = non_null[-1] if non_null else None

        status: HealthStatus
        two_recent_bad = len(non_null) >= 2 and non_null[-1] >= 50.0 and non_null[-2] >= 50.0
        single_recent_dead = len(non_null) == 1 and non_null[0] >= 80.0
        if (
            (success_pct is not None and success_pct < 60.0)
            or (bool(non_null) and green_bars == 0)
            or two_recent_bad
            or single_recent_dead
        ):
            status = "down"
        elif any(r >= 25.0 for r in non_null) or (success_pct is not None and success_pct < 85.0):
            status = "degraded"
        elif success_pct is not None or non_null:
            status = "healthy"
        else:
            status = "unknown"

        out[name] = ModelHealth(
            requests=reqs,
            success_pct=success_pct,
            latency_ms=latency_ms,
            tokens_per_second=tps,
            recent_error_pct=recent,
            status=status,
            green_bars=green_bars,
        )
    return out


# --- Recent & efficient model classification & ranking -----------------------------------------


def _norm_id(model_id: str) -> str:
    base = model_id.strip().lower()
    if "/" in base:
        base = base.rsplit("/", 1)[-1]
    return base.replace(".", "-")


# Preferences apply only to eligible, interactive ModelGateway calls. The catalog,
# probes, explicit pins and batch suggestions retain the provider order.
ASK_MODES = ("agent", "classic", "caption")


def _read_ask_models() -> str:
    return files(__package__).joinpath("ask_models.json").read_text(encoding="utf-8")


def _load_ask_models() -> dict[str, list[dict[str, Any]]]:
    """``ask_models.json``, checked. A file that can't be read or has the wrong shape must not stop
    ``import chatbrain.gateway`` (every command imports it): asks then keep the provider's order,
    and one warning says so."""
    try:
        doc = json.loads(_read_ask_models())
        if not isinstance(doc, dict):
            raise ValueError("not an object")
        for mode in ASK_MODES:
            choices = doc[mode]
            if not isinstance(choices, list):
                raise ValueError(mode)
            for choice in choices:
                if not isinstance(choice, dict) or not MODEL_ID.fullmatch(str(choice.get("model", ""))):
                    raise ValueError(mode)
                for key in ("read_tokens", "caption_tokens"):
                    n = choice.get(key, 1)
                    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
                        raise ValueError(key)
    except (OSError, ValueError, KeyError) as exc:
        log.warning("ask_models.json is unusable (%s); asks keep the provider's model order", type(exc).__name__)
        return {}
    return {mode: doc[mode] for mode in ASK_MODES}


_ASK_MODELS = _load_ask_models()
_ASK_ORDER = {
    mode: {_norm_id(choice["model"]): i for i, choice in enumerate(choices)}
    for mode, choices in _ASK_MODELS.items()
}
_CAPTION_TOKENS = {
    _norm_id(choice["model"]): choice["caption_tokens"]
    for choice in _ASK_MODELS.get("classic", ()) if "caption_tokens" in choice
}
_READ_TOKENS = {
    _norm_id(choice["model"]): choice["read_tokens"]
    for choice in _ASK_MODELS.get("classic", ()) if "read_tokens" in choice
}


def classify_model(model_id: str) -> tuple[bool, int, str]:
    """Return ``(eligible_for_auto, tier, reason)`` for a model ID (any provider; vendor prefixes ignored)."""
    norm = _norm_id(model_id)
    for pat in _LEGACY_PATTERNS:
        if pat.search(norm):
            return False, 9, "legacy"
    for pat in _HEAVY_PATTERNS:
        if pat.search(norm):
            return False, 9, "heavy"
    if norm in _TIER1_INDEX:
        return True, 1, "recent_fast"
    for pat in _RECENT_PATTERNS:
        if pat.search(norm):
            return True, 2, "recent"
    return False, 9, "unlisted"


def _superseded_ids(
    catalog: Sequence[str],
    health_map: Mapping[str, ModelHealth] | None = None,
) -> set[str]:
    hmap = health_map or {}
    healthy_norms = {
        _norm_id(m)
        for m in catalog
        if hmap.get(m) is None or hmap[m].status != "down"
    }
    norms = {_norm_id(m) for m in catalog}
    out: set[str] = set()
    if "gpt-6-sol" in norms and ({"gpt-6-1-sol", "gpt-6-2-sol"} & healthy_norms):
        out.add("gpt-6-sol")
    if "claude-sonnet-5" in norms and "claude-sonnet-5-5" in healthy_norms:
        out.add("claude-sonnet-5")
    return out


def _health_rank(h: ModelHealth | None) -> int:
    if h is None or h.status == "unknown":
        return 2
    if h.status == "healthy":
        return 0 if h.green_bars >= 3 else 1
    if h.status == "degraded":
        return 3
    return 4


def _initial_rank(mid: str, health: ModelHealth | None, order: Mapping[str, int]) -> tuple[int, int]:
    return (2 if _health_rank(health) >= 3 else 1, order.get(_norm_id(mid), len(order)))


def ask_order(ranked: Sequence[RankedModel], mode: str) -> list[str]:
    """Cold start order for the catalog command. A running page also learns from its calls."""
    live = [r for r in ranked if r.runnable]
    order = _ASK_ORDER.get(mode, {})
    return [r.model_id for r in sorted(live, key=lambda r: _initial_rank(r.model_id, r.health, order))]


def rank_models(
    catalog: Sequence[str],
    health_map: Mapping[str, ModelHealth],
    *,
    pricing_map: Mapping[str, ModelPricing] | None = None,
    cooldowns: Mapping[str, float] | None = None,
    now_mono: float = 0.0,
    preferred: str | None = None,
    allow_fallback: bool = True,
) -> list[RankedModel]:
    """Rank a provider's models by recency, Pareto value, efficiency, and live health."""
    cleaned = sorted({m for m in catalog if isinstance(m, str) and MODEL_ID.fullmatch(m)})
    superseded = _superseded_ids(cleaned, health_map)
    cd = cooldowns or {}
    pmap = pricing_map or {}
    pin = preferred if preferred and preferred != "auto" else None

    runnable_items: list[tuple[tuple[Any, ...], str, int, str, ModelHealth | None, ModelPricing | None]] = []
    non_runnable: list[RankedModel] = []

    for mid in cleaned:
        h = health_map.get(mid)
        pr = pmap.get(mid)
        norm = _norm_id(mid)
        eligible, tier, reason = classify_model(mid)
        if eligible and norm in superseded:
            eligible, tier, reason = False, 9, "superseded"
        if (
            eligible
            and pr is not None
            and (pr.prompt_per_m > MAX_PROMPT_PER_M or pr.completion_per_m > MAX_COMPLETION_PER_M)
        ):
            eligible, tier, reason = False, 9, "expensive"

        is_pin = mid == pin
        in_cooldown = cd.get(mid, 0.0) > now_mono

        if pin is not None and not allow_fallback and not is_pin:
            non_runnable.append(RankedModel(mid, tier, False, "excluded", "not_pinned", h, pr))
            continue

        if in_cooldown:
            non_runnable.append(RankedModel(mid, tier, False, "cooldown", "cooldown", h, pr))
            continue

        if h is not None and h.status == "down":
            non_runnable.append(RankedModel(mid, tier, False, "down", "down", h, pr))
            continue

        if not eligible and not is_pin:
            non_runnable.append(RankedModel(mid, tier, False, "excluded", reason, h, pr))
            continue

        effective_tier = tier if eligible else 3
        hrank = _health_rank(h)
        cost_band = round(pr.est_usd_per_1k_asks(cached=True), 2) if pr is not None else 99.0
        latency = h.latency_ms if (h is not None and h.latency_ms is not None) else 5000.0
        success = h.success_pct if (h is not None and h.success_pct is not None) else 0.0
        pref_idx = _TIER1_INDEX.get(norm, 999)
        sort_key = (
            0 if is_pin else 1,
            hrank,
            effective_tier,
            pref_idx,
            cost_band,
            round(latency, 1),
            -round(success, 2),
            mid,
        )
        runnable_items.append((sort_key, mid, effective_tier, "pinned" if is_pin and not eligible else reason, h, pr))

    runnable_items.sort(key=lambda item: item[0])
    ranked: list[RankedModel] = []
    for idx, (_, mid, tier, reason, h, pr) in enumerate(runnable_items):
        state: RankState
        if idx == 0:
            state = "selected"
        elif h is not None and h.status == "degraded":
            state = "degraded"
        else:
            state = "fallback"
        ranked.append(RankedModel(mid, tier, True, state, reason, h, pr))

    state_order = {"cooldown": 0, "down": 1, "excluded": 2}
    non_runnable.sort(key=lambda r: (state_order.get(r.state, 9), r.reason, r.model_id))
    ranked.extend(non_runnable)
    return ranked


# --- Catalog & status fetching -----------------------------------------------------------------


def _parse_price_per_m(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0:
        return None
    return round(num * 1_000_000.0, 4)


def _parse_catalog_pricing(row: Mapping[str, Any]) -> ModelPricing | None:
    pr = row.get("pricing")
    if not isinstance(pr, Mapping):
        return None
    pin = _parse_price_per_m(pr.get("prompt"))
    pout = _parse_price_per_m(pr.get("completion"))
    if pin is None or pout is None:
        return None
    pcch = _parse_price_per_m(pr.get("input_cache_read"))
    return ModelPricing(prompt_per_m=pin, completion_per_m=pout, cache_read_per_m=pcch)


def _supports_low_effort(row: Mapping[str, Any]) -> bool:
    opts = row.get("reasoning_options")
    if not isinstance(opts, list):
        return False
    for opt in opts:
        if isinstance(opt, Mapping) and opt.get("type") == "effort":
            vals = opt.get("values")
            if isinstance(vals, list) and "low" in vals:
                return True
    return False


def fetch_catalog_details(
    client: httpx.Client,
    *,
    provider: Provider = MODELGATEWAY,
    timeout_s: float = PROBE_TIMEOUT_S,
) -> dict[str, CatalogModel]:
    """Fetch available OpenAI/chat-compatible models with pricing & reasoning options from ``GET models``."""
    name = provider.label
    try:
        r = client.get("models", timeout=timeout_s)
    except httpx.HTTPError as exc:
        raise GatewayError(f"{name} is not reachable ({type(exc).__name__})") from None
    if r.status_code in (401, 403):
        raise GatewayError(f"{name} rejected the API key (HTTP {r.status_code})")
    if r.status_code != 200:
        raise GatewayError(f"{name} /models answered HTTP {r.status_code}")
    try:
        doc = r.json()
    except ValueError:
        raise GatewayError(f"{name} /models returned invalid JSON") from None
    rows = doc.get("data") if isinstance(doc, dict) else None
    if not isinstance(rows, list):
        raise GatewayError(f"{name} /models returned an unexpected shape")
    out: dict[str, CatalogModel] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        mid = row.get("id")
        if not isinstance(mid, str) or not MODEL_ID.fullmatch(mid):
            continue
        # null, [] or no list at all: the row isn't annotated, so it is kept. Only a list that names
        # endpoints, none of them chat, drops it.
        types = row.get("supported_endpoint_types")
        if isinstance(types, list) and types and not ("chat" in types or "openai" in types):
            continue
        # Some catalogs publish protocols instead. A Responses or Messages
        # route cannot take our Chat Completions payload. If both declarations
        # are present they must agree. Older bare model IDs remain supported.
        if "protocols" in row:
            protocols = row["protocols"]
            if not isinstance(protocols, list) or "chat" not in protocols:
                continue
        out[mid] = CatalogModel(
            model_id=mid,
            pricing=_parse_catalog_pricing(row),
            supports_low_effort=_supports_low_effort(row),
        )
    return out


def fetch_catalog(
    client: httpx.Client, *, provider: Provider = MODELGATEWAY, timeout_s: float = PROBE_TIMEOUT_S
) -> list[str]:
    """Fetch available OpenAI/chat-compatible model IDs from ``GET models``."""
    return sorted(fetch_catalog_details(client, provider=provider, timeout_s=timeout_s).keys())


def fetch_public_status(
    client: httpx.Client,
    *,
    provider: Provider = MODELGATEWAY,
    status_url: str | None = None,
    timeout_s: float = PROBE_TIMEOUT_S,
) -> dict[str, ModelHealth]:
    """Fetch the provider's public 24h health metrics (no API key required)."""
    name = provider.label
    target = status_url or provider.status_url
    if not target:
        raise GatewayError(f"{name} has no public status feed")
    url = require_gateway_url(target, provider)
    try:
        r = client.get(url, timeout=timeout_s, headers={})
    except httpx.HTTPError as exc:
        raise GatewayError(f"{name} public metrics unreachable ({type(exc).__name__})") from None
    if r.status_code != 200:
        raise GatewayError(f"{name} public metrics answered HTTP {r.status_code}")
    try:
        doc = r.json()
    except ValueError:
        raise GatewayError(f"{name} public metrics returned invalid JSON") from None
    return parse_public_status(doc)


def inspect_gateway_models(
    *,
    api_key: str | None = None,
    preferred: str | None = None,
    allow_fallback: bool = True,
    provider: Provider = MODELGATEWAY,
    base_url: str | None = None,
    status_url: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> tuple[list[RankedModel], bool, bool]:
    """Return ``(ranked_models, catalog_from_key, health_ok)``.

    When ``api_key`` is absent, falls back to the model names present in the public
    24h status feed so operators can still inspect recent model health without a key.
    """
    base = require_gateway_url(base_url or provider.base_url, provider)
    status = status_url or provider.status_url
    if status:
        require_gateway_url(status, provider)
    with make_client(api_key, provider=provider, base_url=base, transport=transport) as client:
        health: dict[str, ModelHealth] = {}
        health_ok = False
        if status:
            try:
                health = fetch_public_status(client, provider=provider, status_url=status)
                health_ok = True
            except GatewayError:
                health = {}

        catalog_from_key = False
        pricing_map: dict[str, ModelPricing] = {}
        if api_key:
            details = fetch_catalog_details(client, provider=provider)
            catalog = sorted(details.keys())
            pricing_map = {k: v.pricing for k, v in details.items() if v.pricing is not None}
            catalog_from_key = True
        else:
            if not health_ok:
                if not status:
                    raise GatewayError(provider.no_key())
                raise GatewayError(f"{provider.label} public metrics are unreachable and no API key is set")
            catalog = sorted(health.keys())

    ranked = rank_models(
        catalog,
        health,
        pricing_map=pricing_map,
        preferred=preferred,
        allow_fallback=allow_fallback,
    )
    return ranked, catalog_from_key, health_ok


# --- GatewayNarrator ---------------------------------------------------------------------------


def _extract_json_object(raw: str) -> dict[str, Any]:
    stripped = raw.strip()
    m = _FENCE.fullmatch(stripped)
    text = m.group(1).strip() if m else stripped
    doc = narrator._strict_json(text)
    if not isinstance(doc, dict):
        raise ValueError("not a JSON object")
    return doc


def _prompt_ignored(messages: list[dict[str, str]], doc: Any) -> bool:
    """True when the reply's ``usage`` says the model read far less than was sent.

    Counts only, never the words. A reply without a prompt-token count is never called ignored.
    """
    usage = doc.get("usage") if isinstance(doc, dict) else None
    if not isinstance(usage, dict):
        return False
    read = usage.get("prompt_tokens")
    if type(read) is not int or read < 0:
        return False
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if type(cached) is int and cached > read:  # a provider that leaves cached tokens out of the count
        read = cached
    sent = sum(len(m.get("content") or "") for m in messages)
    return read * IGNORED_PROMPT_CHARS_PER_TOKEN < sent


class GatewayNarrator:
    """OpenAI-compatible hosted narrator (one ``providers`` entry; ModelGateway by default) with
    live recent-model selection and failover."""

    def __init__(
        self,
        api_key: str | None,
        *,
        provider: Provider = MODELGATEWAY,
        model: str = "auto",
        allow_fallback: bool = True,
        base_url: str | None = None,
        status_url: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_attempts: int = MAX_FAILOVER_ATTEMPTS,
        cooldown_s: float = COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.entry = provider
        self.provider = provider.name  # what the page and Studio compare: "ollama", "none" or this
        self.label = provider.label
        self._base_url = require_gateway_url(base_url or provider.base_url, provider)
        status = status_url or provider.status_url
        self._status_url = require_gateway_url(status, provider) if status else None
        self._api_key = (api_key or "").strip() or None
        self._preferred = None if not model or model == "auto" else model
        self._allow_fallback = allow_fallback
        self._timeout_s = timeout_s
        self._max_attempts = max(1, max_attempts)
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._client = make_client(self._api_key, provider=provider, base_url=self._base_url, transport=transport)

        self._lock = threading.Lock()
        self._catalog: list[str] = []
        self._catalog_meta: dict[str, CatalogModel] = {}
        self._key_verified = False
        self._health: dict[str, ModelHealth] = {}
        self._catalog_until = 0.0
        self._state: narrator.State | None = None
        self._state_until = 0.0
        self._cooldowns: dict[str, float] = {}
        self._last_model: str | None = None
        self._last_attempted: str | None = None
        self._stats: dict[str, _ModelStats] = {}
        self._failovers = 0
        # per model, its last few results in this process: (when, answered, ms)
        self._recent: dict[str, deque[tuple[float, bool, int]]] = {}
        self._caption_recent: dict[str, deque[tuple[float, bool, int]]] = {}
        self._content_streak: dict[str, int] = {}  # per model, bad replies in a row (CONTENT_FAIL_LIMIT)
        self._attempts = threading.local()  # see ``attempt_log``

    @contextmanager
    def attempt_log(self) -> Iterator[list[dict[str, Any]]]:
        """Each model try made on this thread inside the block, as ``{"model", "code", "ms"}``
        (``code`` is ``ok`` or why the try failed), at most ``ATTEMPTS_LOGGED``: names and codes only."""
        tries: list[dict[str, Any]] = []
        before = getattr(self._attempts, "tries", None)
        self._attempts.tries = tries
        try:
            yield tries
        finally:
            self._attempts.tries = before

    def _log_attempt(self, model_id: str, code: str, ms: int) -> None:
        tries = getattr(self._attempts, "tries", None)
        if tries is not None and len(tries) < ATTEMPTS_LOGGED:
            tries.append({"model": model_id, "code": code, "ms": ms})

    @property
    def model(self) -> str:
        with self._lock:
            return self._last_model or self._preferred or "auto"

    @property
    def spec(self) -> str:
        return self._preferred or "auto"

    def close(self) -> None:
        self._client.close()

    def timeout_s(self) -> float:
        return self._timeout_s

    def _pricing_map_locked(self) -> dict[str, ModelPricing]:
        return {k: v.pricing for k, v in self._catalog_meta.items() if v.pricing is not None}

    def _fetch_health(self) -> dict[str, ModelHealth]:
        """The provider's public 24h health feed, or {} when it has none or the feed can't be read."""
        if self._status_url is None:
            return {}
        try:
            return fetch_public_status(self._client, provider=self.entry, status_url=self._status_url)
        except GatewayError:
            return {}

    def _refresh_catalog_locked(self, *, fresh: bool) -> bool:
        now = self._clock()
        if not fresh and self._catalog and now < self._catalog_until:
            return True
        if not self._api_key:
            return False
        try:
            details = fetch_catalog_details(self._client, provider=self.entry)
        except GatewayError:
            return False
        health = self._fetch_health()
        self._catalog_meta = details
        self._catalog = sorted(details.keys())
        self._key_verified = True
        self._health = health
        self._catalog_until = self._clock() + CATALOG_TTL_S
        return True

    def ranked_models(self, *, fresh: bool = False) -> list[RankedModel]:
        with self._lock:
            if not self._refresh_catalog_locked(fresh=fresh):
                return []
            return rank_models(
                self._catalog,
                self._health,
                pricing_map=self._pricing_map_locked(),
                cooldowns=self._cooldowns,
                now_mono=self._clock(),
                preferred=self._preferred,
                allow_fallback=self._allow_fallback,
            )

    def _runnable_candidates(self, *, fresh: bool = False) -> list[str]:
        return [r.model_id for r in self.ranked_models(fresh=fresh) if r.runnable]

    def _cooldown_fallback_candidates(self) -> list[str]:
        ranked = self.ranked_models(fresh=False)
        cooled = [r.model_id for r in ranked if r.state == "cooldown"]
        with self._lock:
            cooled.sort(key=lambda mid: self._cooldowns.get(mid, 0.0))
        return cooled

    def check(self) -> None:
        """Raise ``GatewayError`` if key is missing, gateway is unreachable, or no recent models can run."""
        require_gateway_url(self._base_url, self.entry)
        if not self._api_key:
            raise GatewayError(self.entry.no_key())
        details = fetch_catalog_details(self._client, provider=self.entry)
        health = self._fetch_health()
        with self._lock:
            self._catalog_meta = details
            self._catalog = sorted(details.keys())
            self._key_verified = True
            self._health = health
            self._catalog_until = self._clock() + CATALOG_TTL_S
            ranked = rank_models(
                self._catalog,
                self._health,
                pricing_map=self._pricing_map_locked(),
                cooldowns=self._cooldowns,
                now_mono=self._clock(),
                preferred=self._preferred,
                allow_fallback=self._allow_fallback,
            )
        if not any(r.runnable for r in ranked):
            if self._preferred:
                raise GatewayError(f"{self.label} has no runnable model for {self._preferred!r}")
            raise GatewayError(f"{self.label} has no healthy recent models available")

    def state(self, *, fresh: bool = False) -> narrator.State:
        with self._lock:
            now = self._clock()
            if not fresh and self._state is not None and now < self._state_until:
                return self._state
        st = self._probe(fresh=fresh)
        with self._lock:
            self._state = st
            self._state_until = self._clock() + narrator.STATE_TTL_S
        return st

    def _probe(self, *, fresh: bool) -> narrator.State:
        if not self._api_key:
            return narrator.State("no_key")
        with self._lock:
            ok = self._refresh_catalog_locked(fresh=fresh)
            if not ok:
                return narrator.State("off")
            ranked = rank_models(
                self._catalog,
                self._health,
                pricing_map=self._pricing_map_locked(),
                cooldowns=self._cooldowns,
                now_mono=self._clock(),
                preferred=self._preferred,
                allow_fallback=self._allow_fallback,
            )
        if any(r.runnable for r in ranked):
            return narrator.State(None, cpu=False, loaded=True)
        if any(r.state == "cooldown" for r in ranked):
            return narrator.State("timeout", cpu=False, loaded=True)
        return narrator.State("missing")

    def cooldown_wait_s(self) -> float:
        """Seconds until a model benched after a failure can run again; 0 when one can run now.

        Re-probes rather than trusting a cached "every model is cooling down" state.
        """
        if self.state().ok:
            return 0.0
        with self._lock:
            self._state = None
            self._state_until = 0.0
        if self.state().problem != "timeout":
            return 0.0
        with self._lock:
            now = self._clock()
            ends = [t for t in self._cooldowns.values() if t > now]
        return max(0.0, min(ends) - now) if ends else 0.0

    def note_timeout(self) -> None:
        with self._lock:
            if self._last_attempted:
                self._cooldowns[self._last_attempted] = self._clock() + self._timeout_cooldown_s()
            self._state = None
            self._state_until = 0.0

    def preload(self) -> bool:
        return self.state(fresh=True).ok

    def _record_ok(self, model_id: str, ms: int, *, step: str = "") -> None:
        with self._lock:
            st = self._stats.setdefault(model_id, _ModelStats())
            st.ok += 1
            st.latencies_ms.append(ms)
            self._last_model = model_id
            self._content_streak.pop(model_id, None)
            self._observe_locked(model_id, True, ms, step=step)

    def _observe_locked(self, model_id: str, ok: bool, ms: int, *, step: str = "") -> None:
        # Writing a short caption does not measure query accuracy. An outage affects both.
        recent = self._caption_recent if step == "caption" else self._recent
        for history in (recent,) if ok else (self._recent, self._caption_recent):
            history.setdefault(model_id, deque(maxlen=OBSERVED_KEEP)).append((self._clock(), ok, ms))

    def _interactive_order(self, candidates: list[str], *, step: str = "") -> list[str]:
        """The order to try models in for a person waiting on an ask, from what this process has
        seen in the last ``OBSERVED_TTL_S``: models whose last call answered come first, fastest
        (median of their recent answers) first. For untried pins, avoid degraded routes and
        prefer the measured order for this reader, breaking ties by provider rank. Recent
        failures come last, oldest first. Batch callers (``suggest_window``) keep the provider's ranking."""
        mode = {"read": "classic", "caption": "caption", "agent": "agent"}.get(step, "")
        order = _ASK_ORDER.get(mode, {}) if self.entry == MODELGATEWAY else {}
        with self._lock:
            now = self._clock()
            keys: dict[str, tuple[int, float]] = {}
            recent = self._caption_recent if step == "caption" else self._recent
            for mid in candidates:
                seen = [r for r in recent.get(mid, ()) if now - r[0] <= OBSERVED_TTL_S]
                if not seen:
                    keys[mid] = _initial_rank(mid, self._health.get(mid), order)
                elif seen[-1][1]:
                    oks = sorted(ms for _, ok, ms in seen if ok)
                    keys[mid] = (0, float(oks[len(oks) // 2]))
                else:
                    keys[mid] = (3, seen[-1][0])
        ranked = {mid: i for i, mid in enumerate(candidates)}
        return sorted(candidates, key=lambda mid: (*keys[mid], ranked[mid]))

    def _timeout_cooldown_s(self) -> float:
        """A slow reply benches a model briefly; an error response benches it for the full cooldown."""
        return min(self._cooldown_s, TIMEOUT_COOLDOWN_S)

    def _record_fail(
        self, model_id: str, code: str, *, cooldown: bool, cooldown_s: float | None = None, ms: int = 0,
        observe: bool = True,
    ) -> None:
        with self._lock:
            st = self._stats.setdefault(model_id, _ModelStats())
            st.failed[code] += 1
            if code in CONTENT_FAILS:
                streak = self._content_streak.get(model_id, 0) + 1
                self._content_streak[model_id] = streak
                if streak >= CONTENT_FAIL_LIMIT:  # it keeps breaking the format: treat it as failing
                    self._content_streak.pop(model_id, None)
                    cooldown, cooldown_s = True, None
                    if observe:
                        self._observe_locked(model_id, False, ms)
            elif observe:  # one bad reply says nothing about whether the model is up
                self._observe_locked(model_id, False, ms)
            if cooldown:
                dur = self._cooldown_s if cooldown_s is None else cooldown_s
                self._cooldowns[model_id] = self._clock() + dur
                self._state = None
                self._state_until = 0.0

    def _record_usage(self, model_id: str, doc: Any) -> None:
        """Add a reply's ``usage`` token counts to the model's stats; a reply without them adds nothing."""
        usage = doc.get("usage") if isinstance(doc, dict) else None
        if not isinstance(usage, dict):
            return
        counts = [usage.get(k) for k in ("prompt_tokens", "completion_tokens")]
        counts = [n if type(n) is int and n >= 0 else None for n in counts]
        if counts == [None, None]:
            return
        with self._lock:
            st = self._stats.setdefault(model_id, _ModelStats())
            st.billed += 1
            st.prompt_tokens += counts[0] or 0
            st.completion_tokens += counts[1] or 0

    def stats_summary(self) -> dict[str, Any]:
        """Per model: ok, failed codes, latencies, reported tokens and their cost at catalog prices.

        ``usd`` is None when the model has no catalog price or no reply reported tokens.
        """
        with self._lock:
            models = {}
            for mid, st in self._stats.items():
                meta = self._catalog_meta.get(mid)
                price = meta.pricing if meta is not None else None
                usd = None
                if price is not None and st.billed:
                    usd = (st.prompt_tokens * price.prompt_per_m + st.completion_tokens * price.completion_per_m) / 1e6
                models[mid] = {
                    "ok": st.ok,
                    "failed": dict(st.failed),
                    "latencies_ms": list(st.latencies_ms),
                    "billed": st.billed,
                    "prompt_tokens": st.prompt_tokens,
                    "completion_tokens": st.completion_tokens,
                    "usd": usd,
                }
            return {"models": models, "failovers": self._failovers}

    def _complete_stoppable(
        self, stop: threading.Event | None, model_id: str, messages: list[dict[str, str]],
        *, deadline: float | None, **kw: Any,
    ) -> tuple[str, int]:
        """Bound the interactive wait, including a response that keeps making small reads.

        HTTP timeouts limit individual operations. ``deadline`` ends this try's wait: its slice, or
        the step's deadline when that comes first. Stop or timeout discards the result. The worker
        still records any reported usage, so it is left to finish (it ends when the provider's reply
        does, or a read stalls past the slice). Batch suggestions keep their synchronous transport.
        """
        if deadline is None:
            return self._complete_once(model_id, messages, **kw)
        box: dict[str, Any] = {}
        done = threading.Event()

        def work() -> None:
            try:
                if stop is not None and stop.is_set():
                    raise narrator.Stopped
                if self._clock() >= deadline:
                    raise narrator.StepTimeout
                box["value"] = self._complete_once(model_id, messages, **kw)
            except BaseException as exc:  # handed to the waiting thread, or dropped with a stopped call
                box["error"] = exc
            finally:
                done.set()

        threading.Thread(target=work, name="gateway-call", daemon=True).start()
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise narrator.StepTimeout
            if done.is_set():
                break
            if stop is not None and stop.is_set():
                raise narrator.Stopped
            done.wait(min(STOP_POLL_S, remaining) if stop is not None else remaining)
        if "error" in box:
            raise box["error"]
        if stop is not None and stop.is_set():
            raise narrator.Stopped
        return box["value"]

    def _complete_once(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        json_mode: bool,
        timeout_s: float,
    ) -> tuple[str, int]:
        body: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        with self._lock:
            meta = self._catalog_meta.get(model_id)
            key_verified = self._key_verified
        if meta is not None and meta.supports_low_effort:
            body["reasoning_effort"] = "low"
        started = self._clock()
        try:
            r = self._client.post("chat/completions", json=body, timeout=httpx.Timeout(timeout_s))
        except httpx.TimeoutException:
            raise narrator.StepTimeout from None
        except httpx.HTTPError as exc:
            raise GatewayError(f"{self.label} request failed ({type(exc).__name__})") from None
        ms = round((self._clock() - started) * 1000)
        if r.status_code in (401, 402, 403):
            if key_verified:
                raise narrator.StepFailed(f"http_{r.status_code}")
            raise GatewayError(f"{self.label} rejected the API key (HTTP {r.status_code})")
        if r.status_code != 200:
            raise narrator.StepFailed(f"http_{r.status_code}")
        try:
            doc = r.json()
        except ValueError:
            raise narrator.StepFailed("bad_response") from None
        self._record_usage(model_id, doc)  # a reply that fails below was still billed
        try:
            choices = doc["choices"]
            content = choices[0]["message"]["content"]
            finish = choices[0].get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise narrator.StepFailed("bad_response") from None
        if not isinstance(content, str) or not content.strip():
            raise narrator.StepFailed("empty")
        if json_mode and _prompt_ignored(messages, doc):
            try:
                _extract_json_object(content)
            except ValueError:
                raise narrator.StepFailed("ignored_prompt") from None
        if json_mode and finish == "length":
            # stopped at max_tokens: unparsable JSON here is a cut-off reply, not a model that can't write JSON
            try:
                _extract_json_object(content)
            except ValueError:
                raise narrator.StepFailed("cut_off") from None
        return content, ms

    def _run_with_failover(
        self,
        messages: list[dict[str, str]],
        *,
        step: str,
        max_tokens: int,
        json_mode: bool,
        stop: threading.Event | None,
        timeout_s: float | None,
        interactive: bool = True,
    ) -> tuple[str, dict[str, Any] | None]:
        if not self._api_key:
            raise GatewayError(self.entry.no_key())
        if stop is not None and stop.is_set():
            log.info("%s stopped ms=0", step)
            raise narrator.Stopped

        limit = timeout_s if timeout_s is not None else self._timeout_s
        deadline = self._clock() + limit
        candidates = self._runnable_candidates(fresh=False)
        if not candidates:
            candidates = self._runnable_candidates(fresh=True)
        if not candidates:
            candidates = self._cooldown_fallback_candidates()
        if not candidates:
            raise GatewayError(f"No healthy recent {self.label} models are available")
        if interactive and self._preferred is None:
            candidates = self._interactive_order(candidates, step=step)

        attempt_limit = 1 if not self._allow_fallback else min(self._max_attempts, len(candidates))
        tried = 0
        all_timeouts = True
        all_auth_errors = True
        last_code = "failed"
        last_gateway_err: GatewayError | None = None

        attempts = candidates[:attempt_limit]
        while tried < len(attempts):
            cand = attempts[tried]
            if stop is not None and stop.is_set():
                log.info("%s stopped", step)
                raise narrator.Stopped
            remaining = min(limit, deadline - self._clock())
            if remaining <= 0:
                raise narrator.StepTimeout
            with self._lock:
                self._last_attempted = cand
            if tried > 0 and cand != attempts[tried - 1]:
                with self._lock:
                    self._failovers += 1
            tried += 1
            # Reserve time for backup candidates when multiple candidates are available.
            slice_s = (
                max(INTERACTIVE_SLICE_S, min(INTERACTIVE_SLICE_MAX_S, limit / MAX_FAILOVER_ATTEMPTS))
                if interactive
                else max(8.0, limit * 0.6)
            )
            attempt_timeout = (
                min(remaining, slice_s)
                if (attempt_limit > 1 and tried < attempt_limit)
                else remaining
            )
            started = self._clock()
            # The slice reaches httpx only as a per-read timeout, so a model that trickles bytes would
            # hold the whole step and its backups would never run: the wait for each try ends at its
            # own slice too, not only at the step's deadline.
            try_deadline = min(deadline, started + attempt_timeout) if interactive or stop is not None else None
            # A longer Classic response buffer fixes truncation on Flash. Choose
            # per attempt so backup models keep their own cap on the same ask.
            tokens = max_tokens
            if step == "read" and self.entry == MODELGATEWAY:
                tokens = _READ_TOKENS.get(_norm_id(cand), max_tokens)
            elif step == "caption" and self.entry == MODELGATEWAY:
                tokens = _CAPTION_TOKENS.get(_norm_id(cand), max_tokens)
            try:
                content, ms = self._complete_stoppable(
                    stop,
                    cand,
                    messages,
                    deadline=try_deadline,
                    max_tokens=tokens,
                    json_mode=json_mode,
                    timeout_s=attempt_timeout,
                )
                if step == "caption" and len(content) > narrator.CAPTION_CHARS:
                    raise narrator.StepFailed("too_long")
                parsed: dict[str, Any] | None = None
                if json_mode:
                    try:
                        parsed = _extract_json_object(content)
                    except ValueError:
                        raise narrator.StepFailed("bad_json") from None
            except narrator.Stopped:
                # the person stopped: this says nothing about the model, so nothing is recorded against it
                ms = round((self._clock() - started) * 1000)
                self._log_attempt(cand, "stopped", ms)
                log.info("%s model=%s code=stopped ms=%d", step, cand, ms)
                raise
            except narrator.StepTimeout:
                ms = round((self._clock() - started) * 1000)
                all_auth_errors = False
                fair = not interactive or attempt_timeout >= OBSERVED_TIMEOUT_MIN_S
                self._record_fail(
                    cand, "timeout", cooldown=fair, cooldown_s=self._timeout_cooldown_s(), ms=ms, observe=fair
                )
                self._log_attempt(cand, "timeout", ms)
                log.info("%s model=%s code=timeout ms=%d", step, cand, ms)
                last_code = "timeout"
                continue
            except GatewayError as exc:
                ms = round((self._clock() - started) * 1000)
                if "HTTP 401" in str(exc) or "HTTP 403" in str(exc):
                    self._record_fail(cand, "auth", cooldown=False)
                    self._log_attempt(cand, "auth", ms)
                    log.info("%s model=%s code=auth ms=%d", step, cand, ms)
                    raise
                all_timeouts = False
                all_auth_errors = False
                self._record_fail(cand, "unreachable", cooldown=True, ms=ms)
                self._log_attempt(cand, "unreachable", ms)
                log.info("%s model=%s code=unreachable ms=%d", step, cand, ms)
                last_code = "unreachable"
                last_gateway_err = exc
                continue
            except narrator.StepFailed as exc:
                ms = round((self._clock() - started) * 1000)
                all_timeouts = False
                if exc.code not in ("http_401", "http_403"):
                    all_auth_errors = False
                # With only one candidate, a blank completion has no alternative to
                # fail over to. Retry once within the original read deadline. Keep
                # malformed JSON strict and leave probes and agent calls alone.
                if (
                    step == "read" and exc.code == "empty" and tried == attempt_limit == 1
                    and self._max_attempts > 1 and deadline - self._clock() >= 1.0
                ):
                    self._record_fail(cand, "empty", cooldown=False, ms=ms)
                    self._log_attempt(cand, "empty", ms)
                    log.info("%s model=%s code=empty retry=1 ms=%d", step, cand, ms)
                    attempts.append(cand)
                    continue
                # a bad reply (unparsable JSON, an over-long caption) says nothing about whether the
                # model is up: the next ask tries it again instead of benching it for a minute
                self._record_fail(
                    cand,
                    exc.code,
                    cooldown=exc.code not in CONTENT_FAILS,
                    cooldown_s=IGNORED_PROMPT_COOLDOWN_S if exc.code == "ignored_prompt" else None,
                    ms=ms,
                )
                self._log_attempt(cand, exc.code, ms)
                log.info("%s model=%s code=%s ms=%d", step, cand, exc.code, ms)
                last_code = exc.code
                continue

            self._record_ok(cand, ms, step=step)
            self._log_attempt(cand, "ok", ms)
            log.info("%s model=%s code=ok ms=%d", step, cand, ms)
            return content, parsed

        if tried > 0 and all_timeouts:
            raise narrator.StepTimeout
        if tried > 0 and all_auth_errors:
            raise GatewayError(f"{self.label} rejected all attempted models ({last_code})")
        if last_code == "bad_json":
            raise narrator.StepFailed("bad_json")
        if last_gateway_err is not None and last_code == "unreachable":
            raise last_gateway_err
        raise narrator.StepFailed(last_code)

    def interpret(
        self,
        question: str,
        *,
        schema: dict[str, Any],
        previous: dict[str, Any] | None,
        previous_rows: list[str],
        scheme: Any = None,
        stop: threading.Event | None = None,
        timeout_s: float | None = None,
        raw_only: bool = False,
    ) -> dict[str, Any]:
        """Interpret a question before query.check. Provider probes measure the unassisted reply."""
        messages = [
            {"role": "system", "content": narrator.read_system(schema, scheme) + _GATEWAY_READ_ADDENDUM},
            {"role": "user", "content": narrator.read_user(question, previous, previous_rows)},
        ]
        _, parsed = self._run_with_failover(
            messages,
            step="read",
            max_tokens=narrator.READ_PREDICT,
            json_mode=True,
            stop=stop,
            timeout_s=timeout_s,
        )
        assert parsed is not None
        if raw_only:
            return parsed
        # A free-form provider has no schema-constrained decoder. Reconcile explicit
        # constraints here so page asks and the standalone evaluator use the same read.
        from .ask.keywords import reconcile_model

        return reconcile_model(question, parsed, schema=schema, scheme=scheme, previous=previous)

    def summarize(
        self,
        *,
        chips_in_words: str,
        facts: Mapping[str, str],
        not_sure: Mapping[str, list[str]],
        cause_note: str | None,
        evidence: list[str],
        asks_cause: bool = False,
        cites: int = 0,
        stop: threading.Event | None = None,
        timeout_s: float | None = None,
    ) -> str | None:
        """Step 2: write a checked caption, or None (keep template line)."""
        messages = [
            {"role": "system", "content": narrator.CAPTION_SYSTEM},
            {"role": "user", "content": narrator.caption_user(chips_in_words, facts, not_sure, cause_note, evidence)},
        ]
        try:
            text, _ = self._run_with_failover(
                messages,
                step="caption",
                max_tokens=narrator.CAPTION_PREDICT,
                json_mode=False,
                stop=stop,
                timeout_s=timeout_s,
            )
        except narrator.StepFailed:
            return None
        problem = narrator.check_caption(text, facts=facts, cause_note=cause_note, cites=cites)
        if problem is None and (len(narrator.sentences(text)) != 1 or re.search(r"(\*\*|\x60|__|\n|^#)", text)):
            problem = "format"
        if problem is not None:
            log.info("caption refused code=%s", problem)
            return None
        return narrator.finish(text, facts=facts, not_sure=not_sure, cause_note=cause_note, asks_cause=asks_cause)

    def suggest_window(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Teacher step: classify one 2-minute chat window into strict JSON and return ``(doc, model_id)``."""
        out_messages: list[dict[str, str]] = []
        appended = False
        for m in messages:
            if not appended and m.get("role") == "system":
                out_messages.append({"role": "system", "content": m["content"] + _GATEWAY_SUGGEST_ADDENDUM})
                appended = True
            else:
                out_messages.append(dict(m))
        _, parsed = self._run_with_failover(
            out_messages,
            step="suggest",
            max_tokens=512,
            json_mode=True,
            stop=None,
            timeout_s=timeout_s,
            interactive=False,  # a batch: no person waits, so it keeps the provider's ranking
        )
        assert parsed is not None
        return parsed, self.model

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        step: str = "agent",
        max_tokens: int = 700,
        stop: threading.Event | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Run one multi-turn JSON-object chat step with live model failover."""
        _, parsed = self._run_with_failover(
            messages,
            step=step,
            max_tokens=max_tokens,
            json_mode=True,
            stop=stop,
            timeout_s=timeout_s,
        )
        assert parsed is not None
        return parsed


# --- Live made-up 1-question probe -------------------------------------------------------------


def probe_recent_models(
    *,
    api_key: str | None,
    scheme: Scheme,
    questions_path: Path,
    now: datetime | None = None,
    limit: int = 3,
    timeout_s: float = PROBE_CALL_TIMEOUT_S,
    provider: Provider = MODELGATEWAY,
    base_url: str | None = None,
    status_url: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> list[ProbeResult]:
    """Run a 1-question made-up BrainChat JSON-schema check against the top ``limit`` recent models."""
    from .ask import evaluate as eval_mod
    from .ask import query as q_mod

    if not api_key:
        raise GatewayError(provider.no_key())
    entries = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    sample = entries[14] if len(entries) > 14 else entries[0]
    question = sample["q"]
    expect = sample["expect"]
    ts = now if now is not None else datetime.now(timezone.utc)

    ranked, _, _ = inspect_gateway_models(
        api_key=api_key,
        provider=provider,
        base_url=base_url,
        status_url=status_url,
        transport=transport,
    )
    targets = [r for r in ranked if r.runnable][: max(1, limit)]
    results: list[ProbeResult] = []
    if not targets:
        return results

    with tempfile.TemporaryDirectory(prefix="chatbrain-gw-probe-") as tmp:
        folder = Path(tmp)
        export_file = folder / "probe.json"
        export_file.write_bytes(fake.make_export(3, 12, 16, ts, channels=3))
        with Store(folder / "cb.db") as store:
            ingest.import_export(store, export_file, folder / "imported", ts)
            held = q_mod.held(store)
            schema = q_mod.schema(store, scheme, held)

    for item in targets:
        health_status = item.health.status if item.health is not None else "unknown"
        nr = GatewayNarrator(
            api_key,
            provider=provider,
            model=item.model_id,
            allow_fallback=False,
            base_url=base_url,
            status_url=status_url,
            transport=transport,
            timeout_s=timeout_s,
            max_attempts=1,
        )
        started = time.monotonic()
        try:
            raw = nr.interpret(question, schema=schema, previous=None, previous_rows=[], scheme=scheme, raw_only=True)
        except narrator.StepTimeout:
            ms = round((time.monotonic() - started) * 1000)
            results.append(ProbeResult(item.model_id, "timeout", False, False, False, ms, health_status))
            continue
        except narrator.StepFailed as exc:
            ms = round((time.monotonic() - started) * 1000)
            results.append(ProbeResult(item.model_id, exc.code, False, False, False, ms, health_status))
            continue
        except GatewayError as exc:
            ms = round((time.monotonic() - started) * 1000)
            results.append(ProbeResult(item.model_id, "error", False, False, False, ms, health_status, str(exc)))
            continue
        finally:
            nr.close()

        ms = round((time.monotonic() - started) * 1000)
        checked = q_mod.check(raw, scheme, held, question=question)
        if "unusable" in checked.codes:
            results.append(ProbeResult(item.model_id, "unusable", False, False, False, ms, health_status))
            continue
        q = checked.query
        exact_intent = q["intent"] == expect["intent"]
        exact_filters = exact_intent and eval_mod.same(q, expect) == []
        if exact_filters:
            status = "ok"
        elif exact_intent:
            status = "wrong_filters"
        else:
            status = "wrong_intent"
        results.append(ProbeResult(item.model_id, status, exact_intent, exact_intent, exact_filters, ms, health_status))
    return results
