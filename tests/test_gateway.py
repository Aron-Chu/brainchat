"""Offline tests for ModelGateway recent-model selection, live health ranking, failover, and CLI wiring.

All network calls use ``httpx.MockTransport`` and all data uses ``tmp_path`` made-up
``fakechan01..03`` exports. Never touches real data or live endpoints.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from chatbrain import ask as ask_mod
from chatbrain import cli, fake, gateway, ingest, narrator, paths
from chatbrain import scheme as scheme_module
from chatbrain.ask import model as ask_model
from chatbrain.ask import query as q_mod
from chatbrain.page import app as page_app
from chatbrain.store import Store

NOW = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
SECRET_KEY = "sk-secret-test-token-987654321"
API_KEY_ENV = "MODELGATEWAY_API_KEY"


def _status_payload(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [{"model_name": name, **entry} for name, entry in models.items()]
    return {"data": {"windows": {"24h": {"models": rows}}}}


def _health_entry(
    *,
    requests: int = 120,
    success_rate: float = 99.5,
    latency_ms: float = 850.0,
    tps: float = 95.0,
    recent_err: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, Any]:
    return {
        "request_count": requests,
        "success_rate": success_rate,
        "avg_latency_ms": latency_ms,
        "avg_tps": tps,
        "recent_error_rates": list(recent_err),
    }


def _chat_completion(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def _models_response(
    ids: list[str],
    *,
    pricing: dict[str, tuple[float, float, float | None]] | None = None,
    low_effort: set[str] | None = None,
) -> httpx.Response:
    rows = []
    for mid in ids:
        row: dict[str, Any] = {"id": mid, "supported_endpoint_types": ["openai", "chat"]}
        if pricing and mid in pricing:
            pin, pout, pcch = pricing[mid]
            pr: dict[str, str] = {"prompt": str(pin / 1_000_000.0), "completion": str(pout / 1_000_000.0)}
            if pcch is not None:
                pr["input_cache_read"] = str(pcch / 1_000_000.0)
            row["pricing"] = pr
        if low_effort and mid in low_effort:
            row["reasoning"] = True
            row["reasoning_options"] = [{"type": "effort", "values": ["none", "low", "medium", "high"]}]
        rows.append(row)
    return httpx.Response(200, json={"data": rows})


def _valid_query_json(**overrides: Any) -> str:
    q = q_mod.blank()
    q["intent"] = "list_moments"
    q.update(overrides)
    return json.dumps(q)


# --- 1. Recent vs legacy / heavy / superseded filtering --------------------------------------------


def test_classify_and_filter_recent_vs_legacy_heavy_superseded() -> None:
    catalog = [
        "gpt-6.2-sol",
        "gpt-6-sol",
        "gemini-3.8-flash",
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "claude-sonnet-5",
        "deepseek-v4-chat",
        "qwen3-32b",
        # Legacy
        "gpt-4o",
        "gpt-5-mini",
        "claude-3-5-sonnet",
        "claude-sonnet-4",
        "gemini-2.5-flash",
        "deepseek-v3",
        "qwen2.5-7b",
        "llama-3.1-8b",
        # Heavy
        "claude-opus-5-5",
        "gpt-6-fable",
        "gemini-4-astra",
        "qwen3-120b",
        "deepseek-r1",
        "o3-mini",
    ]
    ranked = gateway.rank_models(catalog, {})
    by_id = {r.model_id: r for r in ranked}

    for recent in ("gpt-6.2-sol", "gemini-3.8-flash", "claude-haiku-5-5", "claude-sonnet-5-5", "deepseek-v4-chat", "qwen3-32b"):
        assert by_id[recent].runnable, f"{recent} should be runnable"
    # claude-haiku-5-5 left the live catalog (6 Dec 2026): no longer tier 1, still a recent model
    assert by_id["claude-haiku-5-5"].tier == 2 and by_id["claude-haiku-5-5"].reason == "recent"
    assert by_id["claude-sonnet-5-5"].tier == 1

    for legacy in ("gpt-4o", "gpt-5-mini", "claude-3-5-sonnet", "claude-sonnet-4", "gemini-2.5-flash", "deepseek-v3", "qwen2.5-7b", "llama-3.1-8b"):
        assert not by_id[legacy].runnable
        assert by_id[legacy].reason == "legacy"

    for heavy in ("claude-opus-5-5", "gpt-6-fable", "gemini-4-astra", "qwen3-120b", "deepseek-r1", "o3-mini"):
        assert not by_id[heavy].runnable
        assert by_id[heavy].reason == "heavy"

    assert not by_id["gpt-6-sol"].runnable
    assert by_id["gpt-6-sol"].reason == "superseded"
    assert not by_id["claude-sonnet-5"].runnable
    assert by_id["claude-sonnet-5"].reason == "superseded"


# --- 2. Live health ranking + public metrics outage fallback ---------------------------------------


def test_live_health_ranking_and_metrics_outage_fallback() -> None:
    doc = _status_payload(
        {
            "gpt-6.2-sol": _health_entry(success_rate=99.8, latency_ms=1400.0, recent_err=(0.0, 0.0, 0.0)),
            "gemini-3.8-flash": _health_entry(success_rate=99.9, latency_ms=650.0, recent_err=(0.0, 0.0, 0.0)),
            "claude-haiku-5-5": _health_entry(success_rate=80.0, latency_ms=500.0, recent_err=(0.0, 30.0, 10.0)),
            "deepseek-v4-chat": _health_entry(success_rate=40.0, latency_ms=400.0, recent_err=(60.0, 70.0, 80.0)),
        }
    )
    health = gateway.parse_public_status(doc)
    assert health["gemini-3.8-flash"].status == "healthy"
    assert health["gemini-3.8-flash"].green_bars == 3
    assert health["claude-haiku-5-5"].status == "degraded"
    assert health["deepseek-v4-chat"].status == "down"

    ranked = gateway.rank_models(list(health.keys()), health)
    runnable = [r for r in ranked if r.runnable]
    # the measured order (gpt-6.2-sol first) outranks gemini's faster public latency among healthy models
    assert [r.model_id for r in runnable] == ["gpt-6.2-sol", "gemini-3.8-flash", "claude-haiku-5-5"]
    assert runnable[0].state == "selected"
    assert runnable[2].state == "degraded"
    by_id = {r.model_id: r for r in ranked}
    assert not by_id["deepseek-v4-chat"].runnable
    assert by_id["deepseek-v4-chat"].state == "down"

    # Public metrics outage -> falls back to /v1/models + static Tier 1 ordering
    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(503, text="metrics down")
        if req.url.path.endswith("/models"):
            return _models_response(["gpt-4o", "gpt-6.2-sol", "gemini-3.8-flash"])
        return httpx.Response(404)

    ranked2, from_key, health_ok = gateway.inspect_gateway_models(
        api_key=SECRET_KEY,
        transport=httpx.MockTransport(handler),
    )
    assert from_key is True
    assert health_ok is False
    assert [r.model_id for r in ranked2 if r.runnable] == ["gpt-6.2-sol", "gemini-3.8-flash"]


# --- 3. Automatic failover, cooldowns, fenced JSON, 401 fail-fast, --no-fallback, Stopped ----------


def test_failover_cooldown_fenced_json_and_controls() -> None:
    calls: list[str] = []
    now_t = [100.0]

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json=_status_payload(
                    {
                        "gemini-3.8-flash": _health_entry(latency_ms=500.0),
                        "gpt-6.2-sol": _health_entry(latency_ms=800.0),
                        "claude-haiku-5-5": _health_entry(latency_ms=900.0),
                    }
                ),
            )
        if req.url.path.endswith("/models"):
            return _models_response(["gemini-3.8-flash", "gpt-6.2-sol", "claude-haiku-5-5"])
        if req.url.path.endswith("/chat/completions"):
            body = json.loads(req.content.decode("utf-8"))
            mid = body["model"]
            calls.append(mid)
            if mid == "gpt-6.2-sol":
                return httpx.Response(503, json={"error": "overloaded"})
            if mid == "gemini-3.8-flash":
                return _chat_completion(f"```json\n{_valid_query_json()}\n```")
        return httpx.Response(404)

    nr = gateway.GatewayNarrator(
        SECRET_KEY,
        model="auto",
        transport=httpx.MockTransport(handler),
        cooldown_s=60.0,
        clock=lambda: now_t[0],
    )
    try:
        scheme = scheme_module.load()
        schema = {"channels": ["fakechan01"], "emotes": []}
        res1 = nr.interpret("show moments", schema=schema, previous=None, previous_rows=[], scheme=scheme)
        assert res1["intent"] == "list_moments"
        assert calls == ["gpt-6.2-sol", "gemini-3.8-flash"]
        assert nr.model == "gemini-3.8-flash"
        assert nr.stats_summary()["failovers"] == 1

        # Second call during cooldown skips gpt-6.2-sol directly!
        calls.clear()
        now_t[0] += 10.0
        res2 = nr.interpret("show moments", schema=schema, previous=None, previous_rows=[], scheme=scheme)
        assert res2["intent"] == "list_moments"
        assert calls == ["gemini-3.8-flash"]

        # Stopped event aborts immediately before HTTP
        calls.clear()
        stop = threading.Event()
        stop.set()
        with pytest.raises(narrator.Stopped):
            nr.interpret("show moments", schema=schema, previous=None, previous_rows=[], scheme=scheme, stop=stop)
        assert calls == []
    finally:
        nr.close()


def test_failover_on_429_timeout_bad_json_and_401_fail_fast_and_no_fallback() -> None:
    # 429 + timeout + bad_json -> failover chain
    attempts: list[str] = []

    def chain_handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json=_status_payload(
                    {
                        "gemini-3.8-flash": _health_entry(latency_ms=400.0),
                        "gpt-6.2-sol": _health_entry(latency_ms=600.0),
                        "claude-haiku-5-5": _health_entry(latency_ms=800.0),
                    }
                ),
            )
        if req.url.path.endswith("/models"):
            return _models_response(["gemini-3.8-flash", "gpt-6.2-sol", "claude-haiku-5-5"])
        body = json.loads(req.content.decode("utf-8"))
        mid = body["model"]
        attempts.append(mid)
        if mid == "gpt-6.2-sol":
            return httpx.Response(429, json={"error": "rate limit"})
        if mid == "gemini-3.8-flash":
            raise httpx.ReadTimeout("timed out")
        return _chat_completion(_valid_query_json())

    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(chain_handler))
    try:
        out = nr.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
        assert out["intent"] == "list_moments"
        assert attempts == ["gpt-6.2-sol", "gemini-3.8-flash", "claude-haiku-5-5"]
    finally:
        nr.close()

    # 401 on /v1/models fails fast without calling /chat/completions
    bad_key_chat_calls: list[str] = []

    def bad_key_handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(200, json=_status_payload({"gpt-6.1-terra": _health_entry()}))
        if req.url.path.endswith("/models"):
            return httpx.Response(401, json={"error": "invalid api key"})
        bad_key_chat_calls.append(req.url.path)
        return httpx.Response(200)

    nr_bad = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(bad_key_handler))
    try:
        with pytest.raises(gateway.GatewayError, match="401"):
            nr_bad.check()
        assert bad_key_chat_calls == []
    finally:
        nr_bad.close()

    # Single-model upstream 401/402 on /chat/completions (after /v1/models succeeded) fails over cleanly
    upstream_attempts: list[str] = []

    def upstream_401_handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json=_status_payload(
                    {
                        "gpt-6.1-terra": _health_entry(latency_ms=500.0),
                        "gpt-6.2-sol": _health_entry(latency_ms=600.0),
                    }
                ),
            )
        if req.url.path.endswith("/models"):
            return _models_response(
                ["gpt-6.1-terra", "gpt-6.2-sol"],
                pricing={"gpt-6.1-terra": (1.0, 5.0, 0.05), "gpt-6.2-sol": (2.0, 10.0, 0.10)},
            )
        mid = json.loads(req.content.decode("utf-8"))["model"]
        upstream_attempts.append(mid)
        if mid == "gpt-6.2-sol":
            return httpx.Response(401, json={"error": "upstream seller key expired"})
        return _chat_completion(_valid_query_json())

    nr_up = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(upstream_401_handler))
    try:
        out_up = nr_up.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
        assert out_up["intent"] == "list_moments"
        assert upstream_attempts == ["gpt-6.2-sol", "gpt-6.1-terra"]
        assert nr_up.model == "gpt-6.1-terra"
    finally:
        nr_up.close()

    # --no-fallback (allow_fallback=False) never tries a second model
    pin_attempts: list[str] = []

    def pin_handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(200, json=_status_payload({"gemini-3.8-flash": _health_entry(), "gpt-6.2-sol": _health_entry()}))
        if req.url.path.endswith("/models"):
            return _models_response(["gemini-3.8-flash", "gpt-6.2-sol"])
        pin_attempts.append(json.loads(req.content.decode("utf-8"))["model"])
        return _chat_completion("not valid json at all")

    nr_pin = gateway.GatewayNarrator(
        SECRET_KEY,
        model="gpt-6.2-sol",
        allow_fallback=False,
        transport=httpx.MockTransport(pin_handler),
    )
    try:
        with pytest.raises(narrator.StepFailed) as exc_info:
            nr_pin.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
        assert exc_info.value.code == "bad_json"
        assert pin_attempts == ["gpt-6.2-sol"]
    finally:
        nr_pin.close()


# --- 4. gateway-models CLI (default, --all, --probe, no CHATBRAIN_DATA) ----------------------------


def test_cli_gateway_models_and_probe(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    monkeypatch.delenv(API_KEY_ENV, raising=False)

    entries = json.loads(cli.ASK_QUESTIONS.read_text(encoding="utf-8"))
    sample_expect = entries[14]["expect"]
    good_q = q_mod.blank()
    good_q.update(sample_expect)

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json=_status_payload(
                    {
                        "gemini-3.8-flash": _health_entry(latency_ms=500.0),
                        "gpt-6.2-sol": _health_entry(latency_ms=700.0),
                        "claude-haiku-5-5": _health_entry(latency_ms=900.0),
                        "deepseek-v4-chat": _health_entry(latency_ms=1100.0),
                        "gpt-4o": _health_entry(latency_ms=400.0),
                    }
                ),
            )
        if req.url.path.endswith("/models"):
            return _models_response(["gemini-3.8-flash", "gpt-6.2-sol", "claude-haiku-5-5", "deepseek-v4-chat", "gpt-4o"])
        if req.url.path.endswith("/chat/completions"):
            mid = json.loads(req.content.decode("utf-8"))["model"]
            if mid == "gemini-3.8-flash":
                return _chat_completion(json.dumps(good_q))
            if mid == "gpt-6.2-sol":
                wrong = q_mod.blank()
                wrong["intent"] = "count" if sample_expect["intent"] != "count" else "list_moments"
                return _chat_completion(json.dumps(wrong))
            if mid == "claude-haiku-5-5":
                return httpx.Response(503, json={"error": "down"})
            if mid == "deepseek-v4-chat":
                raise httpx.ReadTimeout("timeout")
        return httpx.Response(404)

    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(handler))

    # Default (no key, no CHATBRAIN_DATA) -> public status only, hides gpt-4o
    rc = cli.main(["gateway-models"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "public-status-only" in out
    assert "gemini-3.8-flash" in out
    assert "gpt-4o" not in out

    # --all includes excluded legacy model
    rc = cli.main(["gateway-models", "--all"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "gpt-4o" in out
    assert "excluded:legacy" in out

    # --probe with key tests top 4 runnable models
    monkeypatch.setenv(API_KEY_ENV, SECRET_KEY)
    rc = cli.main(["gateway-models", "--probe", "--limit", "4"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "gemini-3.8-flash" in out and "OK" in out
    assert "FAIL (wrong_intent)" in out
    assert "FAIL (http_503)" in out
    assert "FAIL (timeout)" in out
    assert SECRET_KEY not in out


# --- 5. ask-eval --provider modelgateway --limit 6 with mid-run failover ---------------------------


def test_cli_ask_eval_modelgateway_failover(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    monkeypatch.setenv(API_KEY_ENV, SECRET_KEY)
    entries = json.loads(cli.ASK_QUESTIONS.read_text(encoding="utf-8"))[:6]
    idx = [0]

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json=_status_payload(
                    {
                        "gemini-3.8-flash": _health_entry(latency_ms=500.0),
                        "gpt-6.2-sol": _health_entry(latency_ms=700.0),
                    }
                ),
            )
        if req.url.path.endswith("/models"):
            return _models_response(["gemini-3.8-flash", "gpt-6.2-sol"])
        if req.url.path.endswith("/chat/completions"):
            mid = json.loads(req.content.decode("utf-8"))["model"]
            # Fail primary (gpt-6.2-sol, first in the measured order) on question 3 to trigger mid-run failover
            if mid == "gpt-6.2-sol" and idx[0] >= 2:
                return httpx.Response(503, json={"error": "upstream down"})
            q = q_mod.blank()
            q.update(entries[idx[0]]["expect"])
            idx[0] += 1
            return _chat_completion(json.dumps(q))
        return httpx.Response(404)

    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(handler))

    rc = cli.main(["ask-eval", "--provider", "modelgateway", "--limit", "6"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "gateway model (auto): exact intent 6/6 = 100%, exact filters 6/6 = 100%" in out
    assert "models:" in out
    assert "gemini-3.8-flash" in out
    assert "gpt-6.2-sol" in out
    assert "failovers 1" in out
    assert SECRET_KEY not in out


# --- 6. page + ask.model.advance with GatewayNarrator (read, caption, no_key, fallback) ------------


def _build_page_world(tmp_path: Path) -> tuple[Store, Path]:
    export_path = tmp_path / "e1.json"
    export_path.write_bytes(fake.make_export(1, 8, 8, NOW, channels=2))
    store = Store(tmp_path / "cb.db")
    ingest.import_export(store, export_path, tmp_path / "imported", NOW)
    return store, tmp_path


def test_page_and_ask_model_with_gateway_narrator(tmp_path: Path) -> None:
    store, root = _build_page_world(tmp_path)
    try:
        scheme = scheme_module.load()

        # 6a. Missing API key -> dock shows no_key banner with fix
        nr_nokey = gateway.GatewayNarrator(None)
        try:
            app_nokey = page_app.create_app(
                store, scheme, root / "models", imported_dir=root / "imported", narrator=nr_nokey, clock=lambda: NOW
            )
            dock_info = ask_model.dock(app_nokey.state.page)
            assert dock_info["banner"] is True
            assert dock_info["fix"] is not None
            assert dock_info["fix"][1] == "uv run chatbrain key set"
        finally:
            nr_nokey.close()

        # 6b. Working gateway -> Step 1 read + Step 2 caption
        wid = store.window_ids(anchor_kind="moment")[0]

        def ok_handler(req: httpx.Request) -> httpx.Response:
            if "perf-metrics" in str(req.url):
                return httpx.Response(200, json=_status_payload({"gemini-3.8-flash": _health_entry()}))
            if req.url.path.endswith("/models"):
                return _models_response(["gemini-3.8-flash"])
            body = json.loads(req.content.decode("utf-8"))
            if body.get("response_format"):
                q = q_mod.blank()
                q["intent"] = "explain_moment"
                return _chat_completion(json.dumps(q))
            return _chat_completion("Chat reacted at {F1}.")

        nr_ok = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(ok_handler))
        try:
            app_ok = page_app.create_app(
                store, scheme, root / "models", imported_dir=root / "imported", narrator=nr_ok, clock=lambda: NOW
            )
            page = app_ok.state.page
            assert ask_model.dock(page)["banner"] is False
            _, ask_id = ask_mod.submit(page, "what happened here", window_id=wid)
            # Step 1: read
            ask_model.advance(page, ask_id)
            row = store.ask(ask_id, NOW)
            assert row is not None
            notes = json.loads(row["query_json"]).get("notes", {})
            assert notes.get("model", {}).get("stage") == "caption"
            # Step 2: caption
            ask_model.advance(page, ask_id)
            row_final = store.ask(ask_id, NOW)
            assert row_final is not None
            assert row_final["summary"]
            assert json.loads(row_final["query_json"])["notes"]["model"]["stage"] == "done"
        finally:
            nr_ok.close()

        # 6c. All gateway models fail -> keyword fallback answer stays intact
        def fail_handler(req: httpx.Request) -> httpx.Response:
            if "perf-metrics" in str(req.url):
                return httpx.Response(200, json=_status_payload({"gemini-3.8-flash": _health_entry()}))
            if req.url.path.endswith("/models"):
                return _models_response(["gemini-3.8-flash"])
            return httpx.Response(503, json={"error": "down"})

        nr_fail = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(fail_handler))
        try:
            app_fail = page_app.create_app(
                store, scheme, root / "models", imported_dir=root / "imported", narrator=nr_fail, clock=lambda: NOW
            )
            page_fail = app_fail.state.page
            _, ask_id2 = ask_mod.submit(page_fail, "show moments")
            ask_model.advance(page_fail, ask_id2)
            row2 = store.ask(ask_id2, NOW)
            assert row2 is not None
            m2 = json.loads(row2["query_json"])["notes"]["model"]
            assert m2["stage"] == "done"
            assert m2["read"] in ask_model.FALLBACK
        finally:
            nr_fail.close()
    finally:
        store.close()


# --- 7. Security invariants (allowlisted hosts + no key leakage) -----------------------------------


def test_security_host_allowlist_and_no_key_leak(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(gateway.GatewayError):
        gateway.require_gateway_url("https://evil.example.com/v1")
    with pytest.raises(gateway.GatewayError):
        gateway.require_gateway_url("http://www.modelgateway.co/v1")

    def bad_auth(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(200, json=_status_payload({"gemini-3.8-flash": _health_entry()}))
        if req.url.path.endswith("/models"):
            return _models_response(["gemini-3.8-flash"])
        return httpx.Response(401, text=f"unauthorized for {req.headers.get('Authorization', '')}")

    with caplog.at_level(logging.DEBUG, logger="chatbrain.gateway"):
        nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(bad_auth))
        try:
            with pytest.raises(gateway.GatewayError) as exc_info:
                nr.interpret("secret question", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
            assert SECRET_KEY not in str(exc_info.value)
        finally:
            nr.close()

    captured = capsys.readouterr()
    assert SECRET_KEY not in captured.out
    assert SECRET_KEY not in captured.err
    assert SECRET_KEY not in caplog.text
    assert "secret question" not in caplog.text


# --- 8. Pareto pricing, cost ceiling, superseded-when-down, and reasoning_effort=low ---------------


def test_pareto_pricing_cost_ceiling_superseded_and_low_effort(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sent_bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json=_status_payload(
                    {
                        "gpt-6.1-terra": _health_entry(latency_ms=2900.0, success_rate=96.5),
                        "gpt-6.2-sol": _health_entry(latency_ms=2000.0, success_rate=100.0),
                        "gpt-6-sol": _health_entry(latency_ms=1500.0, success_rate=99.0),
                        "claude-sonnet-5": _health_entry(latency_ms=3500.0, success_rate=100.0),
                        "claude-sonnet-5-5": _health_entry(latency_ms=9000.0, success_rate=17.0, recent_err=(100.0, 100.0, 100.0)),
                        "qwen3-32b": _health_entry(latency_ms=1800.0, success_rate=99.0),
                    }
                ),
            )
        if req.url.path.endswith("/models"):
            return _models_response(
                ["gpt-6.1-terra", "gpt-6.2-sol", "gpt-6-sol", "claude-sonnet-5", "claude-sonnet-5-5", "qwen3-32b"],
                pricing={
                    "gpt-6.1-terra": (1.0, 5.0, 0.05),
                    "gpt-6.2-sol": (2.0, 10.0, 0.10),
                    "gpt-6-sol": (5.0, 30.0, 0.50),
                    "claude-sonnet-5": (2.0, 10.0, 0.20),
                    "claude-sonnet-5-5": (2.0, 10.0, 0.20),
                    "qwen3-32b": (4.0, 20.0, None),
                },
                low_effort={"gpt-6.1-terra", "gpt-6.2-sol"},
            )
        if req.url.path.endswith("/chat/completions"):
            body = json.loads(req.content.decode("utf-8"))
            sent_bodies.append(body)
            return _chat_completion(_valid_query_json())
        return httpx.Response(404)

    ranked, from_key, health_ok = gateway.inspect_gateway_models(
        api_key=SECRET_KEY,
        transport=httpx.MockTransport(handler),
    )
    assert from_key and health_ok
    by_id = {r.model_id: r for r in ranked}
    runnable = [r.model_id for r in ranked if r.runnable]

    # the measured order puts gpt-6.2-sol ahead of the cheaper gpt-6.1-terra ($0.94 vs $1.99 per 1k cached)
    assert runnable[0] == "gpt-6.2-sol"
    assert runnable[1] == "gpt-6.1-terra"
    # claude-sonnet-5 stays runnable because claude-sonnet-5-5 is DOWN
    assert "claude-sonnet-5" in runnable
    assert by_id["claude-sonnet-5-5"].state == "down"
    # qwen3-32b ($4/$20) exceeds cost ceiling -> excluded:expensive
    assert not by_id["qwen3-32b"].runnable
    assert by_id["qwen3-32b"].reason == "expensive"
    # gpt-6-sol ($5/$30) is superseded (and expensive)
    assert not by_id["gpt-6-sol"].runnable

    # reasoning_effort="low" is sent for models advertising it, omitted for models that don't
    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler))
    try:
        nr.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
    finally:
        nr.close()
    assert sent_bodies[0]["model"] == "gpt-6.2-sol"
    assert sent_bodies[0]["reasoning_effort"] == "low"

    nr_sonnet = gateway.GatewayNarrator(
        SECRET_KEY,
        model="claude-sonnet-5",
        allow_fallback=False,
        transport=httpx.MockTransport(handler),
    )
    try:
        nr_sonnet.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
    finally:
        nr_sonnet.close()
    assert sent_bodies[1]["model"] == "claude-sonnet-5"
    assert "reasoning_effort" not in sent_bodies[1]

    # CLI gateway-models prints cached $/1k pricing
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    monkeypatch.setenv(API_KEY_ENV, SECRET_KEY)
    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(handler))
    rc = cli.main(["gateway-models", "--all"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "cch=$0.96/1k ($1/$5)" in out
    assert "excluded:expensive" in out


# --- 9. Noisy single-bucket degraded, cooldown starvation release, and per-attempt timeout cap -----


def test_noisy_bucket_degraded_cooldown_release_and_timeout_budget() -> None:
    # Single noisy recent bucket (2/3 green, 92.7% 24h) -> degraded (still runnable as fallback),
    # while two consecutive >=50% buckets or 0/3 green -> down.
    doc = _status_payload(
        {
            "gpt-6.1-sol": _health_entry(success_rate=92.7, latency_ms=3100.0, recent_err=(0.0, 0.0, 86.0)),
            "claude-sonnet-5-5": _health_entry(success_rate=80.0, latency_ms=5000.0, recent_err=(0.0, 60.0, 80.0)),
            "gpt-6-luna": _health_entry(success_rate=80.0, latency_ms=2000.0, recent_err=(30.0, 35.0, 40.0)),
        }
    )
    h = gateway.parse_public_status(doc)
    assert h["gpt-6.1-sol"].status == "degraded"
    assert h["claude-sonnet-5-5"].status == "down"
    assert h["gpt-6-luna"].status == "down"

    # Cooldown starvation release: when the ONLY runnable model times out, the next request
    # still retries it (soonest-expiring cooldown) instead of raising GatewayError.
    solo_calls = [0]

    def solo_handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(200, json=_status_payload({"gpt-6.1-terra": _health_entry()}))
        if req.url.path.endswith("/models"):
            return _models_response(["gpt-6.1-terra"])
        solo_calls[0] += 1
        if solo_calls[0] == 1:
            raise httpx.ReadTimeout("transient")
        return _chat_completion(_valid_query_json())

    now_t = [100.0]
    nr_solo = gateway.GatewayNarrator(
        SECRET_KEY,
        transport=httpx.MockTransport(solo_handler),
        cooldown_s=60.0,
        clock=lambda: now_t[0],
    )
    try:
        with pytest.raises(narrator.StepTimeout):
            nr_solo.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
        now_t[0] += 1.0  # still inside cooldown!
        out = nr_solo.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
        assert out["intent"] == "list_moments"
        assert solo_calls[0] == 2
    finally:
        nr_solo.close()

    # Per-attempt timeout cap: with 2 candidates and timeout_s=20.0, 1st attempt is capped <= 12.0s
    # so the 2nd candidate still runs within the step deadline.
    seen_timeouts: list[float] = []

    def budget_handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json=_status_payload(
                    {
                        "gpt-6.1-terra": _health_entry(latency_ms=1000.0),
                        "gpt-6.2-sol": _health_entry(latency_ms=2000.0),
                    }
                ),
            )
        if req.url.path.endswith("/models"):
            return _models_response(["gpt-6.1-terra", "gpt-6.2-sol"])
        t = req.extensions.get("timeout", {}).get("read")
        if t is not None:
            seen_timeouts.append(float(t))
        mid = json.loads(req.content.decode("utf-8"))["model"]
        if mid == "gpt-6.2-sol":
            raise httpx.ReadTimeout("slow primary")
        return _chat_completion(_valid_query_json())

    nr_budget = gateway.GatewayNarrator(
        SECRET_KEY,
        timeout_s=20.0,
        transport=httpx.MockTransport(budget_handler),
    )
    try:
        out_b = nr_budget.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
        assert out_b["intent"] == "list_moments"
        assert len(seen_timeouts) == 2
        assert seen_timeouts[0] <= 12.0
    finally:
        nr_budget.close()


# --- 10. Teacher ModelGateway auto-labeling (suggest_gateway, run_gateway, cli suggest) ------------


def _valid_teacher_reply() -> str:
    return json.dumps({
        "doing": {"value": ["laughing"], "not_sure": []},
        "aimed_at": {"value": "game_content", "not_sure": []},
        "feeling": {"value": "supportive", "not_sure": []},
        "tone": {"value": "no_clear_tone", "not_sure": []},
    })


def test_teacher_suggest_gateway_failover_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from chatbrain import assign

    now = datetime.now(timezone.utc)
    data = tmp_path / "data"
    inbox = data / "inbox"
    inbox.mkdir(parents=True)
    export_bytes = fake.make_export(1, 12, 8, now, channels=1)
    (inbox / "e1.json").write_bytes(export_bytes)

    # Import (sets freshness gate at now) and assign suggested windows
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    monkeypatch.setenv(API_KEY_ENV, SECRET_KEY)
    with Store(data / cli.DB_NAME) as store:
        ingest.import_export(store, inbox / "e1.json", data / "imported", now)
    assert cli.main(["--data-dir", str(data), "assign", "--seed", "s1"]) == 0
    capsys.readouterr()

    call_n = [0]

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json=_status_payload(
                    {
                        "gpt-6.1-terra": _health_entry(latency_ms=1000.0),
                        "gpt-6.2-sol": _health_entry(latency_ms=1500.0),
                    }
                ),
            )
        if req.url.path.endswith("/models"):
            return _models_response(
                ["gpt-6.1-terra", "gpt-6.2-sol"],
                pricing={"gpt-6.1-terra": (1.0, 5.0, 0.05), "gpt-6.2-sol": (2.0, 10.0, 0.10)},
                low_effort={"gpt-6.1-terra", "gpt-6.2-sol"},
            )
        if req.url.path.endswith("/chat/completions"):
            body = json.loads(req.content.decode("utf-8"))
            mid = body["model"]
            call_n[0] += 1
            # 1st call fails on gpt-6.1-terra -> fails over to gpt-6.2-sol!
            if call_n[0] == 1 and mid == "gpt-6.1-terra":
                return httpx.Response(503, json={"error": "busy"})
            # 3rd window returns invalid schema -> recorded as error='schema', batch continues!
            if call_n[0] == 3:
                return _chat_completion(json.dumps({"doing": {"value": ["not_a_real_label"], "not_sure": []}}))
            return _chat_completion(_valid_teacher_reply())
        return httpx.Response(404)

    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(handler))
    rc = cli.main(["--data-dir", str(data), "suggest", "--provider", "modelgateway", "--limit", "3"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "recorded 3 suggestion(s)" in out
    assert "models:" in out
    assert "suggestions now: 2 with answers; errors: schema 1" in out
    assert SECRET_KEY not in out


# --- 11. Benching: a bad reply doesn't bench a model; a timeout benches it for 15 s, not 60 ---------
# (A person's ask also tries the model that last answered first: see section 13. These checks run the
# batch path, ``suggest_window``, which keeps the provider's ranking.)


def test_bad_json_does_not_bench_a_model_and_a_timeout_benches_it_for_15s() -> None:
    attempts: list[str] = []
    calls = [0]
    now_t = [100.0]

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json=_status_payload(
                    {"gpt-6.2-sol": _health_entry(latency_ms=600.0), "gpt-6.1-sol": _health_entry(latency_ms=900.0)}
                ),
            )
        if req.url.path.endswith("/models"):
            return _models_response(["gpt-6.2-sol", "gpt-6.1-sol"])
        mid = json.loads(req.content.decode("utf-8"))["model"]
        attempts.append(mid)
        calls[0] += 1
        if calls[0] == 1:  # only the very first reply is unparsable
            return _chat_completion("not json at all")
        return _chat_completion(_valid_query_json())

    def ask() -> None:
        out, _model = nr.suggest_window([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        assert out["intent"] == "list_moments"

    nr = gateway.GatewayNarrator(
        SECRET_KEY, transport=httpx.MockTransport(handler), cooldown_s=60.0, clock=lambda: now_t[0]
    )
    try:
        ask()
        assert attempts == ["gpt-6.2-sol", "gpt-6.1-sol"]  # unparsable reply: the next model answers
        assert nr.stats_summary()["models"]["gpt-6.2-sol"]["failed"] == {"bad_json": 1}

        attempts.clear()
        now_t[0] += 1.0
        ask()
        assert attempts == ["gpt-6.2-sol"]  # not benched: tried first again a second later

        nr.note_timeout()  # a step timed out on gpt-6.2-sol
        assert nr.cooldown_wait_s() == 0.0  # gpt-6.1-sol can still run
        attempts.clear()
        now_t[0] += 5.0
        ask()
        assert attempts == ["gpt-6.1-sol"]

        attempts.clear()
        now_t[0] += gateway.TIMEOUT_COOLDOWN_S  # 20 s after the timeout: back, where 60 s used to bench it
        ask()
        assert attempts == ["gpt-6.2-sol"]
    finally:
        nr.close()


# --- 12. A model that answers without reading the prompt is benched, not retried every ask ---------


def _reply_with_usage(content: str, prompt_tokens: int, cached: int | None = None) -> httpx.Response:
    usage: dict[str, Any] = {"prompt_tokens": prompt_tokens, "completion_tokens": 9}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": usage})


def test_a_canned_reply_that_read_a_sliver_of_the_prompt_benches_the_model_for_15_minutes() -> None:
    attempts: list[str] = []
    now_t = [100.0]
    stubs = {"gpt-6.1-sol"}

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(
                200,
                json=_status_payload(
                    {"gpt-6.2-sol": _health_entry(latency_ms=600.0), "gpt-6.1-sol": _health_entry(latency_ms=900.0)}
                ),
            )
        if req.url.path.endswith("/models"):
            return _models_response(["gpt-6.2-sol", "gpt-6.1-sol"])
        mid = json.loads(req.content.decode("utf-8"))["model"]
        attempts.append(mid)
        if mid in stubs:  # a canned one-liner, billed for a few dozen tokens of a prompt thousands long
            return _reply_with_usage("Keep going, you are doing great.", prompt_tokens=40)
        return _reply_with_usage(_valid_query_json(), prompt_tokens=len(req.content) // 4)

    def ask() -> dict[str, Any]:
        return nr.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])

    nr = gateway.GatewayNarrator(
        SECRET_KEY, transport=httpx.MockTransport(handler), cooldown_s=60.0, clock=lambda: now_t[0]
    )
    try:
        assert ask()["intent"] == "list_moments"
        assert attempts == ["gpt-6.1-sol", "gpt-6.2-sol"]
        assert nr.stats_summary()["models"]["gpt-6.1-sol"]["failed"] == {"ignored_prompt": 1}

        attempts.clear()
        now_t[0] += gateway.COOLDOWN_S + 1  # past an ordinary bench: still benched
        assert ask()["intent"] == "list_moments"
        assert attempts == ["gpt-6.2-sol"]

        attempts.clear()
        now_t[0] += gateway.IGNORED_PROMPT_COOLDOWN_S  # the bench ends: runnable again, and tried again
        stubs.clear()
        assert {r.model_id for r in nr.ranked_models() if r.runnable} == {"gpt-6.2-sol", "gpt-6.1-sol"}
        out, _model = nr.suggest_window([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        assert out["intent"] == "list_moments"
        assert attempts == ["gpt-6.2-sol"]  # a batch keeps the provider's ranking even when the reader prefers Sol 6.1

        stubs.update({"gpt-6.2-sol", "gpt-6.1-sol"})  # every model canned: the ask fails with that code
        now_t[0] += 1.0
        with pytest.raises(narrator.StepFailed) as exc_info:
            ask()
        assert exc_info.value.code == "ignored_prompt"
    finally:
        nr.close()


@pytest.mark.parametrize(
    ("usage_tokens", "cached", "content", "code"),
    [
        (40, None, "not json at all", "ignored_prompt"),  # read a sliver, answered something else
        (None, None, "not json at all", "bad_json"),  # no token count: an ordinary bad reply
        (2000, None, "not json at all", "bad_json"),  # read the prompt, wrote bad JSON
        (40, 2000, "not json at all", "bad_json"),  # cached tokens left out of the count
        (40, None, None, None),  # a sliver but valid JSON: the answer stands
    ],
)
def test_ignored_prompt_needs_both_a_sliver_read_and_an_unparsable_reply(
    usage_tokens: int | None, cached: int | None, content: str | None, code: str | None
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(200, json=_status_payload({"gpt-6.2-sol": _health_entry()}))
        if req.url.path.endswith("/models"):
            return _models_response(["gpt-6.2-sol"])
        text = content if content is not None else _valid_query_json()
        if usage_tokens is None:
            return _chat_completion(text)
        return _reply_with_usage(text, prompt_tokens=usage_tokens, cached=cached)

    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler), allow_fallback=False)
    try:
        if code is None:
            out = nr.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
            assert out["intent"] == "list_moments"
        else:
            with pytest.raises(narrator.StepFailed) as exc_info:
                nr.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])
            assert exc_info.value.code == code
    finally:
        nr.close()


# --- 13. A person's ask: models are tried in the order this process just saw them work -------------


def _three_model_handler(attempts: list[str], behaviour: dict[str, str]):
    """gpt-6.2-sol, gpt-6.1-sol and gpt-6.1-terra, all equally healthy (ranked in that order).
    ``behaviour[model]`` is "ok", "timeout" or "503"; every call is recorded in ``attempts``."""

    def handler(req: httpx.Request) -> httpx.Response:
        ids = ["gpt-6.2-sol", "gpt-6.1-sol", "gpt-6.1-terra"]
        if "perf-metrics" in str(req.url):
            return httpx.Response(200, json=_status_payload({m: _health_entry() for m in ids}))
        if req.url.path.endswith("/models"):
            return _models_response(ids)
        mid = json.loads(req.content.decode("utf-8"))["model"]
        attempts.append(mid)
        what = behaviour.get(mid, "ok")
        if what == "timeout":
            raise httpx.ReadTimeout("slow seller")
        if what == "503":
            return httpx.Response(503, json={"error": "overloaded"})
        return _chat_completion(_valid_query_json())

    return handler


def _interpret(nr: gateway.GatewayNarrator) -> dict[str, Any]:
    return nr.interpret("show moments", schema={"channels": [], "emotes": []}, previous=None, previous_rows=[])


@pytest.mark.parametrize("mode", ["success", "again", "cancel", "late", "probe"])
def test_classic_empty_reply_retry_has_one_budget_and_one_model(mode):
    now = [0.0]
    stop = threading.Event()
    attempts = []

    def handler(req):
        if req.url.path.endswith("/chat/completions"):
            attempts.append((json.loads(req.content)["model"], req.extensions["timeout"]["read"]))
            if len(attempts) == 1:
                now[0] += 4.9 if mode == "late" else 2.0
                if mode == "cancel":
                    stop.set()
                return _chat_completion("")
            return _chat_completion("  " if mode == "again" else _valid_query_json())
        return _three_model_handler([], {})(req)

    nr = gateway.GatewayNarrator(
        SECRET_KEY, model="gpt-6.2-sol", transport=httpx.MockTransport(handler), allow_fallback=False,
        timeout_s=5.0, max_attempts=1 if mode == "probe" else 3, clock=lambda: now[0],
    )
    try:
        def ask():
            return nr.interpret("show moments", schema={}, previous=None, previous_rows=[], stop=stop)

        if mode == "success":
            assert ask()["intent"] == "list_moments"
        elif mode == "cancel":
            with pytest.raises(narrator.Stopped):
                ask()
        else:
            with pytest.raises(narrator.StepFailed) as exc:
                ask()
            assert exc.value.code == "empty"
        assert attempts == [("gpt-6.2-sol", 5.0)] + (
            [("gpt-6.2-sol", 3.0)] if mode in ("success", "again") else []
        )
        stats = nr.stats_summary()
        assert stats["failovers"] == 0
        assert stats["models"]["gpt-6.2-sol"]["failed"]["empty"] == (2 if mode == "again" else 1)
    finally:
        nr.close()


def test_a_model_that_just_timed_out_is_not_tried_first_on_the_next_interactive_ask() -> None:
    attempts: list[str] = []
    behaviour = {"gpt-6.1-sol": "timeout"}
    now_t = [100.0]
    nr = gateway.GatewayNarrator(
        SECRET_KEY, transport=httpx.MockTransport(_three_model_handler(attempts, behaviour)),
        clock=lambda: now_t[0],
    )  # fmt: skip
    try:
        assert [r.model_id for r in nr.ranked_models() if r.runnable][0] == "gpt-6.2-sol"  # provider rank, before the mode preference
        assert _interpret(nr)["intent"] == "list_moments"
        assert attempts == ["gpt-6.1-sol", "gpt-6.2-sol"]  # timed out, then the next one answered

        # Its 15 s bench is long over, and it would answer now, but a person's next asks start with
        # the model that just answered; the one that timed out is tried last.
        behaviour.clear()
        for later in (gateway.TIMEOUT_COOLDOWN_S + 1, 60.0, 5 * 60.0):
            attempts.clear()
            now_t[0] += later
            assert _interpret(nr)["intent"] == "list_moments"
            assert attempts == ["gpt-6.2-sol"]
        order = nr._interactive_order([r.model_id for r in nr.ranked_models() if r.runnable], step="read")
        assert order == ["gpt-6.2-sol", "gpt-6.1-terra", "gpt-6.1-sol"]

        # A batch (suggest/watch) keeps the provider's ranking: no person waits on it.
        attempts.clear()
        nr.suggest_window([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        assert attempts == ["gpt-6.2-sol"]

        # Health changes hour to hour: after OBSERVED_TTL_S without news, the measured order applies again.
        now_t[0] += gateway.OBSERVED_TTL_S + 1
        attempts.clear()
        assert _interpret(nr)["intent"] == "list_moments"
        assert attempts == ["gpt-6.1-sol"]
    finally:
        nr.close()


def test_interactive_order_follows_observed_success_and_latency() -> None:
    attempts: list[str] = []
    behaviour: dict[str, str] = {}
    now_t = [1000.0]
    nr = gateway.GatewayNarrator(
        SECRET_KEY, transport=httpx.MockTransport(_three_model_handler(attempts, behaviour)),
        clock=lambda: now_t[0],
    )  # fmt: skip
    try:
        ranking = [r.model_id for r in nr.ranked_models() if r.runnable]
        assert ranking == ["gpt-6.2-sol", "gpt-6.1-sol", "gpt-6.1-terra"]
        assert nr._interactive_order(ranking) == ranking  # nothing seen yet: the ranking stands

        # This process saw gpt-6.1-terra answer in 1 s and gpt-6.1-sol in 4 s; gpt-6.2-sol failed.
        nr._record_ok("gpt-6.1-sol", 4000)
        nr._record_ok("gpt-6.1-terra", 1000)
        nr._record_fail("gpt-6.2-sol", "http_503", cooldown=False)
        assert nr._interactive_order(ranking) == ["gpt-6.1-terra", "gpt-6.1-sol", "gpt-6.2-sol"]

        # gpt-6.1-terra now fails: it drops behind; of two failed models the longer-ago failure goes first.
        now_t[0] += 5.0
        nr._record_fail("gpt-6.1-terra", "timeout", cooldown=False)
        assert nr._interactive_order(ranking) == ["gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.1-terra"]

        # The ask itself goes in that order, and an answer lifts a model again.
        behaviour.update({"gpt-6.1-sol": "503"})
        attempts.clear()
        assert _interpret(nr)["intent"] == "list_moments"
        assert attempts == ["gpt-6.1-sol", "gpt-6.2-sol"]
        assert nr._interactive_order(ranking)[0] == "gpt-6.2-sol"

        # A bad reply (unparsable JSON) is one reply's failure, not the model's: the order keeps it.
        before = nr._interactive_order(ranking)
        nr._record_fail("gpt-6.2-sol", "bad_json", cooldown=False)
        assert nr._interactive_order(ranking) == before
    finally:
        nr.close()


def test_two_bad_replies_in_a_row_bench_a_model_and_send_it_to_the_back() -> None:
    # 11 Dec 2026: a model that kept sending broken JSON was tried first on every call of a run.
    now_t = [100.0]
    nr = gateway.GatewayNarrator(
        SECRET_KEY, transport=httpx.MockTransport(_three_model_handler([], {})), clock=lambda: now_t[0]
    )
    try:
        ranking = [r.model_id for r in nr.ranked_models() if r.runnable]
        nr._record_ok("gpt-6.2-sol", 500)
        nr._record_fail("gpt-6.2-sol", "bad_json", cooldown=False)
        nr._record_ok("gpt-6.2-sol", 500)  # an answer in between starts the count again
        nr._record_fail("gpt-6.2-sol", "cut_off", cooldown=False)
        assert nr._interactive_order(ranking)[0] == "gpt-6.2-sol"
        assert "gpt-6.2-sol" in [r.model_id for r in nr.ranked_models() if r.runnable]

        nr._record_fail("gpt-6.2-sol", "bad_json", cooldown=False)  # the second in a row
        assert nr._interactive_order(ranking)[-1] == "gpt-6.2-sol"
        assert "gpt-6.2-sol" not in [r.model_id for r in nr.ranked_models() if r.runnable]
        now_t[0] += gateway.COOLDOWN_S + 1
        assert "gpt-6.2-sol" in [r.model_id for r in nr.ranked_models() if r.runnable]
    finally:
        nr.close()


def test_json_cut_off_at_max_tokens_is_its_own_code_and_every_try_is_logged() -> None:
    attempts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url) or req.url.path.endswith("/models"):
            return _three_model_handler([], {})(req)
        mid = json.loads(req.content.decode("utf-8"))["model"]
        attempts.append(mid)
        if mid == "gpt-6.1-sol":  # stopped at the limit halfway through the JSON
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"action": "ans'},
                                                          "finish_reason": "length"}]})  # fmt: skip
        if mid == "gpt-6.2-sol":
            raise httpx.ReadTimeout("slow seller")
        return _chat_completion('{"action": "answer"}')

    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler))
    try:
        with nr.attempt_log() as tries:
            assert nr.chat_json([{"role": "user", "content": "u"}], timeout_s=60.0) == {"action": "answer"}
        assert [(t["model"], t["code"]) for t in tries] == [
            ("gpt-6.1-sol", "cut_off"), ("gpt-6.2-sol", "timeout"), ("gpt-6.1-terra", "ok"),
        ]
        assert all(set(t) == {"model", "code", "ms"} and isinstance(t["ms"], int) for t in tries)
        # outside the block nothing is logged, and the block's list is left as it was
        nr.chat_json([{"role": "user", "content": "u"}], timeout_s=60.0)
        assert len(tries) == 3
        assert nr.stats_summary()["models"]["gpt-6.1-sol"]["failed"] == {"cut_off": 1}
    finally:
        nr.close()


def test_a_timeout_in_a_short_slice_neither_benches_nor_demotes_the_model() -> None:
    # Late in an ask only a few seconds remain: a model that can't answer in 3 s is not a slow model,
    # and treating it as one pushed every healthy model to the back on 9 Dec.
    attempts: list[str] = []
    behaviour = {"gpt-6.1-sol": "timeout"}
    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(_three_model_handler(attempts, behaviour)))
    try:
        assert 3.0 < gateway.OBSERVED_TIMEOUT_MIN_S
        nr.chat_json([{"role": "user", "content": "u"}], timeout_s=3.0)
        assert attempts == ["gpt-6.1-sol", "gpt-6.2-sol"]
        ranked = [r.model_id for r in nr.ranked_models() if r.runnable]
        assert "gpt-6.1-sol" in ranked  # a short timeout did not bench it
        assert nr._interactive_order(ranked, step="agent") == ["gpt-6.2-sol", "gpt-6.1-sol", "gpt-6.1-terra"]  # not demoted

        # With a fair slice a timeout counts: gpt-6.2-sol (first now) times out in its 8 s, so it is
        # benched for 15 s and goes behind gpt-6.1-sol, which answered next.
        behaviour.clear()
        behaviour.update({"gpt-6.2-sol": "timeout"})
        attempts.clear()
        nr.chat_json([{"role": "user", "content": "u"}], timeout_s=gateway.DEFAULT_TIMEOUT_S)
        assert attempts == ["gpt-6.2-sol", "gpt-6.1-sol"]
        ranked = [r.model_id for r in nr.ranked_models() if r.runnable]
        assert "gpt-6.2-sol" not in ranked
        assert nr._interactive_order(ranked)[0] == "gpt-6.1-sol"
    finally:
        nr.close()


def test_a_persons_ask_gives_each_model_but_the_last_12_s_of_60_and_batch_keeps_12() -> None:
    from chatbrain.ask import agent as agent_mod

    slices: list[tuple[str, float]] = []
    inner = _three_model_handler([], {"gpt-6.2-sol": "timeout", "gpt-6.1-sol": "timeout"})

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/chat/completions"):
            slices.append((json.loads(req.content.decode("utf-8"))["model"], float(req.extensions["timeout"]["read"])))
        return inner(req)

    assert gateway.INTERACTIVE_SLICE_S == 8.0 and gateway.INTERACTIVE_SLICE_MAX_S == 12.0
    assert agent_mod.AGENT_TIMEOUT_S == 60.0
    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler))
    try:
        nr.chat_json([{"role": "user", "content": "u"}], timeout_s=agent_mod.AGENT_TIMEOUT_S)
        assert [m for m, _ in slices] == ["gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.1-terra"]
        # a hung model holds a waiting person 12 s of the run's 60 (a third would be 20); the last
        # try gets what is left
        assert slices[0][1] == pytest.approx(12.0, abs=0.05)
        assert slices[1][1] == pytest.approx(12.0, abs=0.05)
        assert slices[2][1] > 30.0  # these mocks time out at once
    finally:
        nr.close()

    slices.clear()
    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler))
    try:
        # a 20 s interactive step (a question's translation) still gives each model 8 s
        nr.chat_json([{"role": "user", "content": "u"}], timeout_s=gateway.DEFAULT_TIMEOUT_S)
        assert slices[0][1] == pytest.approx(gateway.INTERACTIVE_SLICE_S, abs=0.05)
    finally:
        nr.close()

    slices.clear()
    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler))
    try:
        nr.suggest_window([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], timeout_s=gateway.DEFAULT_TIMEOUT_S)
        assert slices[0][1] == pytest.approx(0.6 * gateway.DEFAULT_TIMEOUT_S, abs=0.05)  # batch: unchanged
    finally:
        nr.close()


def test_a_pinned_model_is_not_reordered() -> None:
    attempts: list[str] = []
    nr = gateway.GatewayNarrator(
        SECRET_KEY, model="gpt-6.1-terra", transport=httpx.MockTransport(_three_model_handler(attempts, {})),
    )  # fmt: skip
    try:
        nr._record_ok("gpt-6.2-sol", 500)
        assert _interpret(nr)["intent"] == "list_moments"
        assert attempts == ["gpt-6.1-terra"]
    finally:
        nr.close()


@pytest.mark.parametrize("can_stop", [True, False])
def test_a_slow_response_cannot_hold_the_ask_past_its_deadline(can_stop: bool, monkeypatch) -> None:
    # A peer may keep each read alive without finishing the response in time.
    # Even when the person has stopped waiting, reported usage still counts.
    entered, release, accounted = threading.Event(), threading.Event(), threading.Event()
    attempts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if not req.url.path.endswith("/chat/completions"):
            return _three_model_handler([], {})(req)
        attempts.append(json.loads(req.content)["model"])
        entered.set()
        release.wait(5)
        return _reply_with_usage('{"action":"answer","answer":"Too late."}', 36)

    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler))
    record = nr._record_usage

    def note_usage(model: str, doc: Any) -> None:
        record(model, doc)
        accounted.set()

    monkeypatch.setattr(nr, "_record_usage", note_usage)
    try:
        assert nr.ranked_models()
        stop = threading.Event() if can_stop else None
        with nr.attempt_log() as tries, pytest.raises(narrator.StepTimeout):
            nr.chat_json([{"role": "user", "content": "What happened?"}], stop=stop, timeout_s=0.5)
        assert entered.is_set() and not accounted.is_set()
        assert len(attempts) == 1 and [entry["code"] for entry in tries] == ["timeout"]
        release.set()
        assert accounted.wait(3)
        stats = nr.stats_summary()
        seen = stats["models"][attempts[0]]
        assert stats["failovers"] == 0 and seen["ok"] == 0 and seen["failed"] == {"timeout": 1}
        assert (seen["billed"], seen["prompt_tokens"], seen["completion_tokens"]) == (1, 36, 9)
    finally:
        release.set()
        nr.close()


@pytest.mark.parametrize("can_stop", [False, True])
def test_a_model_that_trickles_gets_only_its_slice_and_the_next_model_answers(can_stop: bool, monkeypatch) -> None:
    # A reply that keeps each read alive never trips httpx's per-read timeout. Until 13 Dec 2026 such a
    # model held the whole step and no backup was tried; now the try's own slice ends the wait.
    import time

    monkeypatch.setattr(gateway, "INTERACTIVE_SLICE_S", 0.3)
    monkeypatch.setattr(gateway, "INTERACTIVE_SLICE_MAX_S", 0.3)
    release = threading.Event()
    attempts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if not req.url.path.endswith("/chat/completions"):
            return _three_model_handler([], {})(req)
        attempts.append(json.loads(req.content)["model"])
        if len(attempts) == 1:
            release.wait(5)  # still sending: MockTransport has no read timeout to trip
        return _chat_completion('{"action": "answer"}')

    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler))
    try:
        assert nr.ranked_models()
        stop = threading.Event() if can_stop else None
        t0 = time.monotonic()
        with nr.attempt_log() as tries:
            out = nr.chat_json([{"role": "user", "content": "u"}], stop=stop, timeout_s=3.0)
        took = time.monotonic() - t0
        assert out == {"action": "answer"} and len(set(attempts)) == 2
        assert [t["code"] for t in tries] == ["timeout", "ok"]
        assert 250 <= tries[0]["ms"] < 1000 and took < 1.5  # the step had 3 s
    finally:
        release.set()
        nr.close()


def test_an_answer_that_finishes_on_the_deadline_is_not_an_on_time_answer() -> None:
    # The worker and waiter can wake together. Check elapsed time even on the success path.
    clock = [100.0]

    def handler(req: httpx.Request) -> httpx.Response:
        if not req.url.path.endswith("/chat/completions"):
            return _three_model_handler([], {})(req)
        clock[0] += 60.0
        return _reply_with_usage('{"action":"answer","answer":"Too late."}', 36)

    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler), clock=lambda: clock[0])
    try:
        with nr.attempt_log() as tries, pytest.raises(narrator.StepTimeout):
            nr.chat_json([{"role": "user", "content": "What happened?"}], timeout_s=60.0, stop=threading.Event())
        assert [entry["code"] for entry in tries] == ["timeout"]
    finally:
        nr.close()


def test_stop_ends_the_wait_for_a_model_still_thinking_and_holds_nothing_against_it() -> None:
    # 11 Dec 2026 (Neon's audit): Stop was checked only between tries, so it waited on a stalled model.
    import time

    release, entered = threading.Event(), threading.Event()

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url) or req.url.path.endswith("/models"):
            return _three_model_handler([], {})(req)
        entered.set()
        release.wait(10)  # the model is still thinking
        return _chat_completion('{"action": "answer"}')

    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler))
    stop = threading.Event()
    threading.Thread(target=lambda: entered.wait(5) and stop.set(), daemon=True).start()
    try:
        t0 = time.monotonic()
        with nr.attempt_log() as tries, pytest.raises(narrator.Stopped):
            nr.chat_json([{"role": "user", "content": "u"}], stop=stop, timeout_s=60.0)
        assert time.monotonic() - t0 < 3.0 and not release.is_set()  # the wait ended, not the call
        assert [(t["model"], t["code"]) for t in tries] == [("gpt-6.1-sol", "stopped")]
        assert nr.stats_summary()["models"].get("gpt-6.1-sol", {}).get("failed", {}) == {}
        ranking = [r.model_id for r in nr.ranked_models() if r.runnable]
        assert ranking[0] == "gpt-6.2-sol" and nr._interactive_order(ranking, step="agent")[0] == "gpt-6.1-sol"
    finally:
        release.set()
        nr.close()


def test_classic_scorecard_times_trials_and_counts_billed_retries(monkeypatch, tmp_path):
    from chatbrain import narrator

    mid = "gpt-6.2-sol"
    monkeypatch.setenv(API_KEY_ENV, SECRET_KEY)
    entries = json.loads(cli.ASK_QUESTIONS.read_text(encoding="utf-8"))[:2]
    calls = []

    def handler(req):
        if "perf-metrics" in str(req.url):
            return httpx.Response(200, json=_status_payload({mid: _health_entry(latency_ms=1200)}))
        if req.url.path.endswith("/models"):
            return _models_response([mid], pricing={mid: (2, 10, None)})
        calls.append(req.extensions["timeout"]["read"])
        expected = entries[(len(calls) - 2) % 2]["expect"]
        content = "" if len(calls) == 1 else json.dumps(q_mod.blank() | expected)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        })

    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(handler))
    report = tmp_path / "new" / "scores.json"
    assert cli.main([
        "--data-dir", str(tmp_path / "data"), "ask-eval", "--mode", "classic", "--provider", "modelgateway",
        "--model", mid, "--no-fallback", "--trials", "3", "--limit", "2", "--report-out", str(report),
    ]) == 0
    # the page's step 1 budget (the narrator's own 20 s, see the test below), not the agent's 60 s
    assert len(calls) == 7 and all(gateway.DEFAULT_TIMEOUT_S - 1 < x <= gateway.DEFAULT_TIMEOUT_S for x in calls)
    raw = report.read_text(encoding="utf-8")
    assert SECRET_KEY not in raw and entries[0]["q"] not in raw and "messages" not in raw
    data = json.loads(raw)
    assert data["prompt_version"] == narrator.PROMPT_VERSION
    assert data["total"] == data["passed"] == 6 and data["trials"] == 3
    rows = data["results"]
    assert [(r["trial"], r["id"]) for r in rows] == [(t, i) for t in (1, 2, 3) for i in (1, 2)]
    assert all(r["valid_query"] and r["passed"] and r["wall_ms"] >= 0 for r in rows)
    assert [a["code"] for a in rows[0]["attempts"]] == ["empty", "ok"]
    assert rows[0]["usage"]["usd"] == pytest.approx(0.0008)
    assert sum(r["usage"]["usd"] for r in rows) == pytest.approx(data["models"]["models"][mid]["usd"])


def test_classic_eval_waits_only_for_a_pin_with_a_cached_outage():
    from chatbrain import narrator
    from chatbrain.ask import evaluate

    class Down:
        spec = "gpt-6.2-sol"
        refreshed = 0

        def state(self, fresh=False):
            self.refreshed += int(fresh)
            return narrator.State("missing")

        def cooldown_wait_s(self):
            return 0.0

    nr = Down()
    waits = []
    assert evaluate.wait_for_model(nr, waits.append) == gateway.CATALOG_TTL_S
    assert waits == [gateway.CATALOG_TTL_S] and nr.refreshed == 1
    nr.spec = "auto"
    assert evaluate.wait_for_model(nr, waits.append) == 0 and nr.refreshed == 1


def test_the_classic_eval_reads_with_the_page_s_budget(tmp_path, monkeypatch):
    # The classic order in ask_models.json comes from this eval, so it must time a read as the page
    # does. Until 13 Dec 2026 it gave each read the agent's 60 s; the page's read has the narrator's 20 s.
    import argparse

    import pagekit
    from chatbrain import providers
    from chatbrain.ask import agent as agent_mod
    from chatbrain.ask import evaluate
    from chatbrain.page import api as api_mod

    budgets: list[float] = []
    question = "what made chat laugh the most"

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(200, json=_status_payload({"gpt-6.1-terra": _health_entry()}))
        if req.url.path.endswith("/models"):
            return _models_response(["gpt-6.1-terra"])
        if json.loads(req.content).get("response_format"):
            budgets.append(req.extensions["timeout"]["read"])
            return _chat_completion(json.dumps(q_mod.blank() | {"intent": "top_moments", "doing": ["laughing"]}))
        return _chat_completion("Chat laughed.")

    monkeypatch.setenv(API_KEY_ENV, SECRET_KEY)
    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(handler))
    page_nr, eval_nr = (
        cli._hosted_narrator(providers.MODELGATEWAY, argparse.Namespace(model=None, no_fallback=False)) for _ in "ab"
    )  # both built as `page` and `ask-eval` build theirs
    world = pagekit.build_world(tmp_path)
    try:
        page = pagekit.client(world, narrator=page_nr).app.state.page
        api_mod._finish_model_steps(page, ask_mod.submit(page, question)[1])
        assert budgets, "the page ran no step 1"
        page_s = budgets[0]
        scheme = scheme_module.load()
        held = q_mod.held(world.store)
        entry = {"q": question, "expect": {"intent": "top_moments"}}
        read = evaluate._read(eval_nr, entry, scheme, held, q_mod.schema(world.store, scheme, held), True)
        assert "error" not in read, read
        eval_s = budgets[-1]
    finally:
        page_nr.close()
        eval_nr.close()
        world.store.close()
    assert eval_s == pytest.approx(page_s, abs=0.5) and page_s < agent_mod.AGENT_TIMEOUT_S / 2


@pytest.mark.parametrize("raw", [
    "{not json",
    json.dumps({"agent": [], "classic": []}),  # a mode missing
    json.dumps([]),
    json.dumps({"agent": [{"model": "two words"}], "classic": [], "caption": []}),
    json.dumps({"agent": [], "classic": [{"model": "gpt-6.1-sol", "read_tokens": "many"}], "caption": []}),
    OSError,
])
def test_a_broken_ask_models_file_keeps_the_provider_order(raw, monkeypatch, caplog):
    # A bad file must not break `import chatbrain.gateway`, which every command does.
    assert set(gateway._ASK_MODELS) == set(gateway.ASK_MODES)  # the shipped file loads

    def read() -> str:
        if raw is OSError:
            raise OSError("missing")
        return raw

    monkeypatch.setattr(gateway, "_read_ask_models", read)
    with caplog.at_level(logging.WARNING, logger="chatbrain.gateway"):
        assert gateway._load_ask_models() == {}
    assert [r.levelname for r in caplog.records] == ["WARNING"] and "provider's model order" in caplog.text
    # what the module builds from no file: asks keep the provider's ranking
    for name in ("_ASK_ORDER", "_READ_TOKENS", "_CAPTION_TOKENS"):
        monkeypatch.setattr(gateway, name, {})
    rows = gateway.rank_models(["deepseek-v4.1-flash", "gpt-6.1-sol", "gpt-6.2-sol"], {})
    provider = [r.model_id for r in rows if r.runnable]
    assert provider[0] == "gpt-6.2-sol"
    assert gateway.ask_order(rows, "agent") == gateway.ask_order(rows, "classic") == provider
    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(lambda req: httpx.Response(500)))
    try:
        for step in ("agent", "read", "caption"):
            assert nr._interactive_order(provider, step=step) == provider
    finally:
        nr.close()


def test_gateway_models_names_the_model_each_use_starts_with(monkeypatch, capsys):
    # gpt-6.2-sol leads the provider ranking, which only batch suggestions use: it isn't "selected" for Ask.
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    ids = ["gpt-6.2-sol", "gpt-6.1-sol", "deepseek-v4.1-flash"]

    def handler(req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            return httpx.Response(200, json=_status_payload({m: _health_entry() for m in ids}))
        return httpx.Response(404)

    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(handler))
    assert cli.main(["gateway-models"]) == 0
    out = capsys.readouterr().out
    assert "selected" not in out
    lines = [line.strip() for line in out.splitlines()]
    starts = {
        use: next(line for line in lines if line.startswith(use))[len(use):].split()[0]
        for use in ("Ask agent", "Ask classic", "suggest/watch")
    }
    assert starts == {"Ask agent": "deepseek-v4.1-flash", "Ask classic": "gpt-6.1-sol", "suggest/watch": "gpt-6.2-sol"}


def test_ask_model_order_is_documented_and_limited_to_live_candidates():
    for mode in ("agent", "classic"):
        choices = gateway._ASK_MODELS[mode]
        assert len(gateway._ASK_ORDER[mode]) == len(choices)
        expected = ("deepseek-v4.1-flash", "gpt-6.1-sol")
        assert tuple(c["model"] for c in choices[:2]) == (expected if mode == "agent" else expected[::-1])
        for choice in choices:
            assert gateway.MODEL_ID.fullmatch(choice["model"])
            assert len(choice["why"]) > 25
            assert 0 < choice.get("read_tokens", 512) <= 1200
    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(lambda req: httpx.Response(500)))
    try:
        flash, sol = "deepseek-v4.1-flash", "gpt-6.2-sol"
        assert nr._interactive_order([sol], step="agent") == [sol]
        cheap, accurate = flash, "gpt-6.1-sol"
        for step, first in [("agent", cheap), ("read", accurate), ("caption", cheap)]:
            assert nr._interactive_order([sol, cheap, accurate], step=step)[0] == first
        rows = gateway.rank_models([sol, cheap, accurate], {})
        assert gateway.ask_order(rows, "agent") == [cheap, accurate, sol]
        assert gateway.ask_order(rows, "classic") == [accurate, cheap, sol]
        for step in ("read", "agent"):
            reserves = ["qwen4-max", "gpt-6-luna"]
            assert nr._interactive_order(reserves, step=step) == reserves[::-1]
        for step in ("read", "caption", "agent"):
            assert nr._interactive_order([sol, flash], step=step) == [flash, sol]
        assert nr._interactive_order([sol, flash], step="probe") == [sol, flash]
        nr._health = gateway.parse_public_status(_status_payload({
            sol: _health_entry(),
            flash: _health_entry(success_rate=80.0, recent_err=(0.0, 30.0, 10.0)),
        }))
        assert nr._interactive_order([sol, flash], step="agent") == [sol, flash]
        nr._health = {}
        nr._record_fail(flash, "timeout", cooldown=False)
        assert nr._interactive_order([sol, flash], step="read") == [sol, flash]
        nr._record_ok(accurate, 3000, step="read")
        nr._record_ok(cheap, 800, step="caption")
        assert nr._interactive_order([cheap, accurate], step="read") == [accurate, cheap]
        assert nr._interactive_order([accurate, cheap], step="caption") == [cheap, accurate]
    finally:
        nr.close()


@pytest.mark.parametrize("pin", [None, "gpt-6.2-sol", "deepseek-v4.1-flash"])
def test_classic_buffer_follows_the_candidate_even_on_failover(pin):
    attempts = []
    sol, flash = "gpt-6.2-sol", "deepseek-v4.1-flash"

    def handler(req):
        if "perf-metrics" in str(req.url):
            return httpx.Response(200, json=_status_payload({sol: _health_entry()}))
        if req.url.path.endswith("/models"):
            return _models_response([sol, flash])
        body = json.loads(req.content)
        attempts.append((body["model"], body["max_tokens"]))
        if not pin and len(attempts) == 1:
            return httpx.Response(503)
        return _chat_completion(_valid_query_json())

    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(handler), model=pin, allow_fallback=not pin)
    try:
        assert _interpret(nr)["intent"] == "list_moments"
        expected = [(flash, 1200), (sol, narrator.READ_PREDICT)]
        assert attempts == [pair for pair in expected if not pin or pair[0] == pin]
    finally:
        nr.close()


def test_empty_optional_caption_does_not_disable_the_next_question():
    replies = iter(["", _valid_query_json(), "", ""])

    def handler(req):
        if req.url.path.endswith("/chat/completions"):
            return _chat_completion(next(replies))
        return _three_model_handler([], {})(req)

    nr = gateway.GatewayNarrator(
        SECRET_KEY, model="gpt-6.2-sol", transport=httpx.MockTransport(handler), allow_fallback=False,
        clock=lambda: 42.0,
    )
    try:
        def caption():
            return nr.summarize(chips_in_words="laughs", facts={}, not_sure={}, cause_note=None, evidence=[])

        assert caption() is None
        assert nr.cooldown_wait_s() == 0 and nr.state().ok
        assert nr.interpret("show the latest", schema={}, previous=None, previous_rows=[])["intent"] == "list_moments"
        assert caption() is None
        assert nr.cooldown_wait_s() == 0
        assert caption() is None
        assert nr.cooldown_wait_s() == gateway.COOLDOWN_S  # two consecutive content failures
    finally:
        nr.close()
