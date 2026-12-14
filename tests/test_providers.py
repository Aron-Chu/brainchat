"""The hosted-provider registry (``chatbrain.providers``), on made-up chat with a mocked transport.

The shipped registry holds ModelGateway only (AGENTS.md: real chat reaches no other hosted service).
The second provider here, FakeProv, lives in a test-only registry on a ``.test`` host that does not
exist; no request leaves the mocked transport, and no test reads or writes a real key.
"""

from __future__ import annotations

import dataclasses
import json
import logging

import httpx
import pytest

import pagekit
from chatbrain import cli, gateway, keystore, providers
from chatbrain.ask import query as q_mod
from chatbrain.providers import MODELGATEWAY, Provider
from test_ask_model_page import run_model, stored
from test_ask_page import post_ask

FAKE = Provider(
    name="fakeprov",
    label="FakeProv",
    base_url="https://api.fakeprov.test/v1/",
    allowed_hosts=frozenset({"api.fakeprov.test"}),
    key_target="chatbrain-test/fakeprov",
    key_env=("FAKEPROV_API_KEY",),
)
FAKE_KEY = "sk-made-up-fakeprov-0123456789"
MG_KEY = "sk-made-up-modelgateway-0123456789"


@pytest.fixture
def fake_registry(monkeypatch):
    """A test-only registry: the shipped one plus FakeProv."""
    monkeypatch.setattr(providers, "REGISTRY", {**providers.REGISTRY, FAKE.name: FAKE})
    for var in (*MODELGATEWAY.key_env, *FAKE.key_env):
        monkeypatch.delenv(var, raising=False)


def _chat(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def _never(req: httpx.Request) -> httpx.Response:
    raise AssertionError(f"no request may be sent ({req.url.host})")


def test_the_shipped_registry_is_modelgateway_only():
    # AGENTS.md: BrainChat's own commands may send real chat to ModelGateway and to no other hosted
    # service. A second entry is the owner's decision; this test is the reminder.
    assert providers.names() == ("modelgateway",) and providers.DEFAULT == "modelgateway"
    mg = providers.get("modelgateway")
    assert mg is MODELGATEWAY and mg.label == "ModelGateway" and mg.site == "modelgateway.co"
    assert mg.allowed_hosts == {"modelgateway.co", "www.modelgateway.co"}
    assert mg.key_target == "chatbrain/modelgateway"  # the key stored before the registry still works
    with pytest.raises(ValueError):
        providers.get("fakeprov")
    for cmd in (["suggest", "--limit", "1"], ["page"], ["ask-eval"], ["gateway-models"], ["key", "status"]):
        assert cli._parser().parse_args([*cmd, "--provider", "modelgateway"]).provider == "modelgateway"
        with pytest.raises(SystemExit):
            cli._parser().parse_args([*cmd, "--provider", "fakeprov"])


def test_an_entry_keeps_its_own_urls_on_its_own_hosts():
    for bad in (
        {"name": "ollama"},
        {"name": "none"},
        {"name": "Fake Prov"},
        {"base_url": "https://evil.example/v1/"},
        {"base_url": "http://api.fakeprov.test/v1/"},
        {"status_url": "https://www.modelgateway.co/api/perf-metrics/summary"},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(FAKE, **bad)


def test_the_cli_offers_a_registered_provider(fake_registry):
    for cmd in (["suggest", "--limit", "1"], ["page"], ["ask-eval"], ["gateway-models"], ["key", "status"]):
        assert cli._parser().parse_args([*cmd, "--provider", "fakeprov"]).provider == "fakeprov"
    assert FAKE.key_command() == "uv run chatbrain key set --provider fakeprov"
    assert MODELGATEWAY.key_command() == "uv run chatbrain key set"


def test_a_second_provider_is_held_to_its_own_host_allowlist(fake_registry, monkeypatch, caplog, capsys):
    # Pointing FakeProv anywhere but its own host is refused before any request is built.
    for url in (
        "https://www.modelgateway.co/v1/",
        "https://evil.example/v1/",
        "http://api.fakeprov.test/v1/",
        "https://s1:pw@api.fakeprov.test/v1/",
        "https://api.fakeprov.test/v1/?via=evil.example",
    ):
        with pytest.raises(gateway.GatewayError):
            gateway.require_gateway_url(url, FAKE)
        with pytest.raises(gateway.GatewayError):
            gateway.make_client(FAKE_KEY, provider=FAKE, base_url=url, transport=httpx.MockTransport(_never))
        with pytest.raises(gateway.GatewayError):
            gateway.GatewayNarrator(FAKE_KEY, provider=FAKE, base_url=url, transport=httpx.MockTransport(_never))
    with pytest.raises(gateway.GatewayError):
        gateway.GatewayNarrator(
            FAKE_KEY, provider=FAKE, status_url=MODELGATEWAY.status_url, transport=httpx.MockTransport(_never)
        )
    with pytest.raises(gateway.GatewayError):  # and ModelGateway's entry refuses FakeProv's host
        gateway.GatewayNarrator(MG_KEY, base_url=FAKE.base_url, transport=httpx.MockTransport(_never))

    # A working run: only FakeProv's host is called, with FakeProv's key, and a redirect is not followed.
    seen: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.url.host, req.headers.get("authorization", "")))
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-6.2-sol"}, {"id": "gpt-6.1-terra"}]})
        if json.loads(req.content)["model"] == "gpt-6.2-sol":  # ranked first: answers with a redirect
            return httpx.Response(307, headers={"location": "https://evil.example/v1/chat/completions"})
        return _chat('{"doing": "laughing"}')

    with caplog.at_level(logging.DEBUG, logger="chatbrain"):
        nr = gateway.GatewayNarrator(FAKE_KEY, provider=FAKE, transport=httpx.MockTransport(handler))
        try:
            assert nr.provider == "fakeprov" and nr.label == "FakeProv" and providers.hosted(nr) is FAKE
            assert nr._client.follow_redirects is False and nr._client.trust_env is False
            nr.check()
            doc = nr.chat_json([{"role": "user", "content": "fakechan01 s1: made-up line KEKW"}])
            assert doc == {"doing": "laughing"} and nr.model == "gpt-6.1-terra"
            assert nr.stats_summary()["models"]["gpt-6.2-sol"]["failed"] == {"http_307": 1}
        finally:
            nr.close()

        # gateway-models --provider fakeprov: FakeProv has no public status feed, so no metrics
        monkeypatch.setenv("FAKEPROV_API_KEY", FAKE_KEY)
        monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(handler))
        assert cli.main(["gateway-models", "--provider", "fakeprov"]) == 0

    assert {host for host, _ in seen} == {"api.fakeprov.test"}
    assert {auth for _, auth in seen} == {f"Bearer {FAKE_KEY}"}
    out = capsys.readouterr()
    assert "FakeProv (v1/models, no-metrics): 2 recent runnable, 0 excluded" in out.out
    for secret in (FAKE_KEY, "made-up line"):
        assert secret not in caplog.text and secret not in out.out and secret not in out.err


def test_each_provider_has_its_own_key(fake_registry, monkeypatch, capsys):
    entries = {MODELGATEWAY.key_target: MG_KEY, FAKE.key_target: FAKE_KEY}
    monkeypatch.setattr(keystore, "read", entries.get)
    assert gateway.api_key(FAKE) == FAKE_KEY and gateway.api_key() == MG_KEY
    monkeypatch.setenv("FAKEPROV_API_KEY", "  sk-fakeprov-from-env  ")
    assert gateway.api_key(FAKE) == "sk-fakeprov-from-env" and gateway.api_key() == MG_KEY
    assert gateway.key_source(FAKE) == "the FAKEPROV_API_KEY environment variable"
    assert gateway.key_source() == "Windows Credential Manager"
    monkeypatch.delenv("FAKEPROV_API_KEY")

    written: list[tuple[str, str, str]] = []
    removed: list[str] = []
    monkeypatch.setattr(keystore, "write", lambda target, key, label: written.append((target, key, label)))
    monkeypatch.setattr(keystore, "delete", lambda target: removed.append(target) or True)
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: FAKE_KEY)
    assert cli.main(["key", "set", "--provider", "fakeprov"]) == 0
    assert cli.main(["key", "status", "--provider", "fakeprov"]) == 0
    assert cli.main(["key", "clear", "--provider", "fakeprov"]) == 0
    assert written == [(FAKE.key_target, FAKE_KEY, "FakeProv")] and removed == [FAKE.key_target]
    monkeypatch.setattr(keystore, "read", lambda target: None)
    assert cli.main(["key", "status", "--provider", "fakeprov"]) == 0
    out = capsys.readouterr().out
    assert "FakeProv key: stored in Windows Credential Manager (chatbrain-test/fakeprov)." in out
    assert "FakeProv key: from Windows Credential Manager" in out
    assert "FakeProv key: removed from Windows Credential Manager" in out
    assert "FakeProv key: not set. Run: uv run chatbrain key set --provider fakeprov" in out
    assert FAKE_KEY not in out and MG_KEY not in out


def test_the_page_and_studio_name_the_provider_from_its_entry(fake_registry, tmp_path):
    w = pagekit.build_world(tmp_path)
    pagekit.truth_labels(w, skip={"fake3-w0021"})
    reply: dict[str, dict] = {}
    hosts: set[str] = set()

    def handler(req: httpx.Request) -> httpx.Response:
        hosts.add(req.url.host)
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-6.1-terra"}]})
        if json.loads(req.content).get("response_format"):
            return _chat(json.dumps(reply["read"]))  # step 1 reads the question
        return _chat("Chat was laughing at {F1} [1], with {F2}.")  # step 2 writes the caption

    nr = gateway.GatewayNarrator(FAKE_KEY, provider=FAKE, transport=httpx.MockTransport(handler))
    try:
        c = pagekit.client(w, narrator=nr)
        world_json = c.get("/api/v1/world").json()
        assert world_json["model_provider"] == "fakeprov" and world_json["model_provider_label"] == "FakeProv"
        home = c.get("/page").text
        assert "Uses FakeProv (api.fakeprov.test). Asking sends your question" in home and "ModelGateway" not in home
        assert "marketplace sellers" not in home  # a routing note belongs to its own entry

        _, ask_id, _ = post_ask(c, "what made chat laugh the most")
        reply["read"] = q_mod.blank() | {"intent": "top_moments", "doing": ["laughing"], "aimed": ["streamer"]}
        article = run_model(c, ask_id)
        # An invented target must not make an already complete query look refined.
        assert stored(w, ask_id)["query"]["aimed"] == []
        assert "refined by FakeProv" not in article

        # A target expressed in terms outside the word map really does require the provider.
        _, ask_id, _ = post_ask(c, "rank the laughs aimed at the person hosting this broadcast")
        assert stored(w, ask_id)["query"]["aimed"] == []
        article = run_model(c, ask_id)
        assert stored(w, ask_id)["query"]["aimed"] == ["streamer"]
        assert '<span class="bd" data-state="model">refined by FakeProv</span>' in article

        _, ask_id, _ = post_ask(c, "what was chat doing here", window_id="fake3-w0018")
        reply["read"] = stored(w, ask_id)["query"]
        article = run_model(c, ask_id)
        assert '<span class="bd" data-state="model">FakeProv narrator</span>' in article
        assert "ModelGateway" not in article
    finally:
        nr.close()
        w.store.close()
    assert hosts == {"api.fakeprov.test"}


def test_studio_gets_a_label_for_the_local_model_and_none_without_one(tmp_path):
    w = pagekit.build_world(tmp_path)
    try:
        world_json = pagekit.client(w).get("/api/v1/world").json()
        assert world_json["model_provider"] == "none" and world_json["model_provider_label"] is None
    finally:
        w.store.close()


def test_discovery_respects_chat_protocols_and_keeps_unknown_prices_unknown():
    """Fictional catalog with a mix of API shapes and an incomplete listing."""
    rows = [
        {"id": "chat-only", "protocols": ["chat"]},
        {"id": "mixed", "protocols": ["responses", "chat"],
         "pricing": {"prompt": "0.000002", "completion": 0.000010, "input_cache_read": 0.0000004}},
        {"id": "responses-only", "protocols": ["responses"]},
        {"id": "empty", "protocols": []},
        {"id": "no-endpoints", "supported_endpoint_types": []},
        {"id": "null-endpoints", "supported_endpoint_types": None},
        {"id": "malformed", "supported_endpoint_types": False},
        {"id": "inconsistent", "protocols": ["chat"], "supported_endpoint_types": []},
        {"id": "invalid", "protocols": "chat"},
        {"id": "contradictory", "protocols": ["messages"], "supported_endpoint_types": ["openai"]},
        {"id": "messages", "protocols": ["chat"], "supported_endpoint_types": ["messages"]},
        {"id": "legacy", "supported_endpoint_types": ["openai"]},
        {"id": "unannotated"},
    ]

    def catalog(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "api.fakeprov.test" and req.url.path == "/v1/models"
        return httpx.Response(200, json={"data": rows})

    with gateway.make_client(FAKE_KEY, provider=FAKE, transport=httpx.MockTransport(catalog)) as client:
        models = gateway.fetch_catalog_details(client, provider=FAKE)
    # null, [] or a value that isn't a list is no annotation: the row stays (only "protocols" can drop it)
    assert set(models) == {
        "chat-only", "mixed", "legacy", "unannotated", "no-endpoints", "null-endpoints", "malformed", "inconsistent",
    }
    assert models["chat-only"].pricing is None
    assert models["mixed"].pricing == gateway.ModelPricing(2, 10, 0.4)
    assert not models["mixed"].supports_low_effort


def test_one_malformed_endpoint_list_does_not_prevent_discovery():
    rows = [{"id": "bad", "supported_endpoint_types": [{}]}, {"id": "ok", "protocols": ["chat"]}]
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"data": rows}))
    with gateway.make_client(FAKE_KEY, provider=FAKE, transport=transport) as client:
        assert list(gateway.fetch_catalog_details(client, provider=FAKE)) == ["ok"]
