"""The hosted model providers BrainChat can call: one registry entry each (6 Dec 2026).

Each entry is an OpenAI-compatible API (``GET models`` and ``POST chat/completions`` under its
base URL). ``gateway.GatewayNarrator`` takes an entry. The ``--provider`` choices, each provider's
key in Windows Credential Manager and the names the page and the commands print all come from here.

The shipped registry holds ModelGateway only. AGENTS.md lets BrainChat's own commands send real
chat to ModelGateway and to no other hosted service, so adding a second entry here is the owner's
decision, not an agent's. Tests that need a second provider build one in a registry of their own.

Every URL the client calls must be https on the entry's ``allowed_hosts`` (``url_ok``). The client
never follows redirects or reads proxy settings from the environment, and the key goes only into the
Authorization header of a request to those hosts (``gateway.make_client``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

_NAME = re.compile(r"[a-z][a-z0-9-]{1,31}\Z")
_RESERVED = frozenset({"ollama", "none"})  # the local model, and no model


def url_ok(url: str, hosts: frozenset[str]) -> bool:
    """True when ``url`` is https on one of ``hosts``, with no credentials, query or fragment."""
    parts = urlsplit(url)
    return (
        parts.scheme == "https"
        and (parts.hostname or "").lower() in hosts
        and parts.username is None
        and parts.password is None
        and not parts.query
        and not parts.fragment
    )


@dataclass(frozen=True)
class Provider:
    name: str  # the --provider value
    label: str  # what the page and the commands call it
    base_url: str  # the OpenAI-compatible API root, ending in "/"
    allowed_hosts: frozenset[str]  # the only hosts the client may call
    key_target: str  # its key's entry name in Windows Credential Manager
    key_env: tuple[str, ...] = ()  # environment variables that win over the stored key, first first
    status_url: str | None = None  # a public 24h per-model health feed in ModelGateway's format
    routing_note: str | None = None  # who else may see a request, for the page's privacy line

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name) or self.name in _RESERVED:
            raise ValueError(f"provider name {self.name!r} must be 2-32 of a-z, 0-9, - and not ollama or none")
        for url in (self.base_url, self.status_url):
            if url is not None and not url_ok(url, self.allowed_hosts):
                raise ValueError(f"{self.label}: {url!r} must be https on one of its allowed hosts")

    @property
    def site(self) -> str:
        """The API's host without ``www.``, as in "Uses ModelGateway (modelgateway.co)"."""
        return (urlsplit(self.base_url).hostname or "").removeprefix("www.")

    def key_command(self) -> str:
        flag = "" if self.name == DEFAULT else f" --provider {self.name}"
        return f"uv run chatbrain key set{flag}"

    def no_key(self) -> str:
        env = f" (or set {self.key_env[0]})" if self.key_env else ""
        return f"No {self.label} key: run {self.key_command()}{env}"


MODELGATEWAY = Provider(
    name="modelgateway",
    label="ModelGateway",
    base_url="https://www.modelgateway.co/v1/",
    allowed_hosts=frozenset({"modelgateway.co", "www.modelgateway.co"}),
    key_target="chatbrain/modelgateway",
    key_env=("MODELGATEWAY_API_KEY", "MODEL_GATEWAY_API_KEY"),
    status_url="https://www.modelgateway.co/api/perf-metrics/summary",
    routing_note="ModelGateway passes each request to one of its marketplace sellers.",
)

DEFAULT = MODELGATEWAY.name
# Only ModelGateway may receive real chat (AGENTS.md). A new entry here needs the owner's word.
REGISTRY: dict[str, Provider] = {MODELGATEWAY.name: MODELGATEWAY}


def names() -> tuple[str, ...]:
    return tuple(REGISTRY)


def get(name: str) -> Provider:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown model provider {name!r}") from None


def hosted(nr: object) -> Provider | None:
    """The hosted provider behind a narrator, or None for the local model (or no model)."""
    entry = getattr(nr, "entry", None)
    return entry if isinstance(entry, Provider) else None
