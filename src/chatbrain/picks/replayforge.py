"""BrainChat's client for ReplayForge's pick door (``brainchat.pick/1``) and its device link.

``CHATBRAIN_REPLAYFORGE_API`` is ReplayForge's API origin; unset means the bridge is off.
The token lives in Windows Credential Manager as ``chatbrain/replayforge-link``, bound to
the origin it was issued by, and is never printed or logged. Errors carry fixed text and
an HTTP status: never a token, a code, or a reply body.

What crosses: picks (label codes, counts, VOD times, a fixed-template line) and the
device label ``BrainChat on this PC`` go out; results (codes and a time) come back.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx

from .. import keystore
from ..accounts.streampulse import origin_ok
from ..export_format import ExportRejected, parse_dt
from .body import PICK_ID

API_ENV = "CHATBRAIN_REPLAYFORGE_API"
LINK_TARGET = "chatbrain/replayforge-link"
LABEL = "BrainChat on this PC"
PICKS_PATH = "/v1/sources/brainchat/picks"
FEEDBACK_PATH = "/v1/brainchat/feedback"
# The contract leaves the code-for-token route to this build ("the build task names its route").
# Provisional until ReplayForge names it in INTEGRATION.md.
EXCHANGE_PATH = "/v1/brainchat/device-links/exchange"
SCOPES = frozenset({"picks:create", "feedback:read"})
TIMEOUT_S = 10.0
TOKEN_MAX = 2048
MAX_PICKS = 25  # per request (the contract's 1-25)
FEED_LIMIT = 100

STATUSES = ("drafted", "idea", "refused")
PICK_ERRORS = (
    "invalid_pick", "unknown_field", "unknown_scheme", "unknown_code", "pick_id_conflict",
    "invite_gate_rejected", "source_not_authorized", "source_admission_held",
    "stream_cap_reached", "daily_cap_reached",
)  # fmt: skip
WARNINGS = ("candidate_mismatch", "candidate_already_claimed")
RESULTS = ("kept", "fixed", "skipped")
SKIP_REASONS = ("not_funny", "wrong_moment", "too_long", "chat_misread")
FIXES = ("trim", "caption", "layout", "none")
PICKED = ("A", "B")


class LinkError(Exception):
    """A link step that failed. The message is fixed text plus an HTTP status."""


# --- the token --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Link:
    api: str
    token: str = field(repr=False)

    def to_json(self) -> str:
        return json.dumps({"api": self.api, "token": self.token}, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str | None) -> Link | None:
        try:
            doc = json.loads(text) if text else None
        except ValueError:
            return None
        if not isinstance(doc, dict):
            return None
        api, token = doc.get("api"), _token(doc.get("token"))
        if not isinstance(api, str) or not origin_ok(api) or token is None:
            return None
        return cls(api=api.rstrip("/"), token=token)


class LinkStore(Protocol):
    def get(self) -> Link | None: ...
    def put(self, link: Link) -> None: ...
    def drop(self) -> bool: ...


class CredentialLink:
    """The link in Windows Credential Manager (``chatbrain/replayforge-link``)."""

    def __init__(self, target: str = LINK_TARGET) -> None:
        self.target = target

    def get(self) -> Link | None:
        return Link.from_json(keystore.read_secret(self.target, encoding="utf-8"))

    def put(self, link: Link) -> None:
        keystore.write_secret(self.target, link.to_json(), "BrainChat: ReplayForge link", encoding="utf-8")

    def drop(self) -> bool:
        try:
            return keystore.delete_secret(self.target)
        except OSError:
            return False


class MemoryLink:
    """The link in memory only: for tests and made-up runs."""

    def __init__(self, link: Link | None = None) -> None:
        self.link = link

    def get(self) -> Link | None:
        return self.link

    def put(self, link: Link) -> None:
        self.link = link

    def drop(self) -> bool:
        had, self.link = self.link is not None, None
        return had


def _token(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > TOKEN_MAX or not value.isprintable() or any(ch.isspace() for ch in value):
        return None
    return value


# --- replies ----------------------------------------------------------------------------------------

SendKind = Literal["ok", "relink", "retry", "refused"]


@dataclass(frozen=True)
class PickResult:
    pick_id: str
    status: str
    duplicate: bool = False
    error: str | None = None
    warning: str | None = None
    support_id: str | None = None


@dataclass(frozen=True)
class SendReply:
    kind: SendKind
    results: dict[str, PickResult] = field(default_factory=dict)
    http: int | None = None
    code: str | None = None  # a whole-request refusal's code, or what failed
    retry_after_s: float | None = None


@dataclass(frozen=True)
class FeedItem:
    pick_id: str
    result: str
    reason: str | None
    fix: str
    picked: str | None
    at: str


@dataclass(frozen=True)
class FeedPage:
    kind: Literal["ok", "relink", "retry", "missing"]
    items: tuple[FeedItem, ...] = ()
    next: str | None = None
    dropped: int = 0  # items that failed the check
    http: int | None = None


def _code(value: Any, allowed: Sequence[str]) -> str | None:
    return value if isinstance(value, str) and value in allowed else None


def _support_id(value: Any) -> str | None:
    if isinstance(value, str) and 0 < len(value) <= 64 and value.replace("_", "").replace("-", "").isalnum():
        return value
    return None


def _retry_after(r: httpx.Response) -> float | None:
    try:
        v = float(r.headers.get("Retry-After", ""))
    except ValueError:
        return None
    return v if math.isfinite(v) and v >= 0 else None


def _json(r: httpx.Response) -> dict[str, Any]:
    try:
        body = r.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


# --- the client -------------------------------------------------------------------------------------


class ReplayForge:
    """ReplayForge's pick door at ``api`` (an origin), with ``token`` once linked."""

    def __init__(self, api: str, token: str | None = None, *, transport: httpx.BaseTransport | None = None) -> None:
        if not origin_ok(api):
            raise LinkError(f"{API_ENV} must be an https:// origin (or http:// on 127.0.0.1)")
        self.api = api.rstrip("/")
        self._token = token
        self._http = httpx.Client(
            transport=transport,
            timeout=httpx.Timeout(TIMEOUT_S),
            follow_redirects=False,
            trust_env=transport is None,
            headers={"Accept": "application/json", "User-Agent": "BrainChat-picks/1"},
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> ReplayForge:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _auth(self) -> dict[str, str]:
        if self._token is None:
            raise LinkError("BrainChat isn't linked to ReplayForge yet.")
        return {"Authorization": f"Bearer {self._token}"}

    def exchange(self, code: str) -> tuple[str, frozenset[str]]:
        """Trade the one-time link code for a token. Returns the token and its scopes."""
        try:
            r = self._http.post(f"{self.api}{EXCHANGE_PATH}", json={"code": code, "label": LABEL})
        except httpx.HTTPError as e:
            raise LinkError(f"ReplayForge couldn't be reached ({type(e).__name__}).") from None
        if r.status_code in (400, 401, 404, 410):
            raise LinkError(f"ReplayForge refused the link code (HTTP {r.status_code}): it may be used or expired.")
        if r.status_code not in (200, 201):
            raise LinkError(f"ReplayForge couldn't finish the link (HTTP {r.status_code}).")
        body = _json(r)
        token = _token(body.get("token"))
        scopes = body.get("scopes")
        if token is None or not isinstance(scopes, list) or not all(isinstance(s, str) for s in scopes):
            raise LinkError("ReplayForge's link reply was missing a field.")
        return token, frozenset(scopes)

    def send(self, picks: Sequence[dict[str, Any]]) -> SendReply:
        if not 1 <= len(picks) <= MAX_PICKS:
            raise ValueError("one request carries 1-25 picks")
        try:
            r = self._http.post(f"{self.api}{PICKS_PATH}", json={"picks": list(picks)}, headers=self._auth())
        except httpx.HTTPError as e:
            return SendReply("retry", code=type(e).__name__)
        status = r.status_code
        if status in (401, 403):
            return SendReply("relink", http=status, code=_code(_json(r).get("error"), ("token_invalid", "service_scope_denied")))
        if status in (413, 422):
            return SendReply("refused", http=status, code="too_many_picks" if status == 413 else "invalid_envelope")
        if status != 200:
            return SendReply("retry", http=status, code="rate_limited" if status == 429 else None,
                             retry_after_s=_retry_after(r))  # fmt: skip
        results: dict[str, PickResult] = {}
        raw = _json(r).get("results")
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, dict) or not isinstance(item.get("pick_id"), str):
                continue
            st = _code(item.get("status"), STATUSES)
            if st is None:
                continue
            err = _code(item.get("error"), PICK_ERRORS)
            if st == "refused" and err is None:
                err = "invalid_pick" if item.get("error") is None else "unknown_error"
            results[item["pick_id"]] = PickResult(
                pick_id=item["pick_id"],
                status=st,
                duplicate=item.get("duplicate") is True,
                error=err if st == "refused" else None,
                warning=_code(item.get("warning"), WARNINGS),
                support_id=_support_id(item.get("support_id")),
            )
        return SendReply("ok", results=results, http=status)

    def feedback(self, since: str | None, limit: int = FEED_LIMIT) -> FeedPage:
        params: dict[str, Any] = {"limit": limit}
        if since:
            params["since"] = since
        try:
            r = self._http.get(f"{self.api}{FEEDBACK_PATH}", params=params, headers=self._auth())
        except httpx.HTTPError:
            return FeedPage("retry")
        if r.status_code in (401, 403):
            return FeedPage("relink", http=r.status_code)
        if r.status_code == 404:
            return FeedPage("missing", http=404)  # the contract's feed is built later
        if r.status_code != 200:
            return FeedPage("retry", http=r.status_code)
        body = _json(r)
        raw = body.get("items")
        items: list[FeedItem] = []
        dropped = 0
        for item in raw if isinstance(raw, list) else []:
            it = _feed_item(item)
            if it is None:
                dropped += 1
            else:
                items.append(it)
        nxt = body.get("next")
        nxt = nxt if isinstance(nxt, str) and 0 < len(nxt) <= 200 and nxt.isprintable() else None
        return FeedPage("ok", items=tuple(items), next=nxt, dropped=dropped, http=200)


def _feed_item(item: Any) -> FeedItem | None:
    if not isinstance(item, dict) or set(item) != {"pick_id", "result", "reason", "fix", "picked", "at"}:
        return None
    pid, result, reason, fix, picked, at = (item[k] for k in ("pick_id", "result", "reason", "fix", "picked", "at"))
    if not isinstance(pid, str) or not PICK_ID.fullmatch(pid) or result not in RESULTS or fix not in FIXES:
        return None
    if (result == "skipped") != (reason is not None) or (reason is not None and reason not in SKIP_REASONS):
        return None
    if picked is not None and picked not in PICKED:
        return None
    try:
        parse_dt(at, "at")
    except ExportRejected:
        return None
    return FeedItem(pick_id=pid, result=result, reason=reason, fix=fix, picked=picked, at=at)
