"""The sign-ins together: start and finish each, keep the channel list fresh, sign out.

``Accounts`` is what the page and ``chatbrain account`` use. It holds a started Twitch device code,
started Kick sign-ins, a started StreamPulse link and a started Link with Twitch in memory only, the
tokens in a ``TokenStore`` (Credential Manager unless a test passes another), and writes the channel
list to the store's ``account_channels``. Network calls run outside its lock.
"""

from __future__ import annotations

import hmac
import os
import sys
import threading
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Any

import httpx

from .. import keystore
from ..export_format import iso
from . import PROVIDERS, AccountError, CredentialTokens, ProviderError, Tokens, TokenStore
from . import kick as kick_mod
from . import streampulse as sp_mod
from . import twitch as twitch_mod

PENDING_MAX = 5  # Kick sign-ins started and not finished, kept at once
TWITCH_LINK_MISMATCH = "This Twitch sign-in wasn't started here, or was already used. Start again."
TWITCH_LINK_DENIED = "You declined on Twitch, so BrainChat isn't linked."
TWITCH_LINK_EXPIRED = sp_mod.TWITCH_REFUSED["flow_invalid_or_expired"][1]


class Accounts:
    def __init__(
        self,
        store: Any,
        clock: Callable[[], datetime],
        *,
        tokens: TokenStore,
        twitch: twitch_mod.Twitch | None = None,
        kick: kick_mod.Kick | None = None,
        streampulse: sp_mod.StreamPulse | None = None,
    ) -> None:
        self.store = store
        self.clock = clock
        self.tokens = tokens
        self.twitch = twitch
        self.kick = kick
        self.streampulse = streampulse
        self._lock = threading.Lock()
        self._sync_lock = threading.Lock()  # one sync at a time: Twitch refresh tokens work once
        self._device: tuple[twitch_mod.DeviceStart, datetime] | None = None
        self._kick_pending: dict[str, kick_mod.Pending] = {}
        self._link: tuple[sp_mod.LinkStart, datetime] | None = None
        self._twitch_flow: sp_mod.TwitchFlow | None = None  # one Link with Twitch at a time
        self._twitch_outcome: dict[str, str] | None = None  # how the last one ended, for its poll

    @classmethod
    def from_env(
        cls,
        store: Any,
        clock: Callable[[], datetime],
        *,
        tokens: TokenStore | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> Accounts:
        """Each sign-in is set up only when its settings are: a client ID (and, for Kick, a broker
        or the owner's secret; for StreamPulse, both origins). A bad setting leaves that one off."""
        env = os.environ
        twitch = kick = sp = None
        if env.get(twitch_mod.CLIENT_ID_ENV, "").strip():
            try:
                twitch = twitch_mod.Twitch(env[twitch_mod.CLIENT_ID_ENV], transport=transport)
            except ValueError as e:
                print(f"accounts: Twitch sign-in off: {e}", file=sys.stderr)
        kick_id = env.get(kick_mod.CLIENT_ID_ENV, "").strip()
        if kick_id:
            broker = env.get(kick_mod.BROKER_ENV, "").strip() or None
            secret = None if broker else keystore.read_secret(kick_mod.SECRET_TARGET)
            try:
                kick = kick_mod.Kick(kick_id, secret=secret, broker=broker, transport=transport)
            except ValueError as e:
                print(f"accounts: Kick sign-in off: {e}", file=sys.stderr)
        api, site = env.get(sp_mod.API_ENV, "").strip(), env.get(sp_mod.SITE_ENV, "").strip()
        if api or site:
            try:
                sp = sp_mod.StreamPulse(api, site, transport=transport)
            except ValueError as e:
                print(f"accounts: StreamPulse link off: {e}", file=sys.stderr)
        return cls(store, clock, tokens=tokens or CredentialTokens(), twitch=twitch, kick=kick, streampulse=sp)

    def close(self) -> None:
        for p in (self.twitch, self.kick, self.streampulse):
            if p is not None:
                p.close()

    # --- what the page shows ------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Which sign-ins are set up and signed in. No token, login, user ID or account ID."""
        rows = self.store.account_channels()
        providers: dict[str, Any] = {}
        for name, p in (("twitch", self.twitch), ("kick", self.kick)):
            tok = self.tokens.get(name) if p is not None else None
            mine = [r for r in rows if r[0] == name]
            providers[name] = {
                "set_up": p is not None,
                "signed_in": tok is not None,
                "scopes": list(tok.scopes) if tok is not None else [],
                "channels": len(mine),
                "synced_at": iso(max(r[4] for r in mine)) if mine else None,
            }
        if self.kick is not None:
            providers["kick"]["via"] = self.kick.via
        sp_tok = self.tokens.get("streampulse") if self.streampulse is not None else None
        return {
            "version": 1,
            "providers": providers,
            "streampulse": {"set_up": self.streampulse is not None, "linked": sp_tok is not None},
        }

    def channels(self, streams: Iterable[Any]) -> dict[str, Any]:
        """The signed-in channel list for Home: the viewer's own channel first, then followed
        channels in Twitch's order, each with BrainChat's stream count and newest stream start.

        Kick channels count no streams: BrainChat imports Twitch chat only."""
        per: dict[str, tuple[int, datetime]] = {}
        for s in streams:
            n, newest = per.get(s.channel, (0, s.start))
            per[s.channel] = (n + 1, max(newest, s.start))
        rows = self.store.account_channels()
        out = []
        for provider, channel, pos, mine, _synced in sorted(rows, key=lambda r: (not r[3], r[0] != "twitch", r[2])):
            n, newest = per.get(channel, (0, None)) if provider == "twitch" else (0, None)
            out.append(
                {
                    "channel": channel,
                    "provider": provider,
                    "rank": pos,
                    "mine": bool(mine),
                    "followed": provider == "twitch" and not mine,
                    "streams": n,
                    "last_started_at": iso(newest) if newest is not None else None,
                }
            )
        twitch_rows = [r for r in rows if r[0] == "twitch"]
        return {
            "version": 1,
            "order": "twitch_follows" if twitch_rows else ("kick_own" if rows else "none"),
            "signed_in": {name: self.tokens.get(name) is not None for name in PROVIDERS},
            "synced_at": iso(max(r[4] for r in rows)) if rows else None,
            "channels": out,
        }

    # --- Twitch -------------------------------------------------------------------------------

    def _need(self, provider: Any, name: str, setting: str) -> Any:
        if provider is None:
            raise AccountError(409, f"{name} isn't set up here: set {setting}.")
        return provider

    def twitch_start(self) -> dict[str, Any]:
        tw = self._need(self.twitch, "Twitch sign-in", twitch_mod.CLIENT_ID_ENV)
        try:
            start = tw.start()
        except ProviderError as e:
            raise AccountError(502, e.message) from None
        with self._lock:
            self._device = (start, self.clock())
        return {
            "user_code": start.user_code,
            "verification_uri": start.verification_uri,
            "expires_in": start.expires_in,
            "interval": start.interval,
        }

    def twitch_poll(self) -> str:
        """``pending``, ``slow_down`` (wait 5 s longer between polls), ``signed_in``, ``expired``,
        ``denied`` or ``none`` (nothing started)."""
        tw = self._need(self.twitch, "Twitch sign-in", twitch_mod.CLIENT_ID_ENV)
        with self._lock:
            device = self._device
        if device is None:
            return "none"
        start, at = device
        now = self.clock()
        if (now - at).total_seconds() > start.expires_in:
            self._clear_device(start)
            return "expired"
        try:
            got = tw.poll(start.device_code, now)
        except ProviderError as e:
            self._clear_device(start)
            if e.kind in ("denied", "expired"):
                return e.kind
            raise AccountError(502, e.message) from None
        if isinstance(got, str):
            return got  # pending or slow_down
        self._clear_device(start)
        self.tokens.put("twitch", got)
        self._sync_quietly("twitch")
        return "signed_in"

    def _clear_device(self, start: twitch_mod.DeviceStart) -> None:
        with self._lock:
            if self._device is not None and self._device[0] is start:
                self._device = None

    # --- Kick ---------------------------------------------------------------------------------

    def kick_begin(self) -> str:
        k = self._need(self.kick, "Kick sign-in", f"{kick_mod.CLIENT_ID_ENV} and a broker or the owner's secret")
        now = self.clock()
        url, pending = k.begin(now)
        with self._lock:
            live = {s: p for s, p in self._kick_pending.items() if now - p.made_at <= kick_mod.PENDING_FOR}
            while len(live) >= PENDING_MAX:
                live.pop(min(live, key=lambda s: live[s].made_at))
            live[pending.state] = pending
            self._kick_pending = live
        return url

    def kick_finish(self, state: str, code: str) -> None:
        k = self._need(self.kick, "Kick sign-in", kick_mod.CLIENT_ID_ENV)
        with self._lock:
            pending = self._kick_pending.pop(state, None) if state else None
        if pending is None:
            raise AccountError(400, "This Kick sign-in wasn't started here, or was already used. Start again.")
        try:
            got = k.finish(pending, state, code, self.clock())
        except ProviderError as e:
            raise AccountError(400 if e.kind in ("expired", "denied") else 502, e.message) from None
        self.tokens.put("kick", got)
        self._sync_quietly("kick")

    # --- StreamPulse link ---------------------------------------------------------------------

    def link_start(self) -> dict[str, Any]:
        sp = self._need(self.streampulse, "The StreamPulse link", f"{sp_mod.API_ENV} and {sp_mod.SITE_ENV}")
        try:
            start = sp.start()
        except ProviderError as e:
            raise AccountError(502, e.message) from None
        with self._lock:
            self._link = (start, self.clock())
        return {"code": start.code, "approve_url": start.approve_url, "interval": start.interval}

    def link_poll(self) -> str:
        """``pending``, ``slow_down``, ``linked``, ``expired``, ``denied`` or ``none``."""
        sp = self._need(self.streampulse, "The StreamPulse link", sp_mod.API_ENV)
        with self._lock:
            link = self._link
        if link is None:
            return "none"
        start, _at = link
        try:
            got = sp.poll(start.polling_secret)
        except ProviderError as e:
            with self._lock:
                self._link = None
            if e.kind in ("denied", "expired"):
                return e.kind
            raise AccountError(502, e.message) from None
        if isinstance(got, str):
            return got  # pending or slow_down
        with self._lock:
            self._link = None
        self.tokens.put("streampulse", got)
        return "linked"

    # --- StreamPulse link through Twitch's page (accounts that sign in with Twitch only) --------

    def twitch_link_start(self) -> dict[str, Any]:
        """Start a Link with Twitch: Twitch's page to open, and how many seconds it has. A new start
        replaces one not finished."""
        sp = self._need(self.streampulse, "The StreamPulse link", f"{sp_mod.API_ENV} and {sp_mod.SITE_ENV}")
        now = self.clock()
        try:
            flow = sp.twitch_start(now)
        except ProviderError as e:
            raise AccountError(502, e.message) from None
        with self._lock:
            self._twitch_flow, self._twitch_outcome = flow, None
        return {"authorize_url": flow.authorize_url, "expires_in": max(1, int((flow.expires_at - now).total_seconds()))}

    def twitch_link_poll(self) -> dict[str, str]:
        """``{"state": pending | linked | denied | expired | failed | none}``; denied, expired and
        failed carry a one-sentence ``message``. ``none``: nothing started since the page started."""
        self._need(self.streampulse, "The StreamPulse link", sp_mod.API_ENV)
        with self._lock:
            flow = self._twitch_flow
            if flow is not None and self.clock() >= flow.expires_at:
                self._twitch_flow, flow = None, None
                self._twitch_outcome = {"state": "expired", "message": TWITCH_LINK_EXPIRED}
            outcome = self._twitch_outcome
        if flow is not None:
            return {"state": "pending"}
        return dict(outcome) if outcome is not None else {"state": "none"}

    def twitch_link_finish(self, state: str, id_token: str = "", error: str = "") -> None:
        """Twitch's return, posted by the page's return script. ``state`` must name the one flow
        started here, which is spent at once whatever follows; any other ``state`` is refused and
        leaves that flow alone. The ID token goes to StreamPulse only."""
        sp = self._need(self.streampulse, "The StreamPulse link", sp_mod.API_ENV)
        with self._lock:
            flow = self._twitch_flow
            if flow is None or not state or not hmac.compare_digest(state.encode(), flow.flow_id.encode()):
                raise AccountError(400, TWITCH_LINK_MISMATCH)
            self._twitch_flow = None
        if error == "access_denied":
            raise self._twitch_ended("denied", TWITCH_LINK_DENIED, 400)
        if error:
            raise self._twitch_ended("failed", "Twitch didn't finish the sign-in. Start again.", 400)
        if self.clock() >= flow.expires_at:
            raise self._twitch_ended("expired", TWITCH_LINK_EXPIRED, 400)
        if len(id_token) > sp_mod.ID_TOKEN_MAX or not sp_mod.ID_TOKEN.fullmatch(id_token):
            raise self._twitch_ended("failed", "Twitch sent back no usable sign-in. Start again.", 400)
        try:
            got = sp.twitch_finish(flow, id_token)
        except ProviderError as e:
            expired = e.kind == "expired"
            raise self._twitch_ended("expired" if expired else "failed", e.message, 400 if expired else 502) from None
        self.tokens.put("streampulse", got)
        with self._lock:
            self._twitch_outcome = {"state": "linked"}

    def _twitch_ended(self, state: str, message: str, status: int) -> AccountError:
        with self._lock:
            self._twitch_outcome = {"state": state, "message": message}
        return AccountError(status, message)

    # --- keeping it fresh ---------------------------------------------------------------------

    def _refreshed(self, name: str, tok: Tokens, refresh: Callable[[str], Tokens]) -> Tokens:
        """Swap ``tok``'s refresh token for a new pair and keep it at once (it works once). When
        the provider refuses because another process (the CLI beside the page) already swapped it,
        take the pair that process stored instead of signing out."""
        assert tok.refresh_token is not None
        try:
            new = refresh(tok.refresh_token)
        except ProviderError as e:
            stored = self.tokens.get(name) if e.kind == "signed_out" else None
            if stored is not None and stored.refresh_token != tok.refresh_token:
                return stored
            raise
        self.tokens.put(name, new)
        return new

    def _live_twitch(self) -> tuple[Tokens, twitch_mod.Validated]:
        tw = self.twitch
        tok = self.tokens.get("twitch")
        if tw is None or tok is None:
            raise ProviderError("signed_out", "Not signed in with Twitch.")
        checked = tw.validate(tok.access_token)
        if checked is None and tok.refresh_token:
            tok = self._refreshed("twitch", tok, lambda rt: tw.refresh(rt, self.clock()))
            checked = tw.validate(tok.access_token)
        if checked is None:
            raise ProviderError("signed_out", "Twitch ended the sign-in. Sign in again.")
        return tok, checked

    def _live_kick(self) -> Tokens:
        tok = self.tokens.get("kick")
        if self.kick is None or tok is None:
            raise ProviderError("signed_out", "Not signed in with Kick.")
        if tok.expired(self.clock()) and tok.refresh_token:
            k = self.kick
            tok = self._refreshed("kick", tok, lambda rt: k.refresh(rt, self.clock()))
        return tok

    def sync(self, provider: str | None = None) -> dict[str, Any]:
        """Re-read each signed-in channel list (or ``provider``'s) and store it.

        Returns ``{provider: count}``, or ``{provider: "signed_out" | "failed"}``. A sign-in the
        provider ended loses its token; its channels stay until the viewer signs out."""
        with self._sync_lock:
            return self._sync(provider)

    def _sync(self, provider: str | None) -> dict[str, Any]:
        now = self.clock()
        out: dict[str, Any] = {}
        names = [provider] if provider else [p for p in PROVIDERS if self.tokens.get(p) is not None]
        for name in names:
            try:
                if name == "twitch":
                    tok, checked = self._live_twitch()
                    logins = self.twitch.followed(tok.access_token, checked.user_id)  # type: ignore[union-attr]
                    out[name] = self.store.put_account_channels("twitch", logins, mine=False, now=now)
                elif name == "kick":
                    tok = self._live_kick()
                    slug = self.kick.own_channel(tok.access_token)  # type: ignore[union-attr]
                    out[name] = self.store.put_account_channels("kick", [slug] if slug else [], mine=True, now=now)
                else:
                    raise AccountError(404, "No such sign-in.")
            except ProviderError as e:
                if e.kind == "signed_out":
                    self.tokens.drop(name)
                out[name] = "signed_out" if e.kind == "signed_out" else "failed"
        if self.streampulse is not None and provider is None:
            out["streampulse"] = self._renew_link()
        return out

    def _renew_link(self) -> str:
        """Renew an expired device token, then ask StreamPulse whether the link still stands, so a
        link ended on its site (or by a revoked refresh family) loses its token at the next hourly
        check, not when the 30-day token runs out. The refresh token is spent only on expiry:
        StreamPulse ends an email account's link when a refresh reply is lost. An outage keeps it."""
        sp = self.streampulse
        tok = self.tokens.get("streampulse")
        if tok is None or sp is None:
            return "not_linked"
        try:
            if tok.expired(self.clock()) and tok.refresh_token:
                tok = self._refreshed("streampulse", tok, sp.refresh)
            sp.check(tok.access_token)
            return "linked"
        except ProviderError as e:
            if e.kind != "signed_out":
                return "failed"
            stored = self.tokens.get("streampulse")
            if stored is not None and stored.access_token != tok.access_token:
                return "linked"  # another process (the CLI beside the page) renewed it meanwhile
            self.tokens.drop("streampulse")
            return "signed_out"

    def _sync_quietly(self, provider: str) -> None:
        try:
            self.sync(provider)
        except Exception as e:  # the sign-in itself is stored; the hourly sync tries again
            print(f"accounts: {provider} sync failed ({type(e).__name__})", file=sys.stderr)

    def hourly(self) -> None:
        """At page start and every hour: Twitch asks apps to validate tokens that often."""
        try:
            self.sync()
        except Exception as e:  # keep serving
            print(f"accounts: hourly sync failed ({type(e).__name__})", file=sys.stderr)

    def sign_out(self, name: str) -> bool:
        """End one sign-in (or the StreamPulse link): ask the provider to end the token, forget it,
        and delete its channels. False when there was nothing to end."""
        if name not in (*PROVIDERS, "streampulse"):
            raise AccountError(404, "No such sign-in.")
        tok = self.tokens.get(name)
        try:
            if tok is not None:
                if name == "twitch" and self.twitch is not None:
                    self.twitch.revoke(tok.access_token)
                elif name == "kick" and self.kick is not None:
                    self.kick.revoke(tok.access_token)
                elif name == "streampulse" and self.streampulse is not None:
                    self.streampulse.disconnect(tok.access_token)
        except ProviderError as e:
            print(f"accounts: {name} sign-out: {e.message} Forgetting it here anyway.", file=sys.stderr)
        dropped = self.tokens.drop(name)
        rows = self.store.drop_account_channels(name) if name in PROVIDERS else 0
        return tok is not None or dropped or rows > 0
