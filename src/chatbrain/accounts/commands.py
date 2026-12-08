"""``chatbrain account``: sign in, sign out, re-read the channel lists, link StreamPulse.

- ``status``: which sign-ins are set up and signed in, with channel counts;
- ``signin twitch``: Twitch's device code page opens in the browser; type the code shown, and the
  command waits until Twitch says yes, then reads the followed channels;
- ``signin kick``: asks the running page (``127.0.0.1:14612``, started with ``CHATBRAIN_ACCOUNTS=1``)
  for Kick's sign-in page, opens it, and waits until the page has the sign-in. Kick redirects back
  to the page, so it has to be running;
- ``signout twitch|kick|streampulse``: ends the sign-in at the provider and forgets it here;
- ``sync``: re-reads each signed-in channel list now (the page does it hourly);
- ``link``: links StreamPulse (its site opens; approve the code there);
- ``link --twitch``: links a StreamPulse account that signs in with Twitch only, through Twitch's own
  page. Twitch returns to the running page (started with ``CHATBRAIN_ACCOUNTS=1``), so this asks
  that page to start, opens Twitch's page, and waits until the page has the link;
- ``kick-secret set|clear``: the owner's Kick client secret in Windows Credential Manager, typed in
  hidden. Only for the owner's own PC: a copy others install signs in through the broker.

Output is status and counts only: never a token, a login, a channel name or a user ID.
"""

from __future__ import annotations

import getpass
import sys
import time
import webbrowser
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import httpx

from .. import keystore
from . import FLAG, PROVIDERS, TOKEN_NAMES, AccountError, enabled, json_body
from . import kick as kick_mod
from .service import Accounts

PAGE = "http://127.0.0.1:14612"  # the Kick redirect is registered on this port
KICK_WAIT_S = int(kick_mod.PENDING_FOR.total_seconds())
LINK_WAIT_S = 15 * 60
OFF = f"Sign-ins are off. Set {FLAG}=1 to turn them on (see docs/accounts.md)."


def _utc() -> datetime:
    return datetime.now(timezone.utc)


def run(
    store: Any,
    action: str,
    target: str | None,
    *,
    accounts: Accounts | None = None,
    sleep: Callable[[float], None] = time.sleep,
    open_url: Callable[[str], Any] = webbrowser.open,
    page_transport: httpx.BaseTransport | None = None,
    out: Callable[[str], None] = print,
    twitch: bool = False,
) -> int:
    """One ``chatbrain account`` action. ``twitch``: link through Twitch's page (``link`` only).
    ``accounts``, ``sleep``, ``open_url`` and ``page_transport`` are for tests; by default the
    settings come from the environment."""
    if not enabled():
        out(OFF)
        return 1
    if twitch and action != "link":
        out("account: --twitch goes with link only")
        return 2
    if twitch:
        try:
            return _link_twitch(sleep, open_url, page_transport, out)
        except KeyboardInterrupt:
            out("account: stopped")
            return 1
    own = accounts is None
    acc = accounts if accounts is not None else Accounts.from_env(store, _utc)
    try:
        if action == "status":
            return _status(acc, out)
        if action == "sync":
            return _sync(acc, out)
        if action == "signout":
            if target not in TOKEN_NAMES:
                out(f"account signout: say which: {', '.join(TOKEN_NAMES)}")
                return 2
            ended = acc.sign_out(target)
            out(f"{target}: signed out and forgotten here" if ended else f"{target}: was not signed in")
            return 0
        if action == "signin":
            if target == "twitch":
                return _signin_twitch(acc, sleep, open_url, out)
            if target == "kick":
                return _signin_kick(acc, sleep, open_url, page_transport, out)
            out(f"account signin: say which: {', '.join(PROVIDERS)}")
            return 2
        if action == "link":
            return _link(acc, sleep, open_url, out)
        out(f"account: unknown action {action!r}")
        return 2
    except AccountError as e:
        out(f"account: {e.message}")
        return 1
    except KeyboardInterrupt:
        out("account: stopped")
        return 1
    finally:
        if own:
            acc.close()


def _status(acc: Accounts, out: Callable[[str], None]) -> int:
    st = acc.status()
    for name, p in st["providers"].items():
        if not p["set_up"]:
            out(f"{name}: not set up")
            continue
        via = f", via {p['via'].replace('_', ' ')}" if p.get("via") else ""
        if p["signed_in"]:
            when = f", synced {p['synced_at']}" if p["synced_at"] else ", not synced yet"
            out(f"{name}: signed in, {p['channels']} channel(s){when}{via}")
        else:
            out(f"{name}: set up, not signed in{via}")
    sp = st["streampulse"]
    out("streampulse: linked" if sp["linked"] else ("streampulse: set up, not linked" if sp["set_up"] else "streampulse: not set up"))
    return 0


def _sync(acc: Accounts, out: Callable[[str], None]) -> int:
    got = acc.sync()
    if not got:
        out("sync: nothing signed in")
        return 0
    bad = False
    for name, value in got.items():
        if isinstance(value, int):
            out(f"{name}: {value} channel(s)")
        else:
            out(f"{name}: {value.replace('_', ' ')}")
            bad = bad or value in ("signed_out", "failed")
    return 1 if bad else 0


def _signin_twitch(acc: Accounts, sleep: Callable, open_url: Callable, out: Callable[[str], None]) -> int:
    if acc.tokens.get("twitch") is not None:
        out("twitch: already signed in. To switch accounts: uv run chatbrain account signout twitch")
        return 0
    start = acc.twitch_start()
    out(f"twitch: type the code {start['user_code']} at {start['verification_uri']}")
    out(f"        (opening it now; the code lasts {max(1, start['expires_in'] // 60)} minutes)")
    open_url(start["verification_uri"])
    interval = float(start["interval"])
    for _ in range(int(start["expires_in"] // max(interval, 1.0)) + 5):
        sleep(interval)
        state = acc.twitch_poll()
        if state == "slow_down":
            interval += 5
        elif state == "signed_in":
            n = sum(1 for r in acc.store.account_channels() if r[0] == "twitch")
            out(f"twitch: signed in, {n} followed channel(s) read")
            return 0
        elif state != "pending":
            out(f"twitch: not signed in ({state})")
            return 1
    out("twitch: not signed in (the code ran out)")
    return 1


def _signin_kick(
    acc: Accounts, sleep: Callable, open_url: Callable, transport: httpx.BaseTransport | None, out: Callable[[str], None]
) -> int:
    # The page is on this PC: no proxy from the environment, no redirects.
    with httpx.Client(transport=transport, timeout=httpx.Timeout(10.0), trust_env=False, follow_redirects=False) as http:

        def kick_status() -> dict[str, Any] | None:
            r = http.get(f"{PAGE}/api/v1/account")
            return json_body(r).get("providers", {}).get("kick") if r.status_code == 200 else None

        try:
            before = kick_status()
            if before is None:
                out(f"kick: the running page has sign-ins off. Restart it with {FLAG}=1.")
                return 1
            if before.get("signed_in"):
                out("kick: already signed in. To switch accounts: uv run chatbrain account signout kick")
                return 0
            r = http.post(f"{PAGE}/api/v1/account/kick/start", json={})
            body = json_body(r)
            if r.status_code != 200 or not isinstance(body.get("authorize_url"), str):
                out(f"kick: {body.get('error') or f'the page refused (HTTP {r.status_code})'}")
                return 1
            open_url(body["authorize_url"])
            out("kick: Kick's sign-in page is open in your browser. Approve it there; waiting...")
            for _ in range(KICK_WAIT_S // 2):
                sleep(2)
                now = kick_status()
                if now is not None and now.get("signed_in"):
                    out(f"kick: signed in, {now.get('channels', 0)} channel(s) read (your own)")
                    return 0
        except httpx.HTTPError:
            out(f"kick: the page isn't running. Start it with {FLAG}=1 uv run chatbrain page, then run this again.")
            return 1
    out("kick: not signed in (10 minutes passed). Run this again to start over.")
    return 1


def _link(acc: Accounts, sleep: Callable, open_url: Callable, out: Callable[[str], None]) -> int:
    if acc.tokens.get("streampulse") is not None:
        out("streampulse: already linked. To unlink: uv run chatbrain account signout streampulse")
        return 0
    start = acc.link_start()
    out(f"streampulse: approve the code {start['code']} at {start['approve_url']} (opening it now)")
    open_url(start["approve_url"])
    interval = float(start["interval"])
    for _ in range(int(LINK_WAIT_S // max(interval, 1.0)) + 5):
        sleep(interval)
        state = acc.link_poll()
        if state == "slow_down":
            interval += 5
        elif state == "linked":
            out("streampulse: linked")
            return 0
        elif state != "pending":
            out(f"streampulse: not linked ({state})")
            return 1
    out("streampulse: not linked (the code ran out)")
    return 1


def _link_twitch(sleep: Callable, open_url: Callable, transport: httpx.BaseTransport | None, out: Callable[[str], None]) -> int:
    base = f"{PAGE}/api/v1/account/streampulse/twitch"
    # The page is on this PC: no proxy from the environment, no redirects.
    with httpx.Client(transport=transport, timeout=httpx.Timeout(10.0), trust_env=False, follow_redirects=False) as http:
        try:
            r = http.get(f"{PAGE}/api/v1/account")
            if r.status_code != 200:
                out(f"streampulse: the running page has sign-ins off. Restart it with {FLAG}=1.")
                return 1
            linked = json_body(r).get("streampulse")
            if isinstance(linked, dict) and linked.get("linked"):
                out("streampulse: already linked. To unlink: uv run chatbrain account signout streampulse")
                return 0
            r = http.post(f"{base}/start", json={})
            body = json_body(r)
            if r.status_code != 200 or not isinstance(body.get("authorize_url"), str):
                out(f"streampulse: {body.get('error') or f'the page refused (HTTP {r.status_code})'}")
                return 1
            open_url(body["authorize_url"])
            out("streampulse: Twitch's sign-in page is open in your browser. Approve it there; waiting...")
            expires_in = body.get("expires_in")
            for _ in range((expires_in if isinstance(expires_in, int) else 180) // 2 + 15):
                sleep(2)
                got = json_body(http.post(f"{base}/poll", json={}))
                if got.get("state") == "linked":
                    out("streampulse: linked")
                    return 0
                if got.get("state") != "pending":
                    out(f"streampulse: not linked. {got.get('message') or 'Start again.'}")
                    return 1
        except httpx.HTTPError:
            out(f"streampulse: the page isn't running. Start it with {FLAG}=1 uv run chatbrain page, then run this again.")
            return 1
    out("streampulse: not linked (the Twitch sign-in ran out of time). Run this again to start over.")
    return 1


def kick_secret(action: str | None, *, ask: Callable[[str], str] = getpass.getpass, out: Callable[[str], None] = print) -> int:
    """``chatbrain account kick-secret set|clear``: the owner's Kick client secret. Never printed."""
    if not enabled():
        out(OFF)
        return 1
    try:
        if action == "clear":
            gone = keystore.delete_secret(kick_mod.SECRET_TARGET)
            out("kick secret: removed from Windows Credential Manager" if gone else "kick secret: none stored")
            return 0
        if action != "set":
            out("account kick-secret: say set or clear")
            return 2
        secret = ask("Kick client secret (typed in hidden; Enter stores it): ").strip()
        if not secret or len(secret) > 512 or not secret.isprintable() or any(c.isspace() for c in secret):
            out("kick secret: not stored (empty, too long, or has spaces)")
            return 1
        keystore.write_secret(kick_mod.SECRET_TARGET, secret, "BrainChat: owner's Kick client secret")
    except OSError as e:
        print(f"kick secret: {e}", file=sys.stderr)
        return 1
    out(f"kick secret: stored in Windows Credential Manager ({kick_mod.SECRET_TARGET}). Restart a running page to use it.")
    return 0
