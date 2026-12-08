"""The page's sign-in routes, there only when ``CHATBRAIN_ACCOUNTS=1`` (``chatbrain.accounts``).

All sit behind the page's own guards: the Host check (``127.0.0.1`` or ``localhost`` only, so a
rebinding DNS name is refused) and the refusal of any change posted from another site. Each POST
also takes only ``application/json``, as ``POST /api/v1/ask`` does. No reply carries a token, a
device code, the viewer's login, name, user ID or account ID.

- ``GET /api/v1/account``: which sign-ins are set up and signed in, and the StreamPulse link;
- ``GET /api/v1/me/channels``: the signed-in channel list for Home (``Accounts.channels``);
- ``POST /api/v1/account/twitch/start`` then ``.../twitch/poll``: the device code sign-in
  (start answers the code to type and Twitch's page; poll answers ``pending``, ``slow_down``
  (poll 5 s less often), ``signed_in``, ``expired``, ``denied`` or ``none``);
- ``POST /api/v1/account/kick/start``: the Kick authorize URL to open; Kick sends the viewer back
  to ``GET /auth/kick/callback?code&state``, which finishes it;
- ``POST /api/v1/account/streampulse/start`` then ``.../streampulse/poll``: the StreamPulse link;
- ``POST /api/v1/account/streampulse/twitch/start`` then ``.../twitch/poll``: the StreamPulse link
  through Twitch's page, for an account that signs in with Twitch only. Start answers Twitch's
  ``authorize_url`` to open and ``expires_in``; poll answers ``pending``, ``linked``, ``denied``,
  ``expired``, ``failed`` or ``none``, with a one-sentence ``message`` when it ended without a link.
  Twitch returns to ``GET /auth/streampulse/twitch`` with the sign-in in the address fragment,
  which never reaches a server: that page's script (``static/twitch-return.js``; the page's CSP
  allows no inline script) posts it to ``POST /api/v1/account/streampulse/twitch/finish`` and
  wipes it from the address bar and history;
- ``POST /api/v1/account/sync``: re-read the channel lists now;
- ``POST /api/v1/account/<twitch|kick|streampulse>/sign-out``.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from ..accounts import AccountError
from ..accounts.service import Accounts
from . import app as app_mod

BODY_MAX = 256
FINISH_MAX = 8192  # Twitch's ID token is a JWT of a kilobyte or two


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


async def _json_only(request: Request, limit: int = BODY_MAX) -> JSONResponse | None:
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        return _error(415, "Send JSON.")
    if len(await request.body()) > limit:
        return _error(413, "The request is too long.")
    return None


def add_routes(app: FastAPI, page: app_mod.Page, accounts: Accounts, render: Callable[..., HTMLResponse]) -> None:
    async def run(request: Request, fn: Callable[[], Any]) -> JSONResponse:
        refused = await _json_only(request)
        if refused is not None:
            return refused
        try:
            return JSONResponse(await run_in_threadpool(fn))
        except AccountError as e:
            return _error(e.status, e.message)

    @app.get("/api/v1/account")
    def account_status() -> JSONResponse:
        return JSONResponse(accounts.status())

    @app.get("/api/v1/me/channels")
    def my_channels() -> JSONResponse:
        return JSONResponse(accounts.channels(page.streams(page.now())))

    @app.post("/api/v1/account/twitch/start")
    async def twitch_start(request: Request) -> JSONResponse:
        return await run(request, accounts.twitch_start)

    @app.post("/api/v1/account/twitch/poll")
    async def twitch_poll(request: Request) -> JSONResponse:
        return await run(request, lambda: {"state": accounts.twitch_poll()})

    @app.post("/api/v1/account/kick/start")
    async def kick_start(request: Request) -> JSONResponse:
        return await run(request, lambda: {"authorize_url": accounts.kick_begin()})

    @app.get("/auth/kick/callback")
    async def kick_callback(code: str = "", state: str = "", error: str = "") -> HTMLResponse:
        # A top-level visit from Kick's site: the state, matched to a sign-in started here, is what vouches.
        if error:
            return render("message.html", 400, title="Not signed in", message="The sign-in was declined on Kick.")
        try:
            await run_in_threadpool(accounts.kick_finish, state, code)
        except AccountError as e:
            return render("message.html", e.status, title="Not signed in", message=e.message)
        return render("message.html", 200, title="Signed in", message="Signed in with Kick. You can close this tab.")

    @app.post("/api/v1/account/streampulse/start")
    async def link_start(request: Request) -> JSONResponse:
        return await run(request, accounts.link_start)

    @app.post("/api/v1/account/streampulse/poll")
    async def link_poll(request: Request) -> JSONResponse:
        return await run(request, lambda: {"state": accounts.link_poll()})

    @app.post("/api/v1/account/streampulse/twitch/start")
    async def twitch_link_start(request: Request) -> JSONResponse:
        return await run(request, accounts.twitch_link_start)

    @app.post("/api/v1/account/streampulse/twitch/poll")
    async def twitch_link_poll(request: Request) -> JSONResponse:
        return await run(request, accounts.twitch_link_poll)

    @app.get("/auth/streampulse/twitch")
    def twitch_link_return() -> HTMLResponse:
        # Twitch's return. The sign-in is in the fragment, so this request carries none of it.
        return render("twitch_return.html")

    @app.post("/api/v1/account/streampulse/twitch/finish")
    async def twitch_link_finish(request: Request) -> JSONResponse:
        refused = await _json_only(request, FINISH_MAX)
        if refused is not None:
            return refused
        try:
            body = json.loads(await request.body())
        except ValueError:
            body = None
        fields = {k: body.get(k, "") for k in ("state", "id_token", "error")} if isinstance(body, dict) else {}
        if not fields or not all(isinstance(v, str) for v in fields.values()):
            return _error(400, "Send state, and id_token or error, as text.")
        try:
            await run_in_threadpool(lambda: accounts.twitch_link_finish(**fields))
        except AccountError as e:
            return _error(e.status, e.message)
        return JSONResponse({"state": "linked"})

    @app.post("/api/v1/account/sync")
    async def sync(request: Request) -> JSONResponse:
        return await run(request, lambda: {"synced": accounts.sync()})

    @app.post("/api/v1/account/{name}/sign-out")
    async def sign_out(name: str, request: Request) -> JSONResponse:
        return await run(request, lambda: {"signed_out": accounts.sign_out(name)})
