"""The page's sign-in routes: absent unless CHATBRAIN_ACCOUNTS=1, guarded like the rest of the page,
and never answering a token, a login or an ID. Made-up chat (``pagekit``) and made-up providers
(``accountkit``) in tmp_path."""

from __future__ import annotations

import json
import re
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient

import accountkit as ak
import pagekit
from chatbrain import cli
from chatbrain.accounts import commands
from chatbrain.page import app as app_mod

ORIGIN = {"origin": f"http://{app_mod.HOST}:{app_mod.PORT}"}
JSON = {**ORIGIN, "content-type": "application/json"}
NEVER = ("login", "display_name", "user_id", "access_token", "refresh_token", "device_code", "account_id", "token")


@pytest.fixture
def world(tmp_path):
    w = pagekit.build_world(tmp_path)
    yield w
    w.store.close()


def page(world, accounts=None) -> TestClient:
    app = app_mod.create_app(
        world.store, pagekit.SCHEME, world.models, imported_dir=world.tmp / "imported",
        clock=lambda: pagekit.NOW, hourly=False, accounts=accounts,
    )  # fmt: skip
    return TestClient(app, base_url=f"http://{app_mod.HOST}:{app_mod.PORT}")


def through(c: TestClient) -> httpx.MockTransport:
    """The running page as the CLI's ``httpx`` transport. Starlette's TestClient is built on
    ``httpx2`` when that is installed, and its own transport then can't serve an ``httpx.Client``."""

    def handle(request: httpx.Request) -> httpx.Response:
        sent = [(k, v) for k, v in request.headers.multi_items() if k.lower() not in ("host", "content-length")]
        r = c.request(request.method, str(request.url), content=request.content, headers=sent, follow_redirects=False)
        back = [(k, v) for k, v in r.headers.multi_items() if k.lower() not in ("content-length", "content-encoding")]
        return httpx.Response(r.status_code, headers=back, content=r.content)

    return httpx.MockTransport(handle)


def keys(obj) -> set[str]:
    if isinstance(obj, dict):
        return set(obj) | {k for v in obj.values() for k in keys(v)}
    if isinstance(obj, list):
        return {k for v in obj for k in keys(v)}
    return set()


def clean(r) -> dict:
    """The reply's JSON, checked for anything a reply must never carry."""
    for s in (*ak.SECRETS, "fakechan99"):
        assert s not in r.text, s
    body = r.json()
    assert not keys(body) & set(NEVER), keys(body) & set(NEVER)
    return body


def post(c, path, body=None, headers=JSON):
    return c.post(path, content=json.dumps(body or {}), headers=headers)


def test_no_account_routes_without_the_flag(world):
    c = pagekit.client(world)
    for path in ("/api/v1/account", "/api/v1/me/channels", "/auth/kick/callback?code=x&state=y"):
        assert c.get(path).status_code == 404, path
    assert post(c, "/api/v1/account/twitch/start").status_code == 404
    assert c.app.state.accounts is None


def test_the_flag_builds_sign_ins_from_the_environment(world, monkeypatch):
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", "1")
    c = page(world)
    body = clean(c.get("/api/v1/account"))
    assert body["providers"]["twitch"]["set_up"] is False and body["streampulse"]["set_up"] is False
    r = post(c, "/api/v1/account/twitch/start")
    assert r.status_code == 409 and "CHATBRAIN_TWITCH_CLIENT_ID" in r.json()["error"]
    assert clean(c.get("/api/v1/me/channels"))["order"] == "none"


def test_twitch_sign_in_over_the_page_gives_home_its_channels(world):
    fake = ak.Fake()
    c = page(world, ak.accounts(world.store, fake))
    start = clean(post(c, "/api/v1/account/twitch/start"))
    assert start["user_code"] == "FAKECODE"
    assert [clean(post(c, "/api/v1/account/twitch/poll"))["state"] for _ in range(3)] == ["pending", "slow_down", "signed_in"]
    got = clean(c.get("/api/v1/me/channels"))
    assert got["order"] == "twitch_follows" and got["signed_in"] == {"twitch": True, "kick": False}
    first = got["channels"][0]
    assert first["channel"] == "fakechan01" and first["followed"] and first["streams"] == 2  # the made-up world's two streams
    assert [c_["channel"] for c_ in got["channels"]] == ["fakechan01", "fakechan02", "fakechan03", "fakechan04"]
    assert all(c_["streams"] == 0 for c_ in got["channels"][1:])
    assert c.get("/api/v1/me/channels").headers["cache-control"] == "no-store"
    assert clean(post(c, "/api/v1/account/sync"))["synced"] == {"twitch": 4, "streampulse": "not_linked"}
    assert clean(post(c, "/api/v1/account/twitch/sign-out")) == {"signed_out": True}
    assert clean(c.get("/api/v1/me/channels"))["channels"] == []


def test_posts_take_json_from_the_page_only(world):
    c = page(world, ak.accounts(world.store, ak.Fake()))
    assert post(c, "/api/v1/account/twitch/start", headers=ORIGIN).status_code == 415
    assert c.post("/api/v1/account/twitch/start", content="x" * 300, headers=JSON).status_code == 413
    evil = {"origin": "http://evil.fake.test", "content-type": "application/json"}
    assert post(c, "/api/v1/account/twitch/start", headers=evil).status_code == 403
    cross = {**JSON, "sec-fetch-site": "cross-site"}
    assert post(c, "/api/v1/account/twitch/sign-out", headers=cross).status_code == 403
    rebound = TestClient(c.app, base_url="http://fake-rebind.test:14612")
    assert rebound.get("/api/v1/me/channels").status_code == 400  # a DNS name pointed at 127.0.0.1
    assert post(c, "/api/v1/account/youtube/sign-out").status_code == 404


def test_kick_callback_finishes_a_sign_in_started_on_the_page(world):
    fake = ak.Fake()
    c = page(world, ak.accounts(world.store, fake))
    url = clean(post(c, "/api/v1/account/kick/start"))["authorize_url"]
    state = parse_qs(urlsplit(url).query)["state"][0]
    r = c.get("/auth/kick/callback", params={"code": "made-up-kick-code", "state": "made-up-other"})
    assert r.status_code == 400 and "started here" in r.text  # escaped: wasn&#39;t
    r = c.get("/auth/kick/callback", params={"error": "access_denied", "state": state})
    assert r.status_code == 400 and "declined" in r.text
    r = c.get("/auth/kick/callback", params={"code": "made-up-kick-code", "state": state})
    assert r.status_code == 200 and "Signed in with Kick" in r.text
    for s in ak.SECRETS:
        assert s not in r.text
    got = clean(c.get("/api/v1/me/channels"))
    assert got["order"] == "kick_own" and got["channels"][0] == {
        "channel": "fakechan05", "provider": "kick", "rank": 0, "mine": True, "followed": False,
        "streams": 0, "last_started_at": None,
    }  # fmt: skip
    assert c.get("/auth/kick/callback", params={"code": "made-up-kick-code", "state": state}).status_code == 400


def test_streampulse_link_over_the_page(world):
    fake = ak.Fake()
    c = page(world, ak.accounts(world.store, fake))
    start = clean(post(c, "/api/v1/account/streampulse/start"))
    assert start["code"] == "ABCDE-F0123"
    assert start["approve_url"].endswith("#code=ABCDEF0123")
    assert [clean(post(c, "/api/v1/account/streampulse/poll"))["state"] for _ in range(2)] == ["pending", "linked"]
    assert clean(c.get("/api/v1/account"))["streampulse"] == {"set_up": True, "linked": True}
    fake.sp_error = "twitch_sign_in_required"
    post(c, "/api/v1/account/streampulse/start")
    r = post(c, "/api/v1/account/streampulse/poll")
    assert r.status_code == 502 and "Twitch only" in r.json()["error"]


# --- StreamPulse: Link with Twitch -------------------------------------------------------------------

FINISH = "/api/v1/account/streampulse/twitch/finish"
# What the return page's script sends: the browser's own Origin and Sec-Fetch-Site for a same-origin fetch.
SCRIPT = {**JSON, "sec-fetch-site": "same-origin"}


def twitch_state(start: dict) -> str:
    return parse_qs(urlsplit(start["authorize_url"]).query)["state"][0]


def no_flow_secrets(text: str) -> None:
    for s in (ak.ID_TOKEN, ak.FLOW_SECRET, "made-up-id-token", ak.TWITCH_NAME, "made-up-sp-tw"):
        assert s not in text, s


def test_link_with_twitch_over_the_page(world, caplog, capsys):
    caplog.set_level("DEBUG")
    fake = ak.Fake()
    c = page(world, ak.accounts(world.store, fake))
    start = clean(post(c, "/api/v1/account/streampulse/twitch/start"))
    assert set(start) == {"authorize_url", "expires_in"} and start["expires_in"] == 180
    assert parse_qs(urlsplit(start["authorize_url"]).query)["redirect_uri"] == ["http://127.0.0.1:14612/auth/streampulse/twitch"]
    assert clean(post(c, "/api/v1/account/streampulse/twitch/poll")) == {"state": "pending"}
    # Twitch sends the viewer back; the sign-in is after "#", so the page request carries none of it.
    r = c.get("/auth/streampulse/twitch")
    assert r.status_code == 200 and "Linking StreamPulse" in r.text
    got = post(c, FINISH, {"state": twitch_state(start), "id_token": ak.ID_TOKEN}, headers=SCRIPT)
    assert got.status_code == 200 and clean(got) == {"state": "linked"}
    assert clean(post(c, "/api/v1/account/streampulse/twitch/poll")) == {"state": "linked"}
    assert clean(c.get("/api/v1/account"))["streampulse"] == {"set_up": True, "linked": True}
    # A replay of the same return is refused.
    again = post(c, FINISH, {"state": twitch_state(start), "id_token": ak.ID_TOKEN}, headers=SCRIPT)
    assert again.status_code == 400 and "already used" in clean(again)["error"]
    # No ID token, flow secret or Twitch name in any log line or printed output.
    out = capsys.readouterr()
    no_flow_secrets(caplog.text + out.out + out.err)


def test_the_return_page_runs_a_script_file_the_csp_allows(world):
    c = page(world, ak.accounts(world.store, ak.Fake()))
    for path in ("/auth/streampulse/twitch", "/auth/streampulse/twitch?error=access_denied&state=made-up"):
        r = c.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
        csp = r.headers["content-security-policy"]
        assert "script-src 'self';" in csp and "connect-src 'self'" in csp
        scripts = re.findall(r"<script\b[^>]*>", r.text)
        assert '<script src="/static/twitch-return.js">' in scripts
        assert all("src=" in tag for tag in scripts)  # no inline script: the CSP would block it
        assert "access_denied" not in r.text  # nothing from the address is echoed
    js = c.get("/static/twitch-return.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    for needed in ("location.hash", "location.search", "history.replaceState", FINISH, '"Content-Type": "application/json"'):
        assert needed in js.text, needed
    # The address is wiped before the sign-in is posted, and the script logs nothing.
    assert js.text.index("history.replaceState") < js.text.index("fetch(")
    assert "console." not in js.text and "localStorage" not in js.text and "sessionStorage" not in js.text


def test_link_with_twitch_errors_over_the_page(world):
    fake = ak.Fake()
    c = page(world, ak.accounts(world.store, fake))
    start = clean(post(c, "/api/v1/account/streampulse/twitch/start"))
    state = twitch_state(start)
    r = post(c, FINISH, {"state": "f" * 32, "id_token": ak.ID_TOKEN}, headers=SCRIPT)
    assert r.status_code == 400 and clean(r)["error"] == "This Twitch sign-in wasn't started here, or was already used. Start again."
    for odd in ({"state": 5}, {"state": state, "id_token": ["x"]}, ["x"]):
        r = c.post(FINISH, content=json.dumps(odd), headers=SCRIPT)
        assert r.status_code == 400, odd
    assert c.post(FINISH, content="{", headers=SCRIPT).status_code == 400
    assert c.post(FINISH, content=json.dumps({"state": "x" * 9000}), headers=SCRIPT).status_code == 413
    assert post(c, FINISH, {"state": state}, headers=ORIGIN).status_code == 415
    evil = {"origin": "http://evil.fake.test", "content-type": "application/json"}
    assert post(c, FINISH, {"state": state, "id_token": ak.ID_TOKEN}, headers=evil).status_code == 403
    assert post(c, FINISH, {"state": state, "id_token": ak.ID_TOKEN}, headers={**JSON, "sec-fetch-site": "cross-site"}).status_code == 403
    assert clean(post(c, "/api/v1/account/streampulse/twitch/poll")) == {"state": "pending"}  # none of that spent it
    r = post(c, FINISH, {"state": state, "error": "access_denied"}, headers=SCRIPT)
    assert r.status_code == 400 and clean(r)["error"] == "You declined on Twitch, so BrainChat isn't linked."
    assert clean(post(c, "/api/v1/account/streampulse/twitch/poll")) == {
        "state": "denied", "message": "You declined on Twitch, so BrainChat isn't linked.",
    }  # fmt: skip
    fake.tw_start = "surface_unavailable"
    r = post(c, "/api/v1/account/streampulse/twitch/start")
    assert r.status_code == 502 and clean(r)["error"] == "StreamPulse isn't set up to take a Twitch sign-in from BrainChat yet."
    fake.tw_start = None
    start = clean(post(c, "/api/v1/account/streampulse/twitch/start"))
    fake.tw_finish = "down"
    r = post(c, FINISH, {"state": twitch_state(start), "id_token": ak.ID_TOKEN}, headers=SCRIPT)
    assert r.status_code == 502 and clean(r)["error"] == "StreamPulse couldn't be reached (ConnectError)."
    assert clean(c.get("/api/v1/account"))["streampulse"]["linked"] is False


def test_link_with_twitch_is_off_without_the_flag(world):
    c = pagekit.client(world)
    assert c.get("/auth/streampulse/twitch").status_code == 404
    assert post(c, "/api/v1/account/streampulse/twitch/start").status_code == 404


@pytest.mark.parametrize(
    "returned,code,says",
    [({"id_token": ak.ID_TOKEN}, 0, "streampulse: linked"),
     ({"error": "access_denied"}, 1, "streampulse: not linked. You declined on Twitch, so BrainChat isn't linked.")],
)  # fmt: skip
def test_the_cli_links_with_twitch_through_the_running_page(world, monkeypatch, caplog, capsys, returned, code, says):
    caplog.set_level("DEBUG")
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", "1")
    c = page(world, ak.accounts(world.store, ak.Fake()))
    opened: list[str] = []

    def wait(_seconds):  # while the CLI waits, Twitch sends the viewer back to the page
        if len(opened) == 1:
            state = parse_qs(urlsplit(opened[0]).query)["state"][0]
            post(c, FINISH, {"state": state, **returned}, headers=SCRIPT)
            opened.append("returned")

    out: list[str] = []
    got = commands.run(
        world.store, "link", None, twitch=True, sleep=wait, open_url=opened.append,
        page_transport=through(c), out=out.append,
    )  # fmt: skip
    assert got == code and out[-1] == says, out
    assert opened[0].startswith("https://id.twitch.tv/oauth2/authorize?")
    printed = capsys.readouterr()
    no_flow_secrets("\n".join(out) + caplog.text + printed.out + printed.err)
    if code == 0:  # linked: a second run says so and starts nothing
        assert commands.run(
            world.store, "link", None, twitch=True, sleep=wait, open_url=opened.append,
            page_transport=through(c), out=out.append,
        ) == 0  # fmt: skip
        assert "already linked" in out[-1]


def test_the_cli_says_twitch_goes_with_link_only(world, monkeypatch):
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", "1")
    out: list[str] = []
    assert commands.run(world.store, "signin", "twitch", twitch=True, out=out.append) == 2
    assert out == ["account: --twitch goes with link only"]
    assert cli._parser().parse_args(["account", "link", "--twitch"]).twitch is True
