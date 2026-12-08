"""The page's sign-in routes: absent unless CHATBRAIN_ACCOUNTS=1, guarded like the rest of the page,
and never answering a token, a login or an ID. Made-up chat (``pagekit``) and made-up providers
(``accountkit``) in tmp_path."""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

import accountkit as ak
import pagekit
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
