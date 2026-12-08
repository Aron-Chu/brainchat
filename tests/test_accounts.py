"""Sign in with Twitch or Kick, link StreamPulse: providers, the service, the store table and the
``chatbrain account`` command, all on made-up endpoints (``accountkit``) and stores in tmp_path."""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

import accountkit as ak
from chatbrain import cli, keystore
from chatbrain.accounts import AccountError, MemoryTokens, ProviderError, Tokens, enabled
from chatbrain.accounts import commands
from chatbrain.accounts import kick as kick_mod
from chatbrain.accounts import streampulse as sp_mod
from chatbrain.accounts.service import Accounts
from chatbrain.export_format import parse_dt
from chatbrain.store import Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "cb.db")
    yield s
    s.close()


@pytest.fixture
def fake():
    return ak.Fake()


def no_secrets(text: str) -> None:
    for s in (*ak.SECRETS, "fakechan99"):  # fakechan99 is the made-up viewer's own Twitch login
        assert s not in text, s


def store_dump(store: Store) -> str:
    return json.dumps([list(map(str, r)) for r in store.account_channels()])


# --- the flag and tokens ---------------------------------------------------------------------------


@pytest.mark.parametrize("value,on", [("1", True), (" 1 ", True), ("0", False), ("true", False), ("", False)])
def test_sign_ins_are_on_only_when_the_flag_is_1(monkeypatch, value, on):
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", value)
    assert enabled() is on


def test_tokens_round_trip_and_never_show_in_repr():
    t = Tokens.from_reply(
        {"access_token": "made-up-access-1", "refresh_token": "made-up-refresh-1", "expires_in": 60, "scope": "a b"},
        ak.NOW,
    )
    assert t.scopes == ("a", "b") and t.expires_at == ak.NOW + timedelta(seconds=60)
    assert Tokens.from_json(t.to_json()) == t
    no_secrets(repr(t))
    assert t.expired(ak.NOW) is True  # within the 2-minute margin
    assert Tokens.from_json("not json") is None and Tokens.from_json('{"access_token": "has space"}') is None
    for bad in ([], {}, {"access_token": ""}, {"access_token": "x" * 3000}):
        with pytest.raises(ProviderError):
            Tokens.from_reply(bad, ak.NOW)


# --- Twitch ----------------------------------------------------------------------------------------


def test_twitch_device_sign_in_reads_follows_in_order_and_keeps_no_viewer_id(store, fake):
    acc = ak.accounts(store, fake)
    start = acc.twitch_start()
    assert start == {
        "user_code": "FAKECODE",
        "verification_uri": "https://www.twitch.tv/activate?public=true&device-code=FAKECODE",
        "expires_in": 1800,
        "interval": 5,
    }  # no device code in the reply
    assert acc.twitch_poll() == "pending"
    assert acc.twitch_poll() == "slow_down"
    assert acc.twitch_poll() == "signed_in"
    assert acc.twitch_poll() == "none"  # the device code is gone once used
    assert [(r[0], r[1], r[2], r[3]) for r in store.account_channels()] == [
        ("twitch", "fakechan01", 0, False),
        ("twitch", "fakechan02", 1, False),
        ("twitch", "fakechan03", 2, False),
        ("twitch", "fakechan04", 3, False),
    ]  # Twitch's order, de-duplicated, lower case, a bad login dropped
    tok = acc.tokens.get("twitch")
    assert tok.access_token == "made-up-access-1" and tok.scopes == ("user:read:follows",)
    no_secrets(store_dump(store))
    no_secrets(json.dumps(acc.status()))
    st = acc.status()["providers"]["twitch"]
    assert st["signed_in"] and st["channels"] == 4 and parse_dt(st["synced_at"], "synced_at") == ak.NOW


def test_twitch_poll_says_denied_and_expired(store, fake):
    acc = ak.accounts(store, fake)
    fake.device_answers = ["authorization_denied"]
    acc.twitch_start()
    assert acc.twitch_poll() == "denied" and acc.twitch_poll() == "none"
    fake.device_answers = ["invalid device code"]
    acc.twitch_start()
    assert acc.twitch_poll() == "expired"
    clock = ak.Clock()
    acc = ak.accounts(store, fake, clock)
    acc.twitch_start()
    clock.tick(seconds=1801)
    assert acc.twitch_poll() == "expired"  # our own clock, before asking Twitch
    assert store.account_channels() == []


def test_sync_renews_a_dead_token_and_keeps_the_new_pair_at_once(store, fake):
    acc = ak.accounts(store, fake)
    acc.tokens.put("twitch", Tokens("made-up-access-0", "made-up-refresh-1"))
    assert acc.sync() == {"twitch": 4, "streampulse": "not_linked"}
    tok = acc.tokens.get("twitch")
    assert (tok.access_token, tok.refresh_token) == ("made-up-access-2", "made-up-refresh-2")


def test_a_sign_in_twitch_ended_loses_its_token_and_keeps_its_channels(store, fake):
    acc = ak.accounts(store, fake, sp=False)
    store.put_account_channels("twitch", ["fakechan01"], mine=False, now=ak.NOW)
    acc.tokens.put("twitch", Tokens("made-up-access-0", "made-up-refresh-1"))
    fake.refresh_answer = 400
    assert acc.sync() == {"twitch": "signed_out"}
    assert acc.tokens.get("twitch") is None
    assert [r[1] for r in store.account_channels()] == ["fakechan01"]


def test_a_refresh_another_process_already_used_keeps_the_sign_in(store, fake):
    # the CLI and the page share Credential Manager: when the other one swapped the single-use
    # refresh token first, Twitch refuses ours, and the pair the other one stored is used
    acc = ak.accounts(store, fake, sp=False)
    acc.tokens.put("twitch", Tokens("made-up-access-0", "made-up-refresh-1"))
    fake.refresh_answer = 400
    fake.live_tokens = {"made-up-access-2"}
    fake.on_refresh = lambda: acc.tokens.put("twitch", Tokens("made-up-access-2", "made-up-refresh-2"))
    assert acc.sync() == {"twitch": 4}
    assert acc.tokens.get("twitch").access_token == "made-up-access-2"


def test_a_token_for_another_app_is_never_used(store, fake):
    acc = ak.accounts(store, fake, sp=False)
    acc.tokens.put("twitch", Tokens("made-up-access-1"))
    fake.validate_client = "someotherclient"
    assert acc.sync() == {"twitch": "signed_out"}
    assert fake.requests_to(f"{ak.twitch_mod.API_BASE}/channels/followed") == []


def test_sign_out_revokes_and_forgets_the_token_and_channels(store, fake):
    acc = ak.accounts(store, fake)
    acc.twitch_start()
    fake.device_answers = ["ok"]
    assert acc.twitch_poll() == "signed_in"
    assert acc.sign_out("twitch") is True
    revoked = fake.requests_to(f"{ak.twitch_mod.ID_BASE}/revoke")
    assert len(revoked) == 1 and ak.form(revoked[0]) == {"client_id": ak.TWITCH_ID, "token": "made-up-access-1"}
    assert acc.tokens.get("twitch") is None and store.account_channels() == []
    assert acc.sign_out("twitch") is False
    with pytest.raises(AccountError) as e:
        acc.sign_out("youtube")
    assert e.value.status == 404


# --- Kick ------------------------------------------------------------------------------------------


def test_kick_sign_in_through_the_broker_with_pkce(store, fake):
    acc = ak.accounts(store, fake)
    url = acc.kick_begin()
    parts = urlsplit(url)
    q = {k: v[0] for k, v in parse_qs(parts.query).items()}
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == kick_mod.AUTHORIZE_URL
    assert q["client_id"] == ak.KICK_ID and q["redirect_uri"] == "http://localhost:14612/auth/kick/callback"
    assert q["scope"] == "channel:read" and q["code_challenge_method"] == "S256" and q["response_type"] == "code"
    with pytest.raises(AccountError) as e:
        acc.kick_finish("made-up-wrong-state", "made-up-kick-code")
    assert e.value.status == 400
    acc.kick_finish(q["state"], "made-up-kick-code")
    (token_call,) = fake.requests_to(f"{ak.BROKER}/kick/token")
    sent = ak.form(token_call)
    assert "client_secret" not in sent  # the broker adds it; BrainChat never has it
    assert ak.challenge_of(sent["code_verifier"]) == q["code_challenge"]
    assert fake.requests_to(kick_mod.TOKEN_URL) == []
    assert [(r[0], r[1], r[3]) for r in store.account_channels()] == [("kick", "fakechan05", True)]
    with pytest.raises(AccountError):
        acc.kick_finish(q["state"], "made-up-kick-code")  # a state finishes once
    assert acc.status()["providers"]["kick"]["via"] == "broker"


def test_kick_with_the_owners_secret_sends_it_to_kick_only(store, fake):
    acc = ak.accounts(store, fake, kick="secret")
    state = parse_qs(urlsplit(acc.kick_begin()).query)["state"][0]
    acc.kick_finish(state, "made-up-kick-code")
    (token_call,) = fake.requests_to(kick_mod.TOKEN_URL)
    assert ak.form(token_call)["client_secret"] == "made-up-owner-secret"
    assert fake.requests_to(ak.BROKER) == []
    assert acc.status()["providers"]["kick"]["via"] == "owner_secret"


def test_a_kick_sign_in_older_than_10_minutes_is_refused_before_asking_kick(store, fake):
    clock = ak.Clock()
    acc = ak.accounts(store, fake, clock)
    state = parse_qs(urlsplit(acc.kick_begin()).query)["state"][0]
    clock.tick(minutes=11)
    with pytest.raises(AccountError) as e:
        acc.kick_finish(state, "made-up-kick-code")
    assert e.value.status == 400 and fake.requests_to(ak.BROKER) == []


def test_kick_keeps_at_most_five_started_sign_ins(store, fake):
    clock = ak.Clock()
    acc = ak.accounts(store, fake, clock)
    states = []
    for _ in range(6):
        states.append(parse_qs(urlsplit(acc.kick_begin()).query)["state"][0])
        clock.tick(seconds=1)
    with pytest.raises(AccountError):
        acc.kick_finish(states[0], "made-up-kick-code")  # the oldest was dropped
    acc.kick_finish(states[-1], "made-up-kick-code")


def test_kick_needs_exactly_one_way_to_the_secret_and_a_safe_broker():
    with pytest.raises(ValueError):
        kick_mod.Kick(ak.KICK_ID)
    with pytest.raises(ValueError):
        kick_mod.Kick(ak.KICK_ID, secret="made-up-owner-secret", broker=ak.BROKER)
    for bad in ("http://broker.fake.test", "https://u:p@broker.fake.test", "ftp://x", "https://b.fake.test?x=1"):
        assert not kick_mod.broker_ok(bad), bad
    for good in (ak.BROKER, "http://127.0.0.1:8787", "http://localhost:8787/base"):
        assert kick_mod.broker_ok(good), good


# --- StreamPulse link --------------------------------------------------------------------------------


def test_streampulse_link_keeps_only_the_device_tokens(store, fake):
    acc = ak.accounts(store, fake)
    start = acc.link_start()
    assert start == {"code": "ABCDE-F0123", "approve_url": f"{ak.SP_SITE}/account/link-device#code=ABCDEF0123", "interval": 5}
    assert acc.link_poll() == "pending"
    assert acc.link_poll() == "linked"
    tok = acc.tokens.get("streampulse")
    assert (tok.access_token, tok.refresh_token) == ("made-up-sp-token", "made-up-sp-refresh")
    assert "made-up-account-id" not in tok.to_json() and "made-up-device-id" not in tok.to_json()
    assert acc.status()["streampulse"] == {"set_up": True, "linked": True}
    sent = b"".join(r.content for r in fake.requests_to(ak.SP_API))
    assert b"fakechan" not in sent and b"made-up-access" not in sent  # no follows, no Twitch token
    assert acc.sign_out("streampulse") is True
    assert len(fake.requests_to(f"{ak.SP_API}/v1/account/devices/disconnect")) == 1


def test_streampulse_says_why_a_twitch_only_account_cannot_link(store, fake):
    acc = ak.accounts(store, fake)
    acc.link_start()
    fake.sp_error = "twitch_sign_in_required"
    with pytest.raises(AccountError) as e:
        acc.link_poll()
    assert e.value.status == 502 and "Twitch only" in e.value.message
    fake.sp_start_status, fake.sp_error = 404, None
    with pytest.raises(AccountError) as e:
        acc.link_start()
    assert "aren't switched on" in e.value.message


def test_streampulse_link_renews_when_expired(store, fake):
    clock = ak.Clock()
    acc = ak.accounts(store, fake, clock, kick=None)
    acc.tokens.put("streampulse", Tokens("made-up-sp-token", "made-up-sp-refresh", ak.NOW + timedelta(minutes=1)))
    assert acc.sync() == {"streampulse": "linked"}
    assert len(fake.requests_to(f"{ak.SP_API}/v1/account/devices/refresh")) == 1
    [check] = fake.requests_to(f"{ak.SP_API}{sp_mod.CHECK_PATH}")
    assert check.headers["authorization"] == "Bearer made-up-sp-token-2"  # checked with the new token
    assert acc.tokens.get("streampulse").access_token == "made-up-sp-token-2"


def linked_for_days(acc: Accounts, days: int = 29) -> None:
    acc.tokens.put("streampulse", Tokens("made-up-sp-token", "made-up-sp-refresh", ak.NOW + timedelta(days=days)))


def test_a_live_streampulse_link_is_checked_with_the_device_token_alone(store, fake):
    acc = ak.accounts(store, fake, kick=None)
    linked_for_days(acc)
    assert acc.sync() == {"streampulse": "linked"}
    [check] = fake.requests_to(ak.SP_API)  # no refresh: the refresh token is spent only on expiry
    assert str(check.url) == f"{ak.SP_API}/v1/account/history/settings"
    assert check.headers["authorization"] == "Bearer made-up-sp-token" and check.content == b"{}"
    assert acc.status()["streampulse"] == {"set_up": True, "linked": True}


def test_a_streampulse_link_ended_on_the_site_loses_its_token_at_the_next_check(store, fake):
    acc = ak.accounts(store, fake, kick=None)
    linked_for_days(acc)
    fake.sp_live = set()  # revoked on StreamPulse's site, or its refresh family revoked
    assert acc.sync() == {"streampulse": "signed_out"}
    assert acc.tokens.get("streampulse") is None
    assert acc.status()["streampulse"] == {"set_up": True, "linked": False}
    assert fake.requests_to(f"{ak.SP_API}/v1/account/devices/refresh") == []
    assert acc.sync() == {"streampulse": "not_linked"}  # nothing more is sent once it's gone
    assert len(fake.requests_to(ak.SP_API)) == 1


@pytest.mark.parametrize("outage", [500, 503, 429, "down"])
def test_a_streampulse_outage_keeps_the_link(store, fake, outage):
    acc = ak.accounts(store, fake, kick=None)
    linked_for_days(acc)
    fake.sp_check = outage
    assert acc.sync() == {"streampulse": "failed"}
    assert acc.tokens.get("streampulse").access_token == "made-up-sp-token"
    assert acc.status()["streampulse"]["linked"] is True


def test_a_streampulse_without_the_check_route_keeps_the_link(store, fake):
    acc = ak.accounts(store, fake, kick=None)
    linked_for_days(acc)
    fake.sp_check = 404  # history sync is off there, so StreamPulse can't say
    assert acc.sync() == {"streampulse": "linked"}
    assert acc.status()["streampulse"]["linked"] is True


def test_a_link_the_cli_just_renewed_is_not_dropped_by_the_page(store, fake):
    acc = ak.accounts(store, fake, kick=None)
    linked_for_days(acc)

    def cli_renews():  # the CLI beside the page swaps the pair just before StreamPulse answers
        fake.sp_live = {"made-up-sp-token-2"}
        acc.tokens.put("streampulse", Tokens("made-up-sp-token-2", "made-up-sp-refresh-2", ak.NOW + timedelta(days=30)))

    fake.on_sp_check = cli_renews
    assert acc.sync() == {"streampulse": "linked"}
    assert acc.tokens.get("streampulse").access_token == "made-up-sp-token-2"


@pytest.mark.parametrize(
    "url,ok",
    [("https://api.fake.test", True), ("http://127.0.0.1:8787", True), ("http://api.fake.test", False),
     ("https://api.fake.test/v1", False), ("https://api.fake.test?x=1", False)],
)  # fmt: skip
def test_streampulse_takes_origins_only(url, ok):
    assert sp_mod.origin_ok(url) is ok


# --- StreamPulse: Link with Twitch -------------------------------------------------------------------


def twitch_state(start: dict) -> str:
    """The ``state`` Twitch hands back: the flow ID in the authorize URL BrainChat opened."""
    return parse_qs(urlsplit(start["authorize_url"]).query)["state"][0]


def finishes(fake: ak.Fake) -> list[httpx.Request]:
    return fake.requests_to(f"{ak.SP_API}{sp_mod.TWITCH_FINISH_PATH}")


def test_link_with_twitch_keeps_only_the_device_tokens(store, fake):
    clock = ak.Clock()
    acc = ak.accounts(store, fake, clock)
    start = acc.twitch_link_start()
    assert start["authorize_url"].startswith(f"{sp_mod.TWITCH_AUTHORIZE}?") and start["expires_in"] == 180
    assert acc.twitch_link_poll() == {"state": "pending"}
    acc.twitch_link_finish(twitch_state(start), id_token=ak.ID_TOKEN)
    assert acc.twitch_link_poll() == {"state": "linked"}
    tok = acc.tokens.get("streampulse")
    assert (tok.access_token, tok.refresh_token) == ("made-up-sp-tw-token", "made-up-sp-tw-refresh")
    for gone in ("made-up-account-id", "made-up-device-id", ak.TWITCH_NAME, ak.FLOW_SECRET, ak.ID_TOKEN):
        assert gone not in tok.to_json()
    assert acc.status()["streampulse"] == {"set_up": True, "linked": True}
    # The ID token and the flow secret went to StreamPulse's finish route and nowhere else.
    carried = [r for r in fake.seen if ak.ID_TOKEN.encode() in r.content or ak.FLOW_SECRET.encode() in r.content]
    assert carried == finishes(fake) and len(carried) == 1
    # From here it is the code link's: the hourly check, then unlinking.
    clock.tick(minutes=5)
    assert acc.sync() == {"streampulse": "linked"}
    assert fake.requests_to(f"{ak.SP_API}{sp_mod.CHECK_PATH}")[-1].headers["authorization"] == "Bearer made-up-sp-tw-token"
    assert acc.sign_out("streampulse") is True and acc.tokens.get("streampulse") is None


def test_link_with_twitch_refuses_a_foreign_or_replayed_state(store, fake):
    acc = ak.accounts(store, fake)
    with pytest.raises(AccountError) as e:
        acc.twitch_link_finish(f"{1:032x}", id_token=ak.ID_TOKEN)  # nothing started here
    assert e.value.status == 400 and "wasn't started here" in e.value.message
    start = acc.twitch_link_start()
    for foreign in ("f" * 32, "", "flöw", twitch_state(start) + "0"):
        with pytest.raises(AccountError) as e:
            acc.twitch_link_finish(foreign, id_token=ak.ID_TOKEN)
        assert e.value.status == 400 and "wasn't started here" in e.value.message
    assert acc.twitch_link_poll() == {"state": "pending"}  # a foreign state leaves the started flow alone
    acc.twitch_link_finish(twitch_state(start), id_token=ak.ID_TOKEN)
    with pytest.raises(AccountError) as e:
        acc.twitch_link_finish(twitch_state(start), id_token=ak.ID_TOKEN)  # replayed
    assert e.value.status == 400 and "already used" in e.value.message
    assert len(finishes(fake)) == 1  # refused here, before StreamPulse is asked


def test_a_newer_link_with_twitch_replaces_one_not_finished(store, fake):
    acc = ak.accounts(store, fake)
    old, new = acc.twitch_link_start(), acc.twitch_link_start()
    with pytest.raises(AccountError):
        acc.twitch_link_finish(twitch_state(old), id_token=ak.ID_TOKEN)
    acc.twitch_link_finish(twitch_state(new), id_token=ak.ID_TOKEN)
    assert acc.twitch_link_poll() == {"state": "linked"}


@pytest.mark.parametrize(
    "error,state,says",
    [("access_denied", "denied", "You declined on Twitch, so BrainChat isn't linked."),
     ("server_error", "failed", "Twitch didn't finish the sign-in. Start again.")],
)  # fmt: skip
def test_link_with_twitch_says_when_twitch_declined(store, fake, error, state, says):
    acc = ak.accounts(store, fake)
    start = acc.twitch_link_start()
    with pytest.raises(AccountError) as e:
        acc.twitch_link_finish(twitch_state(start), error=error)
    assert (e.value.status, e.value.message) == (400, says)
    assert acc.twitch_link_poll() == {"state": state, "message": says}
    assert finishes(fake) == [] and acc.tokens.get("streampulse") is None
    with pytest.raises(AccountError):  # spent: Twitch can't come back to it
        acc.twitch_link_finish(twitch_state(start), id_token=ak.ID_TOKEN)


def test_link_with_twitch_runs_out_of_time(store, fake):
    clock = ak.Clock()
    acc = ak.accounts(store, fake, clock)
    expired = {"state": "expired", "message": "That Twitch sign-in ran out of time. Start again."}
    acc.twitch_link_start()
    clock.tick(minutes=3)
    assert acc.twitch_link_poll() == expired
    start = acc.twitch_link_start()
    clock.tick(minutes=4)
    with pytest.raises(AccountError) as e:  # Twitch came back late: refused before StreamPulse is asked
        acc.twitch_link_finish(twitch_state(start), id_token=ak.ID_TOKEN)
    assert e.value.status == 400 and acc.twitch_link_poll() == expired and finishes(fake) == []
    start = acc.twitch_link_start()
    fake.tw_finish = "flow_invalid_or_expired"  # StreamPulse's clock disagrees
    with pytest.raises(AccountError) as e:
        acc.twitch_link_finish(twitch_state(start), id_token=ak.ID_TOKEN)
    assert e.value.status == 400 and acc.twitch_link_poll() == expired


def test_link_with_twitch_keeps_a_flow_ten_minutes_at_most(store, fake, monkeypatch):
    acc = ak.accounts(store, fake)
    real = fake._tw_start

    def far(request):
        return httpx.Response(201, json={**real(request).json(), "expiresAt": "2027-12-06T12:00:00Z"})

    monkeypatch.setattr(fake, "_tw_start", far)
    assert acc.twitch_link_start()["expires_in"] == 600


@pytest.mark.parametrize(
    "refusal,says",
    [("surface_unavailable", "StreamPulse isn't set up to take a Twitch sign-in from BrainChat yet."),
     ("invalid_request", "StreamPulse isn't set up to take a Twitch sign-in from BrainChat yet."),
     (404, "StreamPulse doesn't have Twitch sign-in switched on there."),
     ("down", "StreamPulse couldn't be reached (ConnectError)."),
     (503, "StreamPulse isn't answering right now. Try again in a few minutes."),
     (429, "StreamPulse asked BrainChat to slow down. Try again in a minute.")],
)  # fmt: skip
def test_link_with_twitch_says_why_streampulse_could_not_start_it(store, fake, refusal, says):
    acc = ak.accounts(store, fake)
    fake.tw_start = refusal
    with pytest.raises(AccountError) as e:
        acc.twitch_link_start()
    assert (e.value.status, e.value.message) == (502, says)
    assert acc.twitch_link_poll() == {"state": "none"}


@pytest.mark.parametrize(
    "refusal,says",
    [("down", "StreamPulse couldn't be reached (ConnectError)."),
     (503, "StreamPulse isn't answering right now. Try again in a few minutes."),
     ("surface_unavailable", "StreamPulse isn't set up to take a Twitch sign-in from BrainChat yet."),
     ("token_invalid", "StreamPulse couldn't confirm the Twitch sign-in. Start again."),
     ("pilot_only", "StreamPulse lets only invited Twitch accounts sign in for now."),
     ("link_required", "This Twitch account isn't on a StreamPulse account yet: add Twitch to it on StreamPulse's site first.")],
)  # fmt: skip
def test_link_with_twitch_says_why_streampulse_refused_the_finish(store, fake, refusal, says):
    acc = ak.accounts(store, fake)
    start = acc.twitch_link_start()
    fake.tw_finish = refusal
    with pytest.raises(AccountError) as e:
        acc.twitch_link_finish(twitch_state(start), id_token=ak.ID_TOKEN)
    assert (e.value.status, e.value.message) == (502, says)
    assert acc.twitch_link_poll() == {"state": "failed", "message": says}
    assert acc.tokens.get("streampulse") is None


@pytest.mark.parametrize("bad", ["", "not-a-jwt", "a.b", "a.b.c d", "a." * 3000 + "b"])
def test_link_with_twitch_sends_streampulse_only_a_token_shaped_like_one(store, fake, bad):
    acc = ak.accounts(store, fake)
    start = acc.twitch_link_start()
    with pytest.raises(AccountError) as e:
        acc.twitch_link_finish(twitch_state(start), id_token=bad)
    assert e.value.status == 400 and finishes(fake) == []


@pytest.mark.parametrize(
    "url",
    ["https://id.twitch.tv.evil.test/oauth2/authorize", "http://id.twitch.tv/oauth2/authorize",
     "https://id.twitch.tv/oauth2/token"],
)  # fmt: skip
def test_link_with_twitch_opens_only_twitchs_own_page(store, fake, monkeypatch, url):
    acc = ak.accounts(store, fake)
    real = fake._tw_start

    def elsewhere(request):
        body = real(request).json()
        body["authorizeUrl"] = url + "?" + urlsplit(body["authorizeUrl"]).query
        return httpx.Response(201, json=body)

    monkeypatch.setattr(fake, "_tw_start", elsewhere)
    with pytest.raises(AccountError) as e:
        acc.twitch_link_start()
    assert "doesn't come back to BrainChat" in e.value.message


def test_link_with_twitch_needs_streampulse_to_send_twitch_back_here(store, fake):
    acc = ak.accounts(store, fake)
    fake.tw_redirect = "http://localhost:14612/auth/streampulse/twitch"
    with pytest.raises(AccountError) as e:
        acc.twitch_link_start()
    assert e.value.status == 502 and "doesn't come back to BrainChat on this PC" in e.value.message


def test_a_started_link_with_twitch_shows_no_secret(store, fake):
    acc = ak.accounts(store, fake)
    acc.twitch_link_start()
    assert ak.FLOW_SECRET not in repr(acc._twitch_flow) and "made-up-nonce" not in repr(acc._twitch_flow)


# --- settings from the environment --------------------------------------------------------------------


def test_from_env_sets_up_only_what_is_configured(store, monkeypatch, capsys):
    acc = Accounts.from_env(store, ak.Clock(), tokens=MemoryTokens())
    st = acc.status()
    assert not st["providers"]["twitch"]["set_up"] and not st["providers"]["kick"]["set_up"]
    assert st["streampulse"] == {"set_up": False, "linked": False}
    monkeypatch.setenv("CHATBRAIN_TWITCH_CLIENT_ID", ak.TWITCH_ID)
    monkeypatch.setenv("CHATBRAIN_KICK_CLIENT_ID", ak.KICK_ID)  # no broker, and no stored secret in tests
    monkeypatch.setenv("CHATBRAIN_STREAMPULSE_API", "http://api.fake.test")  # not https: refused
    monkeypatch.setenv("CHATBRAIN_STREAMPULSE_SITE", ak.SP_SITE)
    acc = Accounts.from_env(store, ak.Clock(), tokens=MemoryTokens(), transport=ak.Fake().transport())
    st = acc.status()
    assert st["providers"]["twitch"]["set_up"] and not st["providers"]["kick"]["set_up"]
    assert not st["streampulse"]["set_up"]
    err = capsys.readouterr().err
    assert "Kick sign-in off" in err and "StreamPulse link off" in err
    monkeypatch.setenv("CHATBRAIN_KICK_BROKER_URL", ak.BROKER)
    acc = Accounts.from_env(store, ak.Clock(), tokens=MemoryTokens())
    assert acc.status()["providers"]["kick"] == {
        "set_up": True, "signed_in": False, "scopes": [], "channels": 0, "synced_at": None, "via": "broker",
    }  # fmt: skip


def test_unset_up_sign_ins_answer_409(store):
    acc = Accounts(store, ak.Clock(), tokens=MemoryTokens())
    for fn in (acc.twitch_start, acc.kick_begin, acc.link_start):
        with pytest.raises(AccountError) as e:
            fn()
        assert e.value.status == 409


# --- the channel list for Home -----------------------------------------------------------------------


def test_channels_put_the_viewers_own_first_then_follows_with_stream_counts(store, fake):
    acc = ak.accounts(store, fake)
    store.put_account_channels("twitch", ["fakechan02", "fakechan01"], mine=False, now=ak.NOW)
    store.put_account_channels("kick", ["fakechan05"], mine=True, now=ak.NOW)
    streams = [
        SimpleNamespace(channel="fakechan01", start=ak.NOW - timedelta(days=2)),
        SimpleNamespace(channel="fakechan01", start=ak.NOW - timedelta(days=1)),
        SimpleNamespace(channel="fakechan05", start=ak.NOW),  # a Kick channel never counts Twitch chat
    ]
    got = acc.channels(streams)
    assert got["order"] == "twitch_follows" and got["signed_in"] == {"twitch": False, "kick": False}
    assert [(c["channel"], c["provider"], c["mine"], c["followed"], c["streams"]) for c in got["channels"]] == [
        ("fakechan05", "kick", True, False, 0),
        ("fakechan02", "twitch", False, True, 0),
        ("fakechan01", "twitch", False, True, 2),
    ]
    assert parse_dt(got["channels"][2]["last_started_at"], "x") == ak.NOW - timedelta(days=1)
    assert Accounts(store, ak.Clock(), tokens=MemoryTokens()).channels([])["channels"]  # rows stay without a provider
    store.drop_account_channels("twitch")
    store.drop_account_channels("kick")
    assert acc.channels([]) == {"version": 1, "order": "none", "signed_in": {"twitch": False, "kick": False},
                                "synced_at": None, "channels": []}  # fmt: skip


# --- the store table ---------------------------------------------------------------------------------


def test_account_channels_replace_per_provider_and_refuse_odd_rows(store):
    assert store.put_account_channels("twitch", ["fakechan01", "fakechan02", "fakechan01"], mine=False, now=ak.NOW) == 2
    assert store.put_account_channels("kick", ["fakechan05"], mine=True, now=ak.NOW) == 1
    assert store.put_account_channels("twitch", ["fakechan03"], mine=False, now=ak.NOW + timedelta(hours=1)) == 1
    rows = store.account_channels()
    assert sorted((r[0], r[1], r[2], r[3]) for r in rows) == [("kick", "fakechan05", 0, True), ("twitch", "fakechan03", 0, False)]
    assert {r[4] for r in rows} == {ak.NOW, ak.NOW + timedelta(hours=1)}
    with pytest.raises(sqlite3.IntegrityError):
        store.put_account_channels("youtube", ["fakechan01"], mine=False, now=ak.NOW)
    with pytest.raises(sqlite3.IntegrityError):
        store.put_account_channels("twitch", ["x" * 51], mine=False, now=ak.NOW)
    assert store.drop_account_channels("twitch") == 1 and store.drop_account_channels("twitch") == 0


# --- chatbrain account ---------------------------------------------------------------------------------


def run(store, *argv, acc=None, page=None, opened=None, out=None):
    out = out if out is not None else []
    code = commands.run(
        store, argv[0], argv[1] if len(argv) > 1 else None,
        accounts=acc, sleep=lambda s: None, open_url=(opened if opened is not None else []).append,
        page_transport=page, out=out.append,
    )  # fmt: skip
    return code, "\n".join(out)


def test_the_account_command_is_off_without_the_flag(tmp_path, capsys):
    assert cli.main(["--data-dir", str(tmp_path / "data"), "account", "status"]) == 1
    assert "Sign-ins are off. Set CHATBRAIN_ACCOUNTS=1" in capsys.readouterr().out
    assert cli.main(["account", "kick-secret", "set"]) == 1


def test_account_status_through_the_cli(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", "1")
    assert cli.main(["--data-dir", str(tmp_path / "data"), "account", "status"]) == 0
    out = capsys.readouterr().out
    assert "twitch: not set up" in out and "kick: not set up" in out and "streampulse: not set up" in out


def test_account_signin_twitch_waits_for_the_code_and_prints_counts_only(store, fake, monkeypatch):
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", "1")
    opened: list[str] = []
    code, out = run(store, "signin", "twitch", acc=ak.accounts(store, fake), opened=opened)
    assert code == 0, out
    assert "type the code FAKECODE" in out and "signed in, 4 followed channel(s) read" in out
    assert opened == ["https://www.twitch.tv/activate?public=true&device-code=FAKECODE"]
    no_secrets(out)
    assert "fakechan01" not in out  # counts, not channel names


def test_account_signin_twitch_says_when_it_was_declined(store, fake, monkeypatch):
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", "1")
    fake.device_answers = ["authorization_pending", "authorization_denied"]
    code, out = run(store, "signin", "twitch", acc=ak.accounts(store, fake))
    assert code == 1 and "not signed in (denied)" in out


def page_transport(states: list[bool], posts: list[httpx.Request]) -> httpx.MockTransport:
    """A made-up running page: ``/api/v1/account`` answers each Kick signed-in state in turn."""

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "127.0.0.1" and request.url.port == 14612
        if request.method == "GET" and request.url.path == "/api/v1/account":
            on = states.pop(0) if len(states) > 1 else states[0]
            return httpx.Response(200, json={"providers": {"kick": {"signed_in": on, "channels": int(on)}}})
        if request.method == "POST" and request.url.path == "/api/v1/account/kick/start":
            posts.append(request)
            return httpx.Response(200, json={"authorize_url": "https://id.kick.com/oauth/authorize?state=made-up"})
        return httpx.Response(404)

    return httpx.MockTransport(handle)


def test_account_signin_kick_asks_the_running_page_and_waits(store, fake, monkeypatch):
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", "1")
    posts: list[httpx.Request] = []
    opened: list[str] = []
    code, out = run(
        store, "signin", "kick", acc=ak.accounts(store, fake), page=page_transport([False, False, True], posts), opened=opened
    )
    assert code == 0, out
    assert opened == ["https://id.kick.com/oauth/authorize?state=made-up"] and len(posts) == 1
    assert posts[0].headers["content-type"] == "application/json" and "origin" not in posts[0].headers
    assert "signed in, 1 channel(s) read" in out


def test_account_signin_kick_without_a_running_page(store, fake, monkeypatch):
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", "1")

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    code, out = run(store, "signin", "kick", acc=ak.accounts(store, fake), page=httpx.MockTransport(refuse))
    assert code == 1 and "the page isn't running" in out


def test_account_link_sync_and_signout(store, fake, monkeypatch):
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", "1")
    acc = ak.accounts(store, fake)
    opened: list[str] = []
    code, out = run(store, "link", acc=acc, opened=opened)
    assert code == 0 and "streampulse: linked" in out and opened == [f"{ak.SP_SITE}/account/link-device#code=ABCDEF0123"]
    acc.tokens.put("twitch", Tokens("made-up-access-1", "made-up-refresh-1"))
    code, out = run(store, "sync", acc=acc)
    assert code == 0 and "twitch: 4 channel(s)" in out and "streampulse: linked" in out
    code, out = run(store, "status", acc=acc)
    assert "twitch: signed in, 4 channel(s), synced" in out and "kick: set up, not signed in, via broker" in out
    code, out = run(store, "signout", "twitch", acc=acc)
    assert code == 0 and "twitch: signed out" in out
    assert run(store, "signout", acc=acc)[0] == 2 and run(store, "signin", "youtube", acc=acc)[0] == 2
    no_secrets(out)


def test_kick_secret_is_typed_hidden_and_never_printed(monkeypatch):
    monkeypatch.setenv("CHATBRAIN_ACCOUNTS", "1")
    stored: list[tuple] = []
    monkeypatch.setattr(keystore, "write_secret", lambda target, text, comment, **kw: stored.append((target, text)))
    out: list[str] = []
    assert commands.kick_secret("set", ask=lambda prompt: " made-up-owner-secret ", out=out.append) == 0
    assert stored == [(kick_mod.SECRET_TARGET, "made-up-owner-secret")]
    assert commands.kick_secret("set", ask=lambda prompt: "two parts", out=out.append) == 1
    assert commands.kick_secret("clear", out=out.append) == 0  # conftest: never the real entry
    no_secrets("\n".join(out))
    assert "none stored" in out[-1]
