"""Channel pictures for Studio (page/pictures.py): Twitch's reply is mocked, nothing reaches the network."""

from __future__ import annotations

import json

import httpx
import pytest

import pagekit
from chatbrain.page import pictures

PIC = "https://static-cdn.jtvnw.net/jtv_user_pictures/abc-profile_image-70x70.png"


@pytest.mark.parametrize(
    "raw, ok",
    [
        (PIC, True),
        ("http://static-cdn.jtvnw.net/a.png", False),  # not https
        ("https://evil.example/a.png", False),
        ("https://static-cdn.jtvnw.net.evil.example/a.png", False),
        ("https://user@static-cdn.jtvnw.net/a.png", False),
        ("https://static-cdn.jtvnw.net:8443/a.png", False),
        ("https://static-cdn.jtvnw.net/a.png#x", False),
        (None, False),
        (7, False),
    ],
)
def test_picture_url_keeps_twitchs_picture_host_only(raw, ok):
    assert pictures.picture_url(raw) == (raw if ok else None)


def test_made_up_and_odd_channels_are_never_asked_about():
    assert pictures.askable("somechan_1")
    for c in ("fakechan01", "fakechan14", "Upper", "has space", "x" * 26, ""):
        assert not pictures.askable(c), c


def test_refresh_asks_once_per_channel_and_keeps_good_urls():
    asked: list[list[str]] = []

    def fetch(logins):
        asked.append(logins)
        return {"chan_a": PIC, "chan_b": "https://evil.example/b.png", "chan_z": PIC}

    p = pictures.Pictures(fetch)
    assert p.refresh(["chan_b", "chan_a", "fakechan01", "chan_a"]) == 1
    assert asked == [["chan_a", "chan_b"]]  # sorted, once each, no made-up channel
    assert p.get("chan_a") == PIC and p.get("chan_b") is None and p.get("chan_z") is None  # chan_z wasn't asked
    assert p.refresh(["chan_a", "chan_b"]) == 0 and len(asked) == 1  # asked already: not again
    p.refresh(["chan_c"])
    assert asked[-1] == ["chan_c"]


def test_a_failed_fetch_leaves_the_channels_for_next_time(capsys):
    calls = []

    def fetch(logins):
        calls.append(logins)
        if len(calls) == 1:
            raise httpx.ConnectError("down")
        return {"chan_a": PIC}

    p = pictures.Pictures(fetch)
    assert p.refresh(["chan_a"]) == 0 and p.get("chan_a") is None
    assert "channel pictures failed (ConnectError)" in capsys.readouterr().err
    assert p.refresh(["chan_a"]) == 1 and p.get("chan_a") == PIC


def test_no_fetch_never_asks():
    p = pictures.Pictures()
    assert p.refresh(["chan_a"]) == 0 and p.get("chan_a") is None


def test_fetch_twitch_sends_logins_only_and_reads_the_reply():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        users = [{"login": x, "profileImageURL": PIC} if x != "nobody" else None for x in body["variables"]["logins"]]
        return httpx.Response(200, json={"data": {"users": users}})

    logins = [f"chan_{i:03}" for i in range(150)] + ["nobody"]
    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        got = pictures.fetch_twitch(logins, client=c)
    assert len(seen) == 2  # 100 logins a request
    assert all(str(r.url) == "https://gql.twitch.tv/gql" and r.method == "POST" for r in seen)
    sent = [json.loads(r.content) for r in seen]
    assert [x for s in sent for x in s["variables"]["logins"]] == logins
    assert all(set(s) == {"query", "variables"} and set(s["variables"]) == {"logins"} for s in sent)
    assert len(got) == 150 and "nobody" not in got and got["chan_000"] == PIC


def test_fetch_twitch_raises_on_an_error_status():
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
        with pytest.raises(httpx.HTTPStatusError):
            pictures.fetch_twitch(["chan_a"], client=c)


def test_page_asks_for_its_channels_pictures(tmp_path):
    w = pagekit.build_world(tmp_path)
    try:
        channel = w.export.windows[0].channel
        asked = []
        p = pictures.Pictures(lambda logins: asked.append(logins) or {})
        page = pagekit.client(w).app.state.page
        page.pictures = p
        page.refresh_pictures()
        assert asked == []  # the made-up channel is never asked about
        assert not pictures.askable(channel)
    finally:
        w.store.close()
