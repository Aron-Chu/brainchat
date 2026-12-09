"""``streampulse_top``: StreamPulse's live channels by viewers, from a fake hub only.

Made-up channels ``fakechan01``…; no request leaves the test process.
"""

from __future__ import annotations

import httpx
import pytest

from chatbrain import streampulse_top
from chatbrain.streampulse_top import StreamPulseUnavailable, top_channels


def _hub(body: object = None, *, status: int = 200, content: bytes | None = None, seen: list | None = None):
    def handler(req: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(req)
        if content is not None:
            return httpx.Response(status, content=content)
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


@pytest.fixture(autouse=True)
def _default_api(monkeypatch):
    monkeypatch.delenv(streampulse_top.API_ENV, raising=False)


def test_the_top_n_by_viewers_ties_by_name():
    live = [{"login": f"fakechan{i:02d}", "viewers": v} for i, v in enumerate([5, 70, 70, 9, 300], 1)]
    top, n = top_channels(3, transport=_hub({"liveChannels": live}))
    assert top == ["fakechan05", "fakechan02", "fakechan03"] and n == 5
    top, n = top_channels(50, transport=_hub({"liveChannels": live}))
    assert len(top) == 5


def test_another_streampulse_api_origin(monkeypatch):
    seen: list[httpx.Request] = []
    monkeypatch.setenv(streampulse_top.API_ENV, "http://127.0.0.1:18080/")
    top_channels(1, transport=_hub({"liveChannels": [{"login": "fakechan01", "viewers": 1}]}, seen=seen))
    assert str(seen[0].url) == "http://127.0.0.1:18080/v1/public/hub"
    monkeypatch.setenv(streampulse_top.API_ENV, "http://example.invalid")
    with pytest.raises(StreamPulseUnavailable, match="must be an https:// origin"):
        top_channels(1, transport=_hub({}))


@pytest.mark.parametrize(
    ("transport", "said"),
    [
        (_hub({}, status=404), "answered HTTP 404"),
        (_hub(content=b"<html>"), "not JSON"),
        (_hub({"liveChannels": {"login": "fakechan01"}}), "no live channel list"),
        (_hub(["fakechan01"]), "no live channel list"),
        (_hub({"liveChannels": [{"login": "x" * 26, "viewers": 1}, {"login": "fakechan01", "viewers": -1}]}),
         "listed no live channel"),
        (_hub(content=b" " * (streampulse_top.MAX_BYTES + 1)), "far larger"),
    ],
)  # fmt: skip
def test_a_reply_that_is_not_the_channel_list(transport, said):
    with pytest.raises(StreamPulseUnavailable, match=said):
        top_channels(5, transport=transport)


def test_streampulse_unreachable():
    def down(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    with pytest.raises(StreamPulseUnavailable, match=r"couldn't be reached \(ConnectError\)"):
        top_channels(5, transport=httpx.MockTransport(down))
