"""``chatbrain mention`` on made-up Twitch answers: phrase matching, oldest-first search, the report."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
import pytest

from chatbrain import cli, mention

LOGIN = "fakechan01"


def _edge(i: int, offset_s: int, text: str, speaker: str = "s1") -> dict[str, Any]:
    return {
        "cursor": f"c{i}",
        "node": {
            "id": f"m{i}",
            "contentOffsetSeconds": offset_s,
            "commenter": {"id": f"id-{speaker}", "login": speaker, "displayName": speaker},
            "message": {"fragments": [{"text": text, "emote": None}]},
        },
    }


def _twitch(vods: dict[str, tuple[str, list[dict[str, Any]] | None]], *, page_size: int = 100, seen: list[str]):
    """A fake Twitch GQL: ``vods`` maps a VOD ID to (createdAt, chat edges or None for refused)."""
    ids = sorted(vods, key=int, reverse=True)  # Twitch lists newest first
    # each VOD ends a minute after its last line, so the end-of-chat check needs no waits
    length = {v: max(120, 60 + max((e["node"]["contentOffsetSeconds"] for e in c or ()), default=0)) for v, (_, c) in vods.items()}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if "videos(" in body.get("query", ""):
            after = body["variables"].get("after")
            start = 0 if after is None else ids.index(after.removeprefix("v")) + 1
            chunk = ids[start : start + page_size]
            edges = [
                {"cursor": f"v{v}", "node": {"id": v, "createdAt": vods[v][0], "lengthSeconds": length[v]}}
                for v in chunk
            ]
            more = start + page_size < len(ids)
            return httpx.Response(
                200,
                json={"data": {"user": {"videos": {"edges": edges, "pageInfo": {"hasNextPage": more}}}}},
            )
        vid = body["variables"]["videoID"]
        seen.append(vid)
        chat = vods[vid][1]
        if chat is None:
            return httpx.Response(403)
        if "cursor" in body["variables"]:
            idx = next((i + 1 for i, e in enumerate(chat) if e["cursor"] == body["variables"]["cursor"]), len(chat))
        else:
            off = body["variables"].get("contentOffsetSeconds", 0)
            idx = next((i for i, e in enumerate(chat) if e["node"]["contentOffsetSeconds"] >= off), len(chat))
        page = chat[idx : idx + 25]
        return httpx.Response(
            200,
            json={"data": {"video": {"comments": {"edges": page, "pageInfo": {"hasNextPage": idx + 25 < len(chat)}}}}},
        )

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    "line",
    ["Lang Scott", "@LangScott hello", "lang_scott", "LANG SCOTT's back", "is that langscott?", "ＬＡＮＧ ＳＣＯＴＴ"],
)
def test_phrase_matches_the_ways_chat_writes_a_name(line: str) -> None:
    assert mention.phrase_pattern("lang scott").search(" ".join(mention.words(line)))


@pytest.mark.parametrize("line", ["slang scotty", "lang", "scott lang", "langscotty", "golang scottish"])
def test_phrase_needs_whole_words(line: str) -> None:
    assert not mention.phrase_pattern("lang scott").search(" ".join(mention.words(line)))


def test_phrase_without_letters_is_refused() -> None:
    with pytest.raises(ValueError):
        mention.phrase_pattern("!!! ...")


def test_reads_oldest_first_and_stops_at_the_first_broadcast_with_the_phrase() -> None:
    seen: list[str] = []
    vods = {
        "1001": ("2026-11-01T18:00:00Z", [_edge(1, 10, "hello"), _edge(2, 50, "KEKW", "s2")]),
        "1002": ("2026-11-03T18:00:00Z", [_edge(3, 5, "first"), _edge(4, 754, "lang scott?"), _edge(5, 900, "LangScott")]),
        "1003": ("2026-11-05T18:00:00Z", [_edge(6, 1, "lang scott")]),
    }
    search = mention.first_mention(
        LOGIN, "lang scott", transport=_twitch(vods, seen=seen), progress=lambda _: None, sleep=lambda _: None
    )
    assert "1003" not in seen  # newer than the hit: never read
    assert [v.vod_id for v in search.listed] == ["1001", "1002", "1003"]
    assert search.read == 2 and search.lines == 5
    f = search.found
    assert f is not None and (f.vod_id, f.offset_s) == ("1002", 754)
    assert f.link == "https://www.twitch.tv/videos/1002?t=0h12m34s"


def test_an_early_match_in_a_long_broadcast_stops_the_read_and_shows_progress() -> None:
    chat = [_edge(i, i * 7, "lang scott" if i == 10 else "hello") for i in range(2000)]  # about 3 h 53 min
    vods = {"5001": ("2026-11-01T18:00:00Z", chat)}
    inner = _twitch(vods, seen=[])

    def slow_later_parts(req: httpx.Request) -> httpx.Response:
        if json.loads(req.content.decode("utf-8")).get("variables", {}).get("contentOffsetSeconds", 0) > 0:
            time.sleep(0.02)  # the first part's page lands first
        return inner.handle_request(req)

    notes: list[str] = []
    ticks = iter(range(0, 10_000, 20))
    search = mention.first_mention(
        LOGIN, "lang scott", transport=httpx.MockTransport(slow_later_parts), progress=notes.append,
        sleep=lambda _: None, clock=lambda: next(ticks),
    )  # fmt: skip
    assert search.found is not None and search.found.offset_s == 70
    assert search.lines < 2000  # the rest of the broadcast was never read
    assert any("lines so far, all chat read up to" in n for n in notes)
    assert notes[-1].startswith("mention: 1/1 2026-11-01 match found")
    assert search.cut == [] and search.failed == []


def test_lists_every_page_of_past_broadcasts() -> None:
    seen: list[str] = []
    vods = {str(2000 + i): (f"2026-11-{i + 1:02d}T18:00:00Z", [_edge(i, 5, "hi")]) for i in range(7)}
    with httpx.Client(base_url="https://gql.twitch.tv", transport=_twitch(vods, page_size=3, seen=seen)) as client:
        listed = mention.list_vods(client, LOGIN, sleep=lambda _: None)
    assert [v.vod_id for v in listed] == sorted(vods, key=int)


def test_cli_prints_dates_and_a_link_never_chat_or_names(monkeypatch, capsys) -> None:
    seen: list[str] = []
    vods = {
        "3001": ("2026-11-01T18:00:00Z", None),  # Twitch refuses this one
        "3002": ("2026-11-02T20:00:00Z", [_edge(1, 3725, "omg lang scott said it", "s7")]),
    }
    monkeypatch.delenv("CHATBRAIN_DATA", raising=False)
    monkeypatch.setattr(cli, "_twitch_transport", lambda: _twitch(vods, seen=seen))
    assert cli.main(["mention", LOGIN, "lang", "scott"]) == 0
    out = capsys.readouterr().out
    assert "read 1 of 2 past broadcast(s) (2026-11-01 to 2026-11-02)" in out
    assert 'first "lang scott" in chat: 2026-11-02 21:02 UTC, 1:02:05 into the broadcast' in out
    assert "https://www.twitch.tv/videos/3002?t=1h02m05s" in out
    assert "1 broadcast(s) that could hold an earlier match were not read in full (2026-11-01)" in out
    assert "omg" not in out and "s7" not in out


def test_cli_says_when_the_phrase_is_nowhere(monkeypatch, capsys) -> None:
    vods = {"4001": ("2026-11-01T18:00:00Z", [_edge(1, 5, "hello")])}
    monkeypatch.setattr(cli, "_twitch_transport", lambda: _twitch(vods, seen=[]))
    assert cli.main(["mention", LOGIN, "lang scott"]) == 0
    assert '"lang scott" is not in the chat of any broadcast read' in capsys.readouterr().out
