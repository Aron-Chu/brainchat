"""``chatbrain scale-run``: many ended streams at once, on made-up chat.

Three made-up channels (``fakechan01``…``fakechan03``) with 4 VODs each on a fake Twitch,
and a fake ModelGateway with three models that fails on purpose: an HTTP 500 every 9th
call, a timeout every 13th and an unreadable reply every 17th. Every store lives in
``tmp_path``; no request leaves the test process.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
from test_vod_export import SECRET_KEY, _empty_emote_transport

from chatbrain import cli, gateway, vod_export
from chatbrain.store import Store

CHANNELS = ("fakechan01", "fakechan02", "fakechan03")
VOD_S = 2400  # 40 minutes: a burst every 200 s gives about 11 Moments a VOD
TEXTS = ("KEKW zzqx", "POGGERS zzqx", "nice play zzqx", "LETS GO zzqx")  # made-up lines, each marked zzqx
MODELS = ("gpt-6.1-terra", "gpt-6.2-sol", "qwen-3-fake")
PROMPT_TOKENS, COMPLETION_TOKENS = 1500, 120
PRICE_IN, PRICE_OUT = "0.000001", "0.000004"  # $1 and $4 per million tokens


def _edges(seed: int) -> list[dict[str, Any]]:
    """Background chat every 20 s and a 15-speaker burst every 200 s; speakers s1…s30."""
    out: list[tuple[int, int, str]] = []
    for off in range(10, VOD_S - 10, 20):
        out.append((off, 1 + (off // 20) % 30, TEXTS[(off + seed) % len(TEXTS)]))
    for burst in range(150, VOD_S - 120, 200):
        for k in range(15):
            out.append((burst + k, 1 + (k + seed) % 30, TEXTS[k % len(TEXTS)]))
    out.sort()
    return [
        {
            "cursor": f"c{i}",
            "node": {
                "id": f"cid-{seed}-{i}",
                "contentOffsetSeconds": off,
                "commenter": {"id": f"uid-{s}", "login": f"s{s}", "displayName": f"s{s}"},
                "message": {"body": text, "fragments": [{"text": text}]},
            },
        }
        for i, (off, s, text) in enumerate(out)
    ]


def _z(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeTwitch:
    """Twitch GQL for the made-up channels: recent VODs, metadata, clips and comments."""

    def __init__(self, now: datetime) -> None:
        self.vods: dict[str, dict[str, Any]] = {}
        self.recent: dict[str, list[str]] = {}
        for c, channel in enumerate(CHANNELS):
            self.recent[channel] = []
            for k in range(4):
                vod_id = f"9{c + 1}00{k + 1}0000"
                started = now - timedelta(days=1 + k, hours=c)
                self.vods[vod_id] = {"channel": channel, "started": started, "edges": _edges(c * 10 + k)}
                self.recent[channel].append(vod_id)
        self.now = now
        self.comment_pages = 0

    def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        q = body.get("query") or ""
        v = body.get("variables") or {}
        if "user(login" in q:
            ids = self.recent.get(v["login"])
            if ids is None:
                return httpx.Response(200, json={"data": {"user": None}})
            nodes = [
                {"node": {"id": i, "lengthSeconds": VOD_S, "createdAt": _z(self.vods[i]["started"] if i in self.vods
                                                                            else self.now - timedelta(days=1))}}
                for i in ids[: v["first"]]
            ]  # fmt: skip
            nodes.append({"node": {"id": "11110000", "lengthSeconds": 30}})  # too short: left out
            return httpx.Response(200, json={"data": {"user": {"videos": {"edges": nodes}}}})
        if "clips(" in q:
            empty = {"edges": [], "pageInfo": {"hasNextPage": False}}
            return httpx.Response(200, json={"data": {"video": {"clips": empty}}})
        if "comments(" not in q and body.get("operationName") != "VideoCommentsByOffsetOrCursor":
            vod = self.vods.get(v["id"])
            if vod is None:
                return httpx.Response(200, json={"data": {"video": None}})
            video = {
                "id": v["id"], "title": "made-up", "lengthSeconds": VOD_S, "language": "en",
                "createdAt": vod["started"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "owner": {"id": "555444333", "login": vod["channel"]},
            }  # fmt: skip
            return httpx.Response(200, json={"data": {"video": video}})
        self.comment_pages += 1
        edges = self.vods[v["videoID"]]["edges"]
        if "cursor" in v:
            start = int(v["cursor"][1:]) + 1
        else:
            start = next((i for i, e in enumerate(edges) if e["node"]["contentOffsetSeconds"] >= v.get("contentOffsetSeconds", 0)), len(edges))
        page = edges[start : start + 50]
        info = {"hasNextPage": start + 50 < len(edges)}
        return httpx.Response(200, json={"data": {"video": {"comments": {"edges": page, "pageInfo": info}}}})


def _flaky(call: int) -> str | None:
    """An HTTP 500 every 9th call, a timeout every 13th, an unreadable reply every 17th."""
    return "500" if call % 9 == 0 else "timeout" if call % 13 == 0 else "bad_json" if call % 17 == 0 else None


class FlakyGateway:
    """ModelGateway's catalog, status feed and chat calls; ``fail`` says which calls fail and how."""

    def __init__(self, fail=_flaky) -> None:
        self.calls = 0
        self.models_seen: list[str] = []
        self.fail = fail

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if "perf-metrics" in str(req.url):
            rows = [
                {"model_name": m, "request_count": 50, "success_rate": 99.0, "avg_latency_ms": 1500.0,
                 "avg_tps": 20.0, "recent_error_rates": [0.0, 0.0, 0.0]}
                for m in MODELS
            ]  # fmt: skip
            return httpx.Response(200, json={"data": {"windows": {"24h": {"models": rows}}}})
        if req.url.path.endswith("/models"):
            rows = [
                {"id": m, "supported_endpoint_types": ["openai", "chat"],
                 "pricing": {"prompt": PRICE_IN, "completion": PRICE_OUT}}
                for m in MODELS
            ]  # fmt: skip
            return httpx.Response(200, json={"data": rows})
        self.calls += 1
        self.models_seen.append(json.loads(req.content)["model"])
        usage = {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": COMPLETION_TOKENS}
        how = self.fail(self.calls)
        if how == "500":
            return httpx.Response(500, json={"error": "made-up outage"})
        if how == "timeout":
            raise httpx.ReadTimeout("made-up timeout", request=req)
        if how == "down":
            raise httpx.ConnectError("made-up outage", request=req)
        if how == "bad_json":
            return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}], "usage": usage})
        answers = {
            "doing": {"value": ["laughing"], "not_sure": []},
            "aimed_at": {"value": "game_content", "not_sure": []},
            "feeling": {"value": "supportive", "not_sure": []},
            "tone": {"value": "playful", "not_sure": []},
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answers)}}], "usage": usage})


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A data folder, the fake Twitch and the flaky ModelGateway; returns a ``chatbrain ...`` runner."""
    monkeypatch.setenv("MODELGATEWAY_API_KEY", SECRET_KEY)
    twitch = FakeTwitch(datetime.now(timezone.utc))
    gw = FlakyGateway()
    monkeypatch.setattr(cli, "_twitch_transport", lambda: httpx.MockTransport(twitch))
    monkeypatch.setattr(cli, "_emote_transport", _empty_emote_transport)
    monkeypatch.setattr(cli, "_gateway_transport", lambda: httpx.MockTransport(gw))
    cooldown = {"s": 0.05}  # a failed model is benched this long (60 s for real)

    def narrator(entry, args):
        return gateway.GatewayNarrator(
            gateway.api_key(entry), provider=entry, model=args.model or "auto",
            allow_fallback=not args.no_fallback, transport=cli._gateway_transport(), cooldown_s=cooldown["s"],
        )  # fmt: skip

    monkeypatch.setattr(cli, "_hosted_narrator", narrator)
    data = tmp_path / "data"

    def run(*argv: str) -> int:
        return cli.main(["--data-dir", str(data), *argv])

    run.data = data  # type: ignore[attr-defined]
    run.twitch = twitch  # type: ignore[attr-defined]
    run.gw = gw  # type: ignore[attr-defined]
    run.cooldown = cooldown  # type: ignore[attr-defined]
    return run


ALL = [a for c in CHANNELS for a in ("--channel", c)] + ["--recent", "4"]


def _no_chat(out: str) -> None:
    assert "zzqx" not in out and "made-up outage" not in out and "made-up timeout" not in out
    assert not re.search(r"\bs[0-9]{1,2}\b", out)  # no speaker, not even a made-up one
    assert SECRET_KEY not in out


def _answers(data) -> dict[str, int]:
    with Store(data / cli.DB_NAME) as store, store.lock:
        rows = store.conn.execute(
            "SELECT w.stream_id, COUNT(*) FROM suggestions s JOIN windows w ON w.window_id = s.window_id"
            " WHERE s.error IS NULL GROUP BY w.stream_id"
        ).fetchall()
    return dict(rows)


def _line(out: str, start: str) -> str:
    return next(ln for ln in out.splitlines() if ln.strip().startswith(start))


def _num(line: str, pattern: str) -> int:
    return int(re.search(pattern, line).group(1).replace(",", ""))  # type: ignore[union-attr]


def test_a_dry_run_imports_and_plans_and_sends_nothing(env, capsys):
    assert env("scale-run", *ALL, "--dry-run") == 0
    out = capsys.readouterr().out
    assert out.count("recent VOD(s)") == 3 and "fakechan01: 4 recent VOD(s)" in out
    assert len(re.findall(r"^import \d+/12: VOD \d+ \(fakechan0[123]\): [\d,]+ comments", out, flags=re.M)) == 12
    plan = _line(out, "plan:")
    moments = _num(plan, r"plan: (\d+) Moment")
    assert moments >= 12 * 8 and "across 12 stream(s) from 3 channel(s)" in plan and "at most 500 call(s)" in plan
    assert "cost estimate: about $" in out and "dry run: nothing was sent to ModelGateway" in out
    assert env.gw.calls == 0 and _answers(env.data) == {}
    _no_chat(out)


def test_a_full_run_reports_counts_and_rides_out_a_flaky_gateway(env, capsys):
    assert env("scale-run", *ALL) == 0
    out = capsys.readouterr().out
    plan = _num(_line(out, "plan:"), r"plan: (\d+) Moment")
    assert len(re.findall(r"^ask \d+/12: VOD \d+: \d+ asked, \d+ answered", out, flags=re.M)) == 12
    assert "report (counts and timings only):" in out
    assert "VODs: 12 given, 12 imported, 0 failed; 3 channel(s)" in out

    asks = _line(out, "asks:")
    asked, answered = _num(asks, r"asks: (\d+) Moment"), _num(asks, r"(\d+) answered")
    assert asked == plan and 0 < answered < asked  # some failed on purpose, none was skipped
    assert sum(_answers(env.data).values()) == answered
    left = _num(asks, r"(\d+) still without an answer")
    assert left == asked - answered

    calls = _line(out, "calls:")
    assert _num(calls, r"calls: (\d+) to ModelGateway") == env.gw.calls
    assert "http_500" in calls and "timeout" in calls and "bad_json" in calls
    assert _num(calls, r"(\d+) failover") >= 1
    assert re.search(r"call time \(ok calls\): median [\d.]+ s, 95th percentile [\d.]+ s, slowest [\d.]+ s", out)

    tokens = _line(out, "tokens:")
    billed = _num(tokens, r"over (\d+) replies")
    assert _num(tokens, r"tokens: ([\d,]+) in") == billed * PROMPT_TOKENS
    usd = billed * (PROMPT_TOKENS * 1 + COMPLETION_TOKENS * 4) / 1e6
    assert f"about ${usd:.2f} at catalog prices" in tokens
    assert set(env.gw.models_seen) > {MODELS[0]}  # failover reached another model
    _no_chat(out)

    # again: chat is fetched again, but only the failed Moments are asked
    before = env.gw.calls
    assert env("scale-run", *ALL) == 0
    out = capsys.readouterr().out
    assert _num(_line(out, "plan:"), r"plan: (\d+) Moment") == left
    assert _num(_line(out, "asks:"), r"asks: (\d+) Moment") == left
    assert env.gw.calls - before >= left
    _no_chat(out)


def test_when_every_model_is_benched_it_waits_then_goes_on(env, capsys):
    env.cooldown["s"] = 1.0
    env.gw.fail = lambda call: "500" if call in (9, 10, 11) else None  # all three models fail in turn on ask 9
    assert env("scale-run", *env.twitch.recent["fakechan01"][:2]) == 0
    out = capsys.readouterr().out
    assert re.search(r"^ask 2/2: VOD \d+: every model is cooling down after failures; waiting \d+ s", out, flags=re.M)
    assert re.search(r"^ask 2/2: VOD \d+: 11 asked, 11 answered", out, flags=re.M)
    asks = _line(out, "asks:")
    assert "22 Moment(s) asked, 21 answered; errors: http_500 1; 1 still without an answer" in asks
    assert re.search(r"asking took .* of it waiting for models to cool down", out)
    _no_chat(out)


def test_max_calls_stops_the_asking(env, capsys):
    assert env("scale-run", *ALL, "--max-calls", "10") == 0
    out = capsys.readouterr().out
    assert env.gw.calls <= 10 + gateway.MAX_FAILOVER_ATTEMPTS - 1
    assert "not asked, --max-calls 10 reached" in out
    asks = _line(out, "asks:")
    assert _num(asks, r"(\d+) still without an answer") >= _num(_line(out, "plan:"), r"plan: (\d+) Moment") - 10
    _no_chat(out)


def test_a_vod_that_fails_to_import_is_reported_and_the_rest_run(env, capsys):
    first = env.twitch.recent["fakechan01"][0]
    assert env("scale-run", first, "https://www.twitch.tv/videos/4040404040", "--dry-run") == 1
    out = capsys.readouterr().out
    assert re.search(r"^import 2/2: VOD 4040404040: export-vod: .*not found or is not public", out, flags=re.M)
    assert "across 1 stream(s) from 1 channel(s)" in out
    _no_chat(out)


def test_a_refused_import_is_one_failed_vod_not_a_crash(env, capsys):
    first, second = env.twitch.recent["fakechan01"][:2]
    assert env("scale-run", first, "--dry-run") == 0
    env.twitch.vods[first]["channel"] = "fakechan02"  # the same stream now says another channel
    capsys.readouterr()
    assert env("scale-run", first, second, "--dry-run") == 1
    out = capsys.readouterr().out
    assert re.search(r"^import 1/2: VOD \d+: export-vod: import refused, the file is left in place: ", out, flags=re.M)
    assert re.search(r"^import 2/2: VOD \d+ \(fakechan01\)", out, flags=re.M)
    _no_chat(out)


@pytest.mark.parametrize(
    ("argv", "said"),
    [
        (["https://example.com/videos/1234567"], "VOD must be"),
        (["--channel", "fakechan99"], "Twitch has no channel fakechan99"),
        (["--channel", "Not A Name!"], "channel must be a Twitch channel name"),
        ([], "no VODs"),
        ([str(10_000_000 + i) for i in range(51)], "more than 50 in one run"),
    ],
)
def test_bad_input_is_refused_before_anything_runs(env, capsys, argv, said):
    assert env("scale-run", *argv) == 2
    assert said in capsys.readouterr().out
    assert env.twitch.comment_pages == 0 and env.gw.calls == 0


def test_recent_vods_keeps_ids_only_newest_first_and_long_enough():
    twitch = FakeTwitch(datetime.now(timezone.utc))
    ids = vod_export.recent_vods("FakeChan02", 3, transport=httpx.MockTransport(twitch))
    assert ids == twitch.recent["fakechan02"][:3]
    with pytest.raises(vod_export.VodExportError):
        vod_export.recent_vods("fakechan02", vod_export.RECENT_MAX + 1, transport=httpx.MockTransport(twitch))


def test_gateway_stats_count_reported_tokens_and_price_them():
    gw_fake = FlakyGateway()
    nr = gateway.GatewayNarrator(SECRET_KEY, transport=httpx.MockTransport(gw_fake))
    try:
        nr.check()
        for _ in range(3):
            nr.suggest_window([{"role": "user", "content": "made-up"}], timeout_s=5)
        models = nr.stats_summary()["models"]
    finally:
        nr.close()
    billed = sum(m["billed"] for m in models.values())
    assert billed == 3
    assert sum(m["prompt_tokens"] for m in models.values()) == 3 * PROMPT_TOKENS
    usd = sum(m["usd"] for m in models.values() if m["billed"])
    assert usd == pytest.approx(3 * (PROMPT_TOKENS * 1 + COMPLETION_TOKENS * 4) / 1e6)
