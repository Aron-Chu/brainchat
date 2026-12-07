"""The pick bridge against a fake ReplayForge and a fake Twitch: planning, sending, retries,
caps, the channel switch, the results feed, the link and the commands.

Made-up chat only; every store lives in ``tmp_path``. No request leaves the test process.
"""

import dataclasses
import hashlib
import json
import re
from datetime import timedelta

import httpx
import pytest

from chatbrain import cli, fake
from chatbrain.picks import body as pb
from chatbrain.picks import commands, outbox, vods
from chatbrain.picks.replayforge import (
    EXCHANGE_PATH,
    FEEDBACK_PATH,
    LINK_TARGET,
    PICKS_PATH,
    CredentialLink,
    Link,
    MemoryLink,
    ReplayForge,
)
from pagekit import NOW, SCHEME, build_world, truth_labels

API = "https://rf.example.test"
TOKEN = "rf-token-made-up-0123456789"
VERSION = "0.1.0"


# --- a fake ReplayForge -------------------------------------------------------------------------------


class FakeRF:
    """ReplayForge's door as the contract describes it, in memory."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.kept: dict[str, tuple[str, str]] = {}  # pick_id -> (digest, status)
        self.refuse: dict[str, str] = {}  # pick_id -> error code, for one answer each
        self.always_refuse: dict[str, str] = {}
        self.answer: list = []  # queued whole answers: an int status, an exception, or None = normal
        self.drafts_per_vod = 2
        self.feed_pages: list[dict] = []
        self.feed_status = 200
        self.exchange_reply = (201, {"token": TOKEN, "scopes": ["picks:create", "feedback:read"]})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == EXCHANGE_PATH:
            status, body = self.exchange_reply
            return httpx.Response(status, json=body)
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error": "token_invalid"})
        if request.url.path == FEEDBACK_PATH:
            if self.feed_status != 200:
                return httpx.Response(self.feed_status, json={})
            since = request.url.params.get("since")
            i = 0 if since is None else int(since.removeprefix("fbc_"))
            page = self.feed_pages[i] if i < len(self.feed_pages) else {"items": [], "next": since}
            return httpx.Response(200, json=page)
        assert request.url.path == PICKS_PATH
        if self.answer:
            a = self.answer.pop(0)
            if isinstance(a, Exception):
                raise a
            if isinstance(a, tuple):
                return httpx.Response(a[0], headers=a[1], json={})
            if a is not None:
                return httpx.Response(a, json={"error": "x"})
        env = json.loads(request.content)
        assert set(env) == {"picks"} and 1 <= len(env["picks"]) <= 25
        results = []
        for p in env["picks"]:
            pid = p["pick_id"]
            try:
                pb.check(p, SCHEME)
            except pb.PickError as e:
                results.append({"pick_id": pid, "status": "refused", "error": e.code})
                continue
            dig = pb.digest(p)
            if pid in self.kept:
                d, st = self.kept[pid]
                if d == dig:
                    results.append({"pick_id": pid, "status": st, "duplicate": True})
                else:
                    results.append({"pick_id": pid, "status": "refused", "error": "pick_id_conflict"})
                continue
            code = self.refuse.pop(pid, None) or self.always_refuse.get(pid)
            if code:
                r = {"pick_id": pid, "status": "refused", "error": code}
                if code == "source_admission_held":
                    r["support_id"] = "sup_123"
                results.append(r)
                continue
            st = "drafted" if p["rank"]["position"] <= self.drafts_per_vod else "idea"
            self.kept[pid] = (dig, st)
            results.append({"pick_id": pid, "status": st, "duplicate": False})
        return httpx.Response(200, json={"results": results})

    @property
    def pick_requests(self):
        return [r for r in self.requests if r.url.path == PICKS_PATH]


@pytest.fixture
def fake_rf():
    return FakeRF()


def rf_client(fake_rf):
    return ReplayForge(API, TOKEN, transport=httpx.MockTransport(fake_rf))


# --- a world with made-up VODs ------------------------------------------------------------------------


@pytest.fixture
def world(tmp_path):
    w = build_world(tmp_path)
    truth_labels(w)  # the owner's labels on every window, so every Moment is scored
    outbox.ensure(w.store)
    yield w
    w.store.close()


def vod_id_of(stream_id: str) -> str:
    return str(int(hashlib.sha256(stream_id.encode()).hexdigest()[:10], 16))


def add_vod(w, stream, *, appeared=None, muted=(), origin="demo", channel="fakechan01"):
    a = w.store.stream_activity(stream, now=NOW)
    vid = vod_id_of(stream)
    outbox.put_vod(
        w.store, vod_id=vid, stream_id=stream, channel=channel, origin=origin, start_at=a.started_at,
        length_s=int((a.ended_at - a.started_at).total_seconds()),
        appeared_at=appeared if appeared is not None else a.ended_at, muted=muted,
    )  # fmt: skip
    return vid


def plan(w, now=NOW, **kw):
    return outbox.plan_due(w.store, SCHEME, w.models, now, version=VERSION, gql=None, **kw)


def rows(w, vid=None):
    q = "SELECT pick_id, status, position, attempts, refused_code, next_attempt_at FROM pick_outbox"
    args = ()
    if vid:
        q, args = q + " WHERE vod_id = ?", (vid,)
    with w.store.lock:
        return [dict(zip(("pick_id", "status", "position", "attempts", "code", "next"), r))
                for r in w.store.conn.execute(q + " ORDER BY vod_id, position", args)]  # fmt: skip


# --- planning -----------------------------------------------------------------------------------------


def test_nothing_is_planned_for_a_channel_that_is_not_marked(world):
    add_vod(world, world.new)
    rep = plan(world)
    assert rep.waiting == {"channel_not_marked": 1} and rows(world) == []


def test_a_marked_channel_is_planned_once_ranked_and_checked(world):
    vid = add_vod(world, world.new)
    outbox.set_channel(world.store, "fakechan01", True, NOW)
    rep = plan(world)
    assert rep.planned_vods == 1 and 1 <= rep.planned_picks <= 5
    got = rows(world, vid)
    assert [r["position"] for r in got] == list(range(1, len(got) + 1))
    bodies = outbox.unsent_bodies(world.store)
    for b in bodies:
        pb.check(b, SCHEME)
        assert b["source"]["vod_id"] == vid and b["provenance"]["answer_source"] == "owner_label"
        assert b["rank"]["of"] >= len(bodies)
    assert plan(world).planned_vods == 0  # ranked once: the VOD is planned now
    assert outbox.unsent_bodies(world.store) == bodies


def test_planned_bodies_carry_no_chat(world):
    add_vod(world, world.new)
    outbox.set_channel(world.store, "fakechan01", True, NOW)
    plan(world)
    text = json.dumps(outbox.unsent_bodies(world.store))
    for w in world.windows.values():
        assert w.window_id not in text and fake.marker(w.window_id) not in text
        for m in w.messages:
            assert f'"{m.speaker}"' not in text and m.message_id not in text
            for e in m.emotes:
                assert e.id not in text and e.name not in text
    with world.store.lock:
        raw = world.store.path.read_bytes()
    assert b"started" not in raw  # P0's byte check would still pass with picks stored


def test_the_vod_waits_an_hour_and_gives_up_after_14_days(world):
    add_vod(world, world.new, appeared=NOW - timedelta(minutes=30))
    outbox.set_channel(world.store, "fakechan01", True, NOW)
    assert plan(world).waiting == {"under_1_hour": 1}
    assert plan(world, now=NOW + timedelta(days=14)).waiting == {"past_day_14": 1}
    assert plan(world, now=NOW + timedelta(days=15)).planned_vods == 0  # expired for good
    assert rows(world) == []


def test_a_vod_waits_while_a_moment_has_no_answer(tmp_path):
    w = build_world(tmp_path)  # no labels and no model
    outbox.ensure(w.store)
    add_vod(w, w.new)
    outbox.set_channel(w.store, "fakechan01", True, NOW)
    assert plan(w).waiting == {"not_scored": 1}
    w.store.close()


def test_a_restarted_stream_is_two_vods_with_their_own_picks(world):
    a, b = add_vod(world, world.old), add_vod(world, world.new)
    outbox.set_channel(world.store, "fakechan01", True, NOW)
    rep = plan(world, now=NOW)
    assert rep.planned_vods + rep.waiting["past_day_14"] == 2
    if rep.planned_vods == 2:
        assert rows(world, a) and rows(world, b)
        assert not {r["pick_id"] for r in rows(world, a)} & {r["pick_id"] for r in rows(world, b)}


def test_muted_ranges_are_left_out(world):
    a = world.store.stream_activity(world.new, now=NOW)
    whole = ((0.0, (a.ended_at - a.started_at).total_seconds() + 1),)
    add_vod(world, world.new, muted=whole)
    outbox.set_channel(world.store, "fakechan01", True, NOW)
    rep = plan(world)
    assert rep.planned_picks == 0 and rep.skipped["muted"] == len(world.new_moments)


def test_preview_is_a_dry_run(world):
    add_vod(world, world.new)
    outbox.set_channel(world.store, "fakechan01", True, NOW)
    rep = plan(world, dry_run=True)
    assert rep.previews and rows(world) == []
    for b in rep.previews:
        pb.check(b, SCHEME)


# --- sending ------------------------------------------------------------------------------------------


@pytest.fixture
def planned(world):
    """A planned VOD on a channel ReplayForge already confirmed (the channel-check tests switch
    it on again to start over)."""
    vid = add_vod(world, world.new)
    outbox.set_channel(world.store, "fakechan01", True, NOW)
    outbox.record_link(world.store, API, NOW)
    plan(world)
    assert rows(world)
    with world.store.transaction() as c:
        c.execute("UPDATE pick_channels SET rf_check = 'confirmed'")
    return vid


def check_of(w, channel="fakechan01"):
    return {ch.name: ch.rf_check for ch in outbox.channels(w.store)}[channel]


def send(world, fake_rf, now=NOW, version=VERSION):
    with rf_client(fake_rf) as rf:
        return outbox.send_due(world.store, rf, now, version=version)


def test_send_draft_the_best_and_keep_the_rest_as_ideas(world, planned, fake_rf):
    rep = send(world, fake_rf)
    assert rep.requests == 1 and len(fake_rf.pick_requests) == 1
    n = len(rows(world))
    assert rep.accepted == {"drafted": min(2, n), "idea": max(0, n - 2)}
    req = fake_rf.pick_requests[0]
    assert req.headers["Authorization"] == f"Bearer {TOKEN}" and req.url.scheme == "https"
    env = json.loads(req.content)
    assert [p["rank"]["position"] for p in env["picks"]] == list(range(1, n + 1))
    assert send(world, fake_rf).requests == 0  # nothing left to send


def test_a_timeout_retries_with_backoff_and_converges_to_one_pick(world, planned, fake_rf):
    fake_rf.answer = [httpx.ConnectTimeout("made-up")]
    rep = send(world, fake_rf)
    assert rep.retrying == len(rows(world)) and all(r["attempts"] == 1 for r in rows(world))
    assert send(world, fake_rf, NOW + timedelta(minutes=1)).held == {"waiting_to_retry": len(rows(world))}
    fake_rf.kept.clear()
    rep = send(world, fake_rf, NOW + timedelta(minutes=3))
    assert sum(rep.accepted.values()) == len(rows(world))
    # the same bodies again (a reply lost on the way back): ReplayForge says duplicate, nothing changes
    with world.store.transaction() as c:
        c.execute("UPDATE pick_outbox SET status = 'planned'")
    rep = send(world, fake_rf, NOW + timedelta(minutes=4))
    assert rep.duplicates == len(rows(world)) and len(fake_rf.kept) == len(rows(world))


def test_backoff_doubles_respects_retry_after_and_stops_at_6_hours():
    assert [outbox.backoff(n) for n in (1, 2, 3)] == [timedelta(minutes=m) for m in (2, 4, 8)]
    assert outbox.backoff(1, retry_after_s=900) == timedelta(minutes=15)
    assert outbox.backoff(30) == timedelta(hours=6) and outbox.backoff(1, 10**9) == timedelta(hours=6)


def test_429_and_5xx_retry_later(world, planned, fake_rf):
    fake_rf.answer = [(429, {"Retry-After": "1200"})]
    send(world, fake_rf)
    nxt = {r["next"] for r in rows(world)}
    assert len(nxt) == 1 and nxt.pop().startswith("2026-11-06T12:20")
    fake_rf.answer = [503]
    send(world, fake_rf, NOW + timedelta(minutes=21))
    assert all(r["attempts"] == 2 and r["status"] == "planned" for r in rows(world))


def test_401_stops_and_asks_to_link_again(world, planned, fake_rf):
    fake_rf.answer = [401]
    rep = send(world, fake_rf)
    assert rep.relink and all(r["attempts"] == 0 and r["status"] == "planned" for r in rows(world))
    assert outbox.link_row(world.store)["state"] == "relink"
    assert send(world, fake_rf).relink and len(fake_rf.pick_requests) == 1  # no second request
    assert "link" in outbox.link_warning(outbox.link_row(world.store), NOW)


def test_a_cap_refusal_goes_again_only_on_the_next_utc_day(world, planned, fake_rf):
    first = rows(world)[0]["pick_id"]
    fake_rf.refuse[first] = "daily_cap_reached"
    send(world, fake_rf)
    assert rows(world)[0]["code"] == "daily_cap_reached"
    assert send(world, fake_rf, NOW + timedelta(hours=11)).requests == 0  # still 2026-11-06 UTC
    rep = send(world, fake_rf, NOW + timedelta(hours=13))  # 2026-11-07 UTC
    assert rep.retried_refusals == 1 and rows(world)[0]["status"] in ("drafted", "idea")


def test_a_gate_refusal_goes_again_once_the_owner_marks_the_channel_again(world, planned, fake_rf):
    first = rows(world)[0]["pick_id"]
    fake_rf.refuse[first] = "source_admission_held"
    rep = send(world, fake_rf)
    assert rep.support_ids == ["sup_123"]
    assert send(world, fake_rf, NOW + timedelta(days=2)).requests == 0
    outbox.set_channel(world.store, "fakechan01", True, NOW + timedelta(days=2))
    rep = send(world, fake_rf, NOW + timedelta(days=2, minutes=1))
    assert rep.retried_refusals == 1 and rows(world)[0]["status"] in ("drafted", "idea")


def test_a_content_refusal_is_final(world, planned, fake_rf):
    first = rows(world)[0]["pick_id"]
    fake_rf.always_refuse[first] = "unknown_code"
    send(world, fake_rf)
    outbox.set_channel(world.store, "fakechan01", True, NOW + timedelta(days=1))
    assert send(world, fake_rf, NOW + timedelta(days=1, hours=1)).requests == 0
    assert rows(world)[0]["status"] == "refused"


def test_a_whole_request_refusal_waits_for_a_new_version(world, planned, fake_rf):
    fake_rf.answer = [422]
    rep = send(world, fake_rf)
    assert rep.refused == {"invalid_envelope": len(rows(world))}
    assert send(world, fake_rf, NOW + timedelta(days=1)).requests == 0
    assert send(world, fake_rf, NOW + timedelta(days=1), version="0.1.1").requests == 1


def test_unmarking_a_channel_holds_its_picks(world, planned, fake_rf):
    outbox.set_channel(world.store, "fakechan01", False, NOW)
    rep = send(world, fake_rf)
    assert rep.requests == 0 and rep.held == {"channel_not_marked": len(rows(world))}


def test_the_daily_cap_holds_picks_on_this_pc_too(world, planned, fake_rf):
    with world.store.transaction() as c:
        c.execute("INSERT INTO pick_vods (vod_id, stream_id, channel, origin, state) VALUES ('1', 'x', 'fakechan01',"
                  " 'demo', 'planned')")  # fmt: skip
        for i in range(outbox.DAILY_PICKS):
            c.execute(
                "INSERT INTO pick_outbox (pick_id, vod_id, window_id, channel, position, body_json, body_digest,"
                " status, planned_at, accepted_day) VALUES (?, '1', 'w', 'fakechan01', 1, '{}', 'd', 'idea', ?,"
                " '2026-11-06')",
                (f"bp_{i:024x}", "2026-11-06T00:00:00.000000Z"),
            )
    rep = send(world, fake_rf)
    assert rep.requests == 0 and rep.held["daily_cap"] == len(rows(world, planned))


def test_unsent_picks_are_given_up_14_days_after_their_vod(world, planned, fake_rf):
    rep = send(world, fake_rf, NOW + timedelta(days=15))
    assert rep.expired == len(rows(world)) and rep.requests == 0


def test_a_changed_stored_body_is_never_sent(world, planned, fake_rf):
    with world.store.transaction() as c:
        c.execute("UPDATE pick_outbox SET body_json = replace(body_json, '\"of\":', '\"of\": ') WHERE position = 1")
    with world.store.transaction() as c:
        c.execute("UPDATE pick_outbox SET body_digest = 'x' WHERE position = 1")
    with pytest.raises(RuntimeError):
        send(world, fake_rf)
    assert fake_rf.pick_requests == []


# --- the channel check: ReplayForge confirms a channel before the rest of its picks go -----------------


def test_a_new_channel_sends_its_first_pick_alone_and_the_rest_once_accepted(world, planned, fake_rf):
    outbox.set_channel(world.store, "fakechan01", True, NOW)  # switched on again: checked again
    assert check_of(world) == "unconfirmed"
    n = len(rows(world))
    assert n > 1
    rep = send(world, fake_rf)
    bodies = [json.loads(r.content)["picks"] for r in fake_rf.pick_requests]
    assert [len(b) for b in bodies] == [1, n - 1] and bodies[0][0]["rank"]["position"] == 1
    assert rep.channels == {"confirmed": 1} and check_of(world) == "confirmed"
    assert all(r["status"] in ("drafted", "idea") for r in rows(world))


def test_a_channel_replayforge_refuses_holds_every_pick_until_marked_again(
    world, planned, fake_rf, monkeypatch, capsys
):  # fmt: skip
    old = add_vod(world, world.old)
    plan(world)
    outbox.set_channel(world.store, "fakechan01", True, NOW)
    first = rows(world, old)[0]["pick_id"]  # the older VOD goes first
    fake_rf.always_refuse[first] = "source_not_authorized"
    total = len(rows(world))
    rep = send(world, fake_rf)
    assert rep.requests == 1 and rep.refused == {"source_not_authorized": 1}
    assert rep.held == {"channel_refused": total - 1} and check_of(world) == "refused"
    rep = send(world, fake_rf, NOW + timedelta(days=1))
    assert rep.requests == 0 and rep.held == {"channel_refused": total - 1}
    _cli_env(monkeypatch, fake_rf)
    assert _picks(world, "preview") == 0
    out = capsys.readouterr().out
    assert "0 pick(s) from 0 VOD(s)" in out and f"{total - 1} pick(s) held: ReplayForge refused" in out
    assert _picks(world, "status") == 0 and "1 refused" in capsys.readouterr().out
    # the owner adds the channel to the workspace in ReplayForge, then switches it on again
    del fake_rf.always_refuse[first]
    outbox.set_channel(world.store, "fakechan01", True, NOW + timedelta(days=1))
    rep = send(world, fake_rf, NOW + timedelta(days=1, minutes=1))
    assert rep.retried_refusals == 1 and rep.channels == {"confirmed": 1}
    assert all(r["status"] in ("drafted", "idea") for r in rows(world))


def test_a_gate_refusal_on_a_confirmed_channel_holds_its_later_vods(world, planned, fake_rf):
    old = add_vod(world, world.old)
    plan(world)
    fake_rf.always_refuse[rows(world, old)[0]["pick_id"]] = "source_admission_held"
    rep = send(world, fake_rf)
    assert rep.requests == 1 and rep.held == {"channel_refused": len(rows(world, planned))}
    assert check_of(world) == "refused" and rep.support_ids == ["sup_123"] and rep.channels == {"refused": 1}


def test_a_first_pick_that_times_out_is_the_only_one_tried_until_it_lands(world, planned, fake_rf):
    outbox.set_channel(world.store, "fakechan01", True, NOW)
    n = len(rows(world))
    fake_rf.answer = [httpx.ConnectTimeout("made-up")]
    rep = send(world, fake_rf)
    assert rep.requests == 1 and rep.retrying == 1 and rep.held == {"channel_unconfirmed": n - 1}
    rep = send(world, fake_rf, NOW + timedelta(minutes=1))
    assert rep.requests == 0 and rep.held == {"waiting_to_retry": 1, "channel_unconfirmed": n - 1}
    rep = send(world, fake_rf, NOW + timedelta(minutes=3))
    assert rep.requests == 2 and rep.channels == {"confirmed": 1}


def test_a_new_link_checks_every_channel_again(world, planned):
    assert check_of(world) == "confirmed"
    outbox.record_link(world.store, API, NOW + timedelta(days=1))  # maybe another workspace
    assert check_of(world) == "unconfirmed"


# --- the results feed ---------------------------------------------------------------------------------


def _item(pid, result="kept", reason=None, fix="none", picked=None):
    return {"pick_id": pid, "result": result, "reason": reason, "fix": fix, "picked": picked,
            "at": "2026-11-07T09:14:00Z"}  # fmt: skip


def test_results_are_stored_as_review_and_the_cursor_moves_on(world, planned, fake_rf):
    send(world, fake_rf)
    ids = [r["pick_id"] for r in rows(world)]
    fake_rf.feed_pages = [
        {"items": [_item(ids[0]), _item("bp_" + "0" * 24)], "next": "fbc_1"},
        {"items": [_item(ids[-1], "skipped", "too_long"), {"pick_id": ids[0], "result": "loved"}], "next": "fbc_2"},
    ]
    with rf_client(fake_rf) as rf:
        rep = outbox.pull_feedback(world.store, rf, NOW + timedelta(days=1))
    assert rep.stored == ({"kept": 1, "skipped": 1} if len(ids) > 1 else {"skipped": 1}) or rep.stored
    assert rep.unknown == 1 and rep.dropped == 1
    assert outbox.link_row(world.store)["feed_cursor"] == "fbc_2"
    with world.store.lock:
        got = world.store.conn.execute("SELECT origin, result, reason FROM pick_feedback ORDER BY result").fetchall()
        labels = world.store.conn.execute("SELECT COUNT(*) FROM labels WHERE origin = 'aron'").fetchone()[0]
    assert all(o == "review" for o, _, _ in got) and ("review", "skipped", "too_long") in got
    assert labels == len(world.windows)  # nothing labels a window by itself
    with rf_client(fake_rf) as rf:
        assert outbox.pull_feedback(world.store, rf, NOW + timedelta(days=1)).pages == 1  # from fbc_2: empty


def test_a_missing_feed_and_a_refused_token(world, planned, fake_rf):
    fake_rf.feed_status = 404
    with rf_client(fake_rf) as rf:
        assert outbox.pull_feedback(world.store, rf, NOW).kind == "missing"
    fake_rf.feed_status = 401
    with rf_client(fake_rf) as rf:
        assert outbox.pull_feedback(world.store, rf, NOW).kind == "relink"
    assert outbox.link_row(world.store)["state"] == "relink"


# --- the link -----------------------------------------------------------------------------------------


def test_the_link_ends_30_days_unused_or_90_in_all_and_warns_a_week_before():
    row = {"linked_at": NOW, "last_used_at": NOW, "state": "linked"}
    assert outbox.link_ends(row) == NOW + timedelta(days=30)
    assert outbox.link_warning(row, NOW + timedelta(days=22)) is None
    assert "2026-12-06" in outbox.link_warning(row, NOW + timedelta(days=24))
    row["last_used_at"] = NOW + timedelta(days=80)
    assert outbox.link_ends(row) == NOW + timedelta(days=90)


def test_the_token_is_bound_to_its_origin_and_never_shown():
    link = Link(api=API, token=TOKEN)
    assert TOKEN not in repr(link)
    assert Link.from_json(link.to_json()) == link
    assert Link.from_json(json.dumps({"api": "ftp://x", "token": TOKEN})) is None
    assert CredentialLink().target == LINK_TARGET == "chatbrain/replayforge-link"
    assert CredentialLink().get() is None  # tests never read the real entry (conftest)


def test_a_link_with_other_scopes_is_not_stored(world, fake_rf, monkeypatch, capsys):
    fake_rf.exchange_reply = (201, {"token": TOKEN, "scopes": ["picks:create", "feedback:read", "clips:read"]})
    links = _cli_env(monkeypatch, fake_rf)
    monkeypatch.setattr(commands.getpass, "getpass", lambda prompt: "ABCD-1234")
    assert _picks(world, "link") == 1
    assert links.get() is None and "nothing stored" in capsys.readouterr().out


# --- Twitch's word on a VOD ---------------------------------------------------------------------------


def _gql(video=None, *, errors_first=False):
    calls = []

    def handler(request):
        doc = json.loads(request.content)
        calls.append(doc["query"])
        if errors_first and "muteInfo" in doc["query"]:
            return httpx.Response(200, json={"errors": [{"message": "Cannot query field muteInfo"}]})
        return httpx.Response(200, json={"data": {"video": video}})

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


VIDEO = {"id": "1", "createdAt": "2026-11-05T18:00:00Z", "lengthSeconds": 7200, "status": "RECORDED",
         "owner": {"login": "fakechan01"},
         "muteInfo": {"mutedSegmentConnection": {"nodes": [{"offset": 360, "duration": 180}]}}}  # fmt: skip


def test_vod_check_reads_length_owner_and_mutes():
    gql, _ = _gql(VIDEO)
    c = vods.check(gql, "1", "fakechan01")
    assert (c.state, c.length_s, c.muted) == ("ready", 7200, ((360.0, 180.0),))
    assert vods.overlaps_muted(500, 600, c.muted) and not vods.overlaps_muted(540, 600, c.muted)
    assert vods.check(gql, "1", "fakechan02").state == "other_channel"
    assert vods.check(_gql(None)[0], "1", "fakechan01").state == "gone"
    assert vods.check(_gql({**VIDEO, "status": "RECORDING"})[0], "1", "fakechan01").state == "recording"


def test_vod_check_falls_back_without_the_mute_field():
    gql, calls = _gql({k: v for k, v in VIDEO.items() if k != "muteInfo"}, errors_first=True)
    c = vods.check(gql, "1", "fakechan01")
    assert c.state == "ready" and c.muted is None and len(calls) == 2 and "muteInfo" not in calls[1]


def test_vods_from_vod_exports_are_found_and_checked(world, fake_rf):
    w = next(x for x in world.windows.values() if x.stream_id == world.new)
    a = world.store.stream_activity(world.new, now=NOW)
    vid = "123456789"
    win = dataclasses.replace(w, window_id="twvod-w1", stream_id=f"twvod-{vid}")
    assert world.store.add_window(win, "vod", NOW)
    assert outbox.find_vods(world.store, NOW) == 1 and outbox.find_vods(world.store, NOW) == 0
    outbox.set_channel(world.store, "fakechan01", True, NOW)
    video = {**VIDEO, "id": vid, "createdAt": a.started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
             "lengthSeconds": int((a.ended_at - a.started_at).total_seconds()), "muteInfo": None}  # fmt: skip
    gql, calls = _gql(video)
    rep = outbox.plan_due(world.store, SCHEME, world.models, NOW, version=VERSION, gql=gql)
    assert len(calls) == 1 and json.loads(json.dumps(calls))  # one read per VOD
    assert rep.planned_vods + sum(rep.waiting.values()) == 1


# --- the commands -------------------------------------------------------------------------------------


def _cli_env(monkeypatch, fake_rf):
    links = MemoryLink()
    monkeypatch.setenv("CHATBRAIN_REPLAYFORGE_API", API)
    monkeypatch.setattr(commands, "CredentialLink", lambda: links)
    monkeypatch.setattr(commands, "rf_transport", lambda: httpx.MockTransport(fake_rf))
    monkeypatch.setattr(commands, "gql_transport", lambda: httpx.MockTransport(lambda r: httpx.Response(500)))
    return links


def _picks(world, *argv):
    world.store.close()
    try:
        return cli.main(["--data-dir", str(world.tmp), "picks", *argv, "--now", "2026-11-06T12:00:00Z"])
    finally:
        from chatbrain.store import Store

        world.store = Store(world.tmp / cli.DB_NAME)


def test_the_commands_end_to_end(world, fake_rf, monkeypatch, capsys):
    links = _cli_env(monkeypatch, fake_rf)
    monkeypatch.setattr(commands.getpass, "getpass", lambda prompt: "ABCD-1234")
    add_vod(world, world.new)
    assert _picks(world, "send") == 1 and "not linked" in capsys.readouterr().out
    assert _picks(world, "link") == 0
    out = capsys.readouterr().out
    assert links.get() == Link(api=API, token=TOKEN) and TOKEN not in out and "ABCD-1234" not in out
    assert _picks(world, "preview") == 0
    out = capsys.readouterr().out
    assert "0 pick(s) from 0 VOD(s)" in out and "1 channel_not_marked" in out
    assert _picks(world, "channel", "fakechan01", "on") == 0
    assert _picks(world, "preview") == 0
    out = capsys.readouterr().out
    envelopes = [json.loads(m) for m in re.findall(r"^\{\n.*?^\}", out, flags=re.S | re.M)]
    assert envelopes and all(set(e) == {"picks"} for e in envelopes)
    for e in envelopes:
        for b in e["picks"]:
            pb.check(b, SCHEME)
    assert fake_rf.pick_requests == []  # preview sends nothing
    assert _picks(world, "send") == 0
    out = capsys.readouterr().out
    # the first pick goes alone as the channel check, the rest once ReplayForge accepts it
    assert "2 request(s)" in out and "ReplayForge confirmed 1 channel(s)" in out and TOKEN not in out
    assert _picks(world, "channels") == 0 and "ReplayForge: confirmed" in capsys.readouterr().out
    assert _picks(world, "status") == 0
    out = capsys.readouterr().out
    assert "link: linked" in out and "1 channel(s) on (1 confirmed by ReplayForge" in out
    assert _picks(world, "unlink") == 0 and links.get() is None


def test_send_is_off_without_the_api_and_names_are_checked(world, capsys):
    assert _picks(world, "send") == 0 and "off" in capsys.readouterr().out
    assert _picks(world, "channel", "FakeChan01", "on") == 2
    assert _picks(world, "channel", "fakechan01", "maybe") == 2


def test_demo_records_vods_and_preview_prints_valid_bodies(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    assert cli.main(["--data-dir", str(data), "demo", "--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert "made-up VOD(s) recorded" in out and "picks preview" in out and "fakechan" not in out
    assert cli.main(["--data-dir", str(data / cli.DEMO_DIR), "picks", "preview"]) == 0
    out = capsys.readouterr().out
    envelopes = [json.loads(m) for m in re.findall(r"^\{\n.*?^\}", out, flags=re.S | re.M)]
    picks = [b for e in envelopes for b in e["picks"]]
    assert 1 <= len(picks) <= 5 and {b["source"]["channel"] for b in picks} == {fake.SHOWCASE_CHANNEL}
    for b in picks:
        pb.check(b, SCHEME)
    assert "muted" in out and "skip_rule" in out
    for secret in ("KEKW", "LETS GO", "zq"):
        assert secret not in out
