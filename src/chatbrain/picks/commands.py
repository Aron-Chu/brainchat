"""``chatbrain picks ...``: preview, send, results, status, the channel switch and the link.

- ``preview [--vod ID]`` prints, as JSON, the bodies ``send`` would send now (planned picks
  not yet sent, and those of VODs due now), and plans and sends nothing.
- ``send`` plans every due VOD once, then sends what is due. Run it after a stream, or on a
  schedule; it is safe to run again (a pick's ``pick_id`` makes a repeat a no-op).
- ``results`` reads ReplayForge's results feed and keeps each result as origin ``review``.
- ``channel NAME on|off`` and ``channels``: the per-channel switch (D3), off by default. Only
  ReplayForge knows whether a channel belongs to the linked workspace, so a switched-on
  channel's first pick goes alone, and the rest go once ReplayForge accepts it; a gate refusal
  holds the channel until it is switched on again (``outbox``'s channel check).
- ``flagged NAME on|off``: lets the channel's raided and bot-heavy Moments be picks (off by
  default: ``crowd`` flags them and they're left out, counted as ``raid`` and ``bot_heavy``).
- ``link`` trades a one-time code from ReplayForge's Settings for a token; ``unlink`` forgets it.
- ``status``: counts, the link's state, and a warning a week before the link ends.

Off unless ``CHATBRAIN_REPLAYFORGE_API`` is set (``preview``, ``channel`` and ``status`` work
without it). Output is counts and status only, plus the bodies ``preview`` prints, which hold
codes, VOD times and fixed-template lines: never chat text, window IDs or a token.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
from collections import Counter
from datetime import datetime
from importlib import metadata
from pathlib import Path

import httpx

from .. import vod_export
from ..scheme import load as load_scheme
from ..store import Store
from . import outbox
from .replayforge import API_ENV, SCOPES, CredentialLink, Link, LinkError, LinkStore, ReplayForge

ACTIONS = ("preview", "send", "results", "status", "channel", "channels", "flagged", "link", "unlink")
_CHECK = {
    "unconfirmed": "not confirmed yet (its first pick goes alone)",
    "confirmed": "confirmed (it accepted a pick)",
    "refused": "refused (not in your workspace, not invited, or held)",
}
_REFUSED_HINT = (
    "picks: ReplayForge refused {n} channel(s): add the channel to your ReplayForge workspace (or clear"
    " its hold), then run `chatbrain picks channel NAME on` again"
)
_FLAGGED_HINT = (
    "picks: raided and bot-heavy Moments are left out by default; `chatbrain picks flagged NAME on` lets"
    " a channel's in"
)
_CHANNEL = re.compile(r"[a-z0-9_]{1,25}")
_CODE = re.compile(r"[A-Za-z0-9-]{4,64}")


def version() -> str:
    try:
        v = metadata.version("chatbrain")
    except metadata.PackageNotFoundError:
        return "0.0.0"
    return v if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", v) else "0.0.0"


def rf_transport() -> httpx.BaseTransport | None:
    """None: the real network. Tests replace this with a fake ReplayForge."""
    return None


def gql_transport() -> httpx.BaseTransport | None:
    """None: the real network. Tests replace this with a fake Twitch."""
    return None


def _api() -> str | None:
    return os.environ.get(API_ENV, "").strip().rstrip("/") or None


def _counts(c: Counter[str]) -> str:
    return ", ".join(f"{n} {k}" for k, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))) or "none"


def _left_out(skipped: Counter[str]) -> None:
    if skipped:
        print(f"picks: Moments left out: {_counts(skipped)}")
    if skipped["raid"] or skipped["bot_heavy"]:
        print(_FLAGGED_HINT)


def run(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    outbox.ensure(store)
    action = args.action
    extra = list(getattr(args, "target", None) or [])
    links: LinkStore = getattr(args, "link_store", None) or CredentialLink()
    if action not in ("channel", "flagged") and extra:
        print(f"picks {action}: takes no NAME")
        return 2
    if action in ("channel", "flagged"):
        return _channel(store, now, extra, action)
    if action == "channels":
        chs = outbox.channels(store)
        flagged = outbox.flagged_in(store)
        for ch in chs:
            word = f"; ReplayForge: {_CHECK[ch.rf_check]}" if ch.on else ""
            word += "; raided and bot-heavy Moments in" if ch.name in flagged else ""
            print(f"  {ch.name}: {'on' if ch.on else 'off'} since {ch.changed_at:%Y-%m-%d %H:%M} UTC{word}")
        print(f"picks: {sum(ch.on for ch in chs)} channel(s) on; every other channel is off")
        print(f"picks: {len(flagged)} channel(s) let raided and bot-heavy Moments in; every other leaves them out")
        return 0
    if action == "status":
        return _status(store, now, links)
    if action == "preview":
        return _preview(store, data, now, args)
    if action == "unlink":
        dropped = links.drop()
        outbox.forget_link(store)
        print(f"picks: link {'forgotten on this PC' if dropped else 'was not stored'};"
              " revoke it in ReplayForge's Settings too")  # fmt: skip
        return 0
    api = _api()
    if api is None:
        print(f"picks: off ({API_ENV} is not set)")
        return 0 if action == "send" else 1
    if action == "link":
        return _link(store, now, api, links)
    link = links.get()
    if link is None or outbox.link_row(store) is None:
        print("picks: not linked to ReplayForge: run `chatbrain picks link`")
        return 1
    if link.api != api:
        print(f"picks: the stored link is for another ReplayForge than {API_ENV}: run `chatbrain picks link`")
        return 1
    try:
        rf = ReplayForge(api, link.token, transport=rf_transport())
    except LinkError as e:
        print(f"picks: {e}")
        return 1
    with rf:
        return _send(store, data, now, rf) if action == "send" else _results(store, now, rf)


def _channel(store: Store, now: datetime, extra: list[str], action: str) -> int:
    names, word = list(dict.fromkeys(extra[:-1])), (extra[-1] if extra else "")
    if not names or word not in ("on", "off") or not all(_CHANNEL.fullmatch(n) for n in names):
        print(f"picks {action}: give one or more lowercase channel logins, then on or off")
        return 2
    on = word == "on"
    for name in names:
        if action == "flagged":
            outbox.set_flagged(store, name, on, now)
        else:
            outbox.set_channel(store, name, on, now)
    whose = "the channel's" if len(names) == 1 else f"{len(names)} channels'"
    if action == "flagged":
        word = "may be picks" if on else "are left out (the default)"
        print(f"picks: {whose} raided and bot-heavy Moments {word}; VODs already planned keep their picks")
        return 0
    which = "channel" if len(names) == 1 else f"{len(names)} channels"
    if not on:
        print(f"picks: {which} off")
        return 0
    print(f"picks: {which} on (picks refused by a gate may go again). Switch on only a channel your"
          " ReplayForge workspace may clip: each one's first pick goes alone as the check, the rest once"
          " ReplayForge accepts it")  # fmt: skip
    return 0


def _gql() -> httpx.Client:
    return vod_export.make_gql_client(transport=gql_transport())


def _preview(store: Store, data: Path, now: datetime, args: argparse.Namespace) -> int:
    scheme = load_scheme()
    found = outbox.find_vods(store, now)
    bodies = outbox.unsent_bodies(store)
    with _gql() as gql:
        rep = outbox.plan_due(
            store, scheme, data / "models", now, version=version(), gql=gql, dry_run=True, only_vod=args.vod
        )
    bodies += rep.previews
    if args.vod is not None:
        bodies = [b for b in bodies if b["source"]["vod_id"] == args.vod]
    checks = {ch.name: ch.rf_check for ch in outbox.channels(store) if ch.on}
    refused = [b for b in bodies if checks.get(b["source"]["channel"]) == "refused"]
    bodies = [b for b in bodies if checks.get(b["source"]["channel"]) != "refused"]
    unconfirmed = {b["source"]["channel"] for b in bodies if checks.get(b["source"]["channel"]) == "unconfirmed"}
    by_vod: dict[str, list[dict]] = {}
    for b in bodies:
        by_vod.setdefault(b["source"]["vod_id"], []).append(b)
    for picks in by_vod.values():
        for i in range(0, len(picks), 25):
            print(json.dumps({"picks": picks[i : i + 25]}, indent=2, ensure_ascii=False))
    print(f"picks preview: {len(bodies)} pick(s) from {len(by_vod)} VOD(s) would be sent; nothing was sent")
    if unconfirmed:
        print(f"picks: {len(unconfirmed)} channel(s) not confirmed by ReplayForge yet: the first pick goes alone,"
              " the rest once ReplayForge accepts it")  # fmt: skip
    if refused:
        print(f"picks: {len(refused)} pick(s) held: ReplayForge refused their channel")
    if found:
        print(f"picks: {found} new VOD(s) found")
    if rep.waiting:
        print(f"picks: VODs not ready: {_counts(rep.waiting)}")
    _left_out(rep.skipped)
    return 0


def _send(store: Store, data: Path, now: datetime, rf: ReplayForge) -> int:
    scheme = load_scheme()
    found = outbox.find_vods(store, now)
    with _gql() as gql:
        planned = outbox.plan_due(store, scheme, data / "models", now, version=version(), gql=gql)
    rep = outbox.send_due(store, rf, now, version=version())
    if found:
        print(f"picks: {found} new VOD(s) found")
    print(f"picks: planned {planned.planned_picks} pick(s) from {planned.planned_vods} VOD(s)")
    if planned.waiting:
        print(f"picks: VODs not ready: {_counts(planned.waiting)}")
    _left_out(planned.skipped)
    print(
        f"picks: {rep.requests} request(s); accepted {_counts(rep.accepted)}"
        f" ({rep.duplicates} already there); refused {_counts(rep.refused)}; {rep.retrying} to retry later"
    )
    if rep.retried_refusals:
        print(f"picks: {rep.retried_refusals} refused pick(s) go again: their cause changed")
    if rep.expired:
        print(f"picks: {rep.expired} pick(s) given up: 14 days after their VOD")
    if rep.channels["confirmed"]:
        print(f"picks: ReplayForge confirmed {rep.channels['confirmed']} channel(s): their picks go from now on")
    if rep.held:
        print(f"picks: held: {_counts(rep.held)}")
    if rep.held["channel_refused"]:
        print(_REFUSED_HINT.format(n=sum(ch.rf_check == "refused" for ch in outbox.channels(store) if ch.on)))
    if rep.warnings:
        print(f"picks: warnings: {_counts(rep.warnings)}")
    if rep.support_ids:
        print(f"picks: ReplayForge support id(s) for held channels: {', '.join(rep.support_ids)}")
    warn = outbox.link_warning(outbox.link_row(store), now)
    if warn:
        print(f"picks: {warn}")
    return 1 if rep.relink else 0


def _results(store: Store, now: datetime, rf: ReplayForge) -> int:
    rep = outbox.pull_feedback(store, rf, now)
    if rep.kind == "missing":
        print("picks results: ReplayForge has no results feed yet")
        return 0
    print(
        f"picks results: {sum(rep.stored.values())} stored as review ({_counts(rep.stored)}) from {rep.pages} page(s);"
        f" {rep.unknown} for picks this PC never sent; {rep.dropped} malformed"
    )
    if rep.kind == "relink":
        print("picks: ReplayForge refused the link: run `chatbrain picks link` again")
        return 1
    if rep.kind == "retry":
        print("picks results: ReplayForge couldn't be read; try again later")
    return 0


def _link(store: Store, now: datetime, api: str, links: LinkStore) -> int:
    print("In ReplayForge, open Settings and start a BrainChat link; it shows a one-time code (10 minutes).")
    code = getpass.getpass("Link code (hidden): ").strip()
    if not _CODE.fullmatch(code):
        print("picks link: that doesn't look like a link code")
        return 1
    try:
        with ReplayForge(api, transport=rf_transport()) as rf:
            token, scopes = rf.exchange(code)
    except LinkError as e:
        print(f"picks link: {e}")
        return 1
    if scopes != SCOPES:
        print("picks link: ReplayForge offered other scopes than picks:create and feedback:read; nothing stored")
        return 1
    links.put(Link(api=api, token=token))
    outbox.record_link(store, api, now)
    row = outbox.link_row(store)
    assert row is not None
    ends = outbox.link_ends(row)
    print(f"picks: linked; the link ends by {ends:%Y-%m-%d} (UTC) at the latest, sooner if unused for 30 days")
    return 0


def _status(store: Store, now: datetime, links: LinkStore) -> int:
    api = _api()
    row = outbox.link_row(store)
    c = outbox.status_counts(store)
    on = [ch for ch in outbox.channels(store) if ch.on]
    checked = Counter(ch.rf_check for ch in on)
    print(f"picks: {'on' if api else f'off ({API_ENV} is not set)'}; link: "
          + ("none" if row is None or links.get() is None else row["state"]))  # fmt: skip
    print(f"picks: {len(on)} channel(s) on ({checked['confirmed']} confirmed by ReplayForge, {checked['unconfirmed']}"
          f" not yet, {checked['refused']} refused); VODs: {_counts(c['vods'])}")  # fmt: skip
    if checked["refused"]:
        print(_REFUSED_HINT.format(n=checked["refused"]))
    print(f"picks: {_counts(c['picks'])}; refused by code: {_counts(c['refused'])}")
    print(f"picks: results stored as review: {_counts(c['results'])}")
    warn = outbox.link_warning(row, now)
    if warn:
        print(f"picks: {warn}")
    return 0
