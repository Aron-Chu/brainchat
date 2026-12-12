"""A made-up BrainChat world for the private MCP server's tests, in a test's own ``tmp_path``.

Every chat line holds its window's ``fake.marker`` and an ``@s<N>`` mention, so a reply that leaks
any chat text, a speaker tag or a mention is caught. Channels are ``fakechan01``…, speakers
``s1``…, emote IDs ``fake-<name>`` (``chatbrain.fake``).

The world also fills the tables main gained after the server was written (8 Dec 2026): the export
is ``/4``, so each ``stream_activity`` row has ``emotes_json``, and its stream titles, clip titles
and emote names hold markers too; ``watch_*`` follows a channel and records a VOD and a run; and
``pick_*`` marks a channel, records a VOD, a pick whose body holds a marker, and a link.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from chatbrain import assign, cli, fake, ingest, paths, watch
from chatbrain import scheme as scheme_mod
from chatbrain.export_format import EXPORT_FORMAT_V4, iso
from chatbrain.picks import outbox
from chatbrain.store import Store

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
SPEAKER = re.compile(r"\bs\d+\b")
# Channels, window, stream and VOD IDs, and emote IDs: none may reach a reply.
NAMES = re.compile(r"fakechan\d+|fake\d+-[a-z]\d+|fake-[a-z]|fakevod")


def _emote_counts(doc: dict, markers: set[str]) -> None:
    """Make ``doc`` a ``/4`` export: per-stream emote counts, clips, and a marker in every title and name."""
    doc["format"] = EXPORT_FORMAT_V4
    for i, s in enumerate(doc["streams"], 1):
        title, clip, emote = f"zqtitle{i:02d}", f"zqclip{i:02d}", f"ZqEmote{i:02d}"
        markers.update((title, clip, emote))
        s["title"] = f"{s['title']} {title}"
        s["clips"] = [{"offset_s": 1, "title": f"Made-up clip {clip}", "views": 3}]
        s["emote_people"] = [None if c is None else min(c, 2) for c in s["chatters"]]
        s["top_emotes"] = [None if c is None else f"fake-zqemote{i:02d}" for c in s["chatters"]]
        s["emote_names"] = [{"id": f"fake-zqemote{i:02d}", "name": emote}]


def _watch_and_picks(store: Store, doc: dict, markers: set[str]) -> None:
    """Rows in every ``watch_*`` and ``pick_*`` table, with markers where a table holds text."""
    first = doc["streams"][0]
    note, body, why = "zqwatchnote", "zqpickbody", "zqrunnote"
    markers.update((note, body, why))
    watch.ensure(store)
    watch.add_channel(store, first["channel"], NOW)
    watch.set_full_chat(store, first["channel"], True)
    watch.put_vod(store, "fakevod1", first["channel"], NOW - timedelta(hours=2), "failed", NOW, tried=True)
    run_id = watch.start_run(store, NOW)
    watch.finish_run(store, run_id, NOW, imported=1, done=0, failed=1, calls=2, code=1)
    with store.transaction() as c:  # old free-text notes must stay private too
        c.execute("UPDATE watch_vods SET note = ? WHERE vod_id = 'fakevod1'", (note,))
        c.execute("UPDATE watch_runs SET note = ? WHERE id = ?", (why, run_id))
    watch.mark_refetched(store)
    outbox.ensure(store)
    outbox.set_channel(store, first["channel"], True, NOW)
    outbox.set_flagged(store, first["channel"], True, NOW)
    outbox.put_vod(store, vod_id="fakevod2", stream_id=first["stream_id"], channel=first["channel"], origin="export")
    window_id = doc["windows"][0]["window_id"]
    with store.transaction() as c:
        c.execute(
            "INSERT INTO pick_outbox (pick_id, vod_id, window_id, channel, position, body_json, body_digest, status,"
            " planned_at) VALUES ('fakepick1', 'fakevod2', ?, ?, 0, ?, 'zqdigest', 'planned', ?)",
            (window_id, first["channel"], json.dumps({"window_id": window_id, "note": body}), iso(NOW)),
        )
    outbox.record_link(store, "http://127.0.0.1:9/fake", NOW)


def marked_world(data: Path, *, seed: int = 7, moments: int = 60, ordinary: int = 20, vods: bool = False) -> set[str]:
    """Build the world in ``data`` (made with ``paths.data_dir``); return every marker in it.
    ``vods``: stream IDs shaped like a Twitch VOD's (``twvod-<digits>``), so the answer tools give links."""
    paths.data_dir({paths.ENV_VAR: str(data)})
    made = fake.make_export(seed, moments, ordinary, NOW, channels=3).decode("utf-8")
    if vods:
        made = re.sub(r'"fake[0-9]+-c([0-9]{2})-s([0-9]+)"', lambda m: f'"twvod-90{m[1]}{int(m[2]):03d}"', made)
    doc = json.loads(made)
    markers: set[str] = set()
    for w in doc["windows"]:
        m = fake.marker(w["window_id"])
        markers.add(m)
        poster = w["messages"][0]["speaker"] if w["messages"] else "s1"
        for msg in w["messages"]:
            if msg["text"] != m:
                msg["text"] = f"{msg['text']} {m} @{poster}"
    _emote_counts(doc, markers)
    raw = json.dumps(doc).encode("utf-8")
    export = data / "inbox" / "marked-export.json"
    export.write_bytes(raw)
    with Store(data / cli.DB_NAME) as store:
        ingest.import_export(store, export, data / "imported", NOW)
        assign.assign_new(store, f"mcp-{seed}", NOW)
        cli._demo_labels(store, scheme_mod.load(), fake.truth(raw), NOW)
        cli._demo_repeats(store, seed, NOW)
        _watch_and_picks(store, doc, markers)
    drops = cli._demo_drops(raw, seed)
    (data / "inbox" / "marked-deletion-check.json").write_bytes(fake.make_deletion_check(raw, drops, NOW))
    return markers


def leaks(reply: object, markers: set[str], allowed: Iterable[str] = ()) -> list[str]:
    """What in ``reply`` (any JSON-able value or text) looks like chat: markers, speaker tags, ``@``,
    channels and IDs (``NAMES``). ``allowed`` strings are taken out first: the answer tools may name
    channels and stream IDs (owner's decision, 9 Dec 2026), and a made-up stream ID ends ``-s<N>``."""
    text = reply if isinstance(reply, str) else json.dumps(reply, sort_keys=True)
    for a in sorted(allowed, key=len, reverse=True):
        text = text.replace(a, "")
    found = [m for m in markers if m in text]
    found += SPEAKER.findall(text)
    found += NAMES.findall(text)
    if "@" in text:
        found.append("@")
    return found


def places(data: Path) -> set[str]:
    """Every channel and stream ID in the world at ``data``: what the answer tools may name."""
    with Store(data / cli.DB_NAME) as store, store.lock:
        rows = store.conn.execute("SELECT DISTINCT channel, stream_id FROM windows").fetchall()
    return {x for row in rows for x in row}
