"""A made-up store at the owner's real size, for measuring Studio (9 Dec 2026).

    uv run python scripts/make_big_world.py C:/path/to/empty-folder

Builds, in that folder only: 57 channels (fakechan01...), about 230 streams, about 3,400
Moments and about 1,000 stored model answers, with emote counts per 10 s and made-up games
played on most streams.
Everything comes from ``chatbrain.fake``: speakers s1..., emote IDs fake-<name>. It never reads
CHATBRAIN_DATA. Then run the page on it:

    uv run chatbrain --data-dir C:/path/to/empty-folder page --port 14660 --no-model --no-pictures
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from chatbrain import fake, ingest, scheme
from chatbrain.export_format import EXPORT_FORMAT_V5, Emote, Export, dump_export, iso, parse_export
from chatbrain.store import Store

SEEDS = ((101, 57, 1700, 200), (102, 35, 1700, 100))  # seed, channels, Moments, ordinary windows
ANSWERED = 1000  # Moments with a stored model answer (the owner's store printed 1016)
NO_EMOTES_EVERY = 5  # 1 stream in 5 has no emote counts (an older export)


def _with_emote_counts(raw: bytes, seed: int) -> bytes:
    """The export as /5: who used an emote per 10 s and the top emote, made up from the bins, and
    the games played (``fake.games``)."""
    ex = parse_export(raw)
    emotes = list(fake._EMOTES.values())
    streams = []
    for i, s in enumerate(ex.streams):
        r = random.Random(f"{seed}-{s.stream_id}")
        people: list[int | None] = []
        tops: list[str | None] = []
        for c in s.chatters:
            n = None if c is None else min(c, round(c * r.uniform(0.2, 0.7)))
            people.append(n)
            tops.append(r.choice(emotes).id if n else None)
        used = {t for t in tops if t}
        span_s = int((s.ended_at - s.started_at).total_seconds())
        streams.append(
            replace(s, emote_people=tuple(people), top_emotes=tuple(tops),
                    emote_names=tuple(Emote(e.id, e.name) for e in emotes if e.id in used),
                    games=fake.games(s.stream_id, span_s))
        )  # fmt: skip
    return dump_export(Export(format=EXPORT_FORMAT_V5, exported_at=ex.exported_at, source=ex.source,
                              windows=ex.windows, streams=tuple(streams)))  # fmt: skip


def main(folder: Path) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        print(f"{folder} is not empty; give an empty folder")
        return 2
    now = datetime.now(UTC).replace(microsecond=0)
    sch = scheme.load()
    store = Store(folder / "cb.db")
    imported = folder / "imported"
    imported.mkdir()
    truths: dict[str, dict] = {}
    for n, (seed, channels, n_moment, n_ordinary) in enumerate(SEEDS):
        raw = fake.make_export(seed, n_moment, n_ordinary, now, channels=channels)
        if n == 0:  # the first export carries emote counts and games, the second is older (none)
            raw = _with_emote_counts(raw, seed)
        truths.update(fake.truth(raw))
        path = folder / f"made-up-{seed}.json"
        path.write_bytes(raw)
        print(f"seed {seed}: {ingest.import_export(store, path, imported, now)}")
    with store.lock:
        moments = [r[0] for r in store.conn.execute(
            "SELECT window_id FROM windows WHERE anchor_kind = 'moment' ORDER BY window_id").fetchall()]  # fmt: skip
    picked = sorted(random.Random(9).sample(moments, min(ANSWERED, len(moments))))
    with store.transaction() as conn:
        for wid in picked:
            t = truths[wid]
            answers = {"doing": t["doing"], "aimed_at": t["aimed_at"], "feeling": t["feeling"], "tone": t["tone"]}
            conn.execute(
                "INSERT INTO suggestions (window_id, teacher_model, prompt_version, labels_version, answers_json,"
                " error, created_at) VALUES (?, 'made-up-gateway', 'v1', ?, ?, NULL, ?)",
                (wid, sch.version, json.dumps({"answers": answers, "not_sure": {}}), iso(now)),
            )
    with store.lock:
        c = store.conn
        row = c.execute(
            "SELECT (SELECT COUNT(DISTINCT channel) FROM windows), (SELECT COUNT(DISTINCT stream_id) FROM windows),"
            " (SELECT COUNT(*) FROM windows WHERE anchor_kind = 'moment'), (SELECT COUNT(*) FROM messages),"
            " (SELECT COUNT(*) FROM stream_activity), (SELECT COUNT(emotes_json) FROM stream_activity),"
            " (SELECT COUNT(games_json) FROM stream_activity),"
            " (SELECT COUNT(*) FROM suggestions)"
        ).fetchone()
    store.close()
    print("made-up world: {} channels, {} streams, {} Moments, {} lines, {} streams with counts "
          "({} with emote counts, {} with games), {} stored answers".format(*row))  # fmt: skip
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1])))
