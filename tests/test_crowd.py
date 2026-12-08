"""Crowd signals (``bot_share``, ``raid_suspect``) and picks leaving raided and bot-heavy
Moments out unless the channel lets them in (decision 5).

Made-up chat only: fake's families and hand-written ``s<N>`` lines. Every store lives in
``tmp_path``; no request leaves the test process.
"""

import dataclasses
import re
from collections import Counter
from datetime import timedelta

import httpx
import pytest

from chatbrain import cli, crowd, fake, ingest
from chatbrain.export_format import Emote, Message, parse_export
from chatbrain.picks import commands, outbox
from chatbrain.store import Store
from pagekit import NOW, SCHEME, label

VERSION = "0.1.0"
RAID = Emote("fake-twitchraid", "TwitchRaid")


def lines(*rows) -> list[Message]:
    """Hand-written made-up lines: (seconds into the window, speaker, text)."""
    out = []
    for i, (t, speaker, text) in enumerate(rows):
        emotes = tuple(RAID for x in text.split() if x == RAID.name)
        out.append(Message(f"x-m{i:03d}", int(t * 1000), speaker, text, emotes))
    return out


def chat(n: int, first: int = 1, at: float = 0.0, gap: float = 7.0) -> list[tuple]:
    """``n`` people each saying one ordinary line, ``gap`` seconds apart."""
    return [(at + gap * i, f"s{first + i}", "hi chat how is everyone") for i in range(n)]


# --- the rules on hand-written lines ------------------------------------------------------------------


def test_commands_and_a_bot_answering_them_make_a_bot_heavy_window():
    rows = []
    for i in range(5):
        rows += [(10 + 15 * i, f"s{i + 1}", "!discord"), (11 + 15 * i, "s6", f"@s{i + 1} the discord is in the panels")]
    c = crowd.count(lines(*rows, *chat(3, first=7, at=2)))
    assert (c.lines, c.speakers, c.bot_lines) == (13, 9, 10)
    assert c.bot_share == 10 / 13 and c.bot_heavy and not c.raid_suspect and c.flag == "bot_heavy"


def test_an_answer_later_than_2_s_is_not_a_bots():
    rows = []
    for i in range(5):
        rows += [(10 + 15 * i, f"s{i + 1}", "!discord"), (14 + 15 * i, "s6", f"@s{i + 1} the discord is in the panels")]
    c = crowd.count(lines(*rows, *chat(3, first=7, at=2)))
    assert c.bot_lines == 5 and not c.bot_heavy and c.flag is None


def test_a_timer_said_twice_by_one_speaker_alone_is_a_bots():
    timer = "remember to follow so you never miss a stream"
    c = crowd.count(lines((5, "s1", timer), (65, "s1", timer), (30, "s2", "!uptime"), *chat(2, first=3, at=40)))
    assert c.bot_lines == 3 and c.bot_heavy  # the timer twice and the command, of 5 lines


def test_people_repeating_themselves_or_a_copypasta_are_not_bots():
    pasta = "this is the longest made up copypasta in chat"
    rows = [(5 + i, f"s{i + 1}", pasta) for i in range(6)] + [(60 + i, f"s{i + 1}", pasta) for i in range(6)]
    assert crowd.count(lines(*rows)).bot_lines == 0  # many speakers post it: a chant, not a timer
    question = "is this the new patch today?"
    rows = [(5, "s1", question), (50, "s1", question), (70, "s1", "ok thanks"), (20, "s2", "hi")]
    assert crowd.count(lines(*rows)).bot_lines == 0  # s1 also says something else
    assert crowd.count(lines((5, "s1", "LETS GO"), (50, "s1", "LETS GO"), (20, "s2", "hi"))).bot_lines == 0  # short


def test_chat_asking_for_a_clip_is_people():
    rows = [(30 + i, f"s{i + 1}", "!clip") for i in range(8)] + chat(4, first=9)
    c = crowd.count(lines(*rows))
    assert c.bot_lines == 0 and c.flag is None


def test_raiders_arriving_together_with_a_raid_line_or_emote():
    for raid_line in ("TwitchRaid", "RAID HYPE", "welcome raiders", "fakechanRAID fakechanRAID", "#raid"):
        rows = chat(3) + [(30 + 2 * i, f"s{4 + i}", raid_line) for i in range(8)]
        c = crowd.count(lines(*rows))
        assert c.raid_arrivals == 8 and c.raid_suspect and c.flag == "raid", raid_line


def test_what_is_not_a_raid():
    def flag(rows):
        return crowd.count(lines(*rows)).flag

    assert flag(chat(3) + [(30 + 2 * i, f"s{4 + i}", "im afraid of this boss") for i in range(8)]) is None
    assert flag(chat(3) + [(30 + 2 * i, f"s{4 + i}", "LETS GO") for i in range(8)]) is None  # a hype burst
    assert flag(chat(3) + [(10 * i, f"s{4 + i}", "RAID") for i in range(8)]) is None  # spread over 70 s
    assert flag(chat(3) + [(30 + 2 * i, f"s{4 + i}", "RAID") for i in range(5)]) is None  # too few
    # 6 raid arrivals among 30 speakers is under a third
    assert flag(chat(24, first=7, gap=1) + [(40 + i, f"s{1 + i}", "RAID") for i in range(6)]) is None
    # people already chatting who then say raid didn't arrive with it
    later = [(50 + i, f"s{1 + i}", "RAID") for i in range(8)]
    assert flag(chat(8, gap=1) + later) is None


def test_counts_are_numbers_only_and_an_empty_window_is_not_flagged():
    assert all(f.type == "int" for f in dataclasses.fields(crowd.Crowd))
    c = crowd.count([])
    assert c == crowd.Crowd(0, 0, 0, 0) and c.bot_share == 0.0 and c.flag is None


# --- the made-up families -----------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_every_family_window_gets_its_flag(seed):
    raw = fake.make_families(seed, NOW, per_family=3)
    want = fake.crowd_truth(raw)
    assert Counter(want.values()) == {"raid": 3, "bot_heavy": 3, None: 3}
    assert {w.window_id: crowd.count(w.messages).flag for w in parse_export(raw).windows} == want


@pytest.mark.parametrize("seed", range(6))
def test_ordinary_made_up_chat_is_never_flagged(seed):
    for raw in (fake.make_export(seed, 120, 60, NOW), fake.make_showcase(seed, NOW)):
        assert set(fake.crowd_truth(raw).values()) == {None}
        assert {crowd.count(w.messages).flag for w in parse_export(raw).windows} == {None}


# --- picks ---------------------------------------------------------------------------------------------


@pytest.fixture
def fam(tmp_path):
    """The family stream (2 raids, 2 bot-heavy, 2 hype Moments) imported, labelled with its
    truth, recorded as a due VOD and switched on for picks."""
    raw = fake.make_families(9, NOW)
    (tmp_path / "f.json").write_bytes(raw)
    store = Store(tmp_path / cli.DB_NAME)
    ingest.import_export(store, tmp_path / "f.json", tmp_path / "imported", NOW)
    for wid, answers in fake.truth(raw).items():
        label(store, wid, answers)
    outbox.ensure(store)
    end = NOW.replace(second=0, microsecond=0) - fake.FAMILY_END_BEFORE_NOW
    start = end - timedelta(minutes=fake.FAMILY_GAP_MINUTES * (2 * len(fake.FAMILIES) + 1))
    outbox.put_vod(store, vod_id="1400000001", stream_id="fake9-c14-fam", channel=fake.FAMILY_CHANNEL,
                   origin="demo", start_at=start, length_s=int((end - start).total_seconds()), appeared_at=end)  # fmt: skip
    outbox.set_channel(store, fake.FAMILY_CHANNEL, True, NOW)
    yield store, tmp_path, parse_export(raw)
    store.close()


def plan(store, tmp, **kw):
    return outbox.plan_due(store, SCHEME, tmp / "models", NOW, version=VERSION, gql=None, **kw)


def test_picks_leave_raided_and_bot_heavy_moments_out_by_default(fam):
    store, tmp, _ = fam
    rep = plan(store, tmp)
    assert rep.planned_vods == 1 and rep.skipped == {"raid": 2, "bot_heavy": 2}
    with store.lock:
        picked = [r[0] for r in store.conn.execute("SELECT window_id FROM pick_outbox ORDER BY position")]
    assert len(picked) == 2 and {fake.family_of(w) for w in picked} == {"hype_burst"}


def test_the_channel_switch_lets_them_back_in(fam):
    store, tmp, _ = fam
    outbox.set_flagged(store, "fakechan02", True, NOW)  # another channel's switch changes nothing here
    assert plan(store, tmp, dry_run=True).skipped == {"raid": 2, "bot_heavy": 2}
    outbox.set_flagged(store, fake.FAMILY_CHANNEL, True, NOW)
    assert outbox.flagged_in(store) == {"fakechan02", fake.FAMILY_CHANNEL}
    rep = plan(store, tmp, dry_run=True)
    assert not rep.skipped and rep.planned_picks == 5  # 6 Moments, the best 5 go
    outbox.set_flagged(store, fake.FAMILY_CHANNEL, False, NOW)
    assert plan(store, tmp, dry_run=True).planned_picks == 2


def test_the_commands_switch_and_count_what_was_left_out(fam, monkeypatch, capsys):
    store, tmp, export = fam
    store.close()
    monkeypatch.delenv("CHATBRAIN_REPLAYFORGE_API", raising=False)
    monkeypatch.setattr(commands, "gql_transport", lambda: httpx.MockTransport(lambda r: httpx.Response(500)))

    def picks(*argv):
        return cli.main(["--data-dir", str(tmp), "picks", *argv, "--now", "2026-11-06T12:00:00Z"])

    assert picks("preview") == 0
    out = capsys.readouterr().out
    assert "Moments left out: 2 bot_heavy, 2 raid" in out and "picks flagged NAME on" in out
    assert "2 pick(s) from 1 VOD(s) would be sent" in out
    said = {m.text for w in export.windows for m in w.messages}
    assert not [t for t in said if len(t) >= 6 and t in out]
    assert not re.search(r"TwitchRaid|!\w|@s\d|zq[0-9a-f]{12}", out)

    assert picks("flagged", fake.FAMILY_CHANNEL, "on") == 0
    assert "may be picks" in capsys.readouterr().out
    assert picks("channels") == 0
    out = capsys.readouterr().out
    assert "raided and bot-heavy Moments in" in out and "1 channel(s) let raided" in out
    assert picks("preview") == 0
    out = capsys.readouterr().out
    assert "5 pick(s) from 1 VOD(s)" in out and "left out" not in out
    assert picks("flagged", fake.FAMILY_CHANNEL, "off") == 0 and "left out (the default)" in capsys.readouterr().out

    for bad in (("flagged",), ("flagged", "FakeChan14", "on"), ("flagged", fake.FAMILY_CHANNEL, "maybe")):
        assert picks(*bad) == 2
