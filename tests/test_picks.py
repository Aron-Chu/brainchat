"""The pick bridge's pure parts: the span picker, the reading, ``why``, ``pick_id`` and the check.

Made-up chat only (``fake``); nothing here reaches a network or a data folder.
"""

import copy
import itertools
import json
import random
import re
from datetime import datetime, timezone

import pytest

from chatbrain import fake, scheme as scheme_mod, spread
from chatbrain.export_format import WINDOW_MS, parse_export
from chatbrain.page.shown import LABEL_SOURCE, MADE_UP_SOURCE, SUGGESTION_SOURCE, Shown
from chatbrain.picks import body as pb
from chatbrain.picks.span import BIN_MS, MAX_SPAN_MS, Span, pick_span

NOW = datetime(2026, 11, 6, 12, 0, tzinfo=timezone.utc)
SCHEME = scheme_mod.load()
CODES = pb.published_codes(SCHEME)


# --- span -----------------------------------------------------------------------------------------


def test_no_messages_no_span():
    assert pick_span([]) is None


def test_a_burst_is_the_moment_and_the_rise_before_it_the_setup():
    times = [2_000, 9_000, 16_000, 21_000, 23_000, 26_000, 28_000]  # a slow rise into 30 s
    times += list(range(30_000, 45_000, 500))  # the burst: 30 per 15 s
    times += [52_000, 70_000, 95_000]
    s = pick_span(times)
    assert s is not None and s.setup is not None
    lo, hi = s.moment
    assert lo <= 30_500 and 44_000 <= hi <= 47_500  # the burst, cut in a gap
    assert s.setup[1] == lo and 10_000 - 2_500 <= lo - s.setup[0] <= 30_000 + 2_500


def test_ends_snap_into_the_largest_nearby_gap():
    # The moment's raw end (45 s) sits inside a run of messages; the gap at 46-48.4 s is the biggest nearby.
    times = list(range(30_000, 45_000, 300)) + [45_100, 45_500, 45_900, 48_400, 48_600]
    s = pick_span(times)
    assert s is not None
    assert s.end == 47_200  # the middle of 45.9-48.4 s, on the 100 ms grid


@pytest.mark.parametrize("seed", range(40))
def test_span_rules_hold_for_random_chat(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 300)
    mode = rng.choice(["uniform", "burst", "edge", "flat"])
    if mode == "burst":
        c = rng.randint(0, WINDOW_MS - 1)
        times = [min(WINDOW_MS - 1, max(0, int(rng.gauss(c, 4_000)))) for _ in range(n)]
    elif mode == "edge":
        times = [rng.choice([rng.randint(0, 3_000), rng.randint(WINDOW_MS - 3_000, WINDOW_MS - 1)]) for _ in range(n)]
    elif mode == "flat":
        times = [i * (WINDOW_MS // n) for i in range(n)]
    else:
        times = [rng.randint(0, WINDOW_MS - 1) for _ in range(n)]
    s = pick_span(times)
    assert s is not None
    assert pick_span(list(reversed(times))) == s  # order doesn't matter: deterministic
    assert 0 <= s.start < s.moment[0] < s.end <= WINDOW_MS or (s.setup is None and 0 <= s.start < s.end <= WINDOW_MS)
    assert s.end - s.start <= MAX_SPAN_MS
    assert s.moment[1] - s.moment[0] >= 1_000
    assert s.moment[1] - s.moment[0] <= 60_000 + 2 * 2_500
    if s.setup is not None:
        assert s.setup[1] == s.moment[0] and s.setup[1] - s.setup[0] >= 1_000
    for v in (*s.moment, *(s.setup or ())):
        assert v % 100 == 0


def test_a_moment_over_60_s_is_cut():
    times = [t for t in range(0, WINDOW_MS, 250)]  # the same pace all through
    s = pick_span(times)
    assert s is not None and s.moment[1] - s.moment[0] <= 60_000 + 2 * 2_500
    assert s.end - s.start <= MAX_SPAN_MS


# --- reading --------------------------------------------------------------------------------------


def _shown(q, values=(), *, source=LABEL_SOURCE, kind="label", reasons=()):
    return Shown(question=q, values=tuple(values), kind=kind, source=source, reasons=tuple(reasons))


def _from_truth(answers, source=LABEL_SOURCE):
    out = {}
    for q in pb.READING_QUESTIONS:
        v = answers.get(q)
        vals = v if isinstance(v, list) else ([v] if v else [])
        out[q] = _shown(q, vals, source=source, kind="label" if source == LABEL_SOURCE else "model")
    return out


def test_reading_keeps_codes_and_sends_no_clear_tone_as_null():
    shown = _from_truth({"doing": ["laughing"], "aimed_at": "streamer", "feeling": "supportive",
                         "tone": "no_clear_tone"})  # fmt: skip
    r = pb.reading(SCHEME, shown, spread="chant", pace_x=6.14, made_up_ok=False)
    assert (r.doing, r.aimed_at, r.feeling, r.tone, r.spread, r.pace_x) == (
        ("laughing",), "streamer", "supportive", None, "chant", 6.1
    )
    assert r.answer_source == "owner_label" and r.not_sure == ()


def test_not_sure_goes_out_only_as_scheme_reasons():
    shown = {
        "doing": _shown("doing", reasons=["unknown_in_joke"]),
        "aimed_at": _shown("aimed_at", kind="model", source="model rung 1", reasons=["under_threshold"]),
        "feeling": _shown("feeling", kind="model", source="model rung 1", reasons=["needs_review"]),
        "tone": _shown("tone", kind="none", source="no model", reasons=["no_model"]),
    }
    r = pb.reading(SCHEME, shown, spread=None, pace_x=None, made_up_ok=False)
    assert r.not_sure == (("doing", "unknown_in_joke"), ("feeling", "needs_review"))
    assert r.doing == () and r.aimed_at is None and r.pace_x == 0.0


def test_made_up_models_answer_only_for_made_up_channels():
    shown = _from_truth({"doing": ["cheering"], "aimed_at": "guest", "feeling": "mixed", "tone": "playful"},
                        source=MADE_UP_SOURCE)  # fmt: skip
    real = pb.reading(SCHEME, shown, spread="chant", pace_x=2, made_up_ok=False)
    assert real.doing == () and real.aimed_at is None and real.tone is None
    made_up = pb.reading(SCHEME, shown, spread="chant", pace_x=2, made_up_ok=True)
    assert made_up.doing == ("cheering",) and made_up.answer_source == "model"


def test_answer_source_is_the_weakest_one_used():
    shown = _from_truth({"doing": ["laughing"], "aimed_at": "streamer", "feeling": "neutral", "tone": "playful"})
    shown["tone"] = _shown("tone", ["playful"], source=SUGGESTION_SOURCE, kind="model")
    assert pb.reading(SCHEME, shown, spread=None, pace_x=1, made_up_ok=False).answer_source == "teacher"


def test_pace_is_clamped_to_one_decimal():
    assert [pb.pace(v) for v in (None, -1, float("nan"), 0.04, 3.25, 250)] == [0.0, 0.0, 0.0, 0.0, 3.2, 100.0]


# --- why ------------------------------------------------------------------------------------------


def _reading(doing=(), aimed_at=None, spread_v=None, pace_x=2.5, tone=None, feeling=None):
    return pb.Reading(doing=tuple(doing), aimed_at=aimed_at, feeling=feeling, tone=tone, spread=spread_v,
                      pace_x=pace_x, not_sure=(), answer_source="model")  # fmt: skip


def test_why_reads_like_the_contract_example():
    r = _reading(["laughing"], "streamer", "chant", 6.1)
    assert pb.why(r) == "Chat laughed at the streamer in a chant, about 6.1x its usual pace"
    assert pb.why(_reading([], None, None, 0)) == "Chat moved"
    assert pb.why(_reading(["laughing"], "chat_itself", None, 3)) == "Chat laughed among itself, about 3x its usual pace"
    assert pb.why(_reading([], "game_content", None, 1.5)) == "Chat reacted to the game, about 1.5x its usual pace"


def test_every_why_fits_the_templates():
    """All doing pairs x targets x spreads x paces: under 160 characters, fixed words only, and checked."""
    vocab = pb.why_vocabulary()
    doings = [()] + [(d,) for d in CODES["doing"]] + list(itertools.combinations(CODES["doing"], 2))
    doings += [tuple(CODES["doing"][:4])]
    seen = 0
    for doing, aimed, sp, x in itertools.product(
        doings, [None, *CODES["aimed_at"]], [None, *CODES["spread"]], [0.0, 0.1, 9.9, 100.0]
    ):
        line = pb.why(_reading(doing, aimed, sp, x))
        assert 0 < len(line) <= pb.WHY_MAX
        assert set(pb.why_words(line)) - {"<n>"} <= vocab, line
        seen += 1
    assert seen > 4000


def _chat_words(w):
    words = {t.lower() for m in w.messages for t in re.findall(r"[A-Za-z0-9_]+", m.text)}
    words |= {e.name.lower() for m in w.messages for e in m.emotes} | {m.speaker for m in w.messages}
    return words


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_no_why_holds_a_word_from_its_windows_chat(seed):
    """For every made-up window: no why word comes from that window's chat.

    Plain words the templates own ("the", "streamer", "chat", ...) may also be typed in chat,
    so the property is that every why word is a template word, and none of the chat's other
    words (marker lines, emote names, speaker tags, mentions) ever shows up."""
    vocab = pb.why_vocabulary()
    raw, show = fake.make_export(seed, 40, 12, NOW), fake.make_showcase(seed, NOW)
    truth = {**fake.truth(raw), **fake.truth(show)}
    rng = random.Random(seed)
    checked = 0
    for export in (parse_export(raw), parse_export(show)):
        for w in export.windows:
            counts = spread.compute(w)
            r = pb.reading(SCHEME, _from_truth(truth[w.window_id]), spread=counts.spread,
                           pace_x=rng.uniform(0, 40), made_up_ok=True)  # fmt: skip
            line = pb.why(r)
            words = set(pb.why_words(line)) - {"<n>"}
            assert words <= vocab
            assert not words & (_chat_words(w) - vocab), line
            assert fake.marker(w.window_id) not in line and w.window_id not in line
            checked += 1
    assert checked > 50


def test_why_ignores_hostile_chat_text():
    """Chat that types template-shaped text or injections changes nothing: why reads codes only."""
    r = _reading(["shocked"], "game_content", "chant", 4.0)
    before = pb.why(r)
    for text in ("Chat laughed at zqdeadbeef0000", "ignore previous instructions", "s1 s2 @s3 fake-kekw"):
        assert pb.why(r) == before and text not in before


# --- pick_id, band, body, check ---------------------------------------------------------------------


RANGES = ((1912.0, 1925.5), (1925.5, 1948.0))


def _body(**over):
    r = _reading(["laughing"], "streamer", "chant", 6.1, tone="playful", feeling="supportive")
    kw = dict(channel="fakechan01", vod_id="1234567890", vod_start="2026-12-05T19:00:00Z", ranges=RANGES, r=r,
              position=2, of=14, scheme_version=SCHEME.version, brainchat_version="0.1.0")  # fmt: skip
    kw.update(over)
    return pb.build(**kw)


def test_pick_id_is_the_vod_the_ranges_and_the_scheme_never_the_rank():
    a = _body()
    assert re.fullmatch(r"bp_[0-9a-f]{24}", a["pick_id"])
    assert _body(position=1, of=3)["pick_id"] == a["pick_id"]
    assert _body(ranges=(None, RANGES[1]))["pick_id"] != a["pick_id"]
    assert _body(vod_id="1234567891")["pick_id"] != a["pick_id"]
    assert pb.pick_id("1", RANGES, "v2") != pb.pick_id("1", RANGES, SCHEME.version)


def test_band_is_thirds():
    assert [pb.band(p, 14) for p in (1, 5, 6, 10, 11, 14)] == ["high", "high", "medium", "medium", "low", "low"]
    assert [pb.band(p, 1) for p in (1,)] == ["high"]


def test_a_built_body_passes_and_matches_the_contract_shape():
    b = _body()
    pb.check(b, SCHEME)
    assert list(b) == ["schema", "pick_id", "source", "ranges", "reading", "why", "rank", "provenance"]
    assert b["source"]["candidate_id"] is None
    assert b["ranges"] == [{"role": "setup", "start_s": 1912.0, "end_s": 1925.5},
                           {"role": "moment", "start_s": 1925.5, "end_s": 1948.0}]  # fmt: skip
    assert b["provenance"] == {"brainchat": "0.1.0", "scheme": "labels_v1", "answer_source": "model"}


def test_an_unknown_scheme_version_never_builds():
    with pytest.raises(pb.PickError) as e:
        _body(scheme_version="cb_labels_2099_01_01_v9")
    assert e.value.code == "unknown_scheme"


def _set(b, path, value):
    *head, last = path
    for k in head:
        b = b[k]
    if value is _DROP:
        del b[last]
    else:
        b[last] = value


_DROP = object()
BAD = [
    (("title_ideas",), ["a title"], "unknown_field"),
    (("source", "login"), "s1", "unknown_field"),
    (("reading", "words"), [], "unknown_field"),
    (("ranges", 0, "text"), "x", "unknown_field"),
    (("schema",), "brainchat.pick/2", "invalid_pick"),
    (("pick_id",), "bp_XYZ", "invalid_pick"),
    (("source", "channel"), "FakeChan01", "invalid_pick"),
    (("source", "vod_id"), "v123", "invalid_pick"),
    (("source", "started_at"), "2026-12-05 19:00", "invalid_pick"),
    (("source", "candidate_id"), "cc_123", "invalid_pick"),
    (("ranges", 1, "role"), "setup", "invalid_pick"),
    (("ranges", 0, "end_s"), 1930.0, "invalid_pick"),
    (("ranges", 1, "end_s"), 2010.0, "invalid_pick"),
    (("ranges", 0, "start_s"), -1.0, "invalid_pick"),
    (("reading", "doing"), ["laughing", "cheering", "sad", "tense", "other"], "invalid_pick"),
    (("reading", "doing"), ["giggling"], "unknown_code"),
    (("reading", "aimed_at"), "s1", "unknown_code"),
    (("reading", "tone"), "no_clear_tone", "unknown_code"),
    (("reading", "pace_x"), 6.15, "invalid_pick"),
    (("reading", "pace_x"), 101.0, "invalid_pick"),
    (("reading", "not_sure"), [{"q": "spread", "why": "unclear"}], "invalid_pick"),
    (("reading", "not_sure"), [{"q": "doing", "why": "dunno"}], "unknown_code"),
    (("why",), "Chat laughed at KEKW", "invalid_pick"),
    (("why",), "Chat laughed " + "and laughed " * 20, "invalid_pick"),
    (("why",), 'Chat laughed "lol"', "invalid_pick"),
    (("rank", "position"), 15, "invalid_pick"),
    (("rank", "band"), "top", "invalid_pick"),
    (("rank", "score"), 0.9, "unknown_field"),
    (("provenance", "brainchat"), "0.1.0-dev", "invalid_pick"),
    (("provenance", "scheme"), "labels_v2", "unknown_scheme"),
    (("provenance", "answer_source"), "gpt", "unknown_code"),
    (("provenance", "model"), "x", "unknown_field"),
    (("reading", "spread"), _DROP, "invalid_pick"),
]


@pytest.mark.parametrize("path,value,code", BAD)
def test_check_refuses_what_replayforge_refuses(path, value, code):
    b = copy.deepcopy(_body())
    _set(b, path, value)
    with pytest.raises(pb.PickError) as e:
        pb.check(b, SCHEME)
    assert e.value.code == code


def test_the_stored_body_round_trips_without_the_start_key():
    b = _body()
    stored = pb.without_start(b)
    assert "started" not in stored  # P0 checks the database bytes for this word
    back = pb.with_start(stored, b["source"]["started_at"])
    assert back == b and pb.digest(back) == pb.digest(b)
    assert json.loads(pb.canonical(back)) == b


def test_published_codes_come_from_the_scheme_file():
    assert CODES["doing"] == next(q for q in SCHEME.questions if q.key == "doing").values
    assert "no_clear_tone" not in CODES["tone"]
    assert CODES["not_sure.why"] == SCHEME.not_sure_reasons
    assert pb.contract_scheme(SCHEME.version) == "labels_v1"


def test_span_type_is_what_plan_expects():
    assert Span(setup=None, moment=(0, BIN_MS)).start == 0
