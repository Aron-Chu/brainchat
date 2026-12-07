"""Scrub v2 on made-up chat: names in any script, mentions, shoutouts, links and personal data."""

from __future__ import annotations

import pytest

from chatbrain import export_format, scrub
from chatbrain.ask import agent

ZWSP, ZWJ = "​", "‍"

# Made-up chatters: (login, display name, speaker in the window or None).
CHATTERS = [
    ("fakeviewer9", "FakeViewer9", "s1"),
    ("fakeviewer10", "名前テスト", "s2"),
    ("fakeviewer11", "🦊kitsune", "s3"),
    ("fakeviewer12", "가짜시청자", None),  # posted elsewhere in the VOD, not in this window
    ("fakeviewer13", f"🧑{ZWJ}🚀astro", None),
]


def _setup(skip: tuple[str, ...] = ()) -> tuple[scrub.Names, dict[str, str], scrub.Counts]:
    names = scrub.Names.build((n for login, display, _ in CHATTERS for n in (login, display)), skip=skip)
    speakers: dict[str, str] = {}
    for login, display, s in CHATTERS:
        if s:
            for key in scrub.speaker_keys((login, display)):
                speakers.setdefault(key, s)
    return names, speakers, scrub.Counts()


def _run(text: str, skip: tuple[str, ...] = ()) -> str:
    names, speakers, counts = _setup(skip)
    return scrub.scrub(text, names, speakers, counts)


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        # the four strings the 7 Dec report found passing the old ASCII-only rewrite
        ("@名前テスト", "@s2"),
        ("fakeviewer9 is right", "s1 is right"),
        ("!so fakechan02", "!so someone"),
        ("twitch.tv/fakeviewer9", "[twitch link]"),
        # case, NFKC (full-width) and zero-width characters
        ("FAKEVIEWER9 called it", "s1 called it"),
        ("ｆａｋｅｖｉｅｗｅｒ９!", "s1!"),
        (f"fake{ZWSP}viewer9 lol", "s1 lol"),
        (f"@fake{ZWJ}viewer9 hi", "@s1 hi"),
        ("＠fakeviewer9 hi", "@s1 hi"),
        # CJK and Hangul run straight into the next word
        ("名前テストさん草", "s2さん草"),
        (f"名前{ZWJ}テストすごい", "s2すごい"),
        ("@名前テストさん すごい", "@s2さん すごい"),
        ("가짜시청자님 안녕", "someone님 안녕"),
        # emoji names, and an emoji ZWJ sequence that is a name
        ("🦊kitsune said hi", "s3 said hi"),
        ("@🦊kitsune", "@s3"),
        (f"go 🧑{ZWJ}🚀astro go", "go someone go"),
        # someone who posted elsewhere, a stranger, punctuation and lookalikes
        ("fakeviewer12 was here", "someone was here"),
        ("@stranger99, @fakeviewer9!", "@user, @s1!"),
        ("@fakeviewer99 is not @fakeviewer9", "@user is not @s1"),
        ("fakeviewer99 is a different name", "fakeviewer99 is a different name"),
        ("!SO @fakeviewer9", "!SO @s1"),
        ("/shoutout fakeviewer10", "/shoutout s2"),
        ("https://www.twitch.tv/fakechan02/clip/FakeSlug-1", "[twitch link]"),
        # nothing to find: the line comes back as it was
        ("KEKW KEKW that was so bad", "KEKW KEKW that was so bad"),
        ("@ nobody", "@ nobody"),
    ],
)
def test_scrub_replaces_names_in_any_script(raw: str, want: str) -> None:
    assert _run(raw) == want


def test_emoji_zwj_sequences_that_are_not_names_survive() -> None:
    family = f"👨{ZWJ}👩{ZWJ}👧"
    assert _run(f"fakeviewer9 {family} wholesome") == f"s1 {family} wholesome"


def test_a_name_that_is_an_emote_stays_as_a_bare_word_but_not_as_a_mention() -> None:
    # a made-up chatter called kekw: the bare word can't be told from the emote
    names = scrub.Names.build(["kekw", "KEKW", "fakeviewer9"], skip=["KEKW"])
    speakers = {"kekw": "s4"}
    out = scrub.scrub("KEKW @KEKW kekw fakeviewer9", names, speakers, scrub.Counts())
    assert out == "KEKW @s4 kekw someone"


def test_single_character_names_are_left_alone_as_bare_words() -> None:
    names = scrub.Names.build(["猫", "x"])
    assert scrub.scrub("猫 x 猫ちゃん", names, {"猫": "s1"}, scrub.Counts()) == "猫 x 猫ちゃん"
    assert scrub.scrub("@猫 hi", names, {"猫": "s1"}, scrub.Counts()) == "@s1 hi"


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("mail me fake.viewer+tag@example.com ok", "mail me [email] ok"),
        ("call 555-123-4567 now", "call [phone] now"),
        ("call (555) 123-4567", "call [phone]"),
        ("+44 20 7946 0958", "[phone]"),
        ("+15551234567 pls", "[phone] pls"),
        ("090-1234-5678 です", "[phone] です"),
        ("０９０-１２３４-５６７８", "[phone]"),
        ("06 12 34 56 78", "[phone]"),
        ("server 192.168.0.1 down", "server [ip] down"),
        ("ip fe80::1 and 2001:db8::8a2e:370:7334", "ip [ip] and [ip]"),
    ],
)
def test_personal_data_patterns_are_replaced(raw: str, want: str) -> None:
    assert _run(raw) == want


@pytest.mark.parametrize(
    "raw",
    [
        "score 3-2 at 12:30:45",
        "1000000 points",
        "+100 aura",
        "+999999999 social credit",
        "999-999-9999",
        "patch 1.2.3 is out",
        "01-02-2024 was the date",
        "100 200 300",
        "<3 :D ::",
    ],
)
def test_chat_numbers_that_are_not_personal_data_stay(raw: str) -> None:
    assert _run(raw) == raw


def test_counts_count_each_kind_and_never_hold_text() -> None:
    names, speakers, counts = _setup()
    for line in ("@名前テスト hi", "fakeviewer9 and fakeviewer12", "!so fakechan02", "twitch.tv/x", "a@b.co", "555-123-4567", "10.0.0.1"):
        scrub.scrub(line, names, speakers, counts)
    assert counts == scrub.Counts(mentions=1, names=2, shoutouts=1, links=1, emails=1, phones=1, ips=1)
    assert counts.total() == 8
    assert counts.line() == (
        "1 mention(s), 2 name(s), 1 shoutout(s), 1 twitch link(s), 1 email(s), 1 phone number(s), 1 IP address(es)"
    )


@pytest.mark.parametrize(
    "raw",
    ["@名前テストabc", "@名前テスト_x", "@名前テスト9", "x@名前テスト", "@@名前テスト", "＠名前テスト", "@twitch.tv/fakeviewer9"],
)
def test_output_always_passes_the_export_contracts_mention_rule(raw: str) -> None:
    out = _run(raw)
    for name in export_format._MENTION.findall(out):
        assert name == "user" or name in {"s1", "s2", "s3"}, (raw, out)


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("@名前テスト said hi", "@someone said hi"),
        (f"@fake{ZWSP}viewer9 and @fakeviewer9", "@someone and @someone"),
        ("＠fakeviewer9 hi", "@someone hi"),
        ("@🦊kitsune!", "@someone!"),
        ("@가짜시청자님", "@someone"),
        ("@s3, @someone and @user", "@s3, @someone and @user"),
        ("@s3abc @users @S3", "@someone @someone @someone"),
    ],
)
def test_answer_layer_hides_handles_in_any_script(raw: str, want: str) -> None:
    assert agent.hide_handles(raw) == want
    assert agent.has_raw_handle(raw) == (raw != want)
    assert not agent.has_raw_handle(agent.hide_handles(raw))
