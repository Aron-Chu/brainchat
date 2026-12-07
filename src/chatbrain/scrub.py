"""Scrub v2: what the VOD exporter takes out of a chat line before it is written.

Logins and display names live here only in memory, as normalized keys, while one export is
built. Nothing in this module logs, prints or raises with text or names in it.

One pass per line, on a normalized copy (NFKC, case-folded, zero-width and other invisible
format characters removed) that remembers where each character came from, so only the spans
found are replaced and the rest of the line keeps its own spelling. In order, first come first
served (a later pass never touches a span an earlier one took):

1. ``twitch.tv/...`` links become ``[twitch link]``;
2. emails ``[email]``, IP addresses ``[ip]``, phone numbers ``[phone]`` (best effort: they
   need separators or a leading ``+``, so a bare run of digits stays);
3. ``!so name`` / ``!shoutout name``: the name becomes the speaker's ``s<N>``, else ``someone``;
4. ``@`` (or a full-width ``@``) followed by any run of letters, digits, marks or symbols is a
   mention: ``@s<N>`` when that name posted in the window, else ``@user``;
5. every whole-token match of any login or display name seen anywhere in the export:
   ``s<N>`` when that person posted in the window, else ``someone``. A name that is also an
   emote's name, or is a single character, is left alone as a bare word: the match can't be
   told from the emote or the letter. In scripts that don't space their words (Chinese,
   Japanese, Korean, Thai, ...) a name matches inside a run of text, since ``名前テストさん``
   has no space to look for.

A name nobody exported can't be caught by a list: a real name or another streamer typed into
chat stays unless it is a mention, a shoutout or a link.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, fields

AT_SIGNS = frozenset("@＠﹫")  # @, full-width @, small @
SOMEONE = "someone"  # a bare name or shoutout of someone who didn't post in the window
USER = "user"  # the export contract's word for such a mention: @user


def _invisible(ch: str) -> bool:
    """Zero-width and other format characters, variation selectors, the grapheme joiner."""
    o = ord(ch)
    return (
        unicodedata.category(ch) == "Cf"
        or 0xFE00 <= o <= 0xFE0F
        or 0xE0100 <= o <= 0xE01EF
        or o == 0x034F
    )


def norm(text: str) -> str:
    """``text`` NFKC-normalized and case-folded, with invisible characters removed."""
    if text.isascii():
        return text.lower()
    kept = "".join(ch for ch in text if not _invisible(ch))
    return unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", kept).casefold())


def unspaced(ch: str) -> bool:
    """A character of a script that doesn't put spaces between words."""
    o = ord(ch)
    return (
        0x3005 <= o <= 0x3007  # 々 〆 〇
        or 0x303B <= o <= 0x303C
        or 0x3040 <= o <= 0x30FF  # hiragana, katakana
        or 0x31F0 <= o <= 0x31FF
        or 0x3400 <= o <= 0x4DBF  # CJK
        or 0x4E00 <= o <= 0x9FFF
        or 0xF900 <= o <= 0xFAFF
        or 0x20000 <= o <= 0x3FFFF
        or 0x1100 <= o <= 0x11FF  # Hangul
        or 0xAC00 <= o <= 0xD7AF
        or 0x0E00 <= o <= 0x0EFF  # Thai, Lao
        or 0x1000 <= o <= 0x109F  # Myanmar
        or 0x1780 <= o <= 0x17FF  # Khmer
    )


def _word(ch: str) -> bool:
    """A letter, digit or ``_`` of a script that spaces its words."""
    return (ch.isalnum() or ch == "_") and not unspaced(ch)


def _handle_char(ch: str) -> bool:
    """A character that can be part of a name after ``@``: in ASCII only letters, digits and
    ``_``; beyond it anything but space, punctuation (``_``-like connectors excepted) and @."""
    if ch.isascii():
        return ch.isalnum() or ch == "_"
    if ch.isspace() or ch in AT_SIGNS:
        return False
    cat = unicodedata.category(ch)
    return cat[0] != "P" or cat == "Pc"


def handle_end(text: str, start: int) -> int:
    end = start
    while end < len(text) and _handle_char(text[end]):
        end += 1
    return end


def handles(text: str) -> Iterator[tuple[int, int]]:
    """``(at, end)`` of each ``@name`` in ``text``: ``text[at]`` is the @, the name runs to ``end``."""
    for at, ch in enumerate(text):
        if ch in AT_SIGNS:
            end = handle_end(text, at + 1)
            if end > at + 1:
                yield at, end


@dataclass
class Counts:
    """How many spans the scrub replaced, by kind. Numbers only."""

    mentions: int = 0
    names: int = 0
    shoutouts: int = 0
    links: int = 0
    emails: int = 0
    phones: int = 0
    ips: int = 0

    def total(self) -> int:
        return sum(getattr(self, f.name) for f in fields(self))

    def line(self) -> str:
        return (
            f"{self.mentions} mention(s), {self.names} name(s), {self.shoutouts} shoutout(s),"
            f" {self.links} twitch link(s), {self.emails} email(s), {self.phones} phone number(s),"
            f" {self.ips} IP address(es)"
        )


@dataclass(frozen=True)
class Names:
    """Every login and display name of one export, as ``norm`` keys, for the bare-name pass."""

    words: frozenset[str]  # keys that are one run of word characters of a spaced script
    by_first: Mapping[str, tuple[str, ...]]  # every other key, by first character, longest first

    @classmethod
    def build(cls, raw: Iterable[str | None], *, skip: Iterable[str] = ()) -> Names:
        skipped = {norm(s) for s in skip}
        keys = {k for k in (norm(r) for r in raw if r) if len(k) >= 2 and k not in skipped}
        words = frozenset(k for k in keys if all(_word(ch) for ch in k))
        grouped: dict[str, list[str]] = {}
        for k in keys - words:
            grouped.setdefault(k[0], []).append(k)
        return cls(words, {c: tuple(sorted(ks, key=len, reverse=True)) for c, ks in grouped.items()})


def speaker_keys(names: Iterable[str | None]) -> list[str]:
    """The ``norm`` keys of one person's login and display name, for a window's speaker map."""
    return [k for k in (norm(n) for n in names if n) if k]


_TWITCH_LINK = re.compile(r"(?:https?://)?(?:[a-z0-9-]+\.)*twitch\.tv/\S+")
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}(?![\w-])")
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_IP = re.compile(
    rf"(?<![0-9.]){_OCTET}(?:\.{_OCTET}){{3}}(?![0-9]|\.[0-9])"
    r"|(?<![0-9a-f:])(?:(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}"
    r"|(?:[0-9a-f]{1,4}:){1,6}:(?:[0-9a-f]{1,4}:){0,5}[0-9a-f]{1,4})(?![0-9a-f:])"
)
_PHONE = re.compile(
    r"(?<![\w+])(?:"
    r"\+[0-9]{1,3}(?:[ .-]?\(?[0-9]{1,4}\)?){2,5}"  # +1 555 123 4567, +44 20 7946 0958, +15551234567
    r"|\(?[0-9]{3}\)?[ .-]?[0-9]{3}[ .-][0-9]{4}"  # (555) 123-4567, 555.123.4567
    r"|0[0-9]{1,4}[ .-][0-9]{3,4}[ .-][0-9]{3,4}"  # 090-1234-5678, 020 7946 0958
    r"|0[0-9](?:[ .-][0-9]{2}){4}"  # 06 12 34 56 78
    r")(?!\w)"
)
_SHOUTOUT = re.compile(r"(?:^|(?<=\s))[!/](?:so|shoutout)\s+(?=[^\s@＠﹫])")


def _mapped(text: str) -> tuple[str, list[int], list[int]]:
    """``norm(text)`` with, for each of its characters, the span of ``text`` it came from.

    A base character and the combining marks after it are normalized together; an invisible
    character maps to nothing, so a match around it covers it.
    """
    if text.isascii():
        idx = list(range(len(text)))
        return text.lower(), idx, [i + 1 for i in idx]
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    i = 0
    while i < len(text):
        j = i + 1
        while j < len(text) and unicodedata.category(text[j])[0] == "M" and not _invisible(text[j]):
            j += 1
        piece = norm(text[i:j])
        out.append(piece)
        starts.extend([i] * len(piece))
        ends.extend([j] * len(piece))
        i = j
    return "".join(out), starts, ends


def scrub(text: str, names: Names, speakers: Mapping[str, str], counts: Counts) -> str:
    """``text`` with names, mentions, shoutouts, twitch links and personal data replaced.

    ``speakers`` maps the ``norm`` key of each login and display name of someone who posted
    in this window to their ``s<N>``; ``names`` holds every name of the export. Adds what it
    replaced to ``counts``.
    """
    if not text:
        return text
    n, starts, ends = _mapped(text)
    taken: list[tuple[int, int, str]] = []

    def take(a: int, b: int, repl: str, kind: str) -> None:
        oa, ob = starts[a], ends[b - 1]
        if any(oa < tb and ta < ob for ta, tb, _ in taken):
            return
        taken.append((oa, ob, repl))  # held even when unchanged, so no later pass takes it
        if text[oa:ob] != repl:  # count what was replaced, not what was already clean
            setattr(counts, kind, getattr(counts, kind) + 1)

    for m in _TWITCH_LINK.finditer(n):
        take(m.start(), m.end(), "[twitch link]", "links")
    for m in _EMAIL.finditer(n):
        take(m.start(), m.end(), "[email]", "emails")
    for m in _IP.finditer(n):
        take(m.start(), m.end(), "[ip]", "ips")
    for m in _PHONE.finditer(n):
        digits = re.sub(r"[^0-9]", "", m.group())
        if 9 <= len(digits) <= 15 and len(set(digits)) > 1:  # 999999999 is chat, not a number
            take(m.start(), m.end(), "[phone]", "phones")
    for m in _SHOUTOUT.finditer(n):
        a = m.end()
        b = handle_end(n, a)
        if b > a:
            take(a, b, speakers.get(n[a:b], SOMEONE), "shoutouts")

    for at, end in handles(n):
        target = speakers.get(n[at + 1 : end])
        if target is not None:
            take(at, end, f"@{target}", "mentions")
            continue
        # a speaker's name run straight into text of a script without spaces: @名前テストさん
        cut = next(
            (k for k in range(end - 1, at + 1, -1) if unspaced(n[k]) and n[at + 1 : k] in speakers),
            None,
        )
        if cut is not None:
            take(at, cut, f"@{speakers[n[at + 1 : cut]]}", "mentions")
        else:
            take(at, end, f"@{USER}", "mentions")

    for i, ch in enumerate(n):
        for key in names.by_first.get(ch, ()):
            j = i + len(key)
            if n.startswith(key, i) and _edges_ok(n, i, j, key):
                take(i, j, speakers.get(key, SOMEONE), "names")
                break
    i = 0
    while i < len(n):
        if not _word(n[i]):
            i += 1
            continue
        j = i + 1
        while j < len(n) and _word(n[j]):
            j += 1
        if n[i:j] in names.words:
            take(i, j, speakers.get(n[i:j], SOMEONE), "names")
        i = j

    if not taken:
        return text
    out: list[str] = []
    pos = 0
    for a, b, repl in sorted(taken):
        out.append(text[pos:a])
        out.append(repl)
        pos = b
    out.append(text[pos:])
    return "".join(out)


_NO_NAMES = Names(frozenset(), {})


def scrub_imported(text: str, speakers: Iterable[str], counts: Counts) -> str:
    """One line of an imported file, which carries no names (the contract refuses them).

    ``@s<N>`` of a speaker in ``speakers`` and ``@user`` stay; every other handle, in any
    script, becomes ``@user``; a shoutout's name becomes ``someone``; twitch links and
    personal data are replaced as in ``scrub``. A bare name can't be found without a list.
    A line ``scrub`` already wrote comes back unchanged and uncounted.
    """
    kept = {s: s for s in speakers}
    kept[USER] = USER
    return scrub(text, _NO_NAMES, kept, counts)


def _edges_ok(n: str, i: int, j: int, key: str) -> bool:
    """A key that starts or ends with a spaced-script word character needs a non-word
    neighbour there; at an unspaced-script or symbol edge any neighbour will do."""
    if _word(key[0]) and i > 0 and _word(n[i - 1]):
        return False
    if _word(key[-1]) and j < len(n) and _word(n[j]):
        return False
    return True
