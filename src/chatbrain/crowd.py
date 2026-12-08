"""Counted crowd signals for one window: ``bot_share`` and ``raid_suspect``.

Both come from the window's own lines only: its per-window speakers (``s1``...), times and
text. Nothing links a speaker across windows and nothing here is stored: ``count`` returns
numbers, never words. Picks leave a flagged Moment out unless the channel lets flagged
Moments in (``picks flagged NAME on``; decision 5, 7 Dec 2026).

Bots:

- A command is a line that starts with ``!`` and a word (``!discord``). ``!clip`` is not
  one: chat asking for a clip is people reacting.
- A line is bot-like when it comes within ``BOT_REPLY_MS`` after another speaker's command
  (a command reply), or is a timer line: at least ``TIMER_MIN_TOKENS`` tokens, posted at
  least twice by one speaker and by nobody else (a line many speakers post is a chant).
- A speaker is a bot in the window when they post at least 2 lines and every one is
  bot-like (a person who repeats a question also says other things, or says it once).
  ``bot_share`` is the share of lines that are commands or a bot's.
  A window is bot-heavy when ``bot_share`` is at least ``BOT_HEAVY_SHARE``.

Raids:

- A line names a raid when a word starts with "raid" (``RAID``, ``raiders``) or a name
  holds "Raid" or "RAID" after a lowercase letter or digit (an emote such as
  ``TwitchRaid``). ``afraid`` does not.
- A speaker arrives with a raid when their first line in the window names one.
  ``raid_suspect`` is true when at least ``RAID_MIN_ARRIVALS`` speakers arrive with a raid
  within ``RAID_BURST_MS`` of each other and they are at least ``RAID_MIN_SHARE`` of the
  window's speakers.
- A raid whose lines never name one (raiders posting only their own streamer's emote)
  looks like any hype burst, so it isn't caught and its Moment stays a candidate.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .export_format import Message

BOT_REPLY_MS = 2_000  # VOD chat times are whole seconds, and bots answer within one or two
TIMER_MIN_TOKENS = 5
BOT_HEAVY_SHARE = Fraction(1, 2)
RAID_MIN_ARRIVALS = 6
RAID_BURST_MS = 30_000
RAID_MIN_SHARE = Fraction(1, 3)
PEOPLE_COMMANDS = frozenset({"clip"})

_COMMAND = re.compile(r"!([A-Za-z][A-Za-z0-9_]*)")
_RAID = re.compile(r"(?:^|[^A-Za-z])(?i:raid)|[a-z0-9](?:Raid|RAID)")


@dataclass(frozen=True)
class Crowd:
    """One window's crowd counts. Numbers only."""

    lines: int
    speakers: int
    bot_lines: int  # commands and bots' lines
    raid_arrivals: int  # the most speakers arriving with a raid within RAID_BURST_MS

    @property
    def bot_share(self) -> float:
        return self.bot_lines / self.lines if self.lines else 0.0

    @property
    def bot_heavy(self) -> bool:
        return self.lines > 0 and self.bot_lines * BOT_HEAVY_SHARE.denominator >= BOT_HEAVY_SHARE.numerator * self.lines

    @property
    def raid_suspect(self) -> bool:
        return self.raid_arrivals >= RAID_MIN_ARRIVALS and (
            self.raid_arrivals * RAID_MIN_SHARE.denominator >= RAID_MIN_SHARE.numerator * self.speakers
        )

    @property
    def flag(self) -> str | None:
        """``raid``, ``bot_heavy`` or None: why picks would leave the window out."""
        return "raid" if self.raid_suspect else "bot_heavy" if self.bot_heavy else None


def count(messages: Sequence[Message]) -> Crowd:
    """Count one window's crowd signals (rules in the module docstring)."""
    msgs = sorted(messages, key=lambda m: (m.rel_ms, m.message_id))
    norm = [" ".join(m.text.lower().split()) for m in msgs]
    commands = [i for i, m in enumerate(msgs) if _is_command(m.text)]
    command_times = [msgs[i].rel_ms for i in commands]
    said_by: defaultdict[str, set[str]] = defaultdict(set)
    for m, line in zip(msgs, norm):
        said_by[line].add(m.speaker)
    said = Counter((m.speaker, line) for m, line in zip(msgs, norm))

    def reply(i: int) -> bool:
        t, who = msgs[i].rel_ms, msgs[i].speaker
        lo, hi = bisect_left(command_times, t - BOT_REPLY_MS), bisect_right(command_times, t)
        return any(msgs[commands[k]].speaker != who for k in range(lo, hi))

    def timer(i: int) -> bool:
        line, who = norm[i], msgs[i].speaker
        return len(line.split()) >= TIMER_MIN_TOKENS and said_by[line] == {who} and said[(who, line)] >= 2

    by_speaker: defaultdict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(msgs):
        by_speaker[m.speaker].append(i)
    bot = set(commands)
    for idx in by_speaker.values():
        like = [i for i in idx if i not in bot and (reply(i) or timer(i))]
        if len(like) >= 2 and len(like) == len(idx):
            bot.update(idx)

    arrivals = sorted(msgs[idx[0]].rel_ms for idx in by_speaker.values() if _RAID.search(msgs[idx[0]].text))
    most, lo = 0, 0
    for hi, t in enumerate(arrivals):
        while t - arrivals[lo] > RAID_BURST_MS:
            lo += 1
        most = max(most, hi - lo + 1)
    return Crowd(lines=len(msgs), speakers=len(by_speaker), bot_lines=len(bot), raid_arrivals=most)


def _is_command(text: str) -> bool:
    found = _COMMAND.match(text.strip())
    return found is not None and found.group(1).lower() not in PEOPLE_COMMANDS
