"""The last check on an answer sentence before it leaves through the connector (9 Dec 2026).

The owner's decision: another AI app may get BrainChat's answer sentence, counts, stream times,
offsets, links, channels and the emote or phrase the asker named, and never a chat line, a speaker
label (``s1``…), a viewer name, a window ID or a path. ``problem`` reads one sentence against the
store as it is at that moment and returns a code when the sentence may not leave, else None.

Every sentence, the keyword path's included:

- ``mention``: an ``@``;
- ``speaker_label``: an ``s`` or ``S`` followed by a digit anywhere (the reply schema refuses the
  same, so the two agree);
- ``path``: a backslash, a drive letter, a URL or a ``/folder/`` path;
- ``window_id``: any window ID the store holds;
- ``chat_line``: a kept chat line of 3 words exactly, word for word (case and punctuation aside);
- ``chat_words``: 4 words in a row from any kept chat line.

A model-written sentence also:

- ``short_line``: a kept chat line of 1 or 2 words, word for word, unless every word of it is an
  emote's name (that message's own emotes, or a stored emote name) or the asker's;
- ``quote``: anything in quotation marks;
- ``rare_chat_word``: a word of 4 or more letters that chat used in at most ``RARE_WINDOWS``
  windows, which is how a name or a one-word line shows (a marker, a handle typed without ``@``).

So no kept line leaves word for word in a model-written sentence, whatever its length; a keyword
sentence is BrainChat's own template words, so a 1- or 2-word line is not checked there. Words,
quotes and runs the asker wrote in the question may come back: they are the asker's own. Viewer
clip titles count as chat for a model-written sentence (the model can read them). What no check
here can catch is a paraphrase: chat's meaning in other words ("how huge the boss was" for "that
boss is huge").
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

from chatbrain.store import Store

RARE_WINDOWS = 2
RUN = 4  # words in a row
_WORD = re.compile(r"\w+")
_SPEAKER = re.compile(r"[sS][0-9]")
_PATH = re.compile(r"\\|[A-Za-z]:/|://|(?:^|[\s(\"'])/[\w.-]+/")
_QUOTED = re.compile(r"\"[^\"]+\"|“[^”]+”|„[^“”]+[“”]|«[^»]+»|‘[^’]+’|`[^`]+`")


def words(text: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(text)]


def _emote_words(emotes_json: str | None) -> set[str]:
    """The words of a message's own emote names."""
    try:
        found = json.loads(emotes_json or "[]")
    except ValueError:
        return set()
    return {w for e in found if isinstance(e, dict) for w in words(str(e.get("name") or ""))}


def _joined(ws: Iterable[str]) -> str:
    return " " + " ".join(ws) + " "


def problem(text: str, *, question: str, store: Store, model_written: bool) -> str | None:
    """A code when ``text`` may not leave the PC through the connector, else None."""
    if "@" in text:
        return "mention"
    if _SPEAKER.search(text):
        return "speaker_label"
    if _PATH.search(text):
        return "path"
    asked = _joined(words(question))
    if model_written:
        for q in _QUOTED.findall(text):
            if _joined(words(q[1:-1])) not in asked:
                return "quote"
    said = words(text)
    whole = _joined(said)
    runs = {tuple(said[i : i + RUN]) for i in range(len(said) - RUN + 1)}
    runs = {r for r in runs if _joined(r) not in asked}
    with store.lock:
        ids = [r[0] for r in store.conn.execute("SELECT window_id FROM windows")]
        if any(wid in text for wid in ids):
            return "window_id"
        lines = store.conn.execute("SELECT window_id, text, emotes_json FROM messages").fetchall()
        if model_written:
            lines += store.conn.execute("SELECT stream_id, title, NULL FROM stream_clips").fetchall()
            own = {w for (n,) in store.conn.execute("SELECT DISTINCT name FROM emote_names") for w in words(n)}
            own |= {w for (c,) in store.conn.execute("SELECT DISTINCT channel FROM windows") for w in words(c)}
    rare: dict[str, set[str]] = {}
    if model_written:
        mine = set(words(question)) | own
        rare = {w: set() for w in said if len(w) >= 4 and not w.isdigit() and w not in mine}
    for where, line, emotes in lines:
        ws = words(line or "")
        if len(ws) == 3 and _joined(ws) in whole and _joined(ws) not in asked:
            return "chat_line"
        if model_written and 0 < len(ws) < 3 and _joined(ws) in whole and _joined(ws) not in asked:
            named = own | _emote_words(emotes) | set(words(question))
            if not set(ws) <= named:
                return "short_line"
        if runs and any(tuple(ws[i : i + RUN]) in runs for i in range(len(ws) - RUN + 1)):
            return "chat_words"
        for w in rare.keys() & set(ws):
            if len(rare[w]) <= RARE_WINDOWS:
                rare[w].add(where)
    if any(0 < len(seen) <= RARE_WINDOWS for seen in rare.values()):
        return "rare_chat_word"
    return None
