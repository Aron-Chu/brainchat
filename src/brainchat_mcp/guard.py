"""The last check on an answer sentence before it leaves through the connector (9 Dec 2026).

The owner's decision: another AI app may get BrainChat's answer sentence, counts, stream times,
offsets, links, channels and the emote or phrase the asker named, and never a chat line, a speaker
label (``s1``…), a viewer name, a window ID or a path. ``problem`` reads one sentence and returns a
code when it may not leave, else None.

Its cost does not grow with the store (10 Dec 2026): it reads the lines this answer could have
drawn from, never every kept line. A keyword sentence is built from templates and the query's
values, so its scope is the answer's own windows (the first ``SCOPE_WINDOWS``): a phrase the query
matched is in every one of them. A model can only repeat what it was sent, so a model sentence's
scope is ``shown``, the chat lines picked out of what the ask sent the model, plus the answer's
windows. Window IDs are looked up one candidate at a time by primary key.

Every sentence, the keyword path's included:

- ``mention``: an ``@``;
- ``speaker_label``: a speaker label as a whole token (``s3``, ``S12``; ``CS2`` and ``PS5`` pass);
  the reply schema refuses the same, so the two agree;
- ``path``: a backslash, a drive letter, a URL or a ``/folder/`` path;
- ``window_id``: a window ID the store holds, as a token of the sentence or a run of its parts split
  at ``.``, ``:`` or ``-``;
- ``chat_line``: a line in scope of 3 words exactly, word for word (case and punctuation aside);
- ``chat_words``: 4 words in a row from a line in scope.

A model-written sentence also:

- ``short_line``: a chat line in scope of 1 or 2 words, word for word, unless every word of it is
  an emote's name (that message's own emotes, or a stored emote name of a channel in scope), a
  channel's or the asker's;
- ``quote``: anything in quotation marks;
- ``rare_chat_word``: a word of 4 or more letters from a chat line in scope that turns up in at most
  ``RARE_WINDOWS`` windows of all the guard reads (the windows in scope, the windows the shown lines
  came from, the newest ``BACKGROUND_LINES`` kept lines and the shown lines themselves). That is how
  a name or a one-word line shows (a marker, a handle typed without ``@``).

Words, quotes and runs the asker wrote in the question may come back: they are the asker's own.
Clip titles the model was shown count as chat. A kept line the model was never shown is not checked
against a model sentence. What no check here can catch is a paraphrase: chat's meaning in other
words, which is what "answers only" lets through.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence

from chatbrain.store import Store

RARE_WINDOWS = 2
RUN = 4  # words in a row
SCOPE_WINDOWS = 50  # an answer's windows the guard reads
SHOWN_WINDOWS = 100  # windows the shown lines came from that the guard reads in full, for rare words
BACKGROUND_LINES = 20_000  # newest kept lines, so a common word is not taken for a rare one
ID_PARTS = 12  # a longer token is checked whole and part by part, not run by run
_WORD = re.compile(r"\w+")
_SPEAKER = re.compile(r"(?<![A-Za-z0-9_])[sS][0-9]+(?![A-Za-z0-9_])")
_PATH = re.compile(r"\\|[A-Za-z]:/|://|(?:^|[\s(\"'])/[\w.-]+/")
_QUOTED = re.compile(r"\"[^\"]+\"|“[^”]+”|„[^“”]+[“”]|«[^»]+»|‘[^’]+’|`[^`]+`")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*")
_ID_SPLIT = re.compile(r"[.:-]")

# How the agent's tools write chat (``chatbrain.ask.agent``): search_chat ``[7:05:35 | wid] s1: …``,
# read_window_chat ``[+0:35] s1: … (x3)`` after the doc's ``window_id``, its ``[Repeated lines]``
# header, clip titles ``7:05:35 (12 views): …``, and run_sql's rows as JSON.
_TOOL = re.compile(r"Tool result \((\w+)\): ")
_ESCAPE = re.compile(r"\\(u[0-9a-fA-F]{4}|.)")
_ESCAPED = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f"}
_PAIR = re.compile(r'"(\w+)": "((?:[^"\\]|\\.)*)(?:"|$)')
_WINDOW_KEY = re.compile(r'"window_id": "([A-Za-z0-9][A-Za-z0-9_.:-]*)"')
_FRAMED = re.compile(r"^\[([^\]]*)\]\s*[sS][0-9]+:\s?(.*?)(?: \(x[0-9]+\))?$")
_FRAMED_ID = re.compile(r"\|\s*([A-Za-z0-9][A-Za-z0-9_.:-]*)\s*$")
_CLIP = re.compile(r"^[0-9:]+ \([0-9]+ views\): (.*)$")
_REPEATED = re.compile(r"^\[Repeated lines\] (.*)$")
_REPEATED_ONE = re.compile(r'"(.*?)" \(x[0-9]+\)')
_SQL_TEXT_KEYS = {"text", "title"}  # run_sql's chat columns, by name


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


def _unescape(text: str) -> str:
    """A JSON string's escapes undone, for text that may be cut off mid-string (a capped tool result)."""

    def one(m: re.Match[str]) -> str:
        e = m.group(1)
        return chr(int(e[1:], 16)) if e[0] == "u" and len(e) == 5 else _ESCAPED.get(e, e)

    return _ESCAPE.sub(one, text)


# --- what the model was shown ------------------------------------------------------------------------


class Shown:
    """The chat lines in what an ask sent the model, as ``(window_id or None, text, whole)``.

    ``whole`` lines are chat as the agent's tools frame it, and run_sql's ``text``/``title`` values;
    every check reads them. run_sql's other string values (a label, a channel, a date) are read for
    3-word lines and 4-word runs only.
    """

    def __init__(self) -> None:
        self.lines: list[tuple[str | None, str, bool]] = []
        self._read: set[str] = set()  # the agent sends its whole conversation at every step

    def add_message(self, text: str) -> None:
        """One message the ask sent the model: a tool result, or the ask's opening context."""
        if text in self._read:
            return
        self._read.add(text)
        tool = _TOOL.match(text)
        if tool is not None and tool.group(1) == "run_sql":
            window: str | None = None
            for key, value in _PAIR.findall(text):
                value = _unescape(value)
                if key == "window_id":
                    window = value
                self.lines.append((window, value, key in _SQL_TEXT_KEYS))
            return
        window = None
        for piece in _unescape(text).split("\n"):
            for found in _WINDOW_KEY.findall(piece):
                window = found
            piece = piece.strip()
            if m := _FRAMED.match(piece):
                named = _FRAMED_ID.search(m.group(1))
                self.lines.append((named.group(1) if named else window, m.group(2), True))
            elif m := _CLIP.match(piece):
                self.lines.append((None, m.group(1), True))
            elif m := _REPEATED.match(piece):
                self.lines += [(window, t, True) for t in _REPEATED_ONE.findall(m.group(1))]

    def add_line(self, text: str) -> None:
        """A chat line the model was given as it is (a caption's evidence)."""
        self.lines.append((None, re.sub(r"^\s*[sS][0-9]+:\s*", "", text), True))


# --- the check ---------------------------------------------------------------------------------------


def _id_candidates(text: str) -> set[str]:
    """Each ID-shaped token of ``text``, and each run of its parts split at ``.``, ``:`` or ``-``."""
    out: set[str] = set()
    for token in _ID.findall(text):
        parts = _ID_SPLIT.split(token)
        seps = _ID_SPLIT.findall(token)
        out.add(token)
        if len(parts) > ID_PARTS:
            out.update(parts)
            continue
        for i in range(len(parts)):
            run = parts[i]
            for j in range(i + 1, len(parts)):
                run += seps[j - 1] + parts[j]
                out.add(run)
            out.add(parts[i])
    return {c for c in out if c and c[0].isalnum()}


def _in(column: str, values: Sequence[str]) -> str:
    return f"{column} IN ({', '.join('?' * len(values))})"


def _a_window_id(store: Store, candidates: set[str]) -> bool:
    found = sorted(candidates)
    for i in range(0, len(found), 500):
        chunk = found[i : i + 500]
        if store.conn.execute(f"SELECT 1 FROM windows WHERE {_in('window_id', chunk)} LIMIT 1", chunk).fetchone():
            return True
    return False


def problem(
    text: str,
    *,
    question: str,
    store: Store,
    model_written: bool,
    windows: Sequence[str] = (),
    shown: Shown | None = None,
) -> str | None:
    """A code when ``text`` may not leave the PC through the connector, else None.

    ``windows``: the answer's window IDs, in its order. ``shown``: what the ask sent the model.
    """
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
    seen = shown.lines if shown is not None and model_written else []
    scope = list(dict.fromkeys(windows))[:SCOPE_WINDOWS]
    came_from = list(dict.fromkeys(w for w, _, _ in seen if w and w not in scope))[:SHOWN_WINDOWS]
    own: set[str] = set()
    background: list[tuple[str, str]] = []
    extra: list[tuple[str, str]] = []
    with store.lock:
        if _a_window_id(store, _id_candidates(text)):
            return "window_id"
        sql = "SELECT window_id, text, emotes_json FROM messages WHERE "
        lines = store.conn.execute(sql + _in("window_id", scope), scope).fetchall() if scope else []
        if model_written:
            read = scope + came_from
            if came_from:
                extra = store.conn.execute(sql + _in("window_id", came_from), came_from).fetchall()
            channels = [
                c for (c,) in store.conn.execute(f"SELECT DISTINCT channel FROM windows WHERE {_in('window_id', read)}", read)
            ] if read else []  # fmt: skip
            own = {w for c in channels for w in words(c)}
            if channels:
                names = store.conn.execute(f"SELECT name FROM emote_names WHERE {_in('channel', channels)}", channels)
                own |= {w for (n,) in names for w in words(n)}
            background = store.conn.execute(
                "SELECT window_id, text FROM messages ORDER BY rowid DESC LIMIT ?", (BACKGROUND_LINES,)
            ).fetchall()
    mine = set(words(question)) | own
    # (where, its words, its emotes' words, whole): the lines a sentence may not repeat
    checked = [(where, words(line or ""), _emote_words(emotes), True) for where, line, emotes in lines]
    checked += [(where or f"#shown{i}", words(line), set(), whole_) for i, (where, line, whole_) in enumerate(seen)]
    rare: dict[str, set[str]] = {}
    if model_written:
        chat = {w for _, ws, _, whole_ in checked if whole_ for w in ws}
        rare = {w: set() for w in said if len(w) >= 4 and not w.isdigit() and w not in mine and w in chat}
    for where, ws, emotes, whole_ in checked:
        if len(ws) == 3 and _joined(ws) in whole and _joined(ws) not in asked:
            return "chat_line"
        if model_written and whole_ and 0 < len(ws) < 3 and _joined(ws) in whole and _joined(ws) not in asked:
            if not set(ws) <= mine | emotes:
                return "short_line"
        if runs and any(tuple(ws[i : i + RUN]) in runs for i in range(len(ws) - RUN + 1)):
            return "chat_words"
        for w in rare.keys() & set(ws):
            rare[w].add(where)
    if rare:
        for where, line, *_ in [*extra, *background]:
            low = (line or "").casefold()
            if any(w in low for w in rare):  # a cheap look first: most lines hold none of the words
                for w in rare.keys() & set(words(low)):
                    rare[w].add(where)
    if any(len(places) <= RARE_WINDOWS for places in rare.values()):
        return "rare_chat_word"
    return None
