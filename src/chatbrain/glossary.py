"""What common emotes and chat shorthand usually mean: ``config/emote_glossary.json``.

A hand-written lookup (names and meanings only, nothing fetched from an emote service)
that Ask passes to the model next to real counts, so ``WORST PLAYER ALIVE KEKW`` reads
as roasting, not hostility. Meanings are hints: the chat around an emote wins.

Lookup is exact first, then case-insensitive. The file is checked when read: unknown
keys, a vibe outside ``VIBES``, empty or long text, or two names that differ only by
case all raise ``ValueError``.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path

GLOSSARY_FORMAT = "chatbrain-emote-glossary/1"
GLOSSARY_PATH = Path(__file__).resolve().parents[2] / "config" / "emote_glossary.json"
MAX_NAME_CHARS = 40
MAX_MEANS_CHARS = 100
VIBES = frozenset({
    "agree", "ambiguous", "angry", "awkward", "bored", "confused", "cringe", "denial",
    "disagree", "frustrated", "greeting", "hype", "laughing", "leaving", "love", "mocking",
    "neutral", "respect", "sad", "sarcasm", "shock", "smug", "suspicious", "tense",
    "thinking", "vibing", "watching", "wholesome",
})  # fmt: skip


@dataclass(frozen=True)
class Meaning:
    means: str
    vibe: str
    ironic: bool

    def as_dict(self) -> dict[str, object]:
        return {"means": self.means, "vibe": self.vibe, "often_ironic": self.ironic}


@dataclass(frozen=True)
class Glossary:
    exact: dict[str, Meaning]
    folded: dict[str, Meaning]

    def lookup(self, name: str) -> Meaning | None:
        if not isinstance(name, str):
            return None
        key = name.strip()
        return self.exact.get(key) or self.folded.get(key.casefold())

    def __len__(self) -> int:
        return len(self.exact)


def parse(raw: bytes) -> Glossary:
    """Check and build a glossary from the file's bytes. Raises ``ValueError``."""
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict) or set(doc) != {"format", "note", "emotes"}:
        raise ValueError("emote glossary: top level must hold exactly format, note, emotes")
    if doc["format"] != GLOSSARY_FORMAT:
        raise ValueError(f"emote glossary: format must be {GLOSSARY_FORMAT!r}")
    entries = doc["emotes"]
    if not isinstance(entries, dict) or not entries:
        raise ValueError("emote glossary: emotes must be a non-empty object")
    exact: dict[str, Meaning] = {}
    folded: dict[str, Meaning] = {}
    for name, entry in entries.items():
        if not isinstance(name, str) or name != name.strip() or not 1 <= len(name) <= MAX_NAME_CHARS:
            raise ValueError(f"emote glossary: name {name!r} must be 1-{MAX_NAME_CHARS} characters, no edge spaces")
        if not isinstance(entry, dict) or set(entry) != {"means", "vibe", "ironic"}:
            raise ValueError(f"emote glossary: {name!r} must hold exactly means, vibe, ironic")
        means, vibe, ironic = entry["means"], entry["vibe"], entry["ironic"]
        if not isinstance(means, str) or not 1 <= len(means.strip()) <= MAX_MEANS_CHARS:
            raise ValueError(f"emote glossary: {name!r} means must be 1-{MAX_MEANS_CHARS} characters")
        if vibe not in VIBES:
            raise ValueError(f"emote glossary: {name!r} vibe must be one of glossary.VIBES")
        if type(ironic) is not bool:
            raise ValueError(f"emote glossary: {name!r} ironic must be true or false")
        key = name.casefold()
        if key in folded:
            raise ValueError(f"emote glossary: {name!r} differs from another name only by case")
        meaning = Meaning(means=means.strip(), vibe=vibe, ironic=ironic)
        exact[name] = folded[key] = meaning
    return Glossary(exact=exact, folded=folded)


@functools.cache
def load(path: Path = GLOSSARY_PATH) -> Glossary:
    """The checked glossary at ``path``, read once per process."""
    return parse(Path(path).read_bytes())


def lookup(name: str) -> Meaning | None:
    """The default glossary's meaning for ``name``, or None (also when the file is missing).

    A file that is present but broken raises ``ValueError``, so a bad edit is seen at once.
    """
    try:
        return load().lookup(name)
    except OSError:
        return None
