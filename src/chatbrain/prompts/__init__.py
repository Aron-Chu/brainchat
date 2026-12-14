"""Versioned, package-local instructions. Dynamic scheme values and user data stay out of the files."""

from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path
from typing import Any

SHARED = ("voice.md", "rules.md")
AGENT = (*SHARED, "agent.md", "tools.md", "examples.jsonl", "actions.md", "selection.md", "retry.md")
CLASSIC = (*SHARED, "classic.md", "classic-examples.jsonl", "hosted-read.md", "caption.md", "examples.jsonl",
           "hosted-suggest.md")  # fmt: skip
ILLUSTRATIONS = "Illustrations only. Use facts and IDs exclusively from the current tool results."


def load(root: Path | None = None) -> dict[str, str]:
    """Read only the fixed list, from the package or ``root``. Text mode normalizes CRLF in Windows
    checkouts, and utf-8-sig drops a BOM an editor may add, so neither changes a version."""
    base: Any = files(__name__) if root is None else root
    return {key: base.joinpath(key).read_text(encoding="utf-8-sig") for key in dict.fromkeys((*AGENT, *CLASSIC))}


def jsonl(text: str) -> tuple[dict[str, Any], ...]:
    """One JSON object per line. Blank lines, such as a trailing one, are skipped."""
    return tuple(json.loads(line) for line in text.splitlines() if line.strip())


SOURCE = load()
EXAMPLES = jsonl(SOURCE["examples.jsonl"])
CLASSIC_EXAMPLES = jsonl(SOURCE["classic-examples.jsonl"])


def _join(*parts: str) -> str:
    return "\n\n".join(p.strip() for p in parts)


def systems() -> dict[str, str]:
    """Every system text assembled here, from SOURCE and the examples.

    Keep the agent's style examples short. They show how to report evidence, not facts for the live ask.
    """
    common = _join(*(SOURCE[name] for name in SHARED))
    shown = [ILLUSTRATIONS, *(f"{e['question']} → {e['answer']}" for e in EXAMPLES if e.get("show"))]
    captions = (f"Example: {e['caption']}" for e in EXAMPLES if "caption" in e)
    return {
        "agent": _join(common, SOURCE["agent.md"], SOURCE["tools.md"], "\n".join(shown), SOURCE["actions.md"]),
        "classic": _join(common, SOURCE["classic.md"]),
        "caption": _join(common, SOURCE["caption.md"], *captions),
    }


# The assembled texts each version covers besides its files.
_ASSEMBLED = {AGENT: ("agent",), CLASSIC: ("classic", "caption")}


def version(names: tuple[str, ...]) -> str:
    """Hash the ordered file names and contents, including examples omitted from the short prompt, and
    the system texts assembled from them, so wording or a format added here changes it too."""
    digest = hashlib.sha256()
    for name in names:
        digest.update(f"{name}\0{SOURCE[name]}\0".encode())
    built = systems()
    for key in _ASSEMBLED.get(names, ()):
        digest.update(f"{key}\0{built[key]}\0".encode())
    return digest.hexdigest()[:12]


CLASSIC_SYSTEM = systems()["classic"]
CAPTION_SYSTEM = systems()["caption"]


def agent_system() -> str:
    return systems()["agent"]
