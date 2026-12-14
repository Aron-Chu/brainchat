"""Checks on viewer-facing words only. IDs and query keys keep their wire spelling."""

import re

_INTERNAL = re.compile(
    r"\b(?:posters?|(?:stored\s+)?windows?|cause\s+notes?|records?|in\s+reach|pace)\b", re.IGNORECASE
)


def assert_plain(line: str) -> None:
    assert line.strip(), "empty answer"
    assert not _INTERNAL.search(line), line
