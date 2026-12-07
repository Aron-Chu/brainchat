"""Where a pick's clip starts and ends inside one 120 s window, from chat's pace alone.

Deterministic: the same message times give the same span. Times are whole milliseconds
from the window's start (``Message.rel_ms``), on a 100 ms grid once picked.

1. Count messages per 5 s bin (24 bins). The peak bin has the most; ties go to the bin
   nearest the window's anchor (30 s in), then the earlier one.
2. The ``moment`` is the run of bins around the peak that each hold at least half the
   peak's count (and at least one message). Past 60 s it loses its lower end first
   (on a tie, the end farther from the peak, then the later end).
3. The ``setup`` is the rise before the moment: the bins before it while each holds no
   more than the next, then widened to at least 10 s and cut to at most 30 s, never
   before the window's start. Chat reacts after the stream does, so the setup is
   where the cause usually is. No setup when the moment starts the window.
4. The clip's two ends (the setup's start, or the moment's start without one, and the
   moment's end) move to the middle of the largest gap between messages within 2.5 s,
   so a cut never splits a burst. Ties go to the gap nearest the end, then the earlier.
5. The whole span stays within 90 s, the window, and 0 <= start < end.

No message text is read: only ``rel_ms``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..export_format import WINDOW_MS

BIN_MS = 5_000
BINS = WINDOW_MS // BIN_MS  # 24
ANCHOR_MS = 30_000  # the anchor sits 30 s into the window (export_format.WINDOW_BEFORE)
GRID_MS = 100
MAX_SPAN_MS = 90_000  # the contract's bound on the whole span
MAX_MOMENT_MS = 60_000
MIN_SETUP_MS = 10_000
MAX_SETUP_MS = 30_000
SNAP_MS = 2_500
MIN_RANGE_MS = 1_000  # a range shorter than this is dropped (setup) or refused (moment)


@dataclass(frozen=True)
class Span:
    """Window-relative milliseconds. ``setup`` ends where ``moment`` starts, or is None."""

    setup: tuple[int, int] | None
    moment: tuple[int, int]

    @property
    def start(self) -> int:
        return self.setup[0] if self.setup else self.moment[0]

    @property
    def end(self) -> int:
        return self.moment[1]


def bin_counts(rel_ms: Sequence[int]) -> list[int]:
    counts = [0] * BINS
    for r in rel_ms:
        counts[min(BINS - 1, max(0, r // BIN_MS))] += 1
    return counts


def pick_span(rel_ms: Sequence[int], window_ms: int = WINDOW_MS) -> Span | None:
    """The span for one window's message times, or None for a window with no messages."""
    if not rel_ms:
        return None
    counts = bin_counts(rel_ms)
    peak = max(counts)
    anchor = ANCHOR_MS // BIN_MS
    p = min((i for i in range(BINS) if counts[i] == peak), key=lambda i: (abs(i - anchor), i))

    def busy(i: int) -> bool:
        return counts[i] >= 1 and counts[i] * 2 >= peak

    lo = hi = p
    while lo > 0 and busy(lo - 1):
        lo -= 1
    while hi < BINS - 1 and busy(hi + 1):
        hi += 1
    while (hi - lo + 1) * BIN_MS > MAX_MOMENT_MS:
        left, right = counts[lo], counts[hi]
        if left < right or (left == right and p - lo > hi - p):
            lo += 1
        else:
            hi -= 1
    moment_start, moment_end = lo * BIN_MS, (hi + 1) * BIN_MS

    s = lo
    while s > 0 and counts[s - 1] <= counts[s]:
        s -= 1
    setup_start = s * BIN_MS
    setup_start = min(setup_start, moment_start - MIN_SETUP_MS)
    setup_start = max(setup_start, moment_start - MAX_SETUP_MS, 0)

    times = sorted(rel_ms)
    has_setup = setup_start < moment_start
    start = _snap(setup_start if has_setup else moment_start, times, window_ms)
    if not has_setup:
        moment_start = start
    end = _snap(moment_end, times, window_ms)
    return _fit(start, moment_start, end, window_ms)


def _gaps(times: Sequence[int], window_ms: int) -> list[tuple[int, int]]:
    edges = [0, *times, window_ms]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def _snap(t: int, times: Sequence[int], window_ms: int) -> int:
    """Move ``t`` to the middle of the largest message gap within ``SNAP_MS`` (clamped there)."""
    lo, hi = t - SNAP_MS, t + SNAP_MS
    best: tuple[int, int, int] | None = None  # (-length, distance, point)
    for a, b in _gaps(times, window_ms):
        if b < lo or a > hi:
            continue
        point = min(max((a + b) // 2, lo), hi)
        key = (-(b - a), abs(point - t), point)
        if best is None or key < best:
            best = key
    point = t if best is None else best[2]
    return _grid(min(max(point, 0), window_ms))


def _grid(ms: int) -> int:
    return (ms + GRID_MS // 2) // GRID_MS * GRID_MS


def _fit(start: int, moment_start: int, end: int, window_ms: int) -> Span | None:
    end = min(end, window_ms)
    moment_start = min(max(moment_start, 0), end)
    if end - moment_start < MIN_RANGE_MS:
        moment_start = max(0, end - MIN_RANGE_MS)
    if end - moment_start < MIN_RANGE_MS:
        return None
    start = max(start, 0, end - MAX_SPAN_MS)
    if start >= moment_start or moment_start - start < MIN_RANGE_MS:
        return Span(setup=None, moment=(moment_start, end))
    return Span(setup=(start, moment_start), moment=(moment_start, end))
