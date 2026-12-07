"""What Twitch says about a VOD before BrainChat picks from it: there, whose, how long, muted where.

One public GQL read per VOD, sending only the VOD's ID. The mute field's shape
(``muteInfo.mutedSegmentConnection``) is Twitch's internal schema, unverified here; when
Twitch refuses it, BrainChat asks again without it and the VOD's mutes are unknown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import httpx

from ..export_format import ExportRejected, parse_dt
from ..vod_export import GQL_URL

_FIELDS = "id createdAt lengthSeconds status owner { login }"
QUERY = "query($id: ID!) { video(id: $id) { " + _FIELDS + " muteInfo { mutedSegmentConnection { nodes { offset duration } } } } }"
QUERY_PLAIN = "query($id: ID!) { video(id: $id) { " + _FIELDS + " } }"

Muted = tuple[tuple[float, float], ...]  # (offset_s, duration_s)


@dataclass(frozen=True)
class VodCheck:
    state: Literal["ready", "recording", "gone", "other_channel", "unknown"]
    start_at: datetime | None = None
    length_s: int | None = None
    muted: Muted | None = None  # None = Twitch didn't say


def check(gql: httpx.Client, vod_id: str, channel: str) -> VodCheck:
    """Ask Twitch about ``vod_id``. ``unknown`` when Twitch can't be reached or answers oddly."""
    doc = _post(gql, QUERY, vod_id)
    with_mutes = True
    if doc is not None and doc.get("errors"):
        doc, with_mutes = _post(gql, QUERY_PLAIN, vod_id), False
    if doc is None or doc.get("errors"):
        return VodCheck("unknown")
    data = doc.get("data")
    video = data.get("video") if isinstance(data, dict) else None
    if video is None:
        return VodCheck("gone")
    if not isinstance(video, dict):
        return VodCheck("unknown")
    owner = video.get("owner")
    login = owner.get("login") if isinstance(owner, dict) else None
    if not isinstance(login, str) or login.lower() != channel:
        return VodCheck("other_channel")
    try:
        start_at = parse_dt(video.get("createdAt"), "video.createdAt")
    except ExportRejected:
        return VodCheck("unknown")
    length = video.get("lengthSeconds")
    if type(length) is not int or length <= 0:
        return VodCheck("unknown")
    muted = _muted(video.get("muteInfo")) if with_mutes else None
    state = "recording" if video.get("status") == "RECORDING" else "ready"
    return VodCheck(state, start_at=start_at, length_s=length, muted=muted)


def _post(gql: httpx.Client, query: str, vod_id: str) -> dict[str, Any] | None:
    try:
        r = gql.post(GQL_URL, json={"query": query, "variables": {"id": vod_id}})
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    try:
        doc = r.json()
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def _muted(info: Any) -> Muted | None:
    if info is None:
        return ()
    conn = info.get("mutedSegmentConnection") if isinstance(info, dict) else None
    if conn is None:
        return ()
    nodes = conn.get("nodes") if isinstance(conn, dict) else None
    if not isinstance(nodes, list):
        return None
    out: list[tuple[float, float]] = []
    for n in nodes:
        off = n.get("offset") if isinstance(n, dict) else None
        dur = n.get("duration") if isinstance(n, dict) else None
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (off, dur)):
            return None
        if off < 0 or dur <= 0:
            return None
        out.append((float(off), float(dur)))
    return tuple(sorted(out))


def overlaps_muted(start_s: float, end_s: float, muted: Muted) -> bool:
    return any(start_s < off + dur and end_s > off for off, dur in muted)
