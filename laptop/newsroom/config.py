"""Read and check the TOML config. The YouTube key is never in here: it comes from the env."""

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROLES = ("creator", "clips")
LOGIN_RE = re.compile(r"^[a-z0-9_]{1,25}$")
HANDLE_RE = re.compile(r"^@[A-Za-z0-9._-]{3,30}$")
CHANNEL_ID_RE = re.compile(r"^UC[A-Za-z0-9_-]{22}$")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Channel:
    streamer: str
    youtube: tuple[str, ...]
    role: str


@dataclass(frozen=True)
class Config:
    api_base: str
    user_agent: str
    store: Path
    out_dir: Path
    youtube_daily_unit_cap: int
    youtube_poll_minutes: int
    moments_poll_minutes: int
    channels: tuple[Channel, ...]

    @property
    def streamers(self) -> set[str]:
        return {c.streamer for c in self.channels}


def _int(data, name, default, low, high):
    value = data.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ConfigError(f"{name} must be a whole number from {low} to {high}")
    return value


def load(path) -> Config:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    if any("key" in name.lower() for name in data):
        raise ConfigError("API keys go in the env file (YOUTUBE_API_KEY), never in the config")
    api_base = str(data.get("api_base", "https://api.streampulse.stream")).rstrip("/")
    if not api_base.startswith("https://"):
        raise ConfigError("api_base must start with https://")
    user_agent = str(data.get("user_agent", "streampulse-newsroom/0.1")).strip()
    if not user_agent:
        raise ConfigError("user_agent must not be empty")
    channels = []
    for i, raw in enumerate(data.get("channel", [])):
        streamer = str(raw.get("streamer", "")).strip().lower()
        if not LOGIN_RE.match(streamer):
            raise ConfigError(f"channel {i + 1}: streamer must be a Twitch login")
        role = raw.get("role", "creator")
        if role not in ROLES:
            raise ConfigError(f"channel {i + 1}: role must be creator or clips")
        youtube = tuple(str(e).strip() for e in raw.get("youtube", []))
        for entry in youtube:
            if not (HANDLE_RE.match(entry) or CHANNEL_ID_RE.match(entry)):
                raise ConfigError(f"channel {i + 1}: {entry!r} is not a YouTube channel ID or @handle")
        channels.append(Channel(streamer, youtube, role))
    return Config(
        api_base=api_base,
        user_agent=user_agent,
        store=Path(os.path.expanduser(str(data.get("store", "~/.local/share/streampulse-newsroom/stories.sqlite")))),
        out_dir=Path(os.path.expanduser(str(data.get("out_dir", "~/.local/share/streampulse-newsroom/out")))),
        youtube_daily_unit_cap=_int(data, "youtube_daily_unit_cap", 6000, 1, 10000),
        youtube_poll_minutes=_int(data, "youtube_poll_minutes", 60, 5, 1440),
        moments_poll_minutes=_int(data, "moments_poll_minutes", 5, 1, 1440),
        channels=tuple(channels),
    )
