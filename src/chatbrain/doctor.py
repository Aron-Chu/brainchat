"""``chatbrain doctor``: yes or no for every setup check (7 Dec 2026). Counts and status only.

The checks, in order (``Check.name``):

- ``data_folder_guard``: ``CHATBRAIN_DATA`` is set and passes ``paths.resolve`` (outside the
  repo, OneDrive and any git work tree). The code says which rule refused it; the path is never shown.
- ``bitlocker``: BitLocker protects the data folder's drive. Read without admin rights from the
  shell's ``System.Volume.BitLockerProtection`` value: 1 (on) and 6 (on, locked) pass. 8 is
  "waiting for activation": the drive is encrypted but its key sits in the clear, so it fails.
- ``file_history_off``: File History can't copy the data folder. It passes when File History was
  never set up (no ``Config1.xml``), or when the data folder is outside the user profile and its
  config never names it. Anything else fails, since File History would keep copies past expiry.
- ``expiry_task``: the daily ``BrainChat expire`` task (``scripts/schedule-expiry.ps1``) exists and
  its last run result is 0. The code says ``not_found``, ``never_run``, ``running`` or ``failed``.
- ``ollama_version``: Ollama answers on 127.0.0.1:11434 with ``ollama.MIN_VERSION`` or newer.
- ``ollama_no_cloud``: ``OLLAMA_NO_CLOUD`` is on (1 / true) in this process, the user environment or
  the machine environment, and off in none of them, so Ollama can't hand a prompt to its cloud models.
- ``ollama_debug_unset``: ``OLLAMA_DEBUG`` is unset (or 0 / false) in this process, the user
  environment and the machine environment. Debug logging writes prompts, and so chat, to Ollama's log.
- ``gateway_key``: a ModelGateway key is present, in the environment or Windows Credential Manager.
  The key is never read into the report: only where it is.
- ``label_studio``: Label Studio answers ``GET /health`` on 127.0.0.1:14610.
- ``disk_free``: the data folder's drive has ``DISK_MIN_FREE_GB`` or more free.

Nothing here opens the data folder: the guard only resolves its path (creating nothing), and the
other checks use that path's drive letter and ask Windows, Ollama and Label Studio about themselves.
Every probe is a field of ``Probes``, so tests replace them all.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from . import gateway, ollama, paths, providers

EXPIRY_TASK = "BrainChat expire"  # = schedule-expiry.ps1's default -TaskName
LABEL_STUDIO_HEALTH = "http://127.0.0.1:14610/health"
DISK_MIN_FREE_GB = 10.0
PROBE_TIMEOUT_S = 3.0
POWERSHELL_TIMEOUT_S = 20.0

BITLOCKER = {  # System.Volume.BitLockerProtection
    1: "on",
    2: "off",
    3: "encrypting",
    4: "decrypting",
    5: "suspended",
    6: "on_locked",
    7: "paused",
    8: "waiting_for_activation",
}
BITLOCKER_OK = frozenset({1, 6})
TASK_RUNNING, TASK_NEVER_RUN = 0x41301, 0x41303  # Task Scheduler's SCHED_S_TASK_RUNNING, SCHED_S_TASK_HAS_NOT_RUN
DEBUG_OFF = frozenset({"", "0", "false"})
NO_CLOUD_ON = frozenset({"1", "true"})

LABELS = {
    "data_folder_guard": "data folder guard",
    "bitlocker": "BitLocker on the data drive",
    "file_history_off": "File History off for the data folder",
    "expiry_task": "expiry task's last result",
    "ollama_version": "Ollama version",
    "ollama_no_cloud": "OLLAMA_NO_CLOUD set",
    "ollama_debug_unset": "OLLAMA_DEBUG unset",
    "gateway_key": "ModelGateway key present",
    "label_studio": "Label Studio reachable",
    "disk_free": "free disk space",
}

_DRIVE = re.compile(r"[A-Za-z]:")
_VERSION = re.compile(r"\d{1,4}\.\d{1,4}\.\d{1,4}(?:-[0-9A-Za-z.]{1,32})?")
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


@dataclass(frozen=True)
class Check:
    name: str  # a key of LABELS
    ok: bool | None  # None: could not be told
    code: str  # snake_case status
    value: int | float | None = None  # a number the check read: a result code, a drive's free GB
    version: str | None = None  # Ollama's version
    at: str | None = None  # a UTC time, like the expiry task's last run


@dataclass(frozen=True)
class WindowsState:
    """What one PowerShell call reports about the data folder's drive and the expiry task."""

    bitlocker: int | None = None
    task_found: bool = False
    task_result: int | None = None
    task_last_run: str | None = None


@dataclass
class Probes:
    """Every outside call ``run`` makes; tests replace them."""

    windows: Callable[[str | None], WindowsState | None] = field(default=lambda drive: _windows_state(drive))
    file_history_config: Callable[[], str | None] = field(default=lambda: _file_history_config())
    profile: Callable[[], str | None] = field(default=lambda: os.environ.get("USERPROFILE"))
    ollama_version: Callable[[], str | None] = field(default=lambda: _ollama_version())
    env_values: Callable[[str], tuple[str | None, ...]] = field(default=lambda name: _env_values(name))
    gateway_key_source: Callable[[], str | None] = field(
        default=lambda: gateway.key_source(providers.MODELGATEWAY)
    )
    label_studio_up: Callable[[], bool] = field(default=lambda: _label_studio_up())
    disk_free_bytes: Callable[[str], int | None] = field(default=lambda drive: _disk_free(drive))


def run(env: Mapping[str, str] = os.environ, probes: Probes | None = None) -> list[Check]:
    """Every check, in ``LABELS`` order."""
    p = probes or Probes()
    guard, folder = _guard(env)
    drive = _drive(folder)
    win = p.windows(drive)  # the expiry task is checked even without a data drive
    return [
        guard,
        _bitlocker(drive, win),
        _file_history(folder, p),
        _expiry_task(win),
        _ollama(p.ollama_version()),
        _ollama_no_cloud(p.env_values("OLLAMA_NO_CLOUD")),
        _ollama_debug(p.env_values("OLLAMA_DEBUG")),
        _gateway_key(p.gateway_key_source()),
        Check("label_studio", *((True, "ok") if p.label_studio_up() else (False, "unreachable"))),
        _disk(drive, p),
    ]


def format_line(c: Check) -> str:
    word = {True: "yes", False: "no", None: "unknown"}[c.ok]
    extra = [c.code]
    if c.version:
        extra.append(c.version)
    if c.value is not None and c.name == "disk_free":
        extra.append(f"{c.value:g} GB free")
    elif c.value is not None:
        extra.append(f"code {c.value}")
    if c.at:
        extra.append(f"last run {c.at}")
    return f"{LABELS[c.name]}: {word} ({', '.join(extra)})"


# --- the checks ---------------------------------------------------------------------------------------


def _guard(env: Mapping[str, str]) -> tuple[Check, str | None]:
    """The guard's verdict, and the folder the other checks use (the raw value when the guard refused)."""
    raw = (env.get(paths.ENV_VAR) or "").strip()
    try:
        folder = str(paths.resolve(env))
    except paths.UnsafeDataDir as exc:
        return Check("data_folder_guard", False, _refusal(str(exc))), (raw or None)
    return Check("data_folder_guard", True, "ok"), folder


def _refusal(message: str) -> str:
    """A code for ``paths.UnsafeDataDir``'s message, which names a path and is never shown."""
    for needle, code in (
        ("is not set", "not_set"),
        ("absolute path", "not_absolute"),
        ("space or a dot", "trailing_dot_or_space"),
        ("repo root", "repo_not_found"),
        ("is inside the chat-brain repo", "inside_repo"),
        ("holds the chat-brain repo", "holds_repo"),
        ("OneDrive", "under_onedrive"),
        ("git work tree", "inside_git_tree"),
    ):
        if needle in message:
            return code
    return "unsafe"


def _drive(folder: str | None) -> str | None:
    if not folder:
        return None
    drive = os.path.splitdrive(paths._plain(folder))[0]
    return drive.upper() if _DRIVE.fullmatch(drive) else None


def _bitlocker(drive: str | None, win: WindowsState | None) -> Check:
    if drive is None:
        return Check("bitlocker", None, "no_data_drive")
    if win is None or win.bitlocker is None:
        return Check("bitlocker", None, "unknown")
    v = win.bitlocker
    return Check("bitlocker", v in BITLOCKER_OK, BITLOCKER.get(v, "unknown"), value=v)


def _file_history(folder: str | None, p: Probes) -> Check:
    config = p.file_history_config()
    if config is None:
        return Check("file_history_off", True, "not_configured")
    if folder is None:
        return Check("file_history_off", None, "no_data_folder")
    key = os.path.normcase(paths._plain(folder)).rstrip("\\")
    profile = p.profile()
    under_profile = bool(profile) and paths._within(key, os.path.normcase(paths._plain(profile)).rstrip("\\"))
    named = key in os.path.normcase(config.replace("/", "\\"))
    if under_profile or named:
        return Check("file_history_off", False, "may_copy_data_folder")
    return Check("file_history_off", True, "not_included")


def _expiry_task(win: WindowsState | None) -> Check:
    if win is None:
        return Check("expiry_task", None, "unknown")
    if not win.task_found:
        return Check("expiry_task", False, "not_found")
    r, at = win.task_result, win.task_last_run
    if r is None:
        return Check("expiry_task", None, "unknown", at=at)
    if r == TASK_NEVER_RUN:
        return Check("expiry_task", False, "never_run", value=r)
    if r == TASK_RUNNING:
        return Check("expiry_task", None, "running", value=r, at=at)
    return Check("expiry_task", r == 0, "ok" if r == 0 else "failed", value=r, at=at)


def _ollama(version: str | None) -> Check:
    if version is None:
        return Check("ollama_version", False, "unreachable")
    parsed = ollama._parse_version(version) if _VERSION.fullmatch(version) else None
    if parsed is None:
        return Check("ollama_version", False, "unreadable")
    if parsed < (*ollama.MIN_VERSION, 1):
        return Check("ollama_version", False, "too_old", version=version)
    return Check("ollama_version", True, "ok", version=version)


def _ollama_no_cloud(values: tuple[str | None, ...]) -> Check:
    seen = [v.strip().casefold() for v in values if v is not None]
    ok = any(v in NO_CLOUD_ON for v in seen) and all(v in NO_CLOUD_ON for v in seen)
    return Check("ollama_no_cloud", ok, "set" if ok else ("off" if seen else "not_set"))


def _ollama_debug(values: tuple[str | None, ...]) -> Check:
    on = [v for v in values if v is not None and v.strip().casefold() not in DEBUG_OFF]
    return Check("ollama_debug_unset", not on, "unset" if not on else "set")


def _gateway_key(source: str | None) -> Check:
    if not source:
        return Check("gateway_key", False, "not_set")
    return Check("gateway_key", True, "credential_manager" if source == "Windows Credential Manager" else "environment")


def _disk(drive: str | None, p: Probes) -> Check:
    if drive is None:
        return Check("disk_free", None, "no_data_drive")
    free = p.disk_free_bytes(drive)
    if free is None:
        return Check("disk_free", None, "unknown")
    gb = round(free / 1e9, 1)
    return Check("disk_free", gb >= DISK_MIN_FREE_GB, "ok" if gb >= DISK_MIN_FREE_GB else "low", value=gb)


# --- the real probes ----------------------------------------------------------------------------------

_PS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$o = [ordered]@{ bitlocker = $null; task_found = $false; task_result = $null; task_last_run = $null }
if ('DRIVE' -ne '') {
  $v = (New-Object -ComObject Shell.Application).NameSpace('DRIVE\').Self.ExtendedProperty('System.Volume.BitLockerProtection')
  if ($v -is [int]) { $o.bitlocker = $v }
}
$t = Get-ScheduledTask -TaskName 'TASK' -ErrorAction SilentlyContinue
if ($t) {
  $o.task_found = $true
  $i = $t | Get-ScheduledTaskInfo
  if ($i) {
    $o.task_result = [int64]$i.LastTaskResult
    if ($i.LastRunTime -and $i.LastRunTime.Year -gt 2000) {
      $o.task_last_run = $i.LastRunTime.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
  }
}
$o | ConvertTo-Json -Compress
"""


def _windows_state(drive: str | None) -> WindowsState | None:
    """One PowerShell call (no admin rights needed); None when it fails or this isn't Windows."""
    if sys.platform != "win32" or (drive is not None and not _DRIVE.fullmatch(drive)):
        return None
    script = _PS.replace("DRIVE", drive or "").replace("TASK", EXPIRY_TASK)
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, timeout=POWERSHELL_TIMEOUT_S, check=False, stdin=subprocess.DEVNULL,
        )  # fmt: skip
        doc = json.loads(done.stdout.decode("utf-8", errors="replace").strip() or "null")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    bl, result, last = doc.get("bitlocker"), doc.get("task_result"), doc.get("task_last_run")
    return WindowsState(
        bitlocker=bl if type(bl) is int else None,
        task_found=doc.get("task_found") is True,
        task_result=result if type(result) is int else None,
        task_last_run=last if isinstance(last, str) and _STAMP.fullmatch(last) else None,
    )


def _file_history_config() -> str | None:
    """File History's settings file, or None when File History was never set up."""
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        return None
    path = Path(base) / "Microsoft" / "Windows" / "FileHistory" / "Configuration" / "Config1.xml"
    try:
        return path.read_bytes().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return None
    except OSError:
        return ""  # there, but unreadable: treat as set up


def _ollama_version() -> str | None:
    try:
        with ollama.make_client() as client:
            r = client.get("/api/version", timeout=PROBE_TIMEOUT_S)
        doc = r.json() if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None
    v = doc.get("version") if isinstance(doc, dict) else None
    return v.strip() if isinstance(v, str) else None


def _env_values(name: str) -> tuple[str | None, ...]:
    """``name`` in this process, the user environment and the machine environment."""
    values: list[str | None] = [os.environ.get(name)]
    try:
        import winreg
    except ImportError:
        return tuple(values)
    for hive, sub in (
        (winreg.HKEY_CURRENT_USER, r"Environment"),
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
    ):
        try:
            with winreg.OpenKey(hive, sub) as key:
                value, _ = winreg.QueryValueEx(key, name)
            values.append(str(value))
        except OSError:
            values.append(None)
    return tuple(values)


def _label_studio_up() -> bool:
    try:
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=PROBE_TIMEOUT_S) as client:
            return client.get(LABEL_STUDIO_HEALTH).status_code == 200
    except httpx.HTTPError:
        return False


def _disk_free(drive: str) -> int | None:
    try:
        return shutil.disk_usage(drive + "\\").free
    except OSError:
        return None
