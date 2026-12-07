"""Each hosted model provider's key, kept in Windows Credential Manager (5 Dec 2026).

``chatbrain key set [--provider NAME]`` stores one, typed in hidden, under that provider's own entry
(``providers.Provider.key_target``; ModelGateway's is ``chatbrain/modelgateway``). The page and
BrainChat's own commands read it in their own process. It never sits in a file, the repo or the data
folder, and it goes into one place only: the Authorization header of a request to that provider's
allowed hosts (``gateway.make_client``). No prompt, tool result, log line or page ever holds it, so
nothing typed in chat or asked on the page can make a model repeat it: the model never sees it.

Credential Manager keeps it encrypted for this Windows user on this PC (not roaming). Any program
running as this user can still read it, as with an environment variable.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

_GENERIC = 1  # CRED_TYPE_GENERIC
_LOCAL_MACHINE = 2  # CRED_PERSIST_LOCAL_MACHINE: this user, this PC, across sign-ins; never roams
_NOT_FOUND = 1168  # ERROR_NOT_FOUND
KEY_MAX = 512


class _FileTime(ctypes.Structure):
    _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]


class _Credential(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", _FileTime),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


def _advapi():
    if sys.platform != "win32":
        raise OSError("Windows Credential Manager is only on Windows")
    lib = ctypes.WinDLL("advapi32", use_last_error=True)
    lib.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.POINTER(_Credential))]
    lib.CredReadW.restype = wintypes.BOOL
    lib.CredWriteW.argtypes = [ctypes.POINTER(_Credential), wintypes.DWORD]
    lib.CredWriteW.restype = wintypes.BOOL
    lib.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    lib.CredDeleteW.restype = wintypes.BOOL
    lib.CredFree.argtypes = [ctypes.c_void_p]
    lib.CredFree.restype = None
    return lib


BLOB_MAX = 2560  # CRED_MAX_CREDENTIAL_BLOB_SIZE, in bytes


def read_secret(target: str, *, encoding: str = "utf-16-le") -> str | None:
    """The text stored under ``target``, or None when there is none (or this isn't Windows)."""
    try:
        lib = _advapi()
    except OSError:
        return None
    found = ctypes.POINTER(_Credential)()
    if not lib.CredReadW(target, _GENERIC, 0, ctypes.byref(found)):
        return None
    try:
        c = found.contents
        raw = ctypes.string_at(c.CredentialBlob, c.CredentialBlobSize) if c.CredentialBlobSize else b""
    finally:
        lib.CredFree(found)
    text = raw.decode(encoding, errors="ignore").strip()
    return text or None


def write_secret(target: str, text: str, comment: str, *, encoding: str = "utf-16-le") -> None:
    """Store ``text`` under ``target``, replacing what was there. OSError on failure or when too long."""
    blob = text.encode(encoding)
    if not blob or len(blob) > BLOB_MAX:
        raise OSError(f"Windows Credential Manager holds 1-{BLOB_MAX} bytes per entry")
    lib = _advapi()
    buf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
    cred = _Credential(
        Type=_GENERIC,
        TargetName=target,
        Comment=comment,
        CredentialBlobSize=len(blob),
        CredentialBlob=ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)),
        Persist=_LOCAL_MACHINE,
        UserName="chatbrain",
    )
    if not lib.CredWriteW(ctypes.byref(cred), 0):
        raise OSError(ctypes.get_last_error(), "Windows Credential Manager refused to store the entry")


def delete_secret(target: str) -> bool:
    """Remove what is stored under ``target``. False when there was nothing."""
    lib = _advapi()
    if lib.CredDeleteW(target, _GENERIC, 0):
        return True
    err = ctypes.get_last_error()
    if err == _NOT_FOUND:
        return False
    raise OSError(err, "Windows Credential Manager refused to remove the entry")


def read(target: str) -> str | None:
    """The key stored under ``target``, or None when there is none (or this isn't Windows)."""
    return read_secret(target)


def valid(key: str) -> bool:
    return 0 < len(key) <= KEY_MAX and not any(ch.isspace() for ch in key) and key.isprintable()


def write(target: str, key: str, label: str) -> None:
    """Store ``key`` under ``target``, replacing any stored one. ``label`` names the provider in the
    entry's comment. Raises ValueError for a blank or odd key, OSError on failure."""
    key = key.strip()
    if not valid(key):
        raise ValueError("the key must be 1-512 printable characters with no spaces")
    write_secret(target, key, f"BrainChat: {label} API key")


def delete(target: str) -> bool:
    """Remove the key stored under ``target``. False when there was none."""
    return delete_secret(target)
