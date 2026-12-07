"""The ModelGateway key in Windows Credential Manager: `chatbrain key` and where the page finds it.

Each hosted provider's own key is covered in ``test_providers.py``."""

from __future__ import annotations

import sys
import uuid

import pytest

from chatbrain import cli, gateway, keystore
from chatbrain.keystore import read as real_read  # conftest swaps keystore.read out for every test

MADE_UP = "sk-made-up-key-0123456789"


def test_env_key_wins_then_the_stored_key_then_none(monkeypatch):
    monkeypatch.delenv("MODELGATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_GATEWAY_API_KEY", raising=False)
    assert gateway.api_key() is None and gateway.key_source() is None
    monkeypatch.setattr(keystore, "read", lambda target: MADE_UP if target == "chatbrain/modelgateway" else None)
    assert gateway.api_key() == MADE_UP and gateway.key_source() == "Windows Credential Manager"
    monkeypatch.setenv("MODELGATEWAY_API_KEY", "  sk-from-env  ")
    assert gateway.api_key() == "sk-from-env"
    assert gateway.key_source() == "the MODELGATEWAY_API_KEY environment variable"


def test_key_set_stores_what_was_typed_and_never_prints_it(monkeypatch, capsys):
    monkeypatch.delenv("MODELGATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_GATEWAY_API_KEY", raising=False)
    stored: list[str] = []
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: MADE_UP)
    monkeypatch.setattr(keystore, "write", lambda target, key, label: stored.append(key))
    assert cli.main(["key", "set"]) == 0
    assert stored == [MADE_UP]
    monkeypatch.setattr(keystore, "read", lambda target: stored[-1])
    assert cli.main(["key", "status"]) == 0
    out = capsys.readouterr().out
    assert "stored in Windows Credential Manager" in out and "from Windows Credential Manager" in out
    assert MADE_UP not in out


def test_key_set_refuses_a_blank_or_spaced_key_and_status_says_how_to_set_one(monkeypatch, capsys):
    monkeypatch.delenv("MODELGATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_GATEWAY_API_KEY", raising=False)
    for typed in ("", "   ", "sk two parts"):
        monkeypatch.setattr(cli.getpass, "getpass", lambda prompt, t=typed: t)
        assert cli.main(["key", "set"]) == 1
    assert cli.main(["key", "status"]) == 0
    out = capsys.readouterr().out
    assert out.count("key: the key must be 1-512 printable characters with no spaces") == 3
    assert "not set. Run: uv run chatbrain key set" in out and "sk two parts" not in out


def test_key_clear_says_whether_one_was_stored(monkeypatch, capsys):
    monkeypatch.delenv("MODELGATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_GATEWAY_API_KEY", raising=False)
    gone = iter([True, False])
    monkeypatch.setattr(keystore, "delete", lambda target: next(gone))
    assert cli.main(["key", "clear"]) == 0 and cli.main(["key", "clear"]) == 0
    out = capsys.readouterr().out
    assert "removed from Windows Credential Manager" in out and "none stored" in out


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Credential Manager")
def test_credential_manager_round_trip_under_a_throwaway_name(monkeypatch):
    # the real Windows calls, under a made-up target name that is removed again: never the owner's key
    target = f"chatbrain-test/{uuid.uuid4().hex}"
    try:
        assert real_read(target) is None
        keystore.write(target, f"  {MADE_UP}  ", "ModelGateway")
        assert real_read(target) == MADE_UP
        keystore.write(target, MADE_UP + "-2", "ModelGateway")  # replaces
        assert real_read(target) == MADE_UP + "-2"
        assert keystore.delete(target) is True
        assert real_read(target) is None and keystore.delete(target) is False
    finally:
        try:
            keystore.delete(target)
        except OSError:
            pass
