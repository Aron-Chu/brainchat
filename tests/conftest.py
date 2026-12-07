"""Shared test setup."""

import pytest

from chatbrain import keystore, paths


@pytest.fixture(autouse=True)
def _no_real_data_folder(monkeypatch):
    # No test may reach the real data folder, whatever the shell sets: a test that needs
    # CHATBRAIN_DATA sets it to a folder under its own tmp_path.
    monkeypatch.delenv(paths.ENV_VAR, raising=False)


@pytest.fixture(autouse=True)
def _no_stored_gateway_key(monkeypatch):
    # No test may pick up the owner's real ModelGateway key from Windows Credential Manager: a test
    # that needs a key passes a made-up one, or sets MODELGATEWAY_API_KEY to one.
    monkeypatch.setattr(keystore, "read", lambda target: None)


TEST_TARGET = "chatbrain-test/"  # the only Credential Manager names a test may reach for real
SIGNIN_ENV = (
    "CHATBRAIN_ACCOUNTS",
    "CHATBRAIN_TWITCH_CLIENT_ID",
    "CHATBRAIN_KICK_CLIENT_ID",
    "CHATBRAIN_KICK_BROKER_URL",
    "CHATBRAIN_STREAMPULSE_API",
    "CHATBRAIN_STREAMPULSE_SITE",
    "CHATBRAIN_REPLAYFORGE_API",
)


@pytest.fixture(autouse=True)
def _no_real_signins(monkeypatch):
    # Sign-ins are off in every test unless it turns them on, and no test reads, writes or removes
    # the owner's real sign-in tokens or Kick secret: only throwaway ``chatbrain-test/`` names pass.
    for name in SIGNIN_ENV:
        monkeypatch.delenv(name, raising=False)
    real_read, real_write, real_delete = keystore.read_secret, keystore.write_secret, keystore.delete_secret

    def read_secret(target, *, encoding="utf-16-le"):
        return real_read(target, encoding=encoding) if target.startswith(TEST_TARGET) else None

    def write_secret(target, text, comment, *, encoding="utf-16-le"):
        if not target.startswith(TEST_TARGET):
            raise OSError("tests never write a real Credential Manager entry")
        real_write(target, text, comment, encoding=encoding)

    def delete_secret(target):
        return real_delete(target) if target.startswith(TEST_TARGET) else False

    monkeypatch.setattr(keystore, "read_secret", read_secret)
    monkeypatch.setattr(keystore, "write_secret", write_secret)
    monkeypatch.setattr(keystore, "delete_secret", delete_secret)
