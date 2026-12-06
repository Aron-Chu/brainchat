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
    monkeypatch.setattr(keystore, "read", lambda: None)
