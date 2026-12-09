"""``chatbrain doctor``: every check's yes/no/unknown path, with every outside call made up."""

from __future__ import annotations

import pytest

from chatbrain import cli, doctor, paths
from chatbrain.doctor import Check, Probes, WindowsState

MADE_UP_KEY = "sk-fake-doctor-0000"


def good_probes(**overrides) -> Probes:
    values = dict(
        windows=lambda drive: WindowsState(bitlocker=1, task_found=True, task_result=0, task_last_run="2026-12-06T09:00:00Z"),
        file_history_config=lambda: None,
        profile=lambda: r"C:\Users\fakeprofile",
        ollama_version=lambda: "0.31.2",
        env_values=lambda name: (None, "1", None) if name == "OLLAMA_NO_CLOUD" else (None, None, None),
        gateway_key_source=lambda: "Windows Credential Manager",
        label_studio_up=lambda: True,
        disk_free_bytes=lambda drive: 120_000_000_000,
    )
    values.update(overrides)
    return Probes(**values)


@pytest.fixture
def env(tmp_path):
    return {paths.ENV_VAR: str(tmp_path / "fakedata")}


def by_name(checks: list[Check]) -> dict[str, Check]:
    return {c.name: c for c in checks}


def test_every_check_passes_on_a_good_setup(env, tmp_path):
    checks = doctor.run(env, good_probes())
    assert [c.name for c in checks] == list(doctor.LABELS)
    assert all(c.ok is True for c in checks), checks
    lines = [doctor.format_line(c) for c in checks]
    assert lines[0] == "data folder guard: yes (ok)"
    assert "expiry task's last result: yes (ok, code 0, last run 2026-12-06T09:00:00Z)" in lines
    assert "Ollama version: yes (ok, 0.31.2)" in lines
    assert "free disk space: yes (ok, 120 GB free)" in lines
    assert not (tmp_path / "fakedata").exists()  # the guard resolves the path; it creates nothing
    assert all(str(tmp_path) not in line for line in lines)


@pytest.mark.parametrize(
    "value, ok, code",
    [(1, True, "on"), (6, True, "on_locked"), (2, False, "off"), (5, False, "suspended"),
     (8, False, "waiting_for_activation"), (99, False, "unknown")],
)  # fmt: skip
def test_bitlocker_passes_only_when_protection_is_on(env, value, ok, code):
    c = by_name(doctor.run(env, good_probes(windows=lambda d: WindowsState(bitlocker=value))))["bitlocker"]
    assert (c.ok, c.code, c.value) == (ok, code, value)


def test_windows_unreadable_reads_unknown_not_yes(env):
    checks = by_name(doctor.run(env, good_probes(windows=lambda d: None)))
    assert (checks["bitlocker"].ok, checks["bitlocker"].code) == (None, "unknown")
    assert (checks["expiry_task"].ok, checks["expiry_task"].code) == (None, "unknown")


@pytest.mark.parametrize(
    "state, ok, code",
    [
        (WindowsState(bitlocker=1), False, "not_found"),
        (WindowsState(bitlocker=1, task_found=True, task_result=doctor.TASK_NEVER_RUN), False, "never_run"),
        (WindowsState(bitlocker=1, task_found=True, task_result=doctor.TASK_RUNNING), None, "running"),
        (WindowsState(bitlocker=1, task_found=True, task_result=1, task_last_run="2026-12-06T09:00:00Z"), False, "failed"),
        (WindowsState(bitlocker=1, task_found=True, task_result=None), None, "unknown"),
    ],
)  # fmt: skip
def test_the_expiry_task_says_why(env, state, ok, code):
    c = by_name(doctor.run(env, good_probes(windows=lambda d: state)))["expiry_task"]
    assert (c.ok, c.code) == (ok, code)


def test_file_history(env, tmp_path):
    folder = str(tmp_path / "fakedata")
    elsewhere = good_probes(file_history_config=lambda: "<Config/>", profile=lambda: r"Z:\fakeprofile")
    assert by_name(doctor.run(env, elsewhere))["file_history_off"].code == "not_included"
    named = good_probes(file_history_config=lambda: f"<Include>{folder}</Include>", profile=lambda: r"Z:\fakeprofile")
    c = by_name(doctor.run(env, named))["file_history_off"]
    assert (c.ok, c.code) == (False, "may_copy_data_folder")
    under = good_probes(file_history_config=lambda: "<Config/>", profile=lambda: str(tmp_path))
    assert by_name(doctor.run(env, under))["file_history_off"].ok is False
    assert folder not in doctor.format_line(c)


@pytest.mark.parametrize(
    "version, ok, code",
    [(None, False, "unreachable"), ("0.30.9", False, "too_old"), ("0.31.2-rc1", False, "too_old"),
     ("0.40.0", True, "ok"), ("not a version", False, "unreadable"), ("0.31.2 extra words", False, "unreadable")],
)  # fmt: skip
def test_ollama_version(env, version, ok, code):
    c = by_name(doctor.run(env, good_probes(ollama_version=lambda: version)))["ollama_version"]
    assert (c.ok, c.code) == (ok, code)
    assert c.version in (None, version) and (c.version is None or " " not in c.version)


@pytest.mark.parametrize(
    "values, ok",
    [((None, None, None), True), (("0", "false", ""), True), ((None, "1", None), False), ((None, None, "true"), False)],
)  # fmt: skip
def test_ollama_debug_in_any_environment_fails(env, values, ok):
    c = by_name(doctor.run(env, good_probes(env_values=lambda name: values)))["ollama_debug_unset"]
    assert c.ok is ok


@pytest.mark.parametrize(
    "values, ok, code",
    [((None, None, None), False, "not_set"), (("1", None, None), True, "set"), ((None, "TRUE", "1"), True, "set"),
     (("0", "1", None), False, "off"), ((None, None, "yes"), False, "off")],
)  # fmt: skip
def test_ollama_no_cloud_must_be_on_and_off_nowhere(env, values, ok, code):
    seen = []
    c = by_name(doctor.run(env, good_probes(env_values=lambda name: seen.append(name) or values)))["ollama_no_cloud"]
    assert (c.ok, c.code) == (ok, code)
    assert "OLLAMA_NO_CLOUD" in seen


@pytest.mark.parametrize(
    "source, ok, code",
    [(None, False, "not_set"), ("Windows Credential Manager", True, "credential_manager"),
     ("the MODELGATEWAY_API_KEY environment variable", True, "environment")],
)  # fmt: skip
def test_the_gateway_key_is_present_never_printed(env, source, ok, code):
    c = by_name(doctor.run(env, good_probes(gateway_key_source=lambda: source)))["gateway_key"]
    assert (c.ok, c.code) == (ok, code)


def test_label_studio_and_low_disk(env):
    checks = by_name(doctor.run(env, good_probes(label_studio_up=lambda: False, disk_free_bytes=lambda d: 4_250_000_000)))
    assert (checks["label_studio"].ok, checks["label_studio"].code) == (False, "unreachable")
    assert (checks["disk_free"].ok, checks["disk_free"].code, checks["disk_free"].value) == (False, "low", 4.2)


def test_an_unset_or_unsafe_data_folder_says_which_rule(tmp_path):
    checks = by_name(doctor.run({}, good_probes()))
    assert (checks["data_folder_guard"].ok, checks["data_folder_guard"].code) == (False, "not_set")
    assert checks["bitlocker"].code == checks["disk_free"].code == "no_data_drive"
    inside = str(paths.REPO_ROOT / "fakedata")
    checks = doctor.run({paths.ENV_VAR: inside}, good_probes())
    assert (checks[0].ok, checks[0].code) == (False, "inside_repo")
    assert all(inside not in doctor.format_line(c) for c in checks)
    assert doctor.run({paths.ENV_VAR: "relative\\fakedata"}, good_probes())[0].code == "not_absolute"


def test_the_cli_prints_one_line_per_check_and_exits_1_on_a_no(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("MODELGATEWAY_API_KEY", MADE_UP_KEY)
    data = tmp_path / "fakedata"
    monkeypatch.setattr(doctor, "Probes", lambda: good_probes())
    assert cli.main(["--data-dir", str(data), "doctor"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == len(doctor.LABELS) and ": no " not in out
    monkeypatch.setattr(doctor, "Probes", lambda: good_probes(label_studio_up=lambda: False))
    assert cli.main(["--data-dir", str(data), "doctor"]) == 1
    out += capsys.readouterr().out
    assert "Label Studio reachable: no (unreachable)" in out
    assert str(tmp_path) not in out and MADE_UP_KEY not in out
    assert not data.exists()


def test_the_real_probes_never_print_the_key(monkeypatch):
    # The probe asks only where the key is; it never returns the key itself.
    monkeypatch.setenv("MODELGATEWAY_API_KEY", MADE_UP_KEY)
    source = Probes().gateway_key_source()
    assert source and MADE_UP_KEY not in source
