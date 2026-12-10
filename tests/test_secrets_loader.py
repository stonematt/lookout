"""
Tests for lookout.secrets_loader: the one door every secret read goes through.

The loader looks in env vars, then the TOML secrets file. These tests drive it through `get_secret` only.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from lookout import secrets_loader
from lookout.secrets_loader import MissingSecretError, get_secret, get_setting

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_file(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o600)
    return path


def test_env_var_is_read(no_secrets, monkeypatch):
    monkeypatch.setenv("AMBIENT_API_KEY", "from-env")
    assert get_secret("AMBIENT_API_KEY") == "from-env"


def test_top_level_name_read_from_file(no_secrets, monkeypatch):
    path = _write_file(
        no_secrets / "secrets.toml",
        'AMBIENT_API_KEY = "from-file"\nHC_PING_KEY = "ping"\n',
    )
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    assert get_secret("AMBIENT_API_KEY") == "from-file"
    assert get_secret("HC_PING_KEY") == "ping"


def test_storj_names_map_to_storage_options_table(no_secrets, monkeypatch):
    path = _write_file(
        no_secrets / "secrets.toml",
        "[lookout_storage_options]\n"
        'ACCESS_KEY_ID = "akid"\n'
        'SECRET_ACCESS_KEY = "sak"\n'
        'ENDPOINT_URL = "https://gateway.example"\n',
    )
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    assert get_secret("STORJ_ACCESS_KEY_ID") == "akid"
    assert get_secret("STORJ_SECRET_ACCESS_KEY") == "sak"
    assert get_secret("STORJ_ENDPOINT_URL") == "https://gateway.example"


def test_env_var_beats_file(no_secrets, monkeypatch):
    path = _write_file(no_secrets / "secrets.toml", 'AMBIENT_API_KEY = "file"\n')
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    monkeypatch.setenv("AMBIENT_API_KEY", "env")
    assert get_secret("AMBIENT_API_KEY") == "env"


def test_file_is_read_at_call_time_not_cached(no_secrets, monkeypatch):
    path = _write_file(no_secrets / "secrets.toml", 'AMBIENT_API_KEY = "one"\n')
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    assert get_secret("AMBIENT_API_KEY") == "one"
    _write_file(path, 'AMBIENT_API_KEY = "two"\n')
    assert get_secret("AMBIENT_API_KEY") == "two"


def test_streamlit_secrets_are_not_read(no_secrets, monkeypatch):
    # Streamlit retired (#86): a loaded `st.secrets` is no longer a source.
    fake_st = types.ModuleType("streamlit")
    fake_st.secrets = {"AMBIENT_ENDPOINT": "https://st.example"}
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    with pytest.raises(MissingSecretError):
        get_secret("AMBIENT_ENDPOINT")


def test_missing_secret_names_the_secret_and_the_file(no_secrets):
    with pytest.raises(MissingSecretError) as exc:
        get_secret("HC_PING_KEY")
    message = str(exc.value)
    assert "HC_PING_KEY" in message
    assert "absent.toml" in message


def test_missing_secret_is_a_key_error(no_secrets):
    with pytest.raises(KeyError):
        get_secret("AMBIENT_API_KEY")


def test_unknown_name_is_rejected(no_secrets, monkeypatch):
    monkeypatch.setenv("NOT_A_LOOKOUT_SECRET", "x")
    with pytest.raises(ValueError):
        get_secret("NOT_A_LOOKOUT_SECRET")


def test_loose_file_permissions_log_a_warning(no_secrets, monkeypatch, caplog):
    path = no_secrets / "secrets.toml"
    path.write_text('AMBIENT_API_KEY = "file"\n')
    path.chmod(0o644)
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    caplog.set_level("WARNING")
    assert get_secret("AMBIENT_API_KEY") == "file"
    assert "chmod 600" in caplog.text


def test_loader_does_not_import_streamlit():
    code = (
        "import sys; from lookout.secrets_loader import get_secret; "
        "assert 'streamlit' not in sys.modules, 'streamlit imported'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_example_file_lists_every_name_with_no_values():
    import tomllib

    example = tomllib.loads((REPO_ROOT / "secrets.example.toml").read_text())
    storage = example.pop("lookout_storage_options")
    assert storage == {
        "ACCESS_KEY_ID": "",
        "SECRET_ACCESS_KEY": "",
        "ENDPOINT_URL": "",
    }
    assert example == {
        "AMBIENT_API_KEY": "",
        "AMBIENT_APPLICATION_KEY": "",
        "AMBIENT_ENDPOINT": "",
        "HC_PING_KEY": "",
    }


def test_secret_names_are_the_spec_names():
    assert set(secrets_loader.SECRET_NAMES) == {
        "AMBIENT_API_KEY",
        "AMBIENT_APPLICATION_KEY",
        "AMBIENT_ENDPOINT",
        "HC_PING_KEY",
        "STORJ_ACCESS_KEY_ID",
        "STORJ_SECRET_ACCESS_KEY",
        "STORJ_ENDPOINT_URL",
    }


def test_default_file_is_under_user_config():
    assert secrets_loader.DEFAULT_SECRETS_FILE == (
        Path(os.path.expanduser("~")) / ".config" / "lookout" / "secrets.toml"
    )


# ---------- settings: same sources, but optional ----------


def test_setting_falls_back_to_its_default_when_unset(no_secrets, monkeypatch):
    monkeypatch.delenv("DEV_MODE", raising=False)
    assert get_setting("DEV_MODE") is None
    assert get_setting("DEV_MODE", "fallback") == "fallback"


def test_setting_read_from_env_then_file(no_secrets, monkeypatch):
    monkeypatch.delenv("DEV_MODE", raising=False)
    path = _write_file(no_secrets / "secrets.toml", "[environment]\ndev = false\n")
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    assert get_setting("DEV_MODE", "fallback") == "False"
    monkeypatch.setenv("DEV_MODE", "true")
    assert get_setting("DEV_MODE", "fallback") == "true"


def test_unknown_setting_name_is_rejected():
    with pytest.raises(ValueError):
        get_setting("STATION_NAME")


def test_the_station_pin_is_not_a_setting():
    # Which stations Lookout archives is the station inventory (#271).
    with pytest.raises(ValueError):
        get_setting("STATION_MAC")


def test_dev_mode_setting_reads_the_files_environment_table(no_secrets, monkeypatch):
    monkeypatch.delenv("DEV_MODE", raising=False)
    path = _write_file(no_secrets / "secrets.toml", "[environment]\ndev = true\n")
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    assert get_setting("DEV_MODE") == "True"


def test_settings_are_not_secret_names():
    assert secrets_loader.SETTING_NAMES == ("DEV_MODE",)
    assert not set(secrets_loader.SETTING_NAMES) & set(secrets_loader.SECRET_NAMES)


# ---------- named Ambient accounts (#748) ----------

KEY_A = "named-account-key-aaaa"
KEY_B = "named-account-key-bbbb"

ACCOUNTS_FILE = (
    'AMBIENT_API_KEY = "single-key"\n'
    "[[ambient_accounts]]\n"
    'name = "matt"\n'
    f'api_key = "{KEY_A}"\n'
    "[[ambient_accounts]]\n"
    'name = "kurt"\n'
    f'api_key = "{KEY_B}"\n'
)


def _accounts() -> list:
    return [(a.name, a.api_key) for a in secrets_loader.get_ambient_accounts()]


def test_no_accounts_is_one_default_account_holding_the_api_key(
    no_secrets, monkeypatch
):
    monkeypatch.setenv("AMBIENT_API_KEY", "single-key")
    assert _accounts() == [("default", "single-key")]


def test_no_accounts_and_no_api_key_is_a_missing_secret(no_secrets):
    with pytest.raises(MissingSecretError, match="AMBIENT_API_KEY"):
        secrets_loader.get_ambient_accounts()


def test_the_files_accounts_load_in_list_order(no_secrets, monkeypatch):
    path = _write_file(no_secrets / "secrets.toml", ACCOUNTS_FILE)
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    assert _accounts() == [("matt", KEY_A), ("kurt", KEY_B)]


def test_the_env_var_loads_in_list_order(no_secrets, monkeypatch):
    monkeypatch.setenv("AMBIENT_ACCOUNTS", f"kurt:{KEY_B}, matt:{KEY_A}")
    assert _accounts() == [("kurt", KEY_B), ("matt", KEY_A)]


def test_the_env_var_replaces_the_files_list_whole(no_secrets, monkeypatch):
    path = _write_file(no_secrets / "secrets.toml", ACCOUNTS_FILE)
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    monkeypatch.setenv("AMBIENT_ACCOUNTS", "solo:env-key")
    assert _accounts() == [("solo", "env-key")]


def test_an_accounts_repr_never_shows_its_key(no_secrets, monkeypatch):
    monkeypatch.setenv("AMBIENT_ACCOUNTS", f"matt:{KEY_A}")
    (account,) = secrets_loader.get_ambient_accounts()
    assert KEY_A not in repr(account) and KEY_A not in str(account)


# A real Ambient key: 64 hex characters, too long to pass for an account name.
REAL_KEY = "0123456789abcdef" * 4


@pytest.mark.parametrize(
    "value, named",
    [
        (f"matt:{KEY_A},matt:{KEY_B}", "entry 2 repeats the name of entry 1"),
        (f"matt:{KEY_A},:{KEY_B}", "entry 2 has no name"),
        (f"matt:{KEY_A},kurt", "entry 2 is not <name>:<key>"),
        (f"matt:{KEY_A},kurt:", "entry 2 has no key"),
        (f"matt:{KEY_A},", "entry 2 is empty"),
        (f"matt:{KEY_A},,kurt:{KEY_B}", "entry 2 is empty"),
        # Key-shaped entries: the key must never reach the message.
        (f"matt:{KEY_A},{KEY_B}", "entry 2 is not <name>:<key>"),
        (f"matt:{KEY_A},{KEY_B}:", "entry 2 has no key"),
        (f"matt:{KEY_A},{REAL_KEY}:matt2", "entry 2 has a name that is not"),
        (f"{REAL_KEY}:{KEY_A}", "entry 1 has a name that is not"),
        (f"matt:{KEY_A},kurt bird:{KEY_B}", "entry 2 has a name that is not"),
        (f"matt:{KEY_A},-kurt:{KEY_B}", "entry 2 has a name that is not"),
    ],
)
def test_a_malformed_env_entry_is_named_by_position_never_its_key(
    no_secrets, monkeypatch, value, named
):
    monkeypatch.setenv("AMBIENT_ACCOUNTS", value)
    with pytest.raises(secrets_loader.AccountsConfigError) as exc:
        secrets_loader.get_ambient_accounts()
    message = str(exc.value)
    assert f"AMBIENT_ACCOUNTS {named}" in message
    for secret in (KEY_A, KEY_B, REAL_KEY):
        assert secret not in message


@pytest.mark.parametrize("value", ["", "   ", " \t "])
def test_a_blank_env_var_is_unset_and_falls_back_to_the_api_key(
    no_secrets, monkeypatch, value
):
    monkeypatch.setenv("AMBIENT_ACCOUNTS", value)
    monkeypatch.setenv("AMBIENT_API_KEY", "single-key")
    assert _accounts() == [("default", "single-key")]


@pytest.mark.parametrize(
    "name",
    ["matt", "sisutl", "kestrel", "a", "K2.west_1-b", "x" * 32],
)
def test_a_short_label_is_an_account_name(no_secrets, monkeypatch, name):
    monkeypatch.setenv("AMBIENT_ACCOUNTS", f"{name}:{KEY_A}")
    assert _accounts() == [(name, KEY_A)]


@pytest.mark.parametrize("name", ["x" * 33, "_matt", ".matt", "matt!", "mätt"])
def test_a_name_that_is_not_a_short_label_is_refused(no_secrets, monkeypatch, name):
    monkeypatch.setenv("AMBIENT_ACCOUNTS", f"{name}:{KEY_A}")
    with pytest.raises(secrets_loader.AccountsConfigError) as exc:
        secrets_loader.get_ambient_accounts()
    assert "AMBIENT_ACCOUNTS entry 1 has a name that is not" in str(exc.value)
    assert name not in str(exc.value)


@pytest.mark.parametrize(
    "tables, named",
    [
        (
            f'name = "matt"\napi_key = "{KEY_A}"\n'
            f'[[ambient_accounts]]\nname = "matt"\napi_key = "{KEY_B}"\n',
            "entry 2 repeats the name of entry 1",
        ),
        (
            f'name = "matt"\napi_key = "{KEY_A}"\n'
            f'[[ambient_accounts]]\nname = ""\napi_key = "{KEY_B}"\n',
            "entry 2 has no name",
        ),
        (
            f'name = "matt"\napi_key = "{KEY_A}"\n'
            '[[ambient_accounts]]\nname = "kurt"\n',
            "entry 2 has no key",
        ),
        (
            f'name = "matt"\napi_key = "{KEY_A}"\n'
            f'[[ambient_accounts]]\nname = "{REAL_KEY}"\napi_key = "matt2"\n',
            "entry 2 has a name that is not",
        ),
    ],
)
def test_a_malformed_file_entry_is_named_by_position_never_its_key(
    no_secrets, monkeypatch, tables, named
):
    path = _write_file(no_secrets / "secrets.toml", "[[ambient_accounts]]\n" + tables)
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    with pytest.raises(secrets_loader.AccountsConfigError) as exc:
        secrets_loader.get_ambient_accounts()
    message = str(exc.value)
    assert named in message and "ambient_accounts" in message
    for secret in (KEY_A, KEY_B, REAL_KEY):
        assert secret not in message


def test_accounts_that_are_not_tables_are_a_configuration_error(
    no_secrets, monkeypatch
):
    path = _write_file(no_secrets / "secrets.toml", f'ambient_accounts = "{KEY_A}"\n')
    monkeypatch.setattr(secrets_loader, "SECRETS_FILE", path)
    with pytest.raises(secrets_loader.AccountsConfigError) as exc:
        secrets_loader.get_ambient_accounts()
    assert KEY_A not in str(exc.value)


def test_the_example_file_shows_both_account_forms():
    import tomllib

    text = (REPO_ROOT / "secrets.example.toml").read_text()
    assert "AMBIENT_ACCOUNTS=" in text
    # The commented-out tables parse, uncommented, to named accounts.
    block = [
        line.removeprefix("# ")
        for line in text.splitlines()
        if line.startswith("# [[ambient_accounts]]")
        or line.startswith("# name = ")
        or line.startswith("# api_key = ")
    ]
    tables = tomllib.loads("\n".join(block))["ambient_accounts"]
    assert [sorted(t) for t in tables] == [["api_key", "name"]] * len(tables)
    assert len(tables) >= 2
