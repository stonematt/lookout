"""
secrets_loader.py: The one place Lookout reads a secret.

`get_secret(name)` takes a flat secret name and looks in, in order:

1. the environment variable of that name;
2. the TOML secrets file, `~/.config/lookout/secrets.toml` (mode 600, outside
   the git checkout), read with stdlib `tomllib`.

Nothing is read until `get_secret` is called, so importing a module that needs
secrets never fails for lack of them.

The TOML file keeps the shape of the old Streamlit secrets file: the Ambient
and Healthchecks names are top-level keys, and the three Storj names map to
keys in the `[lookout_storage_options]` table. `secrets.example.toml` at the
repo root lists every name with no values.

The named Ambient accounts are the one list-shaped secret, read by
`get_ambient_accounts()`: the `AMBIENT_ACCOUNTS` env var
(`<name>:<key>,<name>:<key>`), which replaces the file's list whole, else the
file's `[[ambient_accounts]]` tables (each `name` and `api_key`), else one
account named `default` holding `AMBIENT_API_KEY`; a blank `AMBIENT_ACCOUNTS`
counts as unset. List order is the order the accounts are tried. An account
name is a short label (`ACCOUNT_NAME_PATTERN`: 1-32 letters, digits, `_`, `.`
or `-`, starting with a letter or digit), so a key can never pass for one. An
empty entry, an entry without a name or key, a name that is not a short label,
or a repeated name is an `AccountsConfigError` naming the entry by position
only, never its name or key. The site's parser (`web/server/ambient.ts`) keeps
the same rules and wording.
`AMBIENT_APPLICATION_KEY` stays one key, shared by every account.

Non-secret settings (`SETTING_NAMES`: `DEV_MODE`) come from the same sources
in the same order, through `get_setting(name, default)`. Which stations Lookout
archives is not a setting: it is the station inventory on Storj (ADR-0006).

Functions:
- get_secret(name): Return the value of one secret, or raise MissingSecretError.
- get_setting(name, default): Return one setting, or the default when unset.
- get_ambient_accounts(): The named Ambient accounts, in the order to try them,
  as `AmbientAccount`s (name and key; the key kept out of `repr`), or raise
  `AccountsConfigError`.

Example:
    from lookout.secrets_loader import get_secret
    api_key = get_secret("AMBIENT_API_KEY")
"""

import os
import re
import stat
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lookout.utils.log_util import app_logger

logger = app_logger(__name__)

DEFAULT_SECRETS_FILE = Path.home() / ".config" / "lookout" / "secrets.toml"

# Read at call time, so tests and callers can point it elsewhere.
SECRETS_FILE = DEFAULT_SECRETS_FILE

STORAGE_TABLE = "lookout_storage_options"

# Flat name -> path of keys inside the TOML file.
SECRET_PATHS: Dict[str, Tuple[str, ...]] = {
    "AMBIENT_API_KEY": ("AMBIENT_API_KEY",),
    "AMBIENT_APPLICATION_KEY": ("AMBIENT_APPLICATION_KEY",),
    "AMBIENT_ENDPOINT": ("AMBIENT_ENDPOINT",),
    "HC_PING_KEY": ("HC_PING_KEY",),
    "STORJ_ACCESS_KEY_ID": (STORAGE_TABLE, "ACCESS_KEY_ID"),
    "STORJ_SECRET_ACCESS_KEY": (STORAGE_TABLE, "SECRET_ACCESS_KEY"),
    "STORJ_ENDPOINT_URL": (STORAGE_TABLE, "ENDPOINT_URL"),
}

SECRET_NAMES: Tuple[str, ...] = tuple(SECRET_PATHS)

# Non-secret settings, read from the same sources as the secrets. Kept apart
# from SECRET_NAMES because a setting may be unset (its reader has a default).
SETTING_PATHS: Dict[str, Tuple[str, ...]] = {
    # `[environment] dev = true` in the file, or the DEV_MODE env var.
    "DEV_MODE": ("environment", "dev"),
}

SETTING_NAMES: Tuple[str, ...] = tuple(SETTING_PATHS)

# The named Ambient accounts: an env var `<name>:<key>,...`, or an array of
# tables in the file. Not in SECRET_NAMES: it is optional and list-shaped.
ACCOUNTS_ENV = "AMBIENT_ACCOUNTS"
ACCOUNTS_TABLE = "ambient_accounts"
DEFAULT_ACCOUNT = "default"
# An account name is a short label: it is printed in logs, `stations` output
# and the status document, so a key must never pass for one (an Ambient key is
# 64 characters). The site's parser uses the same pattern.
ACCOUNT_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}")
NAME_RULE = "1-32 letters, digits, _ . or -, starting with a letter or digit"


class MissingSecretError(KeyError):
    """Raised when no source holds the requested secret."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class AccountsConfigError(ValueError):
    """The named Ambient accounts are malformed; the message never holds a key."""


@dataclass(frozen=True)
class AmbientAccount:
    """
    One Ambient account: a name for output, and the API key it is read with.

    The key is left out of `repr`, so printing an account never shows it.

    :param name: The account's name, unique among the accounts.
    :param api_key: Its Ambient API key.
    """

    name: str
    api_key: str = field(repr=False)


def _lookup(source: Any, path: Tuple[str, ...]) -> Optional[str]:
    """
    Walk a key path through a mapping-like source.

    :param source: A dict parsed from the secrets file.
    :param path: Keys to follow, outermost first.
    :return: The value as a string, or None when any key is absent or empty.
    """
    node = source
    for key in path:
        try:
            node = node[key]
        except (KeyError, TypeError):
            return None
    if node is None or node == "":
        return None
    return str(node)


def _read_file(path: Path) -> Dict[str, Any]:
    """
    Parse the TOML secrets file, warning when others can read it.

    :param path: Location of the secrets file.
    :return: Parsed contents, or an empty dict when the file is absent.
    """
    if not path.is_file():
        return {}
    mode = path.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        logger.warning(f"Secrets file {path} is readable by others; chmod 600 it")
    with path.open("rb") as f:
        return tomllib.load(f)


def _resolve(name: str, path: Tuple[str, ...]) -> Optional[str]:
    """
    Look one name up in the env var, then the secrets file.

    :param name: The flat name, also the env var's name.
    :param path: Keys to follow inside the file.
    :return: The first value found, or None.
    """
    value = os.environ.get(name)
    if value:
        return value

    return _lookup(_read_file(SECRETS_FILE), path)


def get_secret(name: str) -> str:
    """
    Return one secret, from the env var, then the secrets file.

    :param name: A flat secret name from SECRET_NAMES, e.g. "AMBIENT_API_KEY".
    :return: The secret's value.
    :raises ValueError: If the name is not a known Lookout secret.
    :raises MissingSecretError: If no source holds a value for it.
    """
    if name not in SECRET_PATHS:
        raise ValueError(f"Unknown secret name {name!r}; known: {SECRET_NAMES}")

    path = SECRET_PATHS[name]
    value = _resolve(name, path)
    if value is not None:
        return value

    raise MissingSecretError(
        f"Secret {name} not found: set the {name} env var or add "
        f"{'.'.join(path)} to {SECRETS_FILE}"
    )


def get_setting(name: str, default: Optional[str] = None) -> Optional[str]:
    """
    Return one setting, from the same sources and in the same order as secrets.

    :param name: A flat setting name from SETTING_NAMES, e.g. "DEV_MODE".
    :param default: Returned when no source holds a value.
    :return: The setting's value, or `default`.
    :raises ValueError: If the name is not a known Lookout setting.
    """
    if name not in SETTING_PATHS:
        raise ValueError(f"Unknown setting name {name!r}; known: {SETTING_NAMES}")

    value = _resolve(name, SETTING_PATHS[name])
    return default if value is None else value


def _entry_label(source: str, number: int) -> str:
    """
    Name one account entry for an error, by its position only.

    An entry written key first, or all key, would otherwise echo the key, so
    neither its name nor its key is ever part of the label.

    :param source: Where the list came from (the env var or the file).
    :param number: The entry's position, from 1.
    :return: E.g. "AMBIENT_ACCOUNTS entry 2".
    """
    return f"{source} entry {number}"


def _check_accounts(
    source: str, entries: List[Tuple[str, str]]
) -> List[AmbientAccount]:
    """
    Turn `(name, key)` pairs into accounts, refusing a malformed entry.

    :param source: Where the list came from, for the error.
    :param entries: The pairs in list order, names and keys stripped.
    :return: The accounts, in the same order.
    :raises AccountsConfigError: If a name is empty, repeated or not a short
        label, or a key is missing; the message names the entry by position,
        never its name or key.
    """
    accounts: List[AmbientAccount] = []
    seen: Dict[str, int] = {}
    for number, (name, key) in enumerate(entries, start=1):
        label = _entry_label(source, number)
        if not name:
            raise AccountsConfigError(f"{label} has no name")
        if not key:
            raise AccountsConfigError(f"{label} has no key")
        if not ACCOUNT_NAME_PATTERN.fullmatch(name):
            raise AccountsConfigError(f"{label} has a name that is not {NAME_RULE}")
        if name in seen:
            raise AccountsConfigError(f"{label} repeats the name of entry {seen[name]}")
        seen[name] = number
        accounts.append(AmbientAccount(name, key))
    return accounts


def _env_accounts(value: str) -> List[AmbientAccount]:
    """
    Parse the `AMBIENT_ACCOUNTS` env var, `<name>:<key>,<name>:<key>`.

    :param value: The env var's value, not blank.
    :return: The accounts, in the order given.
    :raises AccountsConfigError: If an entry is empty, has no `:`, or is
        malformed; the message names the entry by position only.
    """
    entries = []
    for number, entry in enumerate(value.split(","), start=1):
        label = _entry_label(ACCOUNTS_ENV, number)
        if not entry.strip():
            raise AccountsConfigError(f"{label} is empty")
        if ":" not in entry:
            raise AccountsConfigError(f"{label} is not <name>:<key>")
        name, _, key = entry.partition(":")
        entries.append((name.strip(), key.strip()))
    return _check_accounts(ACCOUNTS_ENV, entries)


def _file_accounts(tables: Any) -> List[AmbientAccount]:
    """
    Read the file's `[[ambient_accounts]]` tables.

    :param tables: The parsed `ambient_accounts` value.
    :return: The accounts, in file order.
    :raises AccountsConfigError: If it is not a list of tables, or an entry
        is malformed.
    """
    source = f"{ACCOUNTS_TABLE} in {SECRETS_FILE}"
    if not isinstance(tables, list):
        raise AccountsConfigError(
            f"{ACCOUNTS_TABLE} in {SECRETS_FILE} must be [[{ACCOUNTS_TABLE}]] "
            "tables, each with name and api_key"
        )
    entries = []
    for number, table in enumerate(tables, start=1):
        if not isinstance(table, dict):
            raise AccountsConfigError(
                f"{_entry_label(source, number)} is not a table with name "
                "and api_key"
            )
        name = str(table.get("name") or "").strip()
        key = str(table.get("api_key") or "").strip()
        entries.append((name, key))
    return _check_accounts(source, entries)


def get_ambient_accounts() -> List[AmbientAccount]:
    """
    The named Ambient accounts, in the order a station's device is looked for.

    The `AMBIENT_ACCOUNTS` env var replaces the file's `[[ambient_accounts]]`
    list whole; a blank one counts as unset. With neither set, the one
    account is `default`, holding `AMBIENT_API_KEY`, so a single-key setup
    needs no change.

    :return: At least one account.
    :raises AccountsConfigError: If the list is malformed.
    :raises MissingSecretError: If no list is set and `AMBIENT_API_KEY` is
        not set either.
    """
    value = os.environ.get(ACCOUNTS_ENV, "")
    if value.strip():
        return _env_accounts(value)
    tables = _read_file(SECRETS_FILE).get(ACCOUNTS_TABLE)
    if tables:
        return _file_accounts(tables)
    return [AmbientAccount(DEFAULT_ACCOUNT, get_secret("AMBIENT_API_KEY"))]
