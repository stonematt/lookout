"""
test_ambient_accounts.py: the Ambient client across named accounts (#748).

The client's entry points (`scan_devices`, `locate_station`,
`get_station_device`, the history fetchers) run against the fake Ambient,
which answers by API key: account `matt` lists the fixture station and
account `kurt` a second one. No test reads a real secret, and none lets an
API key reach an error, a log line or stdout.
"""

import logging
from typing import Dict, List, Tuple

import pytest

from lookout.api import ambient_client
from lookout.api.ambient_client import StationNotFoundError
from tests.fixtures.ambient import AmbientReplay, devices_body, load_devices
from tests.fixtures.archive import FAKE_MAC

OTHER_MAC = "AA:BB:CC:DD:EE:FF"
MATT_KEY = "fake-key-for-account-matt"
KURT_KEY = "fake-key-for-account-kurt"
APP_KEY = "test-ambient-application-key"


def _devices() -> Dict[str, Dict]:
    """The fixture station and a second one, by MAC."""
    (fixture,) = load_devices()
    (other,) = devices_body(fixture["lastData"])
    other["macAddress"] = OTHER_MAC
    other["info"] = {"name": "Kurt Station"}
    return {FAKE_MAC: fixture, OTHER_MAC: other}


@pytest.fixture
def accounts(ambient_replay: AmbientReplay, monkeypatch) -> AmbientReplay:
    """
    Two named accounts on the fake Ambient: `matt` then `kurt`.

    :return: The fake; its `accounts` maps each key to its device list.
    """
    monkeypatch.setenv("AMBIENT_ACCOUNTS", f"matt:{MATT_KEY},kurt:{KURT_KEY}")
    devices = _devices()
    ambient_replay.accounts = {
        MATT_KEY: [devices[FAKE_MAC]],
        KURT_KEY: [devices[OTHER_MAC]],
    }
    ambient_replay.histories[OTHER_MAC] = ambient_replay.history
    return ambient_replay


def _keys(replay: AmbientReplay, path: str) -> List[str]:
    """
    The API key each request to one path carried, in order.

    :param replay: The fake Ambient.
    :param path: E.g. `/devices` or `/devices/<mac>`.
    :return: The `apiKey` params.
    """
    return [params["apiKey"] for p, params in replay.calls if p == path]


@pytest.fixture
def no_key_anywhere(capsys, caplog):
    """After the test, check no key reached stdout, stderr or the log."""
    caplog.set_level(logging.DEBUG)
    yield
    captured = capsys.readouterr()
    for key in (MATT_KEY, KURT_KEY, APP_KEY):
        assert key not in captured.out + captured.err + caplog.text


def test_scan_tags_each_device_with_its_account(accounts, no_key_anywhere):
    scan = ambient_client.scan_devices()

    assert scan.accounts == ("matt", "kurt")
    assert [(d.account, d.device["macAddress"]) for d in scan.devices] == [
        ("matt", FAKE_MAC),
        ("kurt", OTHER_MAC),
    ]
    assert scan.failed == {}
    assert _keys(accounts, "/devices") == [MATT_KEY, KURT_KEY]


def test_scan_reports_a_failed_account_apart_without_its_key(accounts, no_key_anywhere):
    accounts.failing.add(MATT_KEY)

    scan = ambient_client.scan_devices()

    assert [d.account for d in scan.devices] == ["kurt"]
    assert list(scan.failed) == ["matt"]
    assert "401" in scan.failed["matt"]
    assert MATT_KEY not in scan.failed["matt"]


def test_a_scans_locate_takes_the_first_account_to_list_the_mac(accounts):
    devices = _devices()
    accounts.accounts[KURT_KEY].append(devices[FAKE_MAC])

    scan = ambient_client.scan_devices()

    assert scan.locate(FAKE_MAC.lower()).account == "matt"
    assert scan.macs() == [FAKE_MAC, OTHER_MAC]


def test_get_station_device_finds_a_station_on_the_second_account(
    accounts, no_key_anywhere
):
    device = ambient_client.get_station_device(OTHER_MAC)

    assert device["macAddress"] == OTHER_MAC
    assert ambient_client.locate_station(OTHER_MAC).account == "kurt"


def test_a_located_stations_history_uses_its_accounts_key(accounts):
    ambient_client.get_station_device(OTHER_MAC)
    devices_calls = len(_keys(accounts, "/devices"))

    page = ambient_client.get_device_history_raw(OTHER_MAC, limit=5, strict=True)

    assert len(page) == 5
    assert _keys(accounts, f"/devices/{OTHER_MAC}") == [KURT_KEY]
    # The account was remembered, so the fetch asked no device list again.
    assert len(_keys(accounts, "/devices")) == devices_calls


def test_a_history_fetch_for_a_station_not_yet_found_looks_it_up(accounts):
    page = ambient_client.get_device_history_raw(OTHER_MAC, limit=5, strict=True)

    assert len(page) == 5
    assert _keys(accounts, f"/devices/{OTHER_MAC}") == [KURT_KEY]


def test_a_station_two_accounts_list_uses_the_first_with_no_error(accounts, caplog):
    devices = _devices()
    accounts.accounts[MATT_KEY].append(devices[OTHER_MAC])
    caplog.set_level(logging.DEBUG)

    assert ambient_client.locate_station(OTHER_MAC).account == "matt"
    ambient_client.get_device_history_raw(OTHER_MAC, limit=5, strict=True)

    assert _keys(accounts, f"/devices/{OTHER_MAC}") == [MATT_KEY]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_failed_first_account_passes_to_the_next(accounts, no_key_anywhere):
    accounts.failing.add(MATT_KEY)

    found = ambient_client.locate_station(OTHER_MAC)

    assert found.account == "kurt"


def test_a_failed_account_passed_over_is_logged_by_name_never_its_key(accounts, caplog):
    accounts.failing.add(MATT_KEY)
    caplog.set_level(logging.DEBUG)

    assert ambient_client.locate_station(OTHER_MAC).account == "kurt"

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("matt" in r.getMessage() for r in warnings)
    assert not any("kurt" in r.getMessage() for r in warnings)
    for key in (MATT_KEY, KURT_KEY, APP_KEY):
        assert key not in caplog.text


def test_a_station_no_account_lists_names_the_listed_macs_and_failed_accounts(
    accounts, no_key_anywhere
):
    accounts.failing.add(KURT_KEY)

    with pytest.raises(StationNotFoundError) as err:
        ambient_client.get_station_device("12:34:56:78:9A:BC")

    message = str(err.value)
    assert "12:34:56:78:9A:BC is not on any Ambient account" in message
    assert FAKE_MAC in message
    assert "kurt" in message
    assert KURT_KEY not in message


def test_a_strict_history_fetch_for_an_unlisted_station_raises(accounts):
    with pytest.raises(ambient_client.AmbientRequestError, match="12:34:56"):
        ambient_client.get_device_history_raw("12:34:56:78:9A:BC", strict=True)


def test_every_request_waits_a_second_whichever_account(accounts, monkeypatch):
    timeline: List[Tuple[str, float]] = []

    def get(url: str, params=None, **kw):
        timeline.append(("get", 0.0))
        return accounts(url, params, **kw)

    monkeypatch.setattr(ambient_client, "requests", type("R", (), {"get": get}))
    monkeypatch.setattr(
        ambient_client,
        "time",
        type("T", (), {"sleep": staticmethod(lambda s: timeline.append(("s", s)))}),
    )

    ambient_client.scan_devices()
    ambient_client.get_device_history_raw(OTHER_MAC, limit=1)

    kinds = [kind for kind, _ in timeline]
    assert kinds.count("get") == 3
    for index, kind in enumerate(kinds):
        if kind == "get":
            assert kinds[index - 1] == "s" and timeline[index - 1][1] >= 1


def test_with_no_accounts_set_the_one_account_is_default(ambient_replay):
    found = ambient_client.locate_station(FAKE_MAC)

    assert found.account == "default"
    assert _keys(ambient_replay, "/devices") == ["test-ambient-api-key"]
