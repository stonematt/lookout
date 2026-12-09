"""
ambient.py: Replay recorded Ambient Weather responses without the network.

`ambient/devices.json` and `ambient/history.json` are the `/devices` and
`/devices/{mac}` bodies for the fixture station, reconstructed from the real
archive in the three hours after the real slice ends (see
`make_real_fixtures.py`). The MAC is `FAKE_MAC`; no key appears in them.

`AmbientReplay` stands in for `requests.get` inside
`lookout.api.ambient_client`. `/devices` returns the devices body;
`/devices/{mac}` returns history records newest first, at most `limit` of
them. With an `endDate` it returns only those in the 24 h 5 min up to it, both
ends inclusive (`endDate - 24 h 5 min <= dateutc <= endDate`), as the real API
does (probed 2026-12-08, #753): an `endDate` more than that past the last
reading before a gap returns an empty page, whatever the `limit`. An `endDate`
before 2017 returns a `FakeResponse` with `status_code` 404 and the
`date-invalid` error. The first
device's records come from `history`, any other's from `histories[mac]`.
An unknown MAC returns `[]`.
Every call is kept in `calls` as `(path, params)`.

Named accounts (#747): the fake answers by API key. `accounts` maps an API
key to that account's `/devices` body; a key not in it is served `devices`,
so a test with no accounts set sees one account as before. A key's history
request for a MAC its account does not list is refused with 401
`device-not-on-account`. A key in `failing` is refused with 401
`apiKey-invalid` on every request, as Ambient answers a revoked key.

`on_two_accounts(monkeypatch, replay, matt, kurt)` sets two named accounts,
`matt` and `kurt` (keys `MATT_KEY` and `KURT_KEY`), and splits the replay's
devices between them by MAC.

`to_ambient_records(df)` and `devices_body(last_data)` turn archive rows (real
or from `build_archive`) into those bodies, e.g. to serve a live span that
runs ahead of a synthetic archive with a matching `lastData`.
"""

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd
import pytest

from tests.fixtures.archive import FAKE_MAC, STATION_TZ

AMBIENT_DIR = Path(__file__).parent / "ambient"

# A history page holds the readings from 24 h 5 min before its `endDate` through
# `endDate`, both ends inclusive, newest first, at most `limit`. An `endDate`
# before 2017 is refused with 404 `date-invalid`. Recorded from the real API in
# `ambient/contract.json`; `tests/test_ambient_contract.py` holds the fake to it.
PAGE_WINDOW_MS = (24 * 60 + 5) * 60 * 1000
EARLIEST_END_MS = 1483228800000  # 2017-01-01T00:00:00Z


# Two named accounts' fake API keys (#747): no test output may show them.
MATT_KEY = "fake-api-key-of-account-matt"
KURT_KEY = "fake-api-key-of-account-kurt"


# Columns the archive carries that Ambient's history endpoint does not send.
ARCHIVE_ONLY = ("passkey", "loc", "time", "value_bin", "direction_bin", "hour")


def _iso_z(ts: pd.Timestamp) -> str:
    """Format a time as Ambient does: UTC with milliseconds and a Z."""
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.000Z")


def to_ambient_records(df: pd.DataFrame) -> List[Dict]:
    """
    Reshape archive rows as Ambient history records.

    :param df: Archive rows, real or from `build_archive`, in the order wanted.
    :return: One dict per row: archive-only columns and NaN fields dropped,
        timestamps as ISO-8601 UTC strings, numpy scalars as Python values.
    """
    records = []
    for row in df.drop(columns=[c for c in ARCHIVE_ONLY if c in df.columns]).to_dict(
        "records"
    ):
        record = {}
        for key, value in row.items():
            if value is None or (not isinstance(value, str) and pd.isna(value)):
                continue
            if isinstance(value, pd.Timestamp):
                value = _iso_z(value)
            elif hasattr(value, "item"):
                value = value.item()
            record[key] = value
        records.append(record)
    return records


def devices_body(last_data: Dict) -> List[Dict]:
    """
    Build the `/devices` body for the invented fixture station.

    :param last_data: The record to report as `lastData`; `tz` is added.
    :return: A one-device list under `FAKE_MAC`.
    """
    return [
        {
            "macAddress": FAKE_MAC,
            "lastData": {**last_data, "tz": STATION_TZ},
            "info": {
                "name": "Fixture Station",
                "coords": {
                    "coords": {"lat": 45.0, "lon": -123.0},
                    "address": "Fixture Address",
                    "location": "Fixture",
                    "elevation": 50.0,
                    "geo": {"type": "Point", "coordinates": [-123.0, 45.0]},
                },
            },
        }
    ]


def load_devices() -> List[Dict]:
    """
    Read the recorded `/devices` body.

    :return: A fresh copy each call.
    """
    with open(AMBIENT_DIR / "devices.json") as f:
        return json.load(f)


def load_history() -> List[Dict]:
    """
    Read the recorded history records.

    :return: The records newest first; a fresh copy each call.
    """
    with open(AMBIENT_DIR / "history.json") as f:
        return json.load(f)


class FakeResponse:
    """The slice of `requests.Response` the Ambient client reads."""

    def __init__(self, body: object, status_code: int = 200) -> None:
        self._body = body
        self.status_code = status_code
        self.text = json.dumps(body)

    def json(self) -> object:
        """
        Decode the body.

        :return: A deep copy of the body.
        """
        return copy.deepcopy(self._body)


class AmbientReplay:
    """
    A `requests.get` stand-in serving recorded Ambient bodies.

    :param devices: The `/devices` body; defaults to the recorded one.
    :param history: History records for the first device; defaults to the
        recorded ones. Any order; they are served newest first.
    """

    def __init__(
        self,
        devices: Optional[List[Dict]] = None,
        history: Optional[List[Dict]] = None,
    ) -> None:
        self.devices = load_devices() if devices is None else devices
        records = load_history() if history is None else history
        self.history = sorted(records, key=lambda r: r["dateutc"], reverse=True)
        # Other devices' history, by MAC, served as given (newest first).
        self.histories: Dict[str, List[Dict]] = {}
        # Each named account's `/devices` body, by API key; keys refused.
        self.accounts: Dict[str, List[Dict]] = {}
        self.failing: Set[str] = set()
        self.calls: List[Tuple[str, Dict]] = []

    def _refusal(self, path: str, params: Dict) -> Optional[FakeResponse]:
        """
        Refuse a request whose key fails, or whose account lacks the MAC.

        :param path: The request path, from `/devices`.
        :param params: Query params; `apiKey` picks the account.
        :return: A 401 response, or None when the request may be answered.
        """
        key = params.get("apiKey")
        if key in self.failing:
            return FakeResponse({"error": "apiKey-invalid"}, status_code=401)
        if path != "/devices" and key in self.accounts:
            mac = path.removeprefix("/devices/")
            if mac not in {d.get("macAddress") for d in self.accounts[key]}:
                return FakeResponse({"error": "device-not-on-account"}, status_code=401)
        return None

    def __call__(
        self, url: str, params: Optional[Dict] = None, **_: object
    ) -> FakeResponse:
        """
        Answer one GET the way the Ambient REST API would.

        :param url: The full request URL.
        :param params: Query params; `endDate` and `limit` are honoured.
        :return: The response.
        """
        params = dict(params or {})
        path = "/devices" + url.split("/devices", 1)[1] if "/devices" in url else url
        self.calls.append((path, params))
        refused = self._refusal(path, params)
        if refused is not None:
            return refused
        if path == "/devices":
            return FakeResponse(self.accounts.get(params.get("apiKey"), self.devices))
        mac = path.removeprefix("/devices/")
        if mac in self.histories:
            records = self.histories[mac]
        elif self.devices and mac == self.devices[0]["macAddress"]:
            records = self.history
        else:
            return FakeResponse([])
        if params.get("endDate") is not None:
            end = int(params["endDate"])
            if end < EARLIEST_END_MS:
                return FakeResponse({"error": "date-invalid"}, status_code=404)
            records = [
                r for r in records if end - PAGE_WINDOW_MS <= r["dateutc"] <= end
            ]
        return FakeResponse(records[: int(params.get("limit", 288))])


def on_two_accounts(
    monkeypatch: pytest.MonkeyPatch,
    replay: "AmbientReplay",
    matt: Sequence[str],
    kurt: Sequence[str],
) -> None:
    """
    Name two Ambient accounts, `matt` then `kurt`, and split the devices.

    :param monkeypatch: Sets `AMBIENT_ACCOUNTS` for the test.
    :param replay: The fake Ambient; each MAC must be in its `devices`.
    :param matt: The MACs `matt`'s `/devices` lists, in order.
    :param kurt: The MACs `kurt`'s `/devices` lists, in order.
    """
    monkeypatch.setenv("AMBIENT_ACCOUNTS", f"matt:{MATT_KEY},kurt:{KURT_KEY}")
    by_mac = {d["macAddress"]: d for d in replay.devices}
    replay.accounts = {
        MATT_KEY: [by_mac[mac] for mac in matt],
        KURT_KEY: [by_mac[mac] for mac in kurt],
    }
