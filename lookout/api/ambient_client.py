"""
ambient_client.py: Lightweight interface for interacting with Ambient Weather API
using direct requests. Designed to replace ambient_api.ambientapi with clearer,
testable, and debuggable calls.

Named accounts (#747): every request is made with one account's API key and
the one shared application key (`secrets_loader.get_ambient_accounts`). A
station's account is found when needed, never stored: the accounts' `/devices`
are asked in list order and the first one that lists the MAC wins, with no
error when a later one lists it too. Every history fetch for a station then
uses that account's key: the client remembers, for the process, which
account each MAC was found on, and a fetch for a MAC it has not found yet
looks it up first. Output names an account only by its name.

Functions:
- scan_devices(): every account's devices, each tagged with its account,
  with the accounts whose `/devices` failed reported apart (a `DeviceScan`).
  A job that resolves many stations asks once, then calls
  `DeviceScan.locate(mac)` for each.
- locate_station(mac): the station's device and the account that lists it
  (an `AccountDevice`), asking the accounts in order until one does
- get_station_device(mac): `locate_station(mac).device`; a caller decides
  `mac` first with `station_inventory.resolve_station`
- get_devices(): every account's devices, untagged (one account: as before)
- find_station(devices, mac): one station out of a device list, by MAC and
  never by list position, or StationNotFoundError
- get_device_by_mac(mac)
- get_device_history(mac, limit, end_date, strict): one page, as a frame
- get_device_history_raw(mac, limit, end_date, strict): one page, raw
- forget_station_accounts(): forget which account each MAC was found on

Types: `AccountDevice` (a device and its account's name), `DeviceScan` (the
all-devices result: `.locate(mac)`, `.macs()`, `.failed`).

Every request waits a second first (Ambient's 1 request per second per API
key), so this module is the one throttled path to Ambient; the wait is one
for the process, whichever account a request uses. History fetchers
read a failed request as an empty page by default; with `strict=True` they
raise `AmbientRequestError` instead, for a caller that must not mistake a
failure for "no older readings" (the first archive's backfill).

Every request has a connect and a read timeout (`REQUEST_TIMEOUT`), so a
stalled connection fails instead of holding the archive-writer lock. The keys
travel as query params and a connection error's text carries the full URL, so
a failed request is re-raised as `AmbientRequestError` naming the endpoint and
MAC with the keys redacted, and nothing from the original error is chained.

Requires:
- Secrets AMBIENT_ENDPOINT and AMBIENT_APPLICATION_KEY, and the accounts
  (AMBIENT_ACCOUNTS, or AMBIENT_API_KEY alone), read via
  lookout.secrets_loader on each request, never at import.
"""

import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pprint import pprint
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

from lookout.config import DEFAULT_BUCKET
from lookout.secrets_loader import AmbientAccount, get_ambient_accounts, get_secret
from lookout.storage.storj import StorageReadError
from lookout.utils.log_util import app_logger

logger = app_logger(__name__)


# (connect, read) seconds for every Ambient request.
REQUEST_TIMEOUT = (10.0, 30.0)

_KEY_PARAM = re.compile(r"(apiKey|applicationKey)=[^&\s'\"]*", re.IGNORECASE)


def _redact(text: str) -> str:
    """
    Remove the API and application keys from text.

    :param text: Text that may hold a request URL or a key value.
    :return: The text with key query params and key values masked.
    """
    text = _KEY_PARAM.sub(r"\1=***", text)
    for value in _known_keys():
        text = text.replace(value, "***")
    return text


def _known_keys() -> List[str]:
    """
    Every key the client could send, for redaction; never raises.

    :return: The application key and every account's API key that is set.
    """
    keys = []
    for name in ("AMBIENT_API_KEY", "AMBIENT_APPLICATION_KEY"):
        try:
            keys.append(get_secret(name))
        except Exception:
            pass
    try:
        keys.extend(account.api_key for account in get_ambient_accounts())
    except Exception:
        pass
    return [key for key in keys if key]


def _get(url: str, params: Dict, what: str) -> "requests.Response":
    """
    GET one Ambient URL with the timeout, failing without leaking the keys.

    :param url: The request URL, without query.
    :param params: Query params, keys included.
    :param what: What is being fetched, for the error (endpoint and MAC).
    :return: The response.
    :raises AmbientRequestError: On a timeout or connection error, with the
        keys masked and the original exception not chained.
    """
    failure = None
    try:
        return requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
    except Exception as e:
        failure = f"{type(e).__name__}: {_redact(str(e))}"
    # Raised outside the handler so no traceback chains the original error,
    # whose text holds the full URL.
    raise AmbientRequestError(f"{what} failed: {failure}")


def _base_url() -> str:
    """Return the Ambient endpoint (e.g. https://rt.ambientweather.net/v1)."""
    return get_secret("AMBIENT_ENDPOINT").rstrip("/")


def _auth_params(account: AmbientAccount) -> Dict[str, str]:
    """
    Return one account's API key and the shared application key as params.

    :param account: The account the request is made for.
    :return: The `apiKey` and `applicationKey` params.
    """
    return {
        "apiKey": account.api_key,
        "applicationKey": get_secret("AMBIENT_APPLICATION_KEY"),
    }


def format_ts_utc(ms_ts: Optional[int]) -> str:
    """Convert a UNIX timestamp in ms to a human-readable UTC string."""
    if ms_ts is None:
        return "latest"
    try:
        return datetime.fromtimestamp(ms_ts / 1000, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    except Exception:
        return "Invalid timestamp"


class AmbientRequestError(RuntimeError):
    """A strict request failed: an HTTP error, retries ran out, or the body
    could not be read."""


class StationNotFoundError(RuntimeError):
    """Raised when no account's device list holds a station."""


@dataclass(frozen=True)
class AccountDevice:
    """
    One device, with the name of the account whose `/devices` listed it.

    :param account: The account's name (never its key).
    :param device: The `/devices` entry.
    """

    account: str
    device: Dict


@dataclass(frozen=True)
class DeviceScan:
    """
    Every account's devices, and the accounts whose `/devices` failed.

    :param accounts: Every account's name, in list order.
    :param devices: Each working account's devices, in account order and
        then the account's own order; a MAC two accounts list is here twice.
    :param failed: Each failed account's name, mapped to why it failed,
        with no key in it.
    """

    accounts: Tuple[str, ...]
    devices: Tuple[AccountDevice, ...]
    failed: Dict[str, str] = field(default_factory=dict)

    def macs(self) -> List[str]:
        """
        The MACs the working accounts list, once each, in scan order.

        :return: The MACs as Ambient gives them.
        """
        seen: Dict[str, str] = {}
        for listed in self.devices:
            mac = str(listed.device.get("macAddress", ""))
            seen.setdefault(mac.upper(), mac)
        return list(seen.values())

    def locate(self, mac: str) -> AccountDevice:
        """
        The station's device on the first account, in list order, to list it.

        :param mac: The station's MAC, any case.
        :return: That device and its account's name.
        :raises StationNotFoundError: If no working account lists the MAC;
            the message names the MACs they do list and each failed account.
        """
        wanted = mac.strip().upper()
        for listed in self.devices:
            if str(listed.device.get("macAddress", "")).upper() == wanted:
                return listed
        raise StationNotFoundError(_not_found(wanted, self.macs(), self.failed))


def _not_found(mac: str, listed: List[str], failed: Dict[str, str]) -> str:
    """
    Say why no account gave a station, naming accounts and never a key.

    :param mac: The station's MAC.
    :param listed: The MACs the working accounts list.
    :param failed: Each failed account's name and reason.
    :return: The message.
    """
    message = (
        f"Station {mac} is not on any Ambient account "
        f"(they list: {', '.join(listed) or 'no device'})"
    )
    if failed:
        message += "; failed accounts: " + "; ".join(
            f"{name} ({reason})" for name, reason in failed.items()
        )
    return message


# The account each station was found on, by upper-case MAC, for this process:
# a station's history is fetched with the key of the account that listed it.
_station_accounts: Dict[str, AmbientAccount] = {}


def forget_station_accounts() -> None:
    """Forget which account each station was found on (tests use it)."""
    _station_accounts.clear()


def _remember(mac: str, account: AmbientAccount) -> None:
    """
    Note the account a station was found on.

    :param mac: The station's MAC, any case.
    :param account: The account whose `/devices` listed it.
    """
    _station_accounts[mac.strip().upper()] = account


def _account_devices(account: AmbientAccount, strict: bool) -> List[Dict]:
    """
    One account's `/devices`.

    :param account: The account to ask.
    :param strict: Raise on an HTTP error or a body that is not a device
        list, instead of answering `[]`.
    :return: The account's device dicts.
    :raises AmbientRequestError: On a timeout or connection error, or (if
        `strict`) an HTTP error or unreadable body; the message names the
        account, never its key.
    """
    url = f"{_base_url()}/devices"
    params = _auth_params(account)
    time.sleep(1)
    what = f"device list fetch (/devices) for account {account.name}"
    resp = _get(url, params, what)
    if resp.status_code != 200:
        logger.error(
            f"Device list for account {account.name} failed: "
            f"{resp.status_code} {_redact(resp.text)}"
        )
        if strict:
            raise AmbientRequestError(f"{what} failed: {resp.status_code}")
        return []
    body = resp.json()
    if strict and not isinstance(body, list):
        raise AmbientRequestError(f"{what} answered something not a device list")
    return body


def get_devices() -> List[Dict]:
    """
    Every account's devices, untagged; a MAC two accounts list comes once.

    With one account this is that account's `/devices`, as before named
    accounts. A job that needs each device's account, or which accounts
    failed, calls `scan_devices()`.

    :return: List of device dicts; an account's HTTP error adds none.
    :raises AmbientRequestError: On a timeout or connection error.
    """
    devices: List[Dict] = []
    seen = set()
    for account in get_ambient_accounts():
        for device in _account_devices(account, strict=False):
            mac = str(device.get("macAddress", "")).upper()
            if mac in seen:
                continue
            seen.add(mac)
            _remember(mac, account)
            devices.append(device)
    return devices


def scan_devices() -> DeviceScan:
    """
    Ask every account's `/devices` once: the all-devices call.

    An account whose request fails is reported in `failed`, and the other
    accounts' devices are still returned. Each device's account is
    remembered (the first account to list a MAC wins), so a later history
    fetch for it uses that account's key.

    :return: The scan.
    :raises AccountsConfigError: If the named accounts are malformed.
    """
    accounts = get_ambient_accounts()
    devices: List[AccountDevice] = []
    failed: Dict[str, str] = {}
    seen = set()
    for account in accounts:
        try:
            listed = _account_devices(account, strict=True)
        except AmbientRequestError as e:
            failed[account.name] = _redact(str(e))
            continue
        for device in listed:
            devices.append(AccountDevice(account.name, device))
            mac = str(device.get("macAddress", "")).upper()
            if mac not in seen:
                seen.add(mac)
                _remember(mac, account)
    return DeviceScan(tuple(a.name for a in accounts), tuple(devices), failed)


def locate_station(mac: str) -> AccountDevice:
    """
    Find a station's device and the account that lists it.

    The accounts are asked in list order, stopping at the first that lists
    the MAC; an account whose `/devices` fails is passed over, and logged
    by name (never its key) as a warning when a later account lists the
    station. The account is remembered, so the station's history fetches
    use its key. With one account this is `find_station(get_devices(), mac)`,
    as before.

    :param mac: The station's MAC address, any case.
    :return: The device and its account's name.
    :raises StationNotFoundError: If no account lists the station; the
        message names the MACs the accounts list and each failed account.
    :raises AmbientRequestError: With one account, on a timeout or
        connection error.
    """
    accounts = get_ambient_accounts()
    if len(accounts) == 1:
        return AccountDevice(accounts[0].name, find_station(get_devices(), mac))
    wanted = mac.strip().upper()
    listed: List[str] = []
    failed: Dict[str, str] = {}
    for account in accounts:
        try:
            devices = _account_devices(account, strict=True)
        except AmbientRequestError as e:
            failed[account.name] = _redact(str(e))
            continue
        for device in devices:
            if str(device.get("macAddress", "")).upper() == wanted:
                for name, reason in failed.items():
                    logger.warning(f"Ambient account {name} skipped: {reason}")
                _remember(wanted, account)
                return AccountDevice(account.name, device)
            if str(device.get("macAddress")) not in listed:
                listed.append(str(device.get("macAddress")))
    raise StationNotFoundError(_not_found(wanted, listed, failed))


def _account_for(mac: str) -> AmbientAccount:
    """
    The account whose key a station's history is fetched with.

    :param mac: The station's MAC address.
    :return: The only account; else the one the station was found on,
        finding it first when it has not been found yet.
    :raises StationNotFoundError: If no account lists the station.
    """
    accounts = get_ambient_accounts()
    if len(accounts) == 1:
        return accounts[0]
    known = _station_accounts.get(mac.strip().upper())
    if known in accounts:
        return known
    locate_station(mac)  # remembers the account it finds
    return _station_accounts[mac.strip().upper()]


def find_station(devices: List[Dict], mac: str) -> Dict:
    """
    Pick one station out of a device list, never by list position.

    :param devices: The `/devices` body, as `get_devices()` returns it.
    :param mac: The station's MAC address, any case.
    :return: That station's device dict.
    :raises StationNotFoundError: If the list is empty or lacks the station.
    """
    mac = mac.strip().upper()
    if not devices:
        raise StationNotFoundError(
            f"Ambient returned no devices, so station {mac} cannot be found "
            "(API error, wrong keys, or no station on the account)"
        )
    for device in devices:
        if str(device.get("macAddress", "")).upper() == mac:
            return device
    listed = ", ".join(str(d.get("macAddress")) for d in devices)
    raise StationNotFoundError(
        f"Station {mac} is not on this Ambient account (it lists: {listed})"
    )


def get_station_device(mac: str) -> Dict:
    """
    Return one station's device, from the first account that lists it.

    The caller decides which station: a single-station job passes the MAC
    `station_inventory.resolve_station` returned, so this module does not
    read the station inventory. The station's history fetches then use the
    key of the account that listed it.

    :param mac: The station's MAC address.
    :return: That station's device dict, including `lastData`.
    :raises StationNotFoundError: If no account lists the station.
    """
    return locate_station(mac).device


def get_device_by_mac(mac: str) -> Optional[Dict]:
    """
    Fetch a specific device by MAC address.

    :param mac: MAC address of the device.
    :return: Device dict or None.
    """
    devices = get_devices()
    for d in devices:
        if d.get("macAddress") == mac:
            return d
    return None


def get_device_history(
    mac: str,
    limit: int = 288,
    end_date: Optional[int] = None,
    strict: bool = False,
) -> pd.DataFrame:
    """
    Fetch historical weather data for a specific device.

    Uses `get_device_history_raw()` to retrieve the data and normalizes it into a DataFrame.

    :param mac: MAC address of the device to fetch data for.
    :param limit: Max number of records to return (default: 288).
    :param end_date: Optional UNIX timestamp in milliseconds for the end of the time range.
    :param strict: Raise on a failed request instead of returning empty.
    :return: A DataFrame of weather data; empty when Ambient has none, or
        (unless `strict`) on failure.
    :raises AmbientRequestError: If `strict` and the request failed or its
        body could not be read.
    """
    try:
        # human = format_ts_utc(end_date) if end_date else "latest"
        # logger.info(f"Fetching history: {mac}, limit={limit}, end_date={end_date} ({human})")

        raw = get_device_history_raw(mac, limit=limit, end_date=end_date, strict=strict)
        if not raw:
            logger.debug("No data returned from device history.")
            return pd.DataFrame()

        df = pd.json_normalize(raw)
        if df.empty:
            logger.warning("Normalized DataFrame is empty.")
            return pd.DataFrame()

        df.sort_values(by="dateutc", inplace=True)
        return df

    except AmbientRequestError:
        raise
    except Exception as e:
        logger.error(f"Error during device history fetch: {_redact(str(e))}")
        if strict:
            raise AmbientRequestError(
                f"history for {mac} unreadable: {_redact(str(e))}"
            ) from None
        return pd.DataFrame()


def get_device_history_raw(
    mac: str,
    limit: int = 288,
    end_date: Optional[int] = None,
    strict: bool = False,
) -> list[dict]:
    """
    Fetch raw device history from the Ambient Weather Network.

    :param mac: Device MAC address.
    :param limit: Number of records to retrieve.
    :param end_date: Optional end timestamp (ms).
    :param strict: Raise on a failed request instead of returning `[]`.
    :return: List of raw data records (dict); `[]` when Ambient has none,
        or (unless `strict`) on failure.
    :raises AmbientRequestError: If `strict` and the request failed or the
        429 retries ran out.
    """
    url = f"{_base_url()}/devices/{mac}"
    try:
        account = _account_for(mac)
    except (StationNotFoundError, AmbientRequestError) as e:
        logger.error(f"History fetch for {mac}: {e}")
        return _history_failed(strict, f"history fetch for {mac} failed: {e}")
    params = {**_auth_params(account), "limit": limit}
    if end_date is not None:
        params["endDate"] = end_date

    human = format_ts_utc(end_date) if end_date else "latest"
    logger.info(
        f"Fetching history: {mac}, limit={limit}, end_date={end_date} ({human})"
    )

    for attempt in range(3):
        try:
            time.sleep(1)  # Ambient API rate limit: 1 request/second
            resp = _get(url, params, f"history fetch for {mac} (/devices/{mac})")
            if resp.status_code == 429:
                logger.warning(
                    f"Rate limited (429) on history fetch. Retrying in 1s... attempt {attempt + 1}/3"
                )
                time.sleep(1)
                continue
            if resp.status_code != 200:
                logger.error(
                    f"History fetch failed: {resp.status_code} {_redact(resp.text)}"
                )
                return _history_failed(
                    strict, f"history fetch for {mac} failed: {resp.status_code}"
                )
            return resp.json()
        except AmbientRequestError as e:
            logger.error(f"Request error while fetching raw history: {e}")
            return _history_failed(strict, str(e))
        except Exception as e:
            logger.error(f"Request error while fetching raw history: {_redact(str(e))}")
            return _history_failed(
                strict, f"history fetch for {mac} failed: {_redact(str(e))}"
            )

    logger.error("Exceeded retry attempts after 429 errors")
    return _history_failed(strict, f"history fetch for {mac} rate limited 3 times")


def _history_failed(strict: bool, reason: str) -> list[dict]:
    """
    End a failed history request: an empty page, or a raise when strict.

    :param strict: Whether the caller asked failures to raise.
    :param reason: What failed, for the exception.
    :return: `[]` when not strict.
    :raises AmbientRequestError: If strict.
    """
    if strict:
        raise AmbientRequestError(reason)
    return []


def main():
    from lookout.storage.station_inventory import resolve_station

    try:
        device = get_station_device(resolve_station(DEFAULT_BUCKET))
    except (StationNotFoundError, StorageReadError) as e:
        logger.error(f"❌ {e}")
        sys.exit(1)

    print("✅ Default station:")
    pprint(device)

    mac = device.get("macAddress")
    if not mac:
        print("❌ No MAC address in device data.")
        return

    print(f"\n📡 Pulling latest data for {mac}")

    time.sleep(1)
    raw = get_device_history_raw(mac, limit=1)
    if raw:
        print("✅ Sample Record:")
        pprint(raw[0])
    else:
        print("❌ No data returned.")


if __name__ == "__main__":
    main()
