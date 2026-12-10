"""
probe_ambient.py: Record real Ambient page answers for the fake's contract tests.

Makes a handful of live, read-only Ambient requests for one station and writes
`ambient/contract.json`, which `tests/test_ambient_contract.py` replays against
`AmbientReplay`. Each case keeps only the request's `endDate` and `limit`, the
status, the `dateutc` of each row returned (newest first, as served), and for
an error its `error` field. No key, MAC or other reading field is written.

The cases:

- `end_at_reading` / `end_just_before`: `endDate` on a reading, then 1 ms
  before it, so the recording shows whether the end is inclusive.
- `end_a_window_back`: `endDate` 24 h before that reading, so the cases
  together show where the 24 h window starts.
- `before_gap` / `window_edge_in` / `window_edge_out` / `past_gap`: around the
  longest gap over 26 h in the stored archive: 1 h after its last reading,
  then exactly 24 h 5 min after, then 1 ms later, then 25 h after. The edge
  pair shows where the window starts (probed 2026-12-08: it holds readings
  from `endDate` - 24 h 5 min through `endDate`, both ends inclusive).
- `before_2017`: an `endDate` in 2016.

`rows` holds every `dateutc` seen in any answer, newest first: the history the
fake is given.

Keys come from `get_secret` (env var, then `~/.config/lookout/secrets.toml`).
Finding the gap reads the station inventory and archive from Storj, read only.
Run it on `itri` or a checkout holding real secrets:
    .venv/bin/python -m tests.fixtures.probe_ambient [--station <MAC>]

Functions: `fetch_page`, `longest_gap`, `probe`, `main`.
"""

import argparse
import datetime
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

from lookout.config import DEFAULT_BUCKET
from lookout.secrets_loader import get_secret
from lookout.storage import station_inventory, storj

CONTRACT_FILE = Path(__file__).parent / "ambient" / "contract.json"
HOUR_MS = 3600 * 1000
DAY_MS = 24 * HOUR_MS
PAGE_LIMIT = 288
BEFORE_2017_MS = 1464739200000  # 2016-06-01T00:00:00Z
REQUEST_TIMEOUT = (10, 30)


def fetch_page(mac: str, end_ms: int, limit: int = PAGE_LIMIT) -> Dict:
    """Fetch one history page and keep only what the contract needs.

    :param mac: The station's MAC.
    :param end_ms: The `endDate`, epoch ms.
    :param limit: The `limit`.
    :return: The case: `endDate`, `limit`, `status`, `dateutc` (newest
        first as served), and `error` when the answer is not a list.
    :raises RuntimeError: If the request fails before an answer comes back.
    """
    time.sleep(1)  # Ambient allows about one request per second.
    try:
        resp = requests.get(
            f"{get_secret('AMBIENT_ENDPOINT')}/devices/{mac}",
            params={
                "apiKey": get_secret("AMBIENT_API_KEY"),
                "applicationKey": get_secret("AMBIENT_APPLICATION_KEY"),
                "endDate": end_ms,
                "limit": limit,
            },
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        # The exception's text holds the URL, keys included: name its type only.
        raise RuntimeError(f"request failed: {type(exc).__name__}") from None
    case: Dict = {"endDate": end_ms, "limit": limit, "status": resp.status_code}
    try:
        body = resp.json()
    except ValueError:
        body = None
    if isinstance(body, list):
        case["dateutc"] = [int(row["dateutc"]) for row in body]
    else:
        case["dateutc"] = []
        if isinstance(body, dict) and isinstance(body.get("error"), str):
            case["error"] = body["error"]
    return case


def longest_gap(dateutc: pd.Series) -> Optional[Tuple[int, int]]:
    """Find the longest gap over 26 h between stored readings.

    :param dateutc: The archive's `dateutc`, epoch ms.
    :return: The last reading before the gap and the first after it, or None
        when no gap is over 26 h.
    """
    times = dateutc.astype("int64").sort_values().reset_index(drop=True)
    gaps = times.diff()
    if gaps.empty or gaps.max() <= 26 * HOUR_MS:
        return None
    after = int(gaps.idxmax())
    return int(times[after - 1]), int(times[after])


def probe(mac: str, archive_dateutc: pd.Series, now_ms: int) -> Dict:
    """Run every case against the live API.

    :param mac: The station's MAC.
    :param archive_dateutc: The stored archive's `dateutc`, to find a gap.
    :param now_ms: Now, epoch ms.
    :return: The contract: `probed`, `rows` and `cases`.
    :raises RuntimeError: If the API gives no reading to anchor on, or the
        archive has no gap over 26 h.
    """
    cases: Dict[str, Dict] = {}
    anchor = fetch_page(mac, now_ms - 3 * DAY_MS, limit=1)
    if not anchor["dateutc"]:
        raise RuntimeError("no reading three days back to anchor the cases on")
    reading = anchor["dateutc"][0]
    cases["end_at_reading"] = fetch_page(mac, reading)
    cases["end_just_before"] = fetch_page(mac, reading - 1)
    cases["end_a_window_back"] = fetch_page(mac, reading - DAY_MS)
    gap = longest_gap(archive_dateutc)
    if gap is None:
        raise RuntimeError("the archive has no gap over 26 h to probe")
    last_before, _ = gap
    cases["before_gap"] = fetch_page(mac, last_before + HOUR_MS)
    edge = last_before + DAY_MS + 5 * 60 * 1000
    cases["window_edge_in"] = fetch_page(mac, edge)
    cases["window_edge_out"] = fetch_page(mac, edge + 1)
    cases["past_gap"] = fetch_page(mac, last_before + 25 * HOUR_MS)
    cases["before_2017"] = fetch_page(mac, BEFORE_2017_MS)
    rows = sorted({t for case in cases.values() for t in case["dateutc"]})
    return {
        "probed": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d"),
        "rows": rows[::-1],
        "cases": cases,
    }


def main(argv: Optional[List[str]] = None) -> int:
    """Probe the API and write the contract file.

    :param argv: Command-line arguments; `sys.argv` when None.
    :return: The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--station", help="MAC; the default station without it")
    args = parser.parse_args(argv)
    mac = station_inventory.resolve_station(DEFAULT_BUCKET, args.station)
    archive = storj.load_archive(DEFAULT_BUCKET, mac)
    now_ms = int(time.time() * 1000)
    contract = probe(mac, archive["dateutc"], now_ms)
    CONTRACT_FILE.write_text(json.dumps(contract, indent=2) + "\n")
    for name, case in contract["cases"].items():
        print(f"{name}: status {case['status']}, {len(case['dateutc'])} rows")
    print(f"wrote {CONTRACT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
