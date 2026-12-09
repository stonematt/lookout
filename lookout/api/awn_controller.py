"""
awn_controller.py: Orchestrates historical weather data integration from the Ambient Weather Network (AWN)
with S3-compatible object storage. Replaces legacy AmbientAPI with ambient_client for improved modularity.

Relies on:
- `ambient_client` for fetching AWN data via HTTP.
- `storj.py` for S3-compatible persistence.
- `secrets_loader` for secrets and settings.
- Logging for operational observability.

This module ensures reliable, incremental retrieval and synchronization of weather data archives,
including deduplication, paging, and gap detection—supporting consistent backend storage for
the refresh run and the CLIs.

Functions:
- get_archive: Load local Parquet archive.
- load_archive_for_device: Load archived device data from S3.
- get_device_history_to_date: Fetch records ending at a given timestamp.
- get_device_history_from_date: Fetch records starting from a timestamp.
- fetch_since_last_archive: Fetch Ambient's readings since the archive's newest.
- find_earliest_reading: The time of the earliest reading Ambient holds.
- fetch_history_span: Every reading Ambient holds between two readings,
  by forward fill, across gaps of any length.
- fetch_full_history: Every reading Ambient holds for a device, for the
  station's first archive.
- fill_archive_gap: Fetch Ambient's readings for one archive gap.
- combine_df: Merge same-source frames by 'dateutc', later frame wins.

Helper Functions:
- validate_archive: Ensure archive is non-empty and valid.
- fetch_device_data: Page data from AWN from a starting point.
- is_fresh_data: Check if new data is structurally sound and non-overlapping.
- combine_interim_data: Accumulate paged results.
- update_last_date: Move forward in time for next fetch.
- log_interim_progress: Log fetch progress in paged loop.
"""

import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from lookout.secrets_loader import get_setting
from lookout.utils.dateutc import normalize

import lookout.storage.storj as sj
from lookout.api.ambient_client import (
    AmbientRequestError,
    get_device_history,
    scan_devices,
)
from lookout.utils.log_util import app_logger

logger = app_logger(__name__)

# Constants
sec_in_hour = 3600 * 1000

# A history page holds only the readings in the 24 hours up to its
# `endDate`, inclusive (probed 2026-12-08, #753).
PAGE_WINDOW_MS = 24 * 3600 * 1000
# Ambient answers an `endDate` before about 2017-01-01 with 404
# `date-invalid`; the earliest-reading search keeps its low bound here.
EARLIEST_END_DATE_MS = int(pd.Timestamp("2017-01-02", tz="UTC").value // 1_000_000)
# Day windows an empty probe of the earliest-reading search also asks.
LOOK_BACK_WINDOWS = 7
# Days per chunk of a history fill.
HISTORY_CHUNK_DAYS = 30

# Local cache configuration
DATA_DIR = Path(__file__).parent.parent.parent / "data"
CACHE_FRESHNESS_HOURS = 48  # Refresh cache if older than 2 days

# Cache Management Functions


def get_local_archive_path(mac_address: str) -> Path:
    """
    Get the local parquet file path for a device MAC address.

    :param mac_address: Device MAC address
    :return: Path object for local parquet file
    """
    filename = f"{mac_address.replace(':', '-')}.parquet"
    return DATA_DIR / filename


def is_local_cache_fresh(file_path: Path) -> bool:
    """
    Check if local cache file is fresh (less than 2 days old).

    :param file_path: Path to local cache file
    :return: True if file exists and is fresh, False otherwise
    """
    if not file_path.exists():
        return False

    file_age_hours = (
        datetime.now(timezone.utc)
        - datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc)
    ).total_seconds() / 3600

    return file_age_hours < CACHE_FRESHNESS_HOURS


def load_local_archive(mac_address: str) -> pd.DataFrame:
    """
    Load archive data from local parquet file.

    :param mac_address: Device MAC address
    :return: DataFrame containing local archive data
    """
    local_path = get_local_archive_path(mac_address)
    logger.info(f"Loading local archive: {local_path}")

    try:
        df = pd.read_parquet(local_path)
        logger.info(f"✅ Local cache loaded: {len(df)} records")
        return df
    except FileNotFoundError:
        logger.error(f"Local cache file not found: {local_path}")
        return pd.DataFrame()
    except Exception as e:
        logger.error(f"Error reading local cache: {local_path}, {e}")
        return pd.DataFrame()


def update_local_cache(df: pd.DataFrame, mac_address: str) -> None:
    """
    Update local cache with fresh data from S3.

    :param df: DataFrame to cache locally
    :param mac_address: Device MAC address
    """
    if df.empty:
        logger.debug("Skipping cache update: empty DataFrame")
        return

    local_path = get_local_archive_path(mac_address)

    # Ensure data directory exists
    DATA_DIR.mkdir(exist_ok=True)

    try:
        df.to_parquet(local_path, index=False)
        logger.info(f"✅ Local cache updated: {local_path} ({len(df)} records)")
    except Exception as e:
        logger.error(f"Failed to update local cache: {local_path}, {e}")


def is_dev_mode() -> bool:
    """
    Check if application is running in development mode.

    Read from the `DEV_MODE` setting (the env var, or `[environment] dev` in
    the secrets file), so a run with neither is simply not in dev mode.

    :return: True if dev mode is enabled
    """
    value = get_setting("DEV_MODE", "") or ""
    return value.strip().lower() in ("1", "true", "yes", "on")


# Core Functions


def get_archive(archive_file: str) -> pd.DataFrame:
    """
    Retrieves a DataFrame from a Parquet file stored in the local filesystem.

    :param archive_file: str - The file path of the Parquet file to be read.
    :return: DataFrame - The DataFrame containing the archived weather data.
    """
    logger.info(f"Load archive: {archive_file}")
    try:
        return pd.read_parquet(archive_file)
    except FileNotFoundError:
        logger.error(f"File not found: {archive_file}")
        return pd.DataFrame()
    except Exception as e:
        logger.error(f"Read error: {archive_file}, {e}")
        return pd.DataFrame()


def load_archive_for_device(
    device: dict, bucket: str, file_type: str = "parquet"
) -> pd.DataFrame:
    """
    Loads device-specific weather data from S3 into a DataFrame.
    In dev mode, uses local cache first if available and fresh.

    :param device: Device dictionary with MAC address and metadata.
    :param bucket: Name of the S3 bucket.
    :param file_type: File type ('json' or 'parquet').
    :return: DataFrame containing the device's archived data.
    """
    mac = device.get("macAddress")
    if not mac:
        logger.error("Device missing MAC address")
        return pd.DataFrame()

    # Type assertion for mypy
    mac_address = str(mac)
    key = f"{mac_address}.{file_type}"

    # Dev mode: try local cache first
    if is_dev_mode():
        local_path = get_local_archive_path(mac_address)

        if local_path.exists() and is_local_cache_fresh(local_path):
            logger.info(f"🏎️  Using fresh local cache: {local_path}")
            return load_local_archive(mac_address)
        elif local_path.exists():
            logger.info(
                f"📅 Local cache stale ({CACHE_FRESHNESS_HOURS}h threshold), will refresh"
            )
        else:
            logger.info(f"📂 No local cache found, will create")

    # Load from S3 (production or dev fallback)
    logger.info(f"Load from S3: {bucket}/{key}")
    try:
        df = sj.get_df_from_s3(bucket, key, file_type=file_type)

        # Update local cache in dev mode if we got fresh data
        if is_dev_mode() and not df.empty:
            update_local_cache(df, mac_address)
            logger.info(f"🔄 Dev mode: Updated local cache from S3")

        return df

    except Exception as e:
        logger.error(f"S3 load error: {bucket}/{key}, {e}")

        # Dev mode: try to use stale local cache as last resort
        if is_dev_mode():
            local_path = get_local_archive_path(mac_address)
            if local_path.exists():
                logger.warning(f"🆘 S3 failed, using stale local cache: {local_path}")
                return load_local_archive(mac_address)

        return pd.DataFrame()


def get_device_history_to_date(
    device: dict,
    end_date: Optional[int] = None,
    limit: int = 288,
    strict: bool = False,
) -> pd.DataFrame:
    """
    Fetches historical data for a device up to a specified date.

    :param device: The device to fetch data for.
    :param end_date: End date for data retrieval, defaults to None.
    :param limit: Max records to retrieve, defaults to 288.
    :param strict: Raise on a failed request instead of returning empty.
    :return: DataFrame of device history data.
    :raises AmbientRequestError: If `strict` and the request failed or its
        body could not be read.
    """
    mac = device.get("macAddress")
    if not isinstance(mac, str):
        logger.error("Device is missing a valid 'macAddress'")
        return pd.DataFrame()

    try:
        params = {"limit": limit}
        if end_date:
            params["end_date"] = end_date

        logger.info(f"Fetch history: {mac}, Params: {params}")
        human = None
        if "end_date" in params and isinstance(params["end_date"], (int, float)):
            try:
                human = pd.to_datetime(int(params["end_date"]), unit="ms", utc=True)
            except (ValueError, TypeError) as e:
                logger.error(f"Invalid end_date value: {params['end_date']} ({e})")
                human = None
        logger.debug(f"to_date:params={params}, human_end={human}")
        df = get_device_history(mac, strict=strict, **params)

        if df.empty:
            logger.debug("Empty response, no new data")
            return pd.DataFrame()

        df.sort_values(by="dateutc", inplace=True)

        for col in ["date", "lastRain"]:
            _df_column_to_datetime(df, col, device.get("lastData", {}).get("tz"))

        return df

    except AmbientRequestError:
        raise
    except Exception as e:
        logger.error(f"Fetch error: {e}")
        if strict:
            raise AmbientRequestError(f"history page for {mac} failed: {e}") from e
        return pd.DataFrame()


def get_device_history_from_date(
    device,
    start_date,
    limit=288,
    end_date: Optional[datetime] = None,
    strict: bool = False,
) -> pd.DataFrame:
    """
    Fetches a page of data for the device starting from the specified date.

    :param device: The device dictionary to fetch data for.
    :param start_date: The datetime to start fetching data from.
    :param limit: The number of records to fetch.
    :param end_date: Optional datetime to stop fetching at (exclusive).
    :param strict: Raise on a failed request instead of returning empty.
    :return: A DataFrame with the fetched data.
    :raises AmbientRequestError: If `strict` and the request failed.
    """
    mac = device["macAddress"]
    if not isinstance(mac, str):
        logger.error("Device is missing a valid 'macAddress'")
        return pd.DataFrame()

    # Ensure start is timezone-aware
    if getattr(start_date, "tzinfo", None) is None:
        start_date = start_date.replace(tzinfo=timezone.utc)

    current_time = datetime.now(timezone.utc)

    # Resolve end_date with fallback and clip to current time
    end_date = (
        pd.to_datetime(end_date, utc=True)
        if end_date
        else _page_window_end(start_date, limit)
    )
    end_date = min(end_date, current_time)
    end_ms = int(end_date.timestamp() * 1000)

    logger.debug(
        "from_date: start=%s end=%s (tz=%s) now=%s (tz=%s)",
        start_date,
        end_date,
        start_date.tzinfo,
        current_time,
        current_time.tzinfo,
    )

    return get_device_history_to_date(
        device, end_date=end_ms, limit=limit, strict=strict
    )


def seek_over_time_gap(
    last_date: datetime, gap_attempts: int, limit: int, max_attempts: int = 10
) -> tuple[datetime, int, bool]:
    """
    Move the cursor past a page that brought nothing new, one page at a time.

    Each empty probe advances the cursor by exactly one page of 5-minute
    readings, whatever the attempt count, so the windows requested across
    an outage touch and no stretch goes unrequested (#132). The walk's
    reach is therefore about `max_attempts` pages from where the gap began:
    some 208 hours at 250 records and 10 attempts. A longer outage ends on
    the cap; `fetch_since_last_archive` then crosses it from the
    other side (`_cross_long_gap`, #160).

    :param last_date: datetime - The cursor the empty probe was made from.
    :param gap_attempts: int - Consecutive empty probes before this one.
    :param limit: int - Records per page; the step is `limit` readings.
    :param max_attempts: int - Empty probes after which the walk gives up.
    :return: (next_date, new_gap_attempts, should_exit)
    """
    gap_attempts += 1
    if gap_attempts >= max_attempts:
        logger.info("Maximum gap attempts reached. Exiting.")
        return last_date, gap_attempts, True

    logger.info(f"Seeking ahead: {gap_attempts}/{max_attempts}")
    next_date = _calculate_next_start_date(last_date, limit)
    return next_date, gap_attempts, False


class CatchupStalled(RuntimeError):
    """Ambient holds readings past a gap that one run could not cross (#160)."""


def _cross_long_gap(
    device: dict,
    known_max_ms: int,
    now_utc: datetime,
    limit: int,
    budget: int,
    sleep: bool = False,
    strict: bool = False,
) -> pd.DataFrame:
    """
    Cross a gap the forward walk gave up on, by walking back from `now_utc`.

    Pages end at `now_utc`, then at each page's oldest reading, until a page
    reaches back to `known_max_ms` (the newest row already held): every
    reading after the gap is then fetched, whatever the gap's length (#160).
    A walk back costs one page per 250 readings since the station resumed,
    not per stretch of silence, so a gap of any length Ambient still holds
    data on both sides of is crossed. The first page holding nothing newer
    means the station is still silent: nothing to add.

    :param device: The station's `/devices` entry.
    :param known_max_ms: The newest `dateutc` already held (archive or
        interim), epoch ms.
    :param now_utc: The walk's start: now, or the caller's end bound.
    :param limit: Records per page.
    :param budget: Most pages the walk may fetch.
    :param sleep: Wait a second before each page (Ambient's rate limit).
    :param strict: Raise on a failed request instead of reading it as empty.
    :return: The readings after `known_max_ms`; empty when there are none.
    :raises CatchupStalled: If the budget runs out, or a page comes back
        empty, before the walk reaches `known_max_ms`: saving what it found
        would leave a hole the next run never revisits.
    """
    end_ms = int(_to_utc(now_utc).timestamp() * 1000)
    found = pd.DataFrame()
    reason = f"{budget} page(s) walking back from {now_utc} did not reach it"
    for _ in range(budget):
        if sleep:
            time.sleep(1)
        page = get_device_history_to_date(
            device, end_date=end_ms, limit=limit, strict=strict
        )
        if page.empty:
            if found.empty:
                return found
            reason = (
                f"Ambient returned no readings before "
                f"{pd.to_datetime(end_ms, unit='ms', utc=True)}"
            )
            break
        newer = page[page["dateutc"] > known_max_ms]
        if not newer.empty:
            found = combine_interim_data(found, newer)
        if len(newer) < len(page):
            if not found.empty:
                logger.info(f"Crossed a long gap: +{len(found)} rows after it")
            return found
        end_ms = int(page["dateutc"].min())
    raise CatchupStalled(
        f"Ambient holds readings after a gap past "
        f"{pd.to_datetime(known_max_ms, unit='ms', utc=True)}, but {reason}"
    )


def find_earliest_reading(
    device: dict,
    newest_ms: int,
    floor_ms: int = EARLIEST_END_DATE_MS,
    look_back_windows: int = LOOK_BACK_WINDOWS,
) -> int:
    """
    The time of the earliest reading Ambient holds for a device.

    Bisects on `endDate` with one-reading pages (#753). A page holds only
    the readings in the 24 hours up to its `endDate`, inclusive, so an empty
    page alone cannot tell "before the first reading" from "inside a gap".
    An empty probe therefore also asks the `look_back_windows` day windows
    before it (never below the low bound already known empty): a probe that
    lands in a gap up to that many days long still finds the readings
    before it. A gap longer than that, under a probe, would end the search
    at the gap's far side; the callers report the span they found.

    :param device: The station's `/devices` entry.
    :param newest_ms: The time of a reading Ambient holds (the high bound).
    :param floor_ms: The low bound, epoch ms; Ambient answers an `endDate`
        before about 2017-01-01 with 404 `date-invalid`.
    :param look_back_windows: Day windows an empty probe also asks.
    :return: The earliest reading's `dateutc`, epoch ms; at `floor_ms`'s
        window when Ambient holds readings that far back.
    :raises AmbientRequestError: If a request failed.
    """
    at_floor = _reading_in_windows(device, floor_ms, floor_ms - 1, 0)
    if at_floor is not None:
        logger.warning(
            f"Ambient holds readings at the search floor "
            f"{pd.to_datetime(floor_ms, unit='ms', utc=True)}; searching no lower."
        )
        return at_floor
    lo, hi = floor_ms, newest_ms
    probes = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        found = _reading_in_windows(device, mid, lo, look_back_windows)
        probes += 1
        if found is None:
            lo = mid
        else:
            hi = found
    logger.info(
        f"Earliest reading: {pd.to_datetime(hi, unit='ms', utc=True)} "
        f"({probes} probes)"
    )
    return hi


def _reading_in_windows(
    device: dict, end_ms: int, stop_ms: int, windows: int
) -> Optional[int]:
    """
    A reading in the day window ending at `end_ms`, or in the ones before it.

    :param device: The station's `/devices` entry.
    :param end_ms: The first window's `endDate`, epoch ms.
    :param stop_ms: Ask no window ending at or before this time.
    :param windows: Day windows to ask after the first.
    :return: The `dateutc` of a reading found; None when every window was
        empty.
    :raises AmbientRequestError: If a request failed.
    """
    for k in range(windows + 1):
        window_end = end_ms - k * PAGE_WINDOW_MS
        if k and window_end <= stop_ms:
            break
        page = get_device_history_to_date(
            device, end_date=window_end, limit=1, strict=True
        )
        if not page.empty:
            return int(page["dateutc"].min())
    return None


def fetch_history_span(
    device: dict,
    start_ms: int,
    end_ms: int,
    limit: int = 250,
    chunk_days: int = HISTORY_CHUNK_DAYS,
) -> pd.DataFrame:
    """
    Every reading Ambient holds from one reading to another, by forward fill.

    Walks forward with the forward fill (`fetch_since_last_archive`), the
    path the refresh run and catchup use, in chunks of `chunk_days` so the
    readings gathered in memory are merged once per chunk, not once per
    page. Each chunk's seek budget covers the whole chunk, so a gap of any
    length is crossed forward, one page window at a time (#753). Requests
    are strict: a failed one raises, never reads as a gap.

    :param device: The station's `/devices` entry.
    :param start_ms: The first reading's `dateutc`, epoch ms.
    :param end_ms: The last reading's `dateutc`, epoch ms.
    :param limit: Readings per page.
    :param chunk_days: Days per chunk.
    :return: The readings from `start_ms` to `end_ms`, both included, raw,
        newest first, one row per `dateutc`.
    :raises AmbientRequestError: If a request failed.
    :raises CatchupStalled: If the walk did not reach the reading at
        `end_ms`: saving would leave the history short.
    """
    if start_ms >= end_ms:
        page = get_device_history_to_date(device, end_date=end_ms, limit=1, strict=True)
        return page.reset_index(drop=True)

    chunk_ms = chunk_days * PAGE_WINDOW_MS
    # A page moves the cursor about `limit` readings; allow for short ones.
    step_ms = (limit - 10) * 5 * 60 * 1000
    chunks = []
    cursor_ms = start_ms
    while cursor_ms < end_ms:
        chunk_end = min(cursor_ms + chunk_ms, end_ms)
        pages = int((chunk_end - cursor_ms) / step_ms * 1.5) + 10
        fetched = fetch_since_last_archive(
            device,
            pd.DataFrame({"dateutc": [cursor_ms]}),
            limit=limit,
            pages=pages,
            end_date=chunk_end,
            strict=True,
            max_gap_probes=pages + 1,
        )
        if not fetched.empty:
            inside = (fetched["dateutc"] >= start_ms) & (
                fetched["dateutc"] <= chunk_end
            )
            chunks.append(fetched[inside])
        logger.info(
            f"History span: to {pd.to_datetime(chunk_end, unit='ms', utc=True)}, "
            f"+{len(chunks[-1]) if chunks else 0} rows"
        )
        cursor_ms = chunk_end

    if not chunks:
        found = pd.DataFrame()
    else:
        found = (
            pd.concat(chunks, ignore_index=True)
            .drop_duplicates(subset="dateutc", keep="last")
            .sort_values("dateutc", ascending=False, kind="stable")
            .reset_index(drop=True)
        )
    if found.empty or int(found["dateutc"].max()) < end_ms:
        reached = (
            pd.to_datetime(int(found["dateutc"].max()), unit="ms", utc=True)
            if not found.empty
            else "nothing"
        )
        raise CatchupStalled(
            f"History fill reached {reached}, short of the reading at "
            f"{pd.to_datetime(end_ms, unit='ms', utc=True)}"
        )
    return found


def fetch_full_history(device: dict, limit: int = 250) -> pd.DataFrame:
    """
    Every reading Ambient holds for a device: the station's first archive.

    Finds the newest reading (one page, no `endDate`) and the earliest
    (`find_earliest_reading`), then fills forward between them
    (`fetch_history_span`), crossing gaps of any length (#753). A page
    holds only the 24 hours up to its `endDate`, so the walk back from now
    this replaced ended at the first gap over 24 hours. Every request is
    strict: a failed one raises rather than reading as the end of the
    history, so a transient error never cuts the first archive short.

    :param device: The station's `/devices` entry.
    :param limit: Readings per page of the forward fill.
    :return: The readings, raw, newest first; empty when Ambient holds none.
    :raises AmbientRequestError: If a request failed.
    :raises CatchupStalled: If the forward fill fell short of the newest
        reading.
    """
    latest = get_device_history_to_date(device, limit=1, strict=True)
    if latest.empty:
        logger.info("Full history: Ambient holds no readings")
        return pd.DataFrame()
    newest_ms = int(latest["dateutc"].max())
    earliest_ms = find_earliest_reading(device, newest_ms)
    found = fetch_history_span(device, earliest_ms, newest_ms, limit)
    logger.info(f"Full history: {len(found)} readings")
    return found


def _utc_now():
    return datetime.now(timezone.utc)


def _to_utc(dt: datetime) -> datetime:
    """Return an aware UTC datetime for comparison."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _page_window_end(cursor: datetime, limit: int) -> datetime:
    """
    The end a page requested from `cursor` asks for, before the clip to now.

    :param cursor: The page's start.
    :param limit: Records per page.
    :return: `cursor` plus `limit - 3` five-minute intervals.
    """
    return cursor + timedelta(minutes=(limit - 3) * 5)


def _advance_cursor_from_page(new_data: pd.DataFrame, now_utc: datetime) -> datetime:
    """
    Advance the cursor using page's max dateutc (UTC) + 5 minutes, capped at now.
    """
    page_max_utc = pd.to_datetime(
        new_data["dateutc"].max(), unit="ms", utc=True
    ).to_pydatetime()
    return min(page_max_utc + timedelta(minutes=5), now_utc)


def _fetch_and_validate_page(
    device: dict,
    cursor_dt: datetime,
    limit: int,
    interim_df: pd.DataFrame,
    strict: bool = False,
):
    """
    Fetch one page and decide whether it progresses the timeline.

    :param strict: Raise on a failed request instead of reading it as empty.
    Returns: (new_data_df, progressed_bool)
    """
    new_data, ok = fetch_device_data(device, cursor_dt, limit, strict=strict)
    if not ok or new_data.empty:
        logger.debug("No new data fetched.")
        return pd.DataFrame(), False

    if not is_fresh_data(new_data, interim_df):
        logger.debug("Fetched data did not advance timeline (not fresh).")
        return pd.DataFrame(), False

    return new_data, True


def _first_page_catchup_to_now(
    device: dict, limit: int, strict: bool = False
) -> pd.DataFrame:
    """
    If we hit the 'future' guard before getting any interim data,
    pull one page ending at 'now' so we at least land on the latest snapshot.

    :param strict: Raise on a failed request instead of returning empty.
    """
    end_ms = int(_utc_now().timestamp() * 1000)
    logger.info(
        f"First-page future guard tripped; pulling one page ending at now ({end_ms})."
    )
    df = get_device_history_to_date(device, end_date=end_ms, limit=limit, strict=strict)
    if df.empty:
        logger.info("First-page catch-up returned no data.")
    return df


def fetch_since_last_archive(
    device: dict,
    archive_df: pd.DataFrame,
    limit: int = 250,
    pages: int = 10,
    sleep: bool = False,
    end_date: Optional[datetime] = None,
    strict: bool = False,
    max_gap_probes: int = 10,
) -> pd.DataFrame:
    """
    Fetch Ambient's readings from the archive's newest reading forward.

    Pages forward, avoiding duplicate fetches, handling gaps and skipping
    future timestamps. A gap longer than the forward seek's reach (about
    208 h, #132) is crossed by walking back from the end with the pages left
    (`_cross_long_gap`, #160). Ambient's pages run back from their end, so
    the first one usually repeats the archive's last readings. Paging stops
    once a progressing page's window reaches now (or `end_date`): that page,
    clipped to now, already holds every reading after its start (#292).

    The pages are merged in memory with a plain helper (`combine_df`, later
    page wins); the result never meets the stored rows here.

    :param device: The station's `/devices` entry.
    :param archive_df: The archive; only its newest `dateutc` is used.
    :param limit: Readings per page.
    :param pages: Most pages to fetch.
    :param sleep: Wait a second before each page (Ambient's rate limit).
    :param end_date: Stop paging at this time instead of now.
    :param strict: Raise on a failed request instead of reading it as a
        gap. A caller building history passes True, so a failure never
        leaves a hole.
    :param max_gap_probes: Empty probes the forward seek makes before it
        hands the gap to `_cross_long_gap`. Each probe steps about 20.8 h
        (at 250 readings a page), so a large value crosses a long gap
        forward. Ambient's pages hold only the 24 hours up to their end, so
        the forward seek is the walk that crosses a gap over 24 hours (#753).
    :return: The fetched readings, raw, newest first; empty when there were
        none or the archive is empty or has no `dateutc`.
    :raises CatchupStalled: If Ambient holds readings past a gap that the
        pages left could not cross.
    :raises AmbientRequestError: If `strict` and a request failed.
    """
    if not validate_archive(archive_df):
        return pd.DataFrame()

    interim_df = pd.DataFrame()

    # Always work in UTC for consistency
    last_date = pd.to_datetime(
        archive_df["dateutc"].to_numpy().max(), unit="ms", utc=True
    )

    # Define a fixed loop cap based on end_date (if provided) or now
    if end_date:
        if isinstance(end_date, (int, float)):
            end_date = pd.to_datetime(end_date, unit="ms", utc=True)
        else:
            end_date = _to_utc(pd.to_datetime(end_date, utc=True))
        now_utc = end_date
    else:
        now_utc = _utc_now()

    gap_attempts = 0

    for page in range(pages):
        if sleep:
            time.sleep(1)

        last_date_utc = _to_utc(last_date)

        # Stop if we've hit the future or past end bound
        if _should_stop_for_future(last_date_utc, now_utc):
            if interim_df.empty:
                first_page = _first_page_catchup_to_now(device, limit, strict)
                if not first_page.empty:
                    interim_df = combine_interim_data(interim_df, first_page)
                    log_page_quality(
                        interim_df, f"Interim after page {page+1} (catch-up)"
                    )
            break

        page_label = f"Page {page+1}/{pages} fetched"
        new_data, progressed = _fetch_and_validate_page(
            device, last_date_utc, limit, interim_df, strict
        )
        if progressed:
            log_page_quality(new_data, page_label)

        if not progressed:
            last_date, gap_attempts, exit_flag = seek_over_time_gap(
                last_date, gap_attempts, limit, max_gap_probes
            )
            if exit_flag:
                held = int(archive_df["dateutc"].max())
                if not interim_df.empty:
                    held = max(held, int(interim_df["dateutc"].max()))
                # At least one page, so a still-silent station is told
                # apart from a stall even when the probes used every page.
                crossed = _cross_long_gap(
                    device,
                    held,
                    now_utc,
                    limit,
                    max(1, pages - page - 1),
                    sleep,
                    strict,
                )
                if not crossed.empty:
                    interim_df = combine_interim_data(interim_df, crossed)
                break
            continue

        # Progressing page: merge, log, update cursor
        gap_attempts = 0
        interim_df = combine_interim_data(interim_df, new_data)
        log_page_quality(interim_df, f"Interim after page {page+1}")
        log_interim_progress(page + 1, pages, interim_df)
        # A page whose window reaches now, and which reaches back to the cursor
        # (or holds all Ambient had), holds everything up to now; another
        # request would repeat it (#292).
        cursor_ms = int(last_date_utc.timestamp() * 1000)
        reaches_cursor = (
            len(new_data) < limit or int(new_data["dateutc"].min()) <= cursor_ms
        )
        if _page_window_end(last_date_utc, limit) >= now_utc and reaches_cursor:
            logger.info(f"Caught up to now ({now_utc}) after {page + 1} page(s).")
            break
        last_date = _advance_cursor_from_page(new_data, now_utc)
        logger.debug(f"cursor advance: page_max->next_cursor={last_date} now={now_utc}")

    # Raw, as Ambient reported it: rain corrections are applied on read,
    # never before a save (#95).
    return interim_df


def _should_stop_for_future(next_dt, now_utc) -> bool:
    """
    True if the cursor, the next page's start, is at or past now.
    Normalizes naive datetimes to UTC for a fair comparison.
    """
    next_utc = (
        next_dt
        if getattr(next_dt, "tzinfo", None)
        else next_dt.replace(tzinfo=timezone.utc)
    )
    if next_utc >= now_utc:
        logger.info(f"Cursor {next_utc} is at or past now {now_utc}. Stopping.")
        return True
    return False


@dataclass
class GapFill:
    """
    The outcome of `fill_archive_gap`: what Ambient sent for one gap.

    :param start: The gap's start, UTC (the argument as parsed).
    :param end: The gap's end, UTC.
    :param status: "fetched" (Ambient was asked; `fetched` may be empty) or
        "refused" (inverted gap, or no archive data before it; nothing was
        asked).
    :param fetched: The readings Ambient sent, raw, newest first; may run
        past the gap's end into stored readings. Empty when refused. The
        caller merges them: an archive writer through the archive store
        (`lookout.storage.archive_store`), which reports whether anything
        changed.
    """

    start: pd.Timestamp
    end: pd.Timestamp
    status: str
    fetched: pd.DataFrame


def fill_archive_gap(
    device: dict,
    history_df: pd.DataFrame,
    start,
    end,
    pages: int = 20,
    sleep: bool = False,
) -> GapFill:
    """
    Fetch Ambient's readings for a gap in the archive; merge nothing.

    The fetch starts from the newest archive reading before the gap and
    pages up to the gap's end; its last page may run past it into stored
    readings. The archive passed in is read, never changed.

    :param device: The station's `/devices` entry.
    :param history_df: The archive, raw (as stored), `dateutc` in epoch ms.
        Only its readings before the gap are used, as the fetch's baseline.
    :param start: The gap's start; anything `pd.to_datetime` reads, as UTC.
    :param end: The gap's end.
    :param pages: Most Ambient pages to fetch (about 246 new readings
        each); a long window, like the rain repair's, needs more than the
        default.
    :param sleep: Wait a second before each page, to stay under Ambient's
        rate limit on a long fill.
    :return: A `GapFill` holding the fetched readings, raw.
    :raises CatchupStalled: If Ambient holds readings past a gap that the
        pages left could not cross.
    """
    logger.info(f"*** Attempting to fill gap from {start} to {end} ***")

    start = pd.to_datetime(start, utc=True)
    end = pd.to_datetime(end, utc=True)

    if start >= end:
        logger.warning("Invalid gap: start >= end")
        return GapFill(start, end, "refused", pd.DataFrame())

    # Trim to before the gap, on the int ms column: a slice with Timestamp
    # `dateutc` would meet the fetched int ms rows in one object column, and
    # `normalize` would drop every archive row from the caller's merge.
    start_ms = int(start.value // 1_000_000)
    archive_df = history_df[history_df["dateutc"] < start_ms]

    if archive_df.empty:
        logger.warning("No archive data before gap start; can't determine baseline.")
        return GapFill(start, end, "refused", pd.DataFrame())

    # Fetch from the baseline before the gap; the fetch may run past the
    # gap's end into stored readings, which the caller's merge leaves as
    # they are wherever Ambient sends nothing.
    fetched = fetch_since_last_archive(
        device, archive_df, end_date=end, pages=pages, sleep=sleep
    )
    logger.info(f"Gap fill fetched {len(fetched)} readings.")
    return GapFill(start, end, "fetched", fetched)


def validate_archive(archive_df):
    """Validate that the archive DataFrame is usable."""
    if archive_df.empty or "dateutc" not in archive_df.columns:
        logger.error("archive_df is empty or missing 'dateutc'.")
        return False
    return True


def fetch_device_data(device, last_date, limit, label="Fetched data", strict=False):
    """
    Fetch historical data for a device starting from a given date.

    A failed request reads as an empty page, unless `strict`: then it raises,
    so a caller building history never takes a failure for a gap.

    :param strict: Raise on a failed request instead of reading it as empty.
    """
    try:
        new_data = get_device_history_from_date(device, last_date, limit, strict=strict)
        # after a successful fetch (before freshness check)
        log_page_quality(new_data, label)

        if new_data.empty:
            return pd.DataFrame(), False
        return new_data, True
    except AmbientRequestError:
        raise
    except Exception as e:
        logger.error(f"Error fetching data: {e}")
        return pd.DataFrame(), False


def is_fresh_data(
    new_data: pd.DataFrame,
    interim_df: pd.DataFrame,
) -> bool:
    """
    Validates the new data is structurally complete and non-overlapping.

    :param new_data: Newly fetched DataFrame.
    :param interim_df: Accumulated interim data.
    :return: True if data is fresh and non-duplicate; False otherwise.
    """
    if "dateutc" not in new_data.columns:
        logger.error("New data is missing 'dateutc'.")
        return False

    if not _is_data_new(interim_df, new_data):
        logger.debug("Fetched data is not new or overlaps with interim.")
        return False

    return True


def combine_interim_data(
    interim_df: pd.DataFrame, new_data: pd.DataFrame
) -> pd.DataFrame:
    before = len(interim_df)
    combined = combine_df(interim_df, new_data)
    added = len(combined) - before
    logger.debug(f"combine: +{added} rows (interim total={len(combined)})")
    return combined


def update_last_date(new_data: pd.DataFrame) -> datetime:
    """
    Update the last_date for the next fetch.

    :param new_data: DataFrame containing the new data.
    :return: The max 'dateutc' as a datetime object (UTC aware).
    """
    max_ts = int(new_data["dateutc"].max())
    max_dt = pd.to_datetime(max_ts, unit="ms", utc=True).to_pydatetime()

    logger.debug(
        f"update_last_date: max_ts={max_ts}, max_dt={max_dt} (tz={max_dt.tzinfo})"
    )

    return max_dt


def log_interim_progress(page, pages, interim_df):
    """Log progress during interim data fetching."""
    logger.debug(
        f"Interim Page: {page}/{pages} "
        f"Range: ({interim_df['date'].min().strftime('%y-%m-%d %H:%M')}) - "
        f"({interim_df['date'].max().strftime('%y-%m-%d %H:%M')})"
    )


def combine_df(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    """
    Combine two same-source frames on 'dateutc', `df2`'s row winning.

    The plain in-memory helper for frames from the same source, such as
    catchup's fetched pages: whole rows, later frame wins, no report. Stored
    rows meet Ambient's through the archive merge instead.

    Validation, cast to int64 ms, drop-invalid, and dedupe within each frame
    are delegated to `lookout.utils.dateutc.normalize`. The result is sorted
    **descending** (newest first, the stored order).

    Behavioral note: as of the dateutc consolidation this path also drops
    rows below the post-2020 floor (see ADR-0001), closing the same class
    of corruption that the load/repair paths already guarded.
    """
    try:
        frames = [f for f in (normalize(df1), normalize(df2)) if not f.empty]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True).drop_duplicates(
            subset="dateutc", keep="last"
        )
        return df.sort_values("dateutc", ascending=False, kind="stable").reset_index(
            drop=True
        )
    except Exception as e:
        logger.error(f"Error combining DataFrames: {e}")
        raise


def _calculate_next_start_date(current_cursor: datetime, limit: int) -> datetime:
    """
    The cursor one page of 5-minute readings after `current_cursor`.

    A probe from a cursor requests the `limit` readings before
    `cursor + (limit - 3) * 5` minutes, so the next probe's window starts
    where this one's ended.

    :param current_cursor: The cursor the empty probe was made from.
    :param limit: Number of records to fetch per page.
    :return: The cursor for the next probe.
    """
    return current_cursor + timedelta(minutes=5 * limit)


def _is_data_new(interim_df, new_data):
    """
    Determines if the newly fetched data is truly new.

    :param interim_df: Existing fetched data (interim).
    :param new_data: Just-fetched data to check.
    :return: bool - Whether the new data is considered "new".
    """
    logger.debug("=== _IS_DATA_NEW ===")

    if interim_df.empty:
        logger.debug("Interim is empty. Data considered new.")
        return True

    if new_data.empty:
        logger.debug("New data is empty. Not considered new.")
        return False

    if "dateutc" not in new_data.columns or "dateutc" not in interim_df.columns:
        logger.error("Missing 'dateutc' column in data.")
        return False

    try:
        new_max = pd.to_datetime(new_data["dateutc"].values.max(), unit="ms", utc=True)
        interim_max = pd.to_datetime(
            interim_df["dateutc"].values.max(), unit="ms", utc=True
        )

        logger.debug(
            f"new_max={new_max}, interim_max={interim_max}, delta={new_max - interim_max}"
        )
        is_newer = new_max > interim_max

        if not is_newer:
            overlap = set(new_data["dateutc"]).intersection(interim_df["dateutc"])
            logger.debug(f"Overlapping timestamps: {len(overlap)}")

        return is_newer

    except Exception as e:
        logger.error(f"Error in _is_data_new: {e}")
        return False


def _df_column_to_datetime(df: pd.DataFrame, column: str, tz: str) -> None:
    """
    Converts and adjusts a DataFrame column to a specified timezone.

    :param df: DataFrame with the column.
    :param column: Column name for datetime conversion.
    :param tz: Target timezone for conversion.
    """
    try:
        df[column] = pd.to_datetime(df[column]).dt.tz_convert(tz)
        logger.debug(f"Converted '{column}' to '{tz}'")
    except KeyError:
        logger.error(f"Column not found: '{column}'")
    except Exception as e:
        logger.error(f"Conversion error: {e}")
        raise e


def log_page_quality(df: pd.DataFrame, label: str) -> None:
    """
    Emit quick stats for a fetched/combined page to spot gaps or drops.
    """
    if df is None or df.empty:
        logger.debug(f"{label}: empty page")
        return

    try:
        ts = pd.to_datetime(df["dateutc"], unit="ms", utc=True, errors="coerce")
        ts = ts.dropna()
        if ts.empty:
            logger.debug(f"{label}: no valid timestamps")
            return

        n = len(df)
        n_dup = df["dateutc"].duplicated().sum()
        first_ts = ts.min()
        last_ts = ts.max()
        span = last_ts - first_ts

        # check expected 5‑min cadence (not strict—just a hint)
        cadence = ts.sort_values().diff().dropna().value_counts().head(3).to_dict()

        logger.debug(
            f"{label}: n={n}, dup={n_dup}, range=({first_ts})–({last_ts}), span={span}, top_steps={cadence}"
        )
    except Exception as e:
        logger.debug(f"{label}: page-quality log failed: {e}")


def main() -> None:
    """
    Diagnostic routine:
    - Verifies connectivity to Ambient Weather Network: every account's
      `/devices` once (`scan_devices`), naming each account that failed.
    - Lists available devices, their names and accounts; a MAC two
      accounts list is shown once, on the first.
    - Loads existing archive from S3.
    - Prints archive date range (if available).
    - Fetches a 10-record sample using ambient_client.
    - Prints one raw sample record directly from device JSON.
    """
    logger = app_logger("awn_main")

    try:
        scan = scan_devices()
        for account, why in scan.failed.items():
            logger.error(f"❌ Ambient account {account} failed: {why}")
        listed, seen = [], set()
        for found in scan.devices:
            key = str(found.device.get("macAddress", "")).upper()
            if key not in seen:
                seen.add(key)
                listed.append(found)
        if not listed:
            logger.error("❌ No devices found or no connection to Ambient Network.")
            return

        logger.info(f"✅ Connected. Found {len(listed)} device(s).")

        for found in listed:
            device = found.device
            name = device.get("info", {}).get("name", "Unnamed Device")
            mac = device.get("macAddress")

            if not isinstance(mac, str):
                logger.warning(f"⚠️  Skipping device '{name}' — missing MAC address.")
                continue

            logger.info(f"📡 Device: {name} ({mac}) on account {found.account}")

            archive_df = load_archive_for_device(device, "lookout", "parquet")
            if archive_df.empty:
                logger.info("  📂 Archive: empty")
            else:
                logger.info(
                    f"  📂 Archive Range: {archive_df.date.min()} to {archive_df.date.max()}"
                )

            df = get_device_history(mac, limit=10)
            if df.empty:
                logger.warning("  ⚠️  No recent data retrieved.")
            else:
                latest = df["dateutc"].max()
                logger.info(
                    f"  ✅ Retrieved {len(df)} records. Latest timestamp: {latest}"
                )

            # Direct raw access
            raw = device.get("data", [])[:1]
            if raw:
                print("  🧾 Raw sample:\n", json.dumps(raw[0], indent=2))

    except Exception as e:
        logger.exception(f"❌ Exception during diagnostic: {e}")


if __name__ == "__main__":
    main()
