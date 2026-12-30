"""
Canonical dateutc utilities.

Single source of truth for what counts as a valid `dateutc` value
(int64 epoch ms UTC, >= post-2020 floor) and for converting between
`dateutc` and tz-aware datetimes. Every consumer (catchup CLI,
controller's combine_df, UI date logic) goes through this module.

See:
    - GLOSSARY.md  -- domain glossary (dateutc, normalize, post-2020 floor)
    - docs/adr/0001-dateutc-post-2020-floor.md
    - docs/adr/0002-station-local-time-as-analytical-frame.md

Pure transforms only. Importing this module performs no I/O, has no
Streamlit/config side effects.
"""

from __future__ import annotations

import datetime as _dt
from typing import List, Optional, Union

import pandas as pd

from lookout.utils.log_util import app_logger

logger = app_logger(__name__)

POST_2020_MS: int = 1577836800000
"""Minimum legal `dateutc`: 2020-01-01 UTC in epoch ms.

Rows below the floor are corrupt (small positive ints from parquet
truncation, partial writes, API hiccups) and are dropped at normalize
time. See ADR-0001.
"""

DEFAULT_TZ: str = "America/Los_Angeles"
"""IANA tz of the single lookout post today.

Per ADR-0002 the station-local zone is the analytical frame for all
day-granularity reasoning. Persisting per-row tz is deferred work.
"""


INTERVAL_MS: int = 5 * 60 * 1000
"""The station's reading interval: one archived reading per 5-minute slot."""

HOUR_MS: int = 60 * 60 * 1000
"""One hour in epoch ms."""

DAY_MS: int = 24 * HOUR_MS
"""24 hours in epoch ms: a span of elapsed time, not a station-local day."""

STATION_FRESH_MINUTES: int = 15
"""A live reading this old or older is stale: the station has stopped reporting.

Three missed 5-minute reports. The snapshot publishes it as
`stale_after_minutes`, and the site and the iOS app take it from there.
The station heartbeat (`lookout.utils.healthchecks`) and the snapshot's
unusual rule (`lookout.snapshot.feature`) both read it through `is_fresh`.
"""


def is_fresh(
    observed_at_ms: Optional[int],
    now_ms: int,
    max_age_minutes: int = STATION_FRESH_MINUTES,
) -> bool:
    """
    Whether a reading is recent enough to count as the station reporting.

    :param observed_at_ms: The reading's time, epoch ms UTC; None if unknown.
    :param now_ms: The current time, epoch ms UTC.
    :param max_age_minutes: The oldest age that still counts.
    :return: True when the reading is under `max_age_minutes` old.
    """
    if observed_at_ms is None:
        return False
    return now_ms - observed_at_ms < max_age_minutes * 60_000


def _is_valid_archive(df: pd.DataFrame, min_ms: int) -> bool:
    """
    Whether ``df`` is already what `_normalize_full` would return.

    True when `dateutc` is int64, strictly ascending (sorted and unique),
    above zero and at or above ``min_ms``, and the index is the default
    ``RangeIndex(0, n)``. Reads the column without copying it.

    :param df: Non-empty DataFrame with a `dateutc` column.
    :param min_ms: Floor (epoch ms).
    :return: True when normalizing would change nothing.
    """
    col = df["dateutc"]
    if col.dtype != "int64":
        return False
    idx = df.index
    if not (isinstance(idx, pd.RangeIndex) and idx.start == 0 and idx.step == 1):
        return False
    if not (col.is_monotonic_increasing and col.is_unique):
        return False
    return int(col.iloc[0]) > 0 and int(col.iloc[0]) >= min_ms


def normalize(df: pd.DataFrame, *, min_ms: int = POST_2020_MS) -> pd.DataFrame:
    """
    Validate and cast a DataFrame's `dateutc` column to canonical form.

    An already-valid archive (int64 `dateutc`, strictly ascending, at or
    above the floor, default index) is returned as is: the same object,
    no copy. Any other input gets the full work of `_normalize_full`.
    Callers must treat the result as read-only when it may be the input.

    :param df: DataFrame containing a `dateutc` column.
    :param min_ms: Floor (epoch ms) below which rows are dropped.
    :return: DataFrame, dateutc as int64 ms, ascending, deduped.
    """
    if df is None or df.empty or "dateutc" not in df.columns:
        return pd.DataFrame()
    if _is_valid_archive(df, min_ms):
        return df
    return _normalize_full(df, min_ms=min_ms)


def _normalize_full(df: pd.DataFrame, *, min_ms: int = POST_2020_MS) -> pd.DataFrame:
    """
    Validate and cast a DataFrame's `dateutc` column to canonical form.

    Operations (in order):
        1. Coerce `dateutc` to int64 epoch ms UTC. Accepts numeric or
           datetime64 input at any unit, naive (read as UTC) or tz-aware.
        2. Drop rows whose `dateutc` is null, <= 0, or < ``min_ms``.
        3. Sort ascending, stably, so equal stamps keep input order.
        4. De-duplicate on `dateutc`, keeping the last input row.

    Empty input or input lacking a `dateutc` column returns an empty
    DataFrame without raising.

    Logs a single warning per invocation when **invalid** rows are
    dropped (null, <= 0, or below ``min_ms``), including the input
    dtype and a 3-row sample of the original column. Dedup of
    duplicate `dateutc` values is by design and does not warn.

    :param df: DataFrame containing a `dateutc` column.
    :param min_ms: Floor (epoch ms) below which rows are dropped.
        Defaults to ``POST_2020_MS``. Pass ``min_ms=0`` to disable
        the floor (test affordance only -- production callers take
        the default).
    :return: New DataFrame, dateutc as int64 ms, ascending, deduped.
    """
    if df is None or df.empty or "dateutc" not in df.columns:
        return pd.DataFrame()

    original = df["dateutc"]
    original_dtype = str(original.dtype)
    sample = original.head(3).tolist()
    before = len(df)

    if pd.api.types.is_datetime64_any_dtype(original):
        # Cast to ms first: the int64 view of datetime64 counts in its own
        # unit (`datetime64[us]` from parquet or pandas 3, not only ns).
        as_utc = pd.to_datetime(original, utc=True, errors="coerce").dt.as_unit("ms")
        ms = as_utc.astype("int64", copy=False).where(as_utc.notna())
    else:
        ms = pd.to_numeric(original, errors="coerce")

    valid = df.assign(dateutc=ms).dropna(subset=["dateutc"])
    valid["dateutc"] = valid["dateutc"].astype("int64")
    valid = valid[(valid["dateutc"] > 0) & (valid["dateutc"] >= min_ms)]

    invalid_dropped = before - len(valid)
    if invalid_dropped:
        logger.warning(
            "dateutc.normalize: dropped %d of %d row(s) as invalid "
            "(dtype=%s, sample=%s, min_ms=%d)",
            invalid_dropped,
            before,
            original_dtype,
            sample,
            min_ms,
        )

    out = (
        valid.sort_values("dateutc", kind="stable")
        .drop_duplicates(subset="dateutc", keep="last")
        .reset_index(drop=True)
    )

    return out


def to_utc(series: pd.Series) -> pd.Series:
    """Cast int64 ms `dateutc` series to a tz-aware UTC datetime series."""
    return pd.to_datetime(series, unit="ms", utc=True)


def to_local(series: pd.Series, tz: str = DEFAULT_TZ) -> pd.Series:
    """Cast int64 ms `dateutc` series to a tz-aware station-local datetime series."""
    return to_utc(series).dt.tz_convert(tz)


def local_time(ms: int, tz: str = DEFAULT_TZ) -> pd.Timestamp:
    """
    One `dateutc` value as a station-local timestamp.

    The scalar sibling of `to_local`.

    :param ms: Epoch ms UTC.
    :param tz: Station-local IANA tz. Defaults to ``DEFAULT_TZ``.
    :return: tz-aware `pd.Timestamp` in ``tz``.
    """
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").tz_convert(tz)


def day_span(first: _dt.date, last: _dt.date) -> List[_dt.date]:
    """
    Every calendar day from ``first`` to ``last``, inclusive.

    :param first: The first day.
    :param last: The last day.
    :return: The days, oldest first; empty when ``last`` is before ``first``.
    """
    return [first + _dt.timedelta(days=i) for i in range((last - first).days + 1)]


def years_back(day: _dt.date, years: int) -> _dt.date:
    """
    The same date a whole number of years back; Feb 29 as Feb 28.

    The one rule for "this date in an earlier year": the Rain tab's window
    strip and usual wet hours to date both compare against it.

    :param day: The date.
    :param years: How many years back.
    :return: That date.
    """
    if (day.month, day.day) == (2, 29):
        day = day.replace(day=28)
    return day.replace(year=day.year - years)


def from_local_date(
    date: Union[_dt.date, _dt.datetime, pd.Timestamp, str],
    tz: str = DEFAULT_TZ,
) -> int:
    """
    Convert a station-local calendar date to its midnight `dateutc`.

    The one definition of local midnight in epoch ms: the snapshot sections
    use it, and so do sliders that hand the user a local-day boundary and
    need the matching int64 ms UTC for filtering.

    :param date: Calendar date in the station-local zone.
    :param tz: Station-local IANA tz. Defaults to ``DEFAULT_TZ``.
    :return: int64 epoch ms UTC for local midnight on ``date``.
    """
    return int(from_local_date_ts(date, tz).value // 1_000_000)


def from_local_date_ts(
    date: Union[_dt.date, _dt.datetime, pd.Timestamp, str],
    tz: str = DEFAULT_TZ,
) -> pd.Timestamp:
    """
    Convert a station-local calendar date to its midnight UTC `Timestamp`.

    Sibling of `from_local_date` for UI consumers that compare against
    pandas tz-aware datetime columns (rather than int64 ms) and want a
    `pd.Timestamp` directly.

    :param date: Calendar date in the station-local zone.
    :param tz: Station-local IANA tz. Defaults to ``DEFAULT_TZ``.
    :return: tz-aware UTC `pd.Timestamp` for local midnight on ``date``.
    """
    ts = pd.Timestamp(date)
    if ts.tzinfo is None:
        ts = ts.tz_localize(tz)
    else:
        ts = ts.tz_convert(tz)
    return ts.tz_convert("UTC")
