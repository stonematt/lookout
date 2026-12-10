"""
Rain Event Catalog Management

This module provides functionality to detect, catalog, and manage discrete rain events
using Ambient Weather's built-in event detection via the 'eventrainin' field.

Key concepts:
- Rain events are detected by monitoring eventrainin resets (decreases)
- Each event has start/end times, total rainfall, and quality metrics
- Events are stored in Storj for persistence and incremental updates
- Power outages during events are handled gracefully (data continuity maintained)

Mid-event resets:
- When eventrainin drops to a lower non-zero value (the console reset its event,
  usually inside a data gap after an outage), the current event ends at the
  reading before the drop and a new event starts at the drop reading
- The first part's total is the last eventrainin it read; rain that fell inside
  the gap is not estimated, and its quality comes from the gap at its end
- A part ended by such a drop is kept whatever its length or total, because the
  second part restarts lower and the rain would otherwise be lost; the minimum
  duration and rainfall apply to events ending at 0 and at the archive end

Usage:
    catalog = RainEventCatalog("98:CD:AC:22:0D:E5")
    events = catalog.detect_events(archive_df)
    catalog.save_catalog(events)
"""

import json
import uuid
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from lookout.core.event_quality import classify_event_quality
from lookout.storage import storj
from lookout.utils.log_util import app_logger

logger = app_logger(__name__)


def _flag_set(value: object) -> bool:
    """
    Read one ongoing flag, treating None and NaN as not set.

    :param value: The stored flag: a bool, None or NaN.
    :return: True only for a set, truthy flag.
    """
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return bool(value)


def is_event_ongoing(event: Dict) -> bool:
    """
    Whether a catalog event is marked ongoing, at top level or in its flags.

    Catalogs saved before #72 hold `ongoing` NaN on completed events; NaN is
    read as not ongoing. `flags` may be a dict or its JSON text.

    :param event: One catalog row (a dict or a pandas Series).
    :return: True when either the `ongoing` column or `flags["ongoing"]` is set.
    """
    if _flag_set(event.get("ongoing")):
        return True
    flags = event.get("flags")
    if isinstance(flags, str):
        flags = json.loads(flags)
    return isinstance(flags, dict) and _flag_set(flags.get("ongoing"))


def _complete_event(df: pd.DataFrame, current_event: Dict) -> Dict:
    """
    Build a completed event from an open event, ending at its last reading.

    :param df: The sorted archive frame the event's data point indexes refer to.
    :param current_event: The open event: start_time and data_points.
    :return: The event dict, ongoing False.
    """
    last_row = df.iloc[current_event["data_points"][-1]]
    return {
        "event_id": str(uuid.uuid4()),
        "start_time": current_event["start_time"],
        "end_time": last_row["timestamp"],
        "total_rainfall": last_row.get("eventrainin", 0),
        "duration_minutes": (
            last_row["timestamp"] - current_event["start_time"]
        ).total_seconds()
        / 60,
        "data_point_count": len(current_event["data_points"]),
        "ongoing": False,
        "created_at": datetime.now(timezone.utc),
    }


def detect_rain_events(
    archive_df: pd.DataFrame,
    min_event_duration_min: int = 15,
    min_total_rainfall: float = 0.01,
    min_gap_detection_min: int = 5,
) -> List[Dict]:
    """
    Detect rain events using Ambient's eventrainin field resets.

    Algorithm:
    1. Find where eventrainin > 0 (event active)
    2. End the event where eventrainin reaches 0, or drops to a lower non-zero
       value (a console reset); the latter starts a new event at that reading
    3. Group continuous periods into events
    4. Filter by minimum duration and rainfall, except events ended by a
       non-zero drop, which are kept

    :param archive_df: DataFrame with weather data including eventrainin
    :param min_event_duration_min: Minimum event duration in minutes
    :param min_total_rainfall: Minimum total rainfall in inches
    :param min_gap_detection_min: Minimum gap to detect separate events
    :return: List of event dictionaries
    """
    if archive_df.empty or "eventrainin" not in archive_df.columns:
        logger.warning("No eventrainin data available for event detection")
        return []

    df = archive_df.copy().sort_values("dateutc").reset_index()
    df["timestamp"] = pd.to_datetime(df["dateutc"], unit="ms", utc=True)

    events = []
    current_event = None

    logger.debug(f"Analyzing {len(df)} records for rain events...")

    for idx, row in df.iterrows():
        eventrainin = row.get("eventrainin", 0) or 0  # Handle None values
        timestamp = row["timestamp"]

        # Counter fell to a lower non-zero value: the console reset its event
        # (usually inside a gap in the record). End the current event at its
        # last reading and start a new one at this reading.
        if (
            eventrainin > 0
            and current_event is not None
            and eventrainin < current_event["last_eventrainin"] - 0.001
        ):
            event = _complete_event(df, current_event)
            events.append(event)
            logger.debug(
                f"Event split on non-zero drop: {event['duration_minutes']:.1f}min, "
                f"{event['total_rainfall']:.3f}in"
            )
            current_event = None

        # Event start: eventrainin becomes > 0 for first time
        if eventrainin > 0 and current_event is None:
            current_event = {
                "start_time": timestamp,
                "start_eventrainin": eventrainin,
                "last_eventrainin": eventrainin,
                "data_points": [idx],
            }
            logger.debug(f"Event started at {timestamp}")

        # Event continuation: eventrainin still > 0
        elif eventrainin > 0 and current_event is not None:
            current_event["data_points"].append(idx)
            current_event["last_eventrainin"] = eventrainin

        # Event end: eventrainin resets to 0
        elif current_event is not None and eventrainin == 0:
            event = _complete_event(df, current_event)

            # Apply filters
            if (
                event["duration_minutes"] >= min_event_duration_min
                and event["total_rainfall"] >= min_total_rainfall
            ):
                events.append(event)
                logger.debug(
                    f"Event completed: {event['duration_minutes']:.1f}min, {event['total_rainfall']:.3f}in"
                )
            else:
                logger.debug(
                    f"Event filtered out: {event['duration_minutes']:.1f}min, {event['total_rainfall']:.3f}in"
                )

            current_event = None

    # Handle ongoing event at end of data
    if current_event is not None:
        last_row = df.iloc[-1]
        last_eventrainin = last_row.get("eventrainin", 0) or 0

        # Only mark as ongoing if eventrainin is still > 0 at archive end
        is_ongoing = last_eventrainin > 0

        event = {
            "event_id": str(uuid.uuid4()),
            "start_time": current_event["start_time"],
            "end_time": last_row["timestamp"],
            "total_rainfall": last_eventrainin,
            "duration_minutes": (
                last_row["timestamp"] - current_event["start_time"]
            ).total_seconds()
            / 60,
            "data_point_count": len(current_event["data_points"]),
            "ongoing": is_ongoing,
            "created_at": datetime.now(timezone.utc),
        }

        if (
            event["duration_minutes"] >= min_event_duration_min
            and event["total_rainfall"] >= min_total_rainfall
        ):
            events.append(event)
            status = "ongoing" if is_ongoing else "completed at archive boundary"
            logger.info(
                f"Event at archive end ({status}): {event['duration_minutes']:.1f}min, {event['total_rainfall']:.3f}in"
            )

    # Ensure only the chronologically last event is marked as ongoing
    # All other events have definitive ends (other events came after them)
    if len(events) > 0:
        # Sort by end_time to find chronologically last event
        sorted_events = sorted(events, key=lambda e: e["end_time"])

        # Mark all but last as definitely not ongoing
        for i, event in enumerate(sorted_events):
            if i < len(sorted_events) - 1:
                event["ongoing"] = False

        # Update events list with corrected flags
        events = sorted_events

    logger.info(f"Detected {len(events)} rain events")
    return events


class RainEventCatalog:
    """
    Manages rain event detection, storage, and retrieval.

    Provides CRUD operations for rain event catalog stored in Storj.
    Handles incremental updates and data quality validation.
    """

    def __init__(
        self, mac_address: str, file_type: str = "parquet", bucket: str = "lookout"
    ):
        self.mac_address = mac_address
        self.file_type = file_type
        self.bucket = bucket
        self.catalog_path = f"{mac_address}.event_catalog.{file_type}"
        self.backup_path_prefix = f"backups/{mac_address}.event_catalog"

    def _get_storage_client(self):
        """Get S3 client for Storj operations"""
        return storj.get_s3_client()

    def load_catalog(self) -> Optional[pd.DataFrame]:
        """
        Read the stored Event Catalog, by the reader contract (#180).

        One read, no existence check: found returns the catalog, missing
        returns None, and a failed read raises. A stored catalog that cannot
        be parsed counts as failed, so it is never taken for "none stored"
        and rebuilt over (ADR-0004).

        :return: The stored catalog when found; None when none is stored.
        :raises StorageReadError: If the read failed or the catalog is
            corrupt.
        """
        catalog_df = storj.read_df_from_s3(
            self.bucket, self.catalog_path, file_type=self.file_type
        )
        if catalog_df is None:
            logger.info("No Event Catalog stored")
            return None
        logger.info(f"Loaded catalog with {len(catalog_df)} events")
        return catalog_df

    def save_catalog(self, events_df: pd.DataFrame) -> bool:
        """
        Save event catalog to Storj.

        :param events_df: DataFrame with event data
        :return: Success boolean
        """
        try:
            if events_df.empty:
                logger.warning("Attempting to save empty catalog")
                return False

            # Convert timestamps to ensure proper serialization
            events_df = events_df.copy()
            timestamp_cols = ["start_time", "end_time", "created_at", "updated_at"]
            for col in timestamp_cols:
                if col in events_df.columns:
                    events_df[col] = pd.to_datetime(events_df[col], utc=True)

            # Save to parquet in memory
            import io

            buffer = io.BytesIO()
            events_df.to_parquet(buffer, index=False)
            buffer.seek(0)

            # Upload to Storj
            client = self._get_storage_client()
            client.put_object(
                Bucket=self.bucket,
                Key=self.catalog_path,
                Body=buffer.getvalue(),
                ContentType="application/octet-stream",
            )

            logger.info(
                f"Saved catalog with {len(events_df)} events to {self.catalog_path}"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to save catalog: {e}")
            return False

    def backup_catalog(self) -> Optional[str]:
        """
        Copy the stored catalog, as it is, to a timestamped backup.

        By the reader contract (`storj.backup_object`): a corrupt catalog is
        copied unparsed, for inspection.

        :return: The backup path when a catalog was stored and copied; None
            when none is stored.
        :raises BackupError: If the copy failed; the catalog must not be
            saved over then.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_path = f"{self.backup_path_prefix}_{timestamp}.{self.file_type}"
        return storj.backup_object(self.bucket, self.catalog_path, backup_path)

    def detect_and_catalog_events(
        self,
        archive_df: pd.DataFrame,
        backup_existing: bool = True,
        auto_save: bool = True,
    ) -> pd.DataFrame:
        """
        Detect events from archive data and create/update catalog.

        :param archive_df: Complete weather archive DataFrame
        :param backup_existing: Whether to backup existing catalog first
        :param auto_save: Whether to automatically save to storage
        :return: Complete event catalog DataFrame
        :raises BackupError: If a stored catalog could not be backed up;
            nothing is saved then.
        """
        logger.info("Starting event detection and cataloging...")

        # Backup existing catalog if requested and auto-saving
        if auto_save and backup_existing:
            self.backup_catalog()

        # Detect events
        events_list = detect_rain_events(archive_df)

        if not events_list:
            logger.warning("No events detected")
            return pd.DataFrame()

        # Convert to DataFrame
        events_df = pd.DataFrame(events_list)

        # Add quality metrics
        quality_metrics = []
        logger.info("Analyzing event data quality...")

        for idx, event in events_df.iterrows():
            quality = classify_event_quality(event.to_dict(), archive_df)
            quality_metrics.append(quality)

        # Add quality metrics to DataFrame
        quality_df = pd.DataFrame(quality_metrics)
        events_df = pd.concat([events_df, quality_df], axis=1)

        # Add metadata
        events_df["updated_at"] = datetime.now(timezone.utc)
        events_df["catalog_version"] = "1.0"

        # Save catalog if requested
        if auto_save:
            if self.save_catalog(events_df):
                logger.info(f"Successfully cataloged {len(events_df)} rain events")
            else:
                logger.error("Failed to save event catalog")
        else:
            logger.info(
                f"Catalog generated in memory: {len(events_df)} events (not saved)"
            )

        return events_df

    def update_catalog_with_new_data(
        self,
        archive_df: pd.DataFrame,
        existing_catalog: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Update existing catalog with new events from recent archive data.

        If last cataloged event is ongoing (eventrainin > 0), re-detects from that
        event's start to update it with new data. Only creates new event when
        eventrainin resets to 0 or drops to a lower non-zero value.

        :param archive_df: Complete weather archive DataFrame
        :param existing_catalog: Existing catalog DataFrame (will load if None)
        :return: Updated catalog DataFrame
        :raises StorageReadError: If `existing_catalog` is None and the
            stored catalog cannot be read.
        """
        if existing_catalog is None:
            existing_catalog = self.load_catalog()
        if existing_catalog is None:
            existing_catalog = pd.DataFrame()

        if existing_catalog.empty:
            logger.info("No existing catalog, performing full detection")
            return self.detect_and_catalog_events(archive_df, auto_save=False)

        # Sort by start_time to get chronologically last event
        existing_catalog["start_time"] = pd.to_datetime(
            existing_catalog["start_time"], utc=True
        )
        existing_catalog["end_time"] = pd.to_datetime(
            existing_catalog["end_time"], utc=True
        )
        existing_catalog = existing_catalog.sort_values("start_time").reset_index(
            drop=True
        )
        last_event = existing_catalog.iloc[-1]

        is_ongoing = is_event_ongoing(last_event)

        # Determine where to start re-detection
        archive_copy = archive_df.copy()
        archive_copy["timestamp"] = pd.to_datetime(
            archive_copy["dateutc"], unit="ms", utc=True
        )

        if is_ongoing:
            # Re-detect from ongoing event's start to update with new data
            redetect_from = pd.to_datetime(last_event["start_time"], utc=True)
            logger.info(
                f"Last event ongoing: {last_event.get('event_id', 'unknown')[:8]}, "
                f"started {redetect_from}, was {last_event['total_rainfall']:.3f}\" / "
                f"{last_event['duration_minutes']/60:.1f}h"
            )
            logger.info(f"Re-detecting from {redetect_from} to include new data")

            # Remove ongoing event from catalog (will be replaced with updated version)
            existing_catalog = existing_catalog.iloc[:-1].copy()
        else:
            # Normal case: detect new events after last completed event.
            # Strictly after its end: when it ended on a non-zero drop, the
            # end reading is above 0 and would open a phantom event.
            redetect_from = last_event["end_time"]
            logger.info(
                f"Last event completed at {redetect_from}, detecting new events"
            )

        # Get data for detection (>= to include ongoing event data)
        if is_ongoing:
            mask = archive_copy["timestamp"] >= redetect_from
        else:
            mask = archive_copy["timestamp"] > redetect_from
        detection_data = archive_copy[mask].copy()

        if detection_data.empty:
            logger.debug("No new data to process")
            return existing_catalog

        logger.debug(f"Processing {len(detection_data)} records from {redetect_from}")

        # Detect events (will either update ongoing event or find new ones)
        new_events = detect_rain_events(detection_data)

        if not new_events:
            if is_ongoing:
                logger.warning(
                    "Ongoing event removed but no events detected in re-scan - "
                    "this may indicate data quality issues"
                )
            else:
                logger.debug("No new events detected")
            return existing_catalog

        # Convert to DataFrame and add quality metrics
        new_events_df = pd.DataFrame(new_events)

        quality_metrics = []
        for idx, event in new_events_df.iterrows():
            quality = classify_event_quality(event.to_dict(), archive_df)
            quality_metrics.append(quality)

        quality_df = pd.DataFrame(quality_metrics)
        new_events_df = pd.concat([new_events_df, quality_df], axis=1)
        new_events_df["updated_at"] = datetime.now(timezone.utc)
        new_events_df["catalog_version"] = "1.0"

        # Merge with existing catalog
        updated_catalog = pd.concat(
            [existing_catalog, new_events_df], ignore_index=True
        )
        updated_catalog = updated_catalog.sort_values("start_time").reset_index(
            drop=True
        )

        # Log results
        if is_ongoing:
            updated_event = new_events_df.iloc[0]
            event_status = (
                "ongoing" if updated_event.get("ongoing", False) else "completed"
            )
            logger.info(
                f"Updated event: now {updated_event['total_rainfall']:.3f}\" / "
                f"{updated_event['duration_minutes']/60:.1f}h, status={event_status}"
            )
            if len(new_events) > 1:
                logger.info(
                    f"Also detected {len(new_events)-1} new events after updated event"
                )
            logger.info(f"Total events in catalog: {len(updated_catalog)}")
        else:
            logger.info(
                f"Added {len(new_events)} new events to catalog (total: {len(updated_catalog)})"
            )

        return updated_catalog

    def get_events_in_period(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """
        Retrieve events within specified date range.

        :param start_date: Start of date range (timezone-aware)
        :param end_date: End of date range (timezone-aware)
        :return: Filtered event DataFrame
        """
        catalog_df = self.load_catalog()

        if catalog_df.empty:
            return pd.DataFrame()

        # Ensure timestamps are datetime objects
        catalog_df["start_time"] = pd.to_datetime(catalog_df["start_time"], utc=True)
        catalog_df["end_time"] = pd.to_datetime(catalog_df["end_time"], utc=True)

        # Filter by date range
        mask = (catalog_df["start_time"] >= start_date) & (
            catalog_df["start_time"] <= end_date
        )

        filtered_df = catalog_df[mask]
        return (
            filtered_df.copy()
            if isinstance(filtered_df, pd.DataFrame)
            else pd.DataFrame()
        )

    def get_event_by_id(self, event_id: str) -> Optional[Dict]:
        """
        Retrieve specific event by ID.

        :param event_id: Event UUID string
        :return: Event dictionary or None if not found
        """
        catalog_df = self.load_catalog()

        if catalog_df.empty:
            return None

        event_rows = catalog_df[catalog_df["event_id"] == event_id]

        if event_rows.empty:
            return None

        return event_rows.iloc[0].to_dict()

    def get_event_data(self, event_id: str, archive_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract raw weather data for specific event.

        :param event_id: Event UUID string
        :param archive_df: Complete archive DataFrame
        :return: Weather data for event period
        """
        event = self.get_event_by_id(event_id)

        if not event:
            return pd.DataFrame()

        # Extract event data using timestamps
        archive_copy = archive_df.copy()
        archive_copy["timestamp"] = pd.to_datetime(
            archive_copy["dateutc"], unit="ms", utc=True
        )
        start_time = pd.to_datetime(event["start_time"], utc=True)
        end_time = pd.to_datetime(event["end_time"], utc=True)

        mask = (archive_copy["timestamp"] >= start_time) & (
            archive_copy["timestamp"] <= end_time
        )
        event_slice = archive_copy[mask].sort_values("timestamp")

        if event_slice.empty:
            logger.error(
                f"No data found for event {event_id} in time range "
                f"{start_time} to {end_time}"
            )
            return pd.DataFrame()

        # Remove temporary timestamp column
        event_slice = event_slice.drop(columns=["timestamp"])
        return event_slice.copy()

    def save_if_events_completed(
        self, stored_catalog: Optional[pd.DataFrame], updated_catalog: pd.DataFrame
    ) -> bool:
        """
        Save the updated catalog when it holds a completed event the stored
        one does not, backing up the stored one first.

        That covers a stored ongoing event that has completed, and an event
        that started (and completed) after the last save. With no stored
        catalog, the first completed event seeds one. See `newly_completed`.

        The stored catalog is backed up first. The copy ends in its own read
        outcome (`backup_catalog`): it copies only a catalog that is found,
        whatever `stored_catalog` holds, so a stored catalog with no events
        is backed up too, and a missing one copies nothing. If the copy
        fails, `BackupError` propagates and nothing is saved; the next run
        finds the same events and tries again.

        :param stored_catalog: The catalog as stored; None or empty when it
            holds no event.
        :param updated_catalog: The catalog brought up to the archive.
        :return: True if saved, False otherwise.
        :raises BackupError: If the stored catalog could not be backed up.
        """
        completed = newly_completed(stored_catalog, updated_catalog)
        if completed.empty:
            return False

        for _, event in completed.iterrows():
            logger.info(
                f"Event completed: started {event['start_time']}, "
                f"{event['total_rainfall']:.3f}\" over "
                f"{event['duration_minutes'] / 60:.1f}h"
            )
        try:
            self.backup_catalog()
        except storj.BackupError:
            logger.error("Event Catalog backup failed; not saving (next run retries)")
            raise
        saved = self.save_catalog(updated_catalog)
        if saved:
            logger.info(
                f"Catalog auto-saved to Storj ({len(completed)} event(s) completed)"
            )
        return saved


def _completed_starts(catalog: Optional[pd.DataFrame]) -> pd.Series:
    """The start of each completed event in a catalog, UTC; empty if none."""
    if catalog is None or catalog.empty:
        return pd.Series([], dtype="datetime64[ns, UTC]")
    completed = [not is_event_ongoing(row) for _, row in catalog.iterrows()]
    return pd.to_datetime(catalog.loc[completed, "start_time"], utc=True)


def newly_completed(
    stored: Optional[pd.DataFrame], updated: pd.DataFrame
) -> pd.DataFrame:
    """
    The completed events in `updated` that `stored` has no completed event for.

    Events are matched by `start_time`, not `event_id`: re-detecting an
    ongoing event mints a new id every run, while its start stays put.

    :param stored: The catalog as stored; None or empty when none is.
    :param updated: The catalog brought up to the archive.
    :return: Those rows of `updated`, in start order; empty when none.
    """
    if updated is None or updated.empty:
        return pd.DataFrame()
    known = set(_completed_starts(stored))
    starts = _completed_starts(updated)
    new = starts[~starts.isin(known)]
    return updated.loc[new.sort_values().index]


def filter_events(
    events: pd.DataFrame,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    qualities: Optional[Sequence[str]] = None,
    min_rainfall: float = 0.0,
) -> pd.DataFrame:
    """
    The Rain Events tab's filters, applied to an Event Catalog.

    :param events: The catalog (or any frame with its columns).
    :param start: Keep events starting at or after this time, tz-aware.
    :param end: Keep events starting before this time, tz-aware.
    :param qualities: Keep only these `quality_rating` values; None keeps all.
    :param min_rainfall: Keep events with at least this `total_rainfall`.
    :return: The kept rows, in their original order.
    """
    if events.empty:
        return events.copy()
    mask = pd.Series(True, index=events.index)
    starts = pd.to_datetime(events["start_time"], utc=True)
    if start is not None:
        mask &= starts >= start
    if end is not None:
        mask &= starts < end
    if qualities is not None:
        mask &= events["quality_rating"].isin(list(qualities))
    mask &= events["total_rainfall"] >= min_rainfall
    return events.loc[mask].copy()


def summarize_events(events: pd.DataFrame) -> Dict[str, Optional[float]]:
    """
    The Rain Events tab's summary metrics over a set of events.

    :param events: Catalog rows, usually from `filter_events`.
    :return: `count`, `total_in`, `median_in` and `mean_duration_minutes`;
        the median and mean are None when there are no events.
    """
    if events.empty:
        return {
            "count": 0,
            "total_in": 0.0,
            "median_in": None,
            "mean_duration_minutes": None,
        }
    return {
        "count": int(len(events)),
        "total_in": float(events["total_rainfall"].sum()),
        "median_in": float(events["total_rainfall"].median()),
        "mean_duration_minutes": float(events["duration_minutes"].mean()),
    }


__all__ = [
    "RainEventCatalog",
    "detect_rain_events",
    "classify_event_quality",
    "filter_events",
    "is_event_ongoing",
    "newly_completed",
    "summarize_events",
]
