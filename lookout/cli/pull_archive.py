#!/usr/bin/env python3
"""
pull_archive.py: Pull weather data archive from S3 to local storage for offline analysis.

This script downloads the parquet archive from S3 and saves it locally in the data/ directory,
enabling fast offline analysis without cloud round-trips.

Usage:
    python pull_archive.py [--bucket lookout] [--station 98:CD:AC:22:0D:E5]

`--device-mac` is the older name of `--station`. The station is found on
whichever Ambient account lists it (#749).
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

import lookout.api.awn_controller as awn
import lookout.storage.storj as sj
from lookout.api.ambient_client import get_station_device
from lookout.storage.station_inventory import resolve_station
from lookout.utils.log_util import app_logger

logger = app_logger(__name__)

# Ensure data directory exists (repo root)
DATA_DIR = Path(__file__).parent.parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def get_device_info(
    bucket_name: str, mac_address: Optional[str] = None
) -> Tuple[str, str, Dict]:
    """
    Get the station's (mac, name, device) from the Ambient API.

    :param bucket_name: The bucket holding the station inventory.
    :param mac_address: A station to pull instead of the default station.
    :return: The station's MAC, name and device dict.
    :raises StationNotInInventory: If a MAC is given that the station
        inventory does not list.
    :raises StorageReadError: If the station inventory cannot be read.
    :raises StationNotFoundError: If the account does not list that station.
    """
    device = get_station_device(resolve_station(bucket_name, mac_address))

    mac = device.get("macAddress")
    name = device.get("info", {}).get("name", "Unnamed Device")
    return mac, name, device


def pull_archive_to_local(bucket_name: str, mac_address: str = None) -> str:
    """
    Pull archive from S3 and save locally.

    Returns path to local parquet file.
    """
    mac, name, device = get_device_info(bucket_name, mac_address)
    logger.info(f"Pulling archive for: {name} ({mac})")

    # Load archive from S3
    archive_df = awn.load_archive_for_device(device, bucket=bucket_name)

    if archive_df is None or archive_df.empty:
        logger.warning("No archive data found")
        return ""

    logger.info(f"Archive contains {len(archive_df)} records")

    # Save locally
    local_path = DATA_DIR / f"{mac.replace(':', '-')}.parquet"
    archive_df.to_parquet(local_path, index=False)
    logger.info(f"Archive saved to: {local_path}")

    # Show date range
    if "dateutc" in archive_df.columns:
        min_ms = archive_df["dateutc"].min()
        max_ms = archive_df["dateutc"].max()
        min_date = pd.to_datetime(min_ms, unit="ms", utc=True)
        max_date = pd.to_datetime(max_ms, unit="ms", utc=True)
        logger.info(f"Date range: {min_date} to {max_date}")

    return str(local_path)


def main() -> None:
    """
    Pull one station's archive from Storj to local storage.

    Reads `--bucket` and `--station` (the default station without it) from
    the command line. Exits 1 when the pull raises, a `--station` not in the
    station inventory included; an empty archive is reported and exits 0.

    :return: None.
    """
    parser = argparse.ArgumentParser(
        description="Pull weather archive from S3 to local storage"
    )
    parser.add_argument("--bucket", type=str, default="lookout", help="S3 bucket name")
    parser.add_argument(
        "--station",
        "--device-mac",
        dest="device_mac",
        metavar="MAC",
        type=str,
        help="Station to pull; must be in the station inventory "
        "(default: the default station)",
    )
    args = parser.parse_args()

    try:
        local_path = pull_archive_to_local(args.bucket, args.device_mac)
        if local_path:
            print(f"✅ Archive pulled to: {local_path}")
        else:
            print("❌ No archive data found")
    except Exception as e:
        logger.exception(f"Failed to pull archive: {e}")
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
