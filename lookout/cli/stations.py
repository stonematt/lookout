"""
stations.py: the station inventory's one writer, as a command (ADR-0006).

Usage:
    python -m lookout.cli.stations scan [--bucket lookout]
    python -m lookout.cli.stations add <MAC> [--bucket lookout]

Commands:
    scan  List every device on every Ambient account (MAC, Ambient name and
          account name), marking which are in the station inventory, and
          any inventory station no account lists. An account whose key
          failed is named, with why, and its devices are not listed.
          Writes nothing.
    add   Add one station. It must be on an Ambient account (the first
          account, in list order, that lists it; the report names it) and
          not in the inventory. Then it gets an archive, built with that
          account's key: one stored for the MAC is
          adopted as it is, never rewritten; with none stored, the first
          archive is built from Ambient's history, from the earliest
          reading Ambient holds forward to the newest across gaps of any
          length (#753), and created through the
          archive store (`archive_store.open` adopts, `archive_store.create`
          builds; a failed read is never taken for no archive). The
          inventory is backed up before the archive step, so a failed
          backup writes nothing, and the station is appended after it, so
          a failed backfill leaves the inventory as it was.
          The first add seeds the inventory, and that station is the
          default station. Running `add` again adopts an archive that a
          failed inventory write left behind.

`add` is an archive writer: it takes the archive-writer lock (#244) before
any work, and exits 1 naming the lock file when another writer holds it.
`scan` takes no lock. Every Ambient request goes through the client's
throttle (a second before each). The accounts are the named Ambient accounts
(`secrets_loader.get_ambient_accounts`); output names an account only by its
name, never its key. Exit status: 0 done, 1 refused or failed.
"""

import argparse
import sys
from typing import Callable, Dict, List, Optional

import pandas as pd

import lookout.api.awn_controller as awn
from lookout.api.ambient_client import DeviceScan, StationNotFoundError, scan_devices
from lookout.config import DEFAULT_BUCKET
from lookout.storage import archive_store, station_inventory, storj
from lookout.utils.archive_lock import ArchiveLockHeld, writer_lock
from lookout.utils.log_util import app_logger

logger = app_logger(__name__, log_file="stations.log")

STAMP = "%Y-%m-%d %H:%M"


class Refused(RuntimeError):
    """The command was refused before it wrote anything."""


def emit(line: str = "") -> None:
    """
    Print one line of the command's report to stdout.

    :param line: The text.
    """
    print(line, flush=True)


def device_name(device: Dict) -> str:
    """
    A device's Ambient name.

    :param device: A `/devices` entry.
    :return: `info.name`, or "(unnamed)".
    """
    return str((device.get("info") or {}).get("name") or "(unnamed)")


def failures(scan: DeviceScan) -> List[str]:
    """
    One line per account whose `/devices` failed, by name, never by key.

    :param scan: The accounts' devices.
    :return: The lines, in account order.
    """
    return [f"Account {name} failed: {why}" for name, why in scan.failed.items()]


def account_devices() -> DeviceScan:
    """
    Every account's devices, refusing when no account lists one.

    :return: The scan, each device tagged with its account.
    :raises Refused: If no account lists a device: every account failed
        (each named), or none has a station.
    """
    scan = scan_devices()
    if scan.devices:
        return scan
    if scan.failed:
        raise Refused("Ambient returned no devices. " + " ".join(failures(scan)))
    raise Refused(
        "Ambient returned no devices (API error, wrong keys, or no station "
        "on the account)"
    )


def span(archive: pd.DataFrame) -> str:
    """
    An archive's reach, for the report.

    :param archive: A normalized archive.
    :return: "<n> readings, <oldest> to <newest> UTC".
    """
    oldest = pd.to_datetime(int(archive["dateutc"].min()), unit="ms", utc=True)
    newest = pd.to_datetime(int(archive["dateutc"].max()), unit="ms", utc=True)
    return (
        f"{len(archive)} readings, {oldest.strftime(STAMP)} to "
        f"{newest.strftime(STAMP)} UTC"
    )


def cmd_scan(args: argparse.Namespace) -> int:
    """
    List every account's devices and mark inventory membership; write nothing.

    :param args: Parsed arguments.
    :return: 0.
    :raises Refused: If no account lists a device.
    :raises StorageReadError: If the inventory read failed or it is corrupt.
    """
    scan = account_devices()
    inventory = station_inventory.read_inventory(args.bucket)

    if len(scan.accounts) == 1:
        emit(f"Devices on the Ambient account: {len(scan.devices)}")
    else:
        emit(
            f"Devices on the Ambient accounts ({', '.join(scan.accounts)}): "
            f"{len(scan.devices)}"
        )
    for line in failures(scan):
        emit(f"{line}; its devices are not listed.")
    # The account each MAC is used from: the first, in list order, to list it.
    used_from: Dict[str, str] = {}
    for listed in scan.devices:
        mac = str(listed.device.get("macAddress", ""))
        position = inventory.position(mac) if inventory else None
        if mac.upper() in used_from:
            mark = f"also on account {used_from[mac.upper()]}, which is used"
        elif position is None:
            mark = "not in the inventory"
        else:
            mark = f"in the inventory, #{position}"
            if position == 1:
                mark += " (default station)"
        used_from.setdefault(mac.upper(), listed.account)
        name = device_name(listed.device)
        emit(f"  {mac:<17}  {name:<24}  {listed.account:<12}  {mark}")

    if inventory is None:
        emit("No station inventory is stored yet; the first `add` seeds it.")
        return 0
    if scan.failed:
        absent = "(not on a working account)"
    elif len(scan.accounts) == 1:
        absent = "(not on the account)"
    else:
        absent = "(not on any account)"
    for mac in inventory.macs:
        if mac.upper() not in used_from:
            emit(f"  {mac:<17}  {absent:<24}  {'':<12}  in the inventory")
    emit(f"Station inventory: {', '.join(inventory.macs)}")
    return 0


def give_archive(bucket: str, device: Dict) -> None:
    """
    Make sure a station has an archive: adopt a stored one, or build it.

    :param bucket: The bucket.
    :param device: The station's `/devices` entry.
    :raises StorageReadError: If the archive read failed, or a stored
        archive is corrupt or holds no valid reading; nothing is written.
    :raises Refused: If Ambient holds no reading for the station.
    :raises AmbientRequestError: If a history page request failed.
    :raises ArchiveExists: If an archive appeared between the two reads;
        nothing is written.
    :raises StorageWriteError: If the save failed.
    """
    mac = device["macAddress"]
    try:
        # Adopting reads through the archive store, with every load's checks.
        adopted = archive_store.open(bucket, mac)
    except storj.ArchiveMissing:
        pass  # only a found-nothing read builds; a failed one raises (ADR-0004)
    else:
        emit(f"Adopted the stored archive, unchanged: {span(adopted.archive)}.")
        return

    emit(f"No archive stored for {mac}; building it from Ambient's history.")
    fetched = awn.fetch_full_history(device)
    try:
        created = archive_store.create(bucket, mac, fetched)
    except archive_store.NoReadings:
        raise Refused(
            f"Ambient holds no readings for {mac}; nothing to archive"
        ) from None
    emit(f"Built and saved the first archive: {span(created.archive)}.")


def cmd_add(args: argparse.Namespace) -> int:
    """
    Add a station: check it, give it an archive, then append it.

    :param args: Parsed arguments; `args.mac` is the station.
    :return: 0 when added.
    :raises Refused: If no account lists the MAC (the refusal names the
        MACs they do list), the MAC is already in the inventory, or Ambient
        holds no reading for it.
    :raises StorageReadError: If the inventory or archive read failed.
    :raises BackupError: If the inventory backup failed.
    :raises StorageWriteError: If a save failed.
    """
    scan = account_devices()
    try:
        found = scan.locate(args.mac)
    except StationNotFoundError:
        wanted = args.mac.strip().upper()
        listed = ", ".join(scan.macs())
        if len(scan.accounts) == 1 and not scan.failed:
            raise Refused(
                f"{wanted} is not on the Ambient account (it lists: {listed})"
            ) from None
        raise Refused(
            " ".join(
                [f"{wanted} is not on any Ambient account (they list: {listed})."]
                + failures(scan)
            )
        ) from None
    for line in failures(scan):
        emit(line)
    device = found.device
    mac = device["macAddress"]
    name = device_name(device)
    emit(f"Found {mac} ({name}) on Ambient account {found.account}.")
    inventory = station_inventory.read_inventory(args.bucket)
    if inventory is not None and mac in inventory:
        raise Refused(
            f"{mac} ({name}) is already in the station inventory, "
            f"#{inventory.position(mac)}"
        )

    # Backup, then the archive, then the inventory write: a failed backup
    # writes nothing, and a failed backfill leaves the inventory as it was.
    written = station_inventory.append_station(
        args.bucket,
        mac,
        inventory,
        before_write=lambda: give_archive(args.bucket, device),
    )
    if inventory is None:
        emit(f"Seeded the station inventory with {mac} ({name}), the default station.")
    else:
        emit(
            f"Added {mac} ({name}) to the station inventory, #{len(written.macs)}; "
            "the previous inventory is backed up under backups/."
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """
    The command line.

    :return: The parser, one subparser per command.
    """
    parser = argparse.ArgumentParser(description="The station inventory.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(
        name: str, handler: Callable[[argparse.Namespace], int], help_: str
    ) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_)
        sub.add_argument("--bucket", default=DEFAULT_BUCKET, help="S3 bucket name")
        sub.set_defaults(handler=handler)
        return sub

    command("scan", cmd_scan, "List every account's devices; write nothing")
    add = command("add", cmd_add, "Add a station to the inventory")
    add.add_argument("mac", help="The station's MAC, as `scan` lists it")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """
    The shell entry point; `add` holds the archive-writer lock.

    :param argv: Arguments, without the program name; `sys.argv` when None.
    :return: The exit status: 0 done, 1 refused or failed.
    """
    args = build_parser().parse_args(argv)
    try:
        with writer_lock(saves=args.command == "add"):
            return args.handler(args)
    except ArchiveLockHeld as e:
        emit(f"{e}; {args.command} did nothing.")
        return 1
    except Refused as e:
        emit(f"Refused: {e}")
        return 1
    except Exception as e:
        logger.exception(f"{args.command} failed: {e}")
        emit(f"{args.command} failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
