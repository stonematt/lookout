"""
The diagnostics CLI (#104): `lookout.cli.diagnostics`.

The station is the shared SCENARIO week (a carryover gap and a plain gap)
seeded in the moto bucket by `tests.test_catchup.catchup_station`, with the
fake Ambient API serving `/devices` and history. Nothing here touches a real
secret or the live Storj.
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Optional, Tuple

import pandas as pd
import pytest

from lookout.api import ambient_client
from lookout.api import awn_controller as awn
from lookout.cli import diagnostics
from lookout.core import rain_corrections
from lookout.core.rain_events import RainEventCatalog
from lookout.storage import storj
from lookout.utils.archive_lock import hold_archive_lock
from tests.fixtures.ambient import (
    KURT_KEY,
    MATT_KEY,
    FakeResponse,
    devices_body,
    on_two_accounts,
    to_ambient_records,
)
from tests.fixtures.archive import (
    FAKE_MAC,
    SCENARIO,
    Gap,
    RainSpell,
    build_archive,
    scenario_archive,
)
from tests.fixtures.storage import BUCKET, FROZEN_DAY, flaky_storj, seed_inventory
from tests.test_refresh import SECOND_MAC, second_device
from tests.test_catchup import (  # noqa: F401 (catchup_station is a fixture)
    ARCHIVE_KEY,
    CatchupStation,
    catchup_station,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NOW = "2026-01-11T09:00:00Z"
BACKUP_KEY = f".backups/{FAKE_MAC}/{FROZEN_DAY}/{ARCHIVE_KEY}"
CATALOG_KEY = f"{FAKE_MAC}.energy_catalog.parquet"
CATALOG_BACKUP_KEY = f".backups/{FAKE_MAC}.energy_catalog/{FROZEN_DAY}/{CATALOG_KEY}"
EVENT_KEY = f"{FAKE_MAC}.event_catalog.parquet"
CORRUPT_CATALOG = b"not a parquet file"
CARRY_GAP_LINE = "2026-01-09 06:55  2026-01-09 09:00"
PLAIN_GAP_LINE = "2026-01-10 17:55  2026-01-10 22:00"
RAIN_COUNTERS = ["dailyrainin", "weeklyrainin", "monthlyrainin", "yearlyrainin"]


@pytest.fixture
def seed(catchup_station) -> Callable[..., CatchupStation]:  # noqa: F811
    """
    Seed the SCENARIO week: archive in the bucket, `lastData` at its newest row.

    :return: `seed(history=())`: `history` is what Ambient serves for fills.
    """

    def _seed(history: Optional[pd.DataFrame] = None) -> CatchupStation:
        archive = scenario_archive()
        records = [] if history is None else to_ambient_records(history)
        last = to_ambient_records(archive.head(1))[0]
        return catchup_station(
            archive=archive, history=records, devices=devices_body(last), now=NOW
        )

    return _seed


SECOND_ROWS = 300  # the second station's archive: the newest of the first's


def with_second_station(station: CatchupStation) -> None:
    """
    Add Salmon Run to the account, the inventory (second) and the bucket.

    Its archive is the first station's newest `SECOND_ROWS` rows, so the two
    stations tell apart by row count.

    :param station: The seeded fixture station.
    """
    (first,) = station.replay.devices
    station.replay.devices = [second_device(first), first]
    storj.save_df_to_s3(
        station.archive.head(SECOND_ROWS), BUCKET, f"{SECOND_MAC}.parquet"
    )
    seed_inventory(FAKE_MAC, SECOND_MAC)


def run(argv: List[str], capsys: pytest.CaptureFixture) -> Tuple[int, str]:
    """
    Run the CLI as the shell does.

    :param argv: Arguments after the program name; `--bucket` is added.
    :param capsys: pytest's capture.
    :return: The exit status and stdout.
    """
    capsys.readouterr()
    status = diagnostics.main([argv[0], "--bucket", BUCKET, *argv[1:]])
    return status, capsys.readouterr().out


class TestGaps:
    def test_lists_both_scenario_gaps_oldest_first(self, seed, capsys):
        seed()

        status, out = run(["gaps"], capsys)

        assert status == 0
        assert "Gaps over 30 minutes: 2" in out
        assert out.index(CARRY_GAP_LINE) < out.index(PLAIN_GAP_LINE)
        assert "125" in out  # carryover gap: 06:55 to 09:00
        assert "245" in out  # plain gap: 17:55 to 22:00

    def test_threshold_drops_the_shorter_gap(self, seed, capsys):
        seed()

        status, out = run(["gaps", "--threshold", "200"], capsys)

        assert status == 0
        assert "Gaps over 200 minutes: 1" in out
        assert PLAIN_GAP_LINE in out
        assert CARRY_GAP_LINE not in out

    def test_a_date_window_keeps_only_gaps_inside_it(self, seed, capsys):
        seed()

        status, out = run(["gaps", "--since", "2026-01-10"], capsys)

        assert status == 0
        assert "Gaps over 30 minutes: 1" in out
        assert PLAIN_GAP_LINE in out


class TestStationFlag:
    """`--station` picks the station; none means the default; unknown is refused."""

    def test_without_it_the_default_station_is_used(self, seed, capsys):
        with_second_station(seed())

        status, out = run(["gaps"], capsys)

        assert status == 0
        assert f"Station {FAKE_MAC}, " in out
        assert f"{SECOND_ROWS} archive rows" not in out

    @pytest.mark.parametrize("spelling", [SECOND_MAC, SECOND_MAC.lower()])
    def test_it_picks_the_second_station(self, seed, capsys, spelling):
        with_second_station(seed())

        status, out = run(["gaps", "--station", spelling], capsys)

        assert status == 0
        assert f"Station {SECOND_MAC}, {SECOND_ROWS} archive rows" in out

    @pytest.mark.parametrize(
        "argv",
        [
            ["gaps"],
            ["coverage"],
            ["status"],
            ["last-record"],
            ["fill-gap", "--index", "0"],
            ["fill-gap", "--index", "0", "--dry-run"],
            ["fill-history"],
            ["fill-history", "--dry-run"],
            ["energy-catalog", "--save"],
            ["event-catalog", "--save"],
        ],
    )
    def test_a_mac_outside_the_inventory_is_refused_before_ambient_or_a_write(
        self, seed, capsys, argv
    ):
        station = seed()
        with_second_station(station)
        keys = station.keys()
        station.replay.calls.clear()

        status, out = run([*argv, "--station", "00:00:00:00:00:99"], capsys)

        assert status == 1
        assert "Refused: Station 00:00:00:00:00:99 is not in the station" in out
        assert station.replay.calls == []
        assert station.keys() == keys

    def test_the_station_flag_reaches_the_live_reading_and_status(self, seed, capsys):
        with_second_station(seed())

        _, last = run(["last-record", "--station", SECOND_MAC], capsys)
        _, state = run(["status", "--station", SECOND_MAC], capsys)

        assert f"Station {SECOND_MAC}" in last
        assert f"Station {SECOND_MAC}" in state
        assert f"Archive: {SECOND_ROWS} rows" in state

    def test_a_fill_dry_run_on_the_second_station_reads_its_archive(self, seed, capsys):
        station = seed()
        with_second_station(station)

        status, out = run(
            ["fill-gap", "--station", SECOND_MAC, "--index", "0", "--dry-run"], capsys
        )

        assert status == 0
        assert "Dry run" in out
        assert "No gap" not in out

    @pytest.mark.parametrize(
        "argv",
        [
            ["status"],
            ["last-record"],
            ["fill-gap", "--index", "0", "--dry-run"],
        ],
    )
    def test_a_station_on_the_second_account_is_found_there(
        self, seed, capsys, caplog, monkeypatch, argv
    ):
        # Named accounts (#749): Salmon Run is on `kurt`, the second account.
        station = seed()
        with_second_station(station)
        on_two_accounts(monkeypatch, station.replay, [FAKE_MAC], [SECOND_MAC])

        status, out = run([*argv, "--station", SECOND_MAC], capsys)

        assert status == 0
        assert f"Station {SECOND_MAC}" in out or "Dry run" in out
        assert [params["apiKey"] for _, params in station.replay.calls] == [
            MATT_KEY,
            KURT_KEY,
        ]
        for key in (MATT_KEY, KURT_KEY):
            assert key not in out and key not in caplog.text


class TestFillGap:
    def test_dry_run_fetches_and_writes_nothing(self, seed, capsys):
        station = seed()
        keys = station.keys()

        status, out = run(["fill-gap", "--index", "1", "--dry-run"], capsys)

        assert status == 0
        assert "Dry run" in out
        assert "2026-01-10 17:55" in out
        assert station.keys() == keys
        # Only the device list was asked for, never history.
        assert [path for path, _ in station.replay.calls] == ["/devices"]
        assert len(station.stored()) == len(station.archive)

    def test_fills_the_gap_after_backing_up_the_archive(self, seed, capsys):
        truth = build_archive(
            SCENARIO.start, SCENARIO.end, rain=SCENARIO.rain, gaps=SCENARIO.gaps[:1]
        )
        station = seed(history=truth)
        before = len(station.archive)

        status, out = run(["fill-gap", "--index", "1"], capsys)

        assert status == 0
        assert f"Merged {len(truth) - before} added, 0 filled, 0 updated" in out
        assert len(station.stored()) == len(truth)
        assert BACKUP_KEY in station.keys()
        backed_up = storj.get_df_from_s3(BUCKET, BACKUP_KEY, file_type="parquet")
        assert len(backed_up) == before

    def test_a_fill_saves_the_rain_counters_raw(self, seed, capsys):
        """
        With a corrections catalog stored, a fill and save leaves every
        stored rain counter raw (#95), archived rows and fetched rows alike.
        """
        truth = build_archive(
            SCENARIO.start, SCENARIO.end, rain=SCENARIO.rain, gaps=SCENARIO.gaps[:1]
        )
        station = seed(history=truth)
        rain_corrections.save_catalog(
            {"corrections": rain_corrections.detect_carryovers(truth)}, FAKE_MAC
        )

        status, _ = run(["fill-gap", "--index", "1"], capsys)

        assert status == 0
        merged = station.stored().merge(truth, on="dateutc", suffixes=("", "_raw"))
        assert len(merged) == len(truth)
        for col in RAIN_COUNTERS:
            assert (merged[col] - merged[col + "_raw"]).abs().max() < 1e-9

    @pytest.mark.parametrize(
        "fail", [{"write": ARCHIVE_KEY}, {"copy": True}], ids=["save", "backup"]
    )
    def test_a_failed_save_or_backup_fails_and_claims_nothing(
        self, seed, capsys, monkeypatch, fail
    ):
        """#160: no "saved" line and a non-zero exit when storage refuses."""
        truth = build_archive(
            SCENARIO.start, SCENARIO.end, rain=SCENARIO.rain, gaps=SCENARIO.gaps[:1]
        )
        station = seed(history=truth)
        flaky_storj(monkeypatch, station.s3, **fail)

        status, out = run(["fill-gap", "--index", "1"], capsys)

        assert status == 1
        assert "Merged" not in out
        assert "fill-gap failed" in out
        assert len(station.stored()) == len(station.archive)

    def test_a_failed_archive_read_fails_the_fill_and_saves_nothing(
        self, seed, capsys, monkeypatch
    ):
        station = seed()
        keys = station.keys()
        flaky_storj(monkeypatch, station.s3, read=ARCHIVE_KEY)

        status, out = run(["fill-gap", "--index", "1"], capsys)

        assert status == 1
        assert "fill-gap failed" in out
        assert station.keys() == keys

    def test_a_gap_ambient_cannot_fill_fails_and_saves_nothing(self, seed, capsys):
        station = seed()

        status, out = run(
            [
                "fill-gap",
                "--start",
                "2026-01-10T17:55:00Z",
                "--end",
                "2026-01-10T22:00:00Z",
            ],
            capsys,
        )

        assert status == 1
        assert "no new data" in out
        assert len(station.stored()) == len(station.archive)
        assert BACKUP_KEY not in station.keys()

    def test_a_fill_that_changes_nothing_saves_nothing_and_exits_1(self, seed, capsys):
        """
        Ambient sends the gap's neighbours exactly as stored: readings come
        back, the merge changes nothing, so no backup and no save (#242).
        """
        station = seed(history=scenario_archive())
        keys = station.keys()

        status, out = run(["fill-gap", "--index", "1"], capsys)

        assert status == 1
        assert "0 added, 0 filled, 0 updated). Nothing saved." in out
        assert "Merged" not in out
        assert station.keys() == keys
        assert BACKUP_KEY not in station.keys()
        assert any(path != "/devices" for path, _ in station.replay.calls)

    def test_a_fill_that_only_updates_values_saves_and_prints_the_counts(
        self, seed, capsys
    ):
        changed = scenario_archive().copy()
        changed["tempf"] = changed["tempf"] + 1.0
        station = seed(history=changed)
        before = len(station.archive)

        status, out = run(["fill-gap", "--index", "1"], capsys)

        assert status == 0
        assert "Merged 0 added, 0 filled," in out
        assert " 0 updated" not in out
        assert BACKUP_KEY in station.keys()
        assert len(station.stored()) == before

    def test_an_index_outside_the_window_is_refused(self, seed, capsys):
        seed()

        status, out = run(["fill-gap", "--index", "9", "--dry-run"], capsys)

        assert status == 1
        assert "No gap 9" in out

    def test_no_gap_named_is_refused(self, seed, capsys):
        seed()

        status, out = run(["fill-gap", "--dry-run"], capsys)

        assert status == 1
        assert "--index" in out


class TestEnergyCatalog:
    def test_reports_without_saving_by_default(self, seed, capsys):
        station = seed()

        status, out = run(["energy-catalog"], capsys)

        assert status == 0
        assert "Regenerated:" in out
        assert "Not saved" in out
        assert CATALOG_KEY not in station.keys()

    def test_save_dry_run_writes_nothing(self, seed, capsys):
        station = seed()

        status, out = run(["energy-catalog", "--save", "--dry-run"], capsys)

        assert status == 0
        assert "Dry run" in out
        assert CATALOG_KEY not in station.keys()

    def test_dry_run_without_save_is_refused(self, seed, capsys):
        station = seed()

        status, out = run(["energy-catalog", "--dry-run"], capsys)

        assert status == 1
        assert "--dry-run only applies with --save" in out
        assert "Regenerated:" not in out
        assert CATALOG_KEY not in station.keys()

    def test_save_backs_up_the_stored_catalog_then_replaces_it(self, seed, capsys):
        station = seed()
        stored = pd.DataFrame(
            {
                "period_start": pd.to_datetime(["2025-12-01 10:00"]),
                "period_end": pd.to_datetime(["2025-12-01 10:15"]),
                "energy_kwh": [0.01],
            }
        )
        storj.save_df_to_s3(stored, BUCKET, CATALOG_KEY)

        status, out = run(["energy-catalog", "--save"], capsys)

        assert status == 0
        assert "backed up and replaced" in out
        backup = storj.get_df_from_s3(BUCKET, CATALOG_BACKUP_KEY, file_type="parquet")
        assert len(backup) == 1
        replaced = station.stored(CATALOG_KEY)
        assert len(replaced) > 1
        assert replaced["energy_kwh"].sum() > 0.01

    @pytest.mark.parametrize("corrupt", [False, True], ids=["read-fails", "corrupt"])
    def test_a_failed_read_reports_an_error_and_saves_nothing(
        self, seed, capsys, monkeypatch, corrupt
    ):
        station = seed()
        body = b"not parquet" if corrupt else b"stored"
        station.s3.put_object(Bucket=BUCKET, Key=CATALOG_KEY, Body=body)
        if not corrupt:
            flaky_storj(monkeypatch, station.s3, read=CATALOG_KEY)

        status, out = run(["energy-catalog", "--save"], capsys)

        assert status == 1
        assert "energy-catalog failed" in out
        assert "backed up and replaced" not in out
        stored = station.s3.get_object(Bucket=BUCKET, Key=CATALOG_KEY)["Body"].read()
        assert stored == body
        assert [k for k in station.keys() if "energy_catalog" in k] == [CATALOG_KEY]

    def test_with_none_stored_save_writes_the_regenerated_catalog(self, seed, capsys):
        station = seed()

        status, out = run(["energy-catalog", "--save"], capsys)

        assert status == 0
        assert "Stored catalog: none" in out
        assert len(station.stored(CATALOG_KEY)) > 1


class TestRainCatalog:
    def backups(self, station) -> List[str]:
        return [k for k in station.keys() if k.startswith("backups/")]

    def store_catalog(self, station) -> pd.DataFrame:
        """Store a one-event catalog that matches no detected event."""
        stored = pd.DataFrame(
            {
                "event_id": ["old"],
                "start_time": pd.to_datetime(["2025-12-01 10:00"], utc=True),
                "end_time": pd.to_datetime(["2025-12-01 11:00"], utc=True),
            }
        )
        storj.save_df_to_s3(stored, BUCKET, EVENT_KEY)
        return stored

    def test_dry_run_reports_a_found_catalog_and_writes_nothing(self, seed, capsys):
        station = seed()
        self.store_catalog(station)
        keys = station.keys()

        status, out = run(["event-catalog"], capsys)

        assert status == 0
        assert "Stored catalog: found, 1 events" in out
        assert "Detected: 3 events" in out
        assert "Added: 3" in out
        assert "Dropped: 1" in out
        assert "Not saved" in out
        assert station.keys() == keys

    def test_dry_run_reports_a_missing_catalog(self, seed, capsys):
        station = seed()

        status, out = run(["event-catalog"], capsys)

        assert status == 0
        assert "Stored catalog: missing" in out
        assert EVENT_KEY not in station.keys()

    def test_dry_run_reports_a_corrupt_catalog_and_writes_nothing(self, seed, capsys):
        station = seed()
        storj.get_s3_client().put_object(
            Bucket=BUCKET, Key=EVENT_KEY, Body=CORRUPT_CATALOG
        )
        keys = station.keys()

        status, out = run(["event-catalog"], capsys)

        assert status == 0
        assert "Stored catalog: failed" in out
        assert station.keys() == keys

    def test_nothing_detected_exits_1_and_writes_nothing(
        self, seed, capsys, monkeypatch
    ):
        station = seed()
        self.store_catalog(station)
        keys = station.keys()
        monkeypatch.setattr(
            RainEventCatalog,
            "detect_and_catalog_events",
            lambda self, archive, auto_save=False: pd.DataFrame(),
        )

        status, out = run(["event-catalog", "--save"], capsys)

        assert status == 1
        assert "No rain events could be detected" in out
        assert "Detected:" not in out
        assert station.keys() == keys

    def test_save_backs_up_a_found_catalog_then_writes(self, seed, capsys):
        station = seed()
        self.store_catalog(station)

        status, out = run(["event-catalog", "--save"], capsys)

        assert status == 0
        assert "backed up to backups/" in out
        (backup,) = self.backups(station)
        assert len(storj.get_df_from_s3(BUCKET, backup, file_type="parquet")) == 1
        assert len(station.stored(EVENT_KEY)) == 3

    def test_save_with_no_catalog_writes_with_no_backup(self, seed, capsys):
        station = seed()

        status, out = run(["event-catalog", "--save"], capsys)

        assert status == 0
        assert "no backup" in out
        assert self.backups(station) == []
        assert len(station.stored(EVENT_KEY)) == 3

    def test_save_backs_up_a_corrupt_catalog_raw_then_writes(self, seed, capsys):
        station = seed()
        storj.get_s3_client().put_object(
            Bucket=BUCKET, Key=EVENT_KEY, Body=CORRUPT_CATALOG
        )

        status, out = run(["event-catalog", "--save"], capsys)

        assert status == 0
        (backup,) = self.backups(station)
        raw = storj.get_s3_client().get_object(Bucket=BUCKET, Key=backup)
        assert raw["Body"].read() == CORRUPT_CATALOG
        assert len(station.stored(EVENT_KEY)) == 3

    def test_save_with_a_failing_backup_writes_nothing(self, seed, capsys, monkeypatch):
        station = seed()
        self.store_catalog(station)
        stored = storj.read_object(BUCKET, EVENT_KEY)

        def refuse(*args, **kwargs):
            raise storj.BackupError("copy refused")

        monkeypatch.setattr(storj, "backup_object", refuse)

        status, out = run(["event-catalog", "--save"], capsys)

        assert status == 1
        assert "unchanged" in out
        assert storj.read_object(BUCKET, EVENT_KEY) == stored


class TestReadOnlyCommands:
    def test_status_reports_the_lag_to_the_device(self, seed, capsys):
        station = seed()
        newest = int(station.archive["dateutc"].max())
        late = to_ambient_records(station.archive.head(1))[0]
        late["dateutc"] = newest + 3 * 3600 * 1000
        station.replay.devices = devices_body(late)

        status, out = run(["status"], capsys)

        assert status == 0
        assert "Archive lag: 3.0 hours" in out
        assert "2026-01-11 07:55" in out  # archive newest, UTC

    def test_last_record_prints_the_live_reading(self, seed, capsys):
        seed()

        status, out = run(["last-record"], capsys)

        assert status == 0
        assert FAKE_MAC in out
        assert "tempf:" in out
        assert "reading time: 2026-01-11 07:55 UTC" in out

    def test_coverage_counts_samples_per_hour(self, seed, capsys):
        seed()

        status, out = run(["coverage", "--days", "7"], capsys)

        assert status == 0
        lines = out.splitlines()
        # Sunday 2026-01-04 local: 24 hours of 12 samples, 288 in all.
        sunday = next(line for line in lines if line.startswith("2026-01-04"))
        assert sunday.split()[1:25] == ["12"] * 24
        assert sunday.split()[-1] == "288"
        # Friday's gap leaves local hours 0 and 23 short, and the day total too.
        friday = next(line for line in lines if line.startswith("2026-01-09"))
        assert int(friday.split()[-1]) < 288


def test_importing_the_diagnostics_cli_loads_no_streamlit():
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    code = (
        "import sys, lookout.cli.diagnostics\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'streamlit'))\n"
    )

    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert out.stdout.strip() == "[]"


class TestEventRecheck:
    """
    `event-recheck` (#654): a shower at 0.36 in/h across local midnight,
    with a burst in the five minutes before 00:00. The reading right after
    the counter's reset is the peak, 1.56 in/h, which the build before
    #654 read as 0 (peak 0.36, a shower); the archive now makes it a storm.
    """

    def seed_reset_event(self, catchup_station, stored_peak: float):  # noqa: F811
        archive = build_archive(
            "2026-01-05T08:00:00Z",
            "2026-01-07T08:00:00Z",
            rain=[
                RainSpell("2026-01-06T07:30:00Z", 1, 0.36),
                RainSpell("2026-01-06T08:00:00Z", 1 / 12, 1.2),
            ],
        )
        last = to_ambient_records(archive.head(1))[0]
        station = catchup_station(
            archive=archive, history=[], devices=devices_body(last), now=NOW
        )
        stored = RainEventCatalog(FAKE_MAC).detect_and_catalog_events(
            archive, auto_save=False
        )
        stored["max_hourly_rate"] = stored_peak
        storj.save_df_to_s3(stored, BUCKET, EVENT_KEY)
        return station

    def test_it_lists_an_event_whose_values_moved_and_writes_nothing(
        self, catchup_station, capsys  # noqa: F811
    ):
        station = self.seed_reset_event(catchup_station, stored_peak=0.36)
        keys = station.keys()
        stored = storj.read_object(BUCKET, EVENT_KEY)

        status, out = run(["event-recheck"], capsys)

        assert status == 0
        assert "Stored catalog: found, 1 events" in out
        assert "Checked: 1 events, differ: 1" in out
        start_ms = int(pd.Timestamp("2026-01-06T07:30:00Z").value // 10**6)
        assert (
            f"{start_ms}  2026-01-05 23:30  0.36 -> 1.56  "
            "excellent -> excellent  shower -> storm"
        ) in out
        assert station.keys() == keys
        assert storj.read_object(BUCKET, EVENT_KEY) == stored

    def test_a_catalog_that_still_holds_lists_nothing(
        self, catchup_station, capsys  # noqa: F811
    ):
        station = self.seed_reset_event(catchup_station, stored_peak=1.56)
        keys = station.keys()

        status, out = run(["event-recheck"], capsys)

        assert status == 0
        assert "Checked: 1 events, differ: 0" in out
        assert station.keys() == keys

    def test_no_stored_catalog_exits_1(self, seed, capsys):
        station = seed()
        keys = station.keys()

        status, out = run(["event-recheck"], capsys)

        assert status == 1
        assert "Stored catalog: missing" in out
        assert station.keys() == keys


# ---------- fill-history: back to Ambient's earliest reading (#755) ----------


# Ambient holds readings from here, before the archive's first; a 60-hour
# gap in between is longer than a page's 24 hours.
EARLIEST = "2025-12-10T00:00:00Z"
OLD_GAP = Gap("2025-12-15T00:00:00Z", "2025-12-17T12:00:00Z")


def older_history() -> pd.DataFrame:
    """
    What Ambient holds before the SCENARIO archive starts.

    :return: Readings from `EARLIEST` to the archive's first, `OLD_GAP` out.
    """
    return build_archive(EARLIEST, SCENARIO.start, gaps=[OLD_GAP])


class TestFillHistory:
    def test_adds_every_reading_back_to_the_earliest_across_a_long_gap(
        self, seed, capsys
    ):
        older = older_history()
        station = seed(history=pd.concat([scenario_archive(), older]))

        status, out = run(["fill-history"], capsys)

        assert status == 0, out
        assert f"Added {len(older)} readings, 2025-12-10 00:00 to" in out
        stored = station.stored()
        assert set(stored["dateutc"]) == set(older["dateutc"]) | set(
            station.archive["dateutc"]
        )
        # The archive keeps every reading it held, unchanged.
        first = int(station.archive["dateutc"].min())
        kept = stored[stored["dateutc"] >= first].sort_values("dateutc")
        pd.testing.assert_frame_equal(
            kept.reset_index(drop=True)[station.archive.columns],
            station.archive.sort_values("dateutc").reset_index(drop=True),
            check_dtype=False,
        )
        assert BACKUP_KEY in station.keys()

    def test_dry_run_reports_the_span_and_count_and_writes_nothing(self, seed, capsys):
        older = older_history()
        station = seed(history=pd.concat([scenario_archive(), older]))
        keys = station.keys()

        status, out = run(["fill-history", "--dry-run"], capsys)

        assert status == 0, out
        newest = pd.Timestamp(SCENARIO.start) - pd.Timedelta(minutes=5)
        assert (
            f"Would add {len(older)} readings, 2025-12-10 00:00 to "
            f"{newest:%Y-%m-%d %H:%M} UTC" in out
        )
        assert "Dry run: nothing written." in out
        assert station.keys() == keys
        assert len(station.stored()) == len(station.archive)

    def test_an_archive_already_at_the_earliest_reading_adds_nothing(
        self, seed, capsys
    ):
        station = seed(history=scenario_archive())
        keys = station.keys()

        status, out = run(["fill-history"], capsys)

        assert status == 0, out
        assert "Nothing to add" in out
        assert station.keys() == keys

    def test_a_failed_request_saves_nothing(self, seed, capsys, monkeypatch):
        older = older_history()
        station = seed(history=pd.concat([scenario_archive(), older]))
        keys = station.keys()
        replay = station.replay
        fill_pages = []

        def failing(url, params=None, **kw):
            if int((params or {}).get("limit", 0)) > 1:
                fill_pages.append(params)
                if len(fill_pages) == 3:
                    response = FakeResponse({"error": "server error"})
                    response.status_code = 500
                    return response
            return replay(url, params, **kw)

        monkeypatch.setattr(ambient_client, "requests", SimpleNamespace(get=failing))

        status, out = run(["fill-history"], capsys)

        assert status == 1
        assert "fill-history failed" in out
        assert station.keys() == keys
        assert len(station.stored()) == len(station.archive)


# ---------- the archive-writer lock (#244) ----------


WRITERS = [
    ["fill-gap", "--index", "1"],
    ["fill-history"],
    ["fill-history", "--dry-run"],  # it holds months of readings (#294)
    ["energy-catalog", "--save"],
    ["event-catalog", "--save"],
]
READERS = [
    ["gaps"],
    ["coverage"],
    ["status"],
    ["last-record"],
    ["fill-gap", "--index", "1", "--dry-run"],
    ["energy-catalog"],
    ["energy-catalog", "--save", "--dry-run"],
    ["event-catalog"],
    ["event-recheck"],
]


class TestArchiveWriterLock:
    @pytest.mark.parametrize("argv", WRITERS, ids=lambda a: " ".join(a))
    def test_a_held_lock_refuses_a_writer_naming_the_lock_file(
        self, seed, capsys, archive_lock_file, argv
    ):
        station = seed(history=scenario_archive())
        keys = station.keys()

        with hold_archive_lock():
            status, out = run(argv, capsys)

        assert status == 1
        assert str(archive_lock_file) in out
        assert station.replay.calls == []
        assert station.keys() == keys

    @pytest.mark.parametrize("argv", READERS, ids=lambda a: " ".join(a))
    def test_a_read_or_unsaved_command_runs_while_the_lock_is_held(
        self, seed, capsys, argv
    ):
        station = seed()
        keys = station.keys()

        with hold_archive_lock():
            status, out = run(argv, capsys)

        assert "holds the lock" not in out
        assert station.replay.calls != []
        assert station.keys() == keys

    def test_a_writer_leaves_the_lock_free_when_it_ends(self, seed, capsys):
        seed()

        status, _ = run(["event-catalog", "--save"], capsys)

        assert status == 0
        with hold_archive_lock():
            pass


class TestAwnControllerDiagnostic:
    def test_it_lists_every_device_on_the_account(self, seed, caplog):
        station = seed()
        with_second_station(station)

        with caplog.at_level("INFO"):
            awn.main()

        text = caplog.text
        assert "Found 2 device(s)" in text
        assert f"({FAKE_MAC})" in text
        assert f"({SECOND_MAC})" in text

    def test_it_names_each_device_s_account_and_each_failed_one(
        self, seed, caplog, monkeypatch
    ):
        # Named accounts (#749): `kurt`'s key is refused; `matt` still lists.
        station = seed()
        with_second_station(station)
        on_two_accounts(monkeypatch, station.replay, [FAKE_MAC], [SECOND_MAC])
        station.replay.failing = {KURT_KEY}

        with caplog.at_level("INFO"):
            awn.main()

        text = caplog.text
        assert "Found 1 device(s)" in text
        assert f"({FAKE_MAC}) on account matt" in text
        assert "Ambient account kurt failed" in text
        assert MATT_KEY not in text and KURT_KEY not in text
