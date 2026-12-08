"""
Characterize how the AWN controller merges history into the archive.

Pins what `lookout.api.awn_controller` does today with data in and data out:
combine, dedup and sort on `dateutc`; paging forward from the newest archive
row, then `archive_merge.merge` of what came back; gap filling, which fetches
and never merges, and its outcome (fetched or refused). Where the
behaviour looks wrong
the test pins it as it is and says so, so the phase-1 refactor changes it on
purpose or not at all.

Archives come from `tests/fixtures/archive.py`, Ambient pages from
`AmbientReplay`, and the rain corrections
catalog lives in the moto bucket.
"""

from typing import List, Sequence, Tuple

import pandas as pd
import pytest

from lookout.api import awn_controller as awn
from lookout.core import archive_merge, rain_corrections
from tests.fixtures.ambient import AmbientReplay, devices_body, to_ambient_records
from tests.fixtures.archive import (
    FAKE_MAC,
    SCENARIO,
    Gap,
    build_archive,
    scenario_archive,
)
from tests.fixtures.real import load_real_slice

COUNTERS = ["dailyrainin", "weeklyrainin", "monthlyrainin", "yearlyrainin"]
CARRY_GAP = SCENARIO.gaps[0]
PLAIN_GAP = SCENARIO.gaps[1]
# The carryover gap's rows are missing but the counters reset properly.
NO_CARRY_GAP = Gap(CARRY_GAP.start, CARRY_GAP.end)


def ms(when: str) -> int:
    """Epoch ms for an ISO-8601 UTC time."""
    return int(pd.Timestamp(when).value // 10**6)


def week(gaps: Sequence[Gap] = SCENARIO.gaps) -> pd.DataFrame:
    """The SCENARIO week with the given gaps, newest first."""
    return build_archive(SCENARIO.start, SCENARIO.end, rain=SCENARIO.rain, gaps=gaps)


@pytest.fixture
def device() -> dict:
    """The fixture station as the controller receives it, `lastData.tz` set."""
    return devices_body({"dateutc": 1})[0]


def since_last_archive(device: dict, archive: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """
    The archive with what Ambient holds since its newest reading merged in.

    The fetch, then the archive merge (Ambient wins), as an archive writer
    runs them before the archive store saves.

    :param device: The station's `/devices` entry.
    :param archive: The archive, raw.
    :param kwargs: Passed to `fetch_since_last_archive`.
    :return: The merged archive, newest first.
    """
    fetched = awn.fetch_since_last_archive(device, archive, **kwargs)
    return archive_merge.merge(archive, fetched).archive


def serve(ambient_replay, df: pd.DataFrame) -> None:
    """Make the fake Ambient API serve `df` as its history."""
    ambient_replay.history = sorted(
        to_ambient_records(df), key=lambda r: r["dateutc"], reverse=True
    )


class TestCombine:
    """`combine_df`: dedup and sort on `dateutc`."""

    def test_overlapping_slices_combine_to_the_full_archive(self):
        full = week()
        older = full[full.dateutc <= ms("2026-01-08T00:00:00Z")]
        newer = full[full.dateutc >= ms("2026-01-07T00:00:00Z")]

        combined = awn.combine_df(newer, older)

        pd.testing.assert_frame_equal(combined, full)

    def test_sorts_newest_first_whatever_the_input_order(self):
        full = week()
        shuffled = full.sample(frac=1, random_state=3)
        ascending = full.sort_values("dateutc")

        for frame in (shuffled, ascending):
            combined = awn.combine_df(frame, full.iloc[0:0])
            assert combined["dateutc"].is_monotonic_decreasing
            assert len(combined) == len(full)

    def test_the_later_frame_wins_a_duplicate_timestamp(self):
        """In-memory page merge: the frame passed second wins, whole row."""
        old = week().head(3).copy()
        new = old.copy()
        new["tempf"] = 99.0

        combined = awn.combine_df(old, new)

        assert len(combined) == 3
        assert combined["dateutc"].is_unique
        assert list(combined["tempf"]) == [99.0, 99.0, 99.0]

    def test_drops_rows_with_invalid_dateutc(self):
        good = week().head(2)
        junk = good.copy()
        junk["dateutc"] = [12345, -1]  # below the post-2020 floor
        missing = good.head(1).copy()
        missing["dateutc"] = float("nan")

        combined = awn.combine_df(good, pd.concat([junk, missing]))

        assert len(combined) == 2
        assert set(combined["dateutc"]) == set(good["dateutc"])


T0 = ms("2026-01-08T00:00:00Z")
STEP = 5 * 60 * 1000


def readings(*rows: dict) -> pd.DataFrame:
    """
    A small frame of readings, one dict per row, `dateutc` given as a slot.

    :param rows: Column values per row; `slot` is the 5-minute slot after
        `T0`, turned into `dateutc`.
    :return: The frame, in the order given.
    """
    out = [dict(r) for r in rows]
    for r in out:
        r["dateutc"] = T0 + r.pop("slot") * STEP
    return pd.DataFrame(out)


def at(df: pd.DataFrame, slot: int) -> pd.Series:
    """The row of `df` at a slot after `T0`."""
    return df.set_index("dateutc").loc[T0 + slot * STEP]


class TestArchiveMerge:
    """`archive_merge.merge`: Ambient wins for each value it sends."""

    def test_a_reading_only_ambient_has_is_added(self):
        stored = readings({"slot": 0, "tempf": 50.0})
        ambient = readings({"slot": 1, "tempf": 51.0})

        archive, report = archive_merge.merge(stored, ambient)

        assert list(archive["dateutc"]) == [T0 + STEP, T0]
        assert at(archive, 1)["tempf"] == 51.0
        assert (report.added, report.filled, report.updated) == (1, 0, 0)

    def test_ambients_value_wins_a_shared_reading(self):
        stored = readings({"slot": 0, "tempf": 50.0, "humidity": 40})
        ambient = readings({"slot": 0, "tempf": 52.5, "humidity": 40})

        archive, report = archive_merge.merge(stored, ambient)

        assert len(archive) == 1
        assert at(archive, 0)["tempf"] == 52.5
        assert (report.added, report.filled, report.updated) == (0, 0, 1)

    def test_a_stored_gap_is_filled_from_ambient(self):
        stored = readings({"slot": 0, "tempf": None, "humidity": 40.0})
        ambient = readings({"slot": 0, "tempf": 50.0, "humidity": 40.0})

        archive, report = archive_merge.merge(stored, ambient)

        assert at(archive, 0)["tempf"] == 50.0
        assert (report.added, report.filled, report.updated) == (0, 1, 0)

    def test_ambients_nan_keeps_the_stored_value(self):
        stored = readings({"slot": 0, "tempf": 50.0, "humidity": 40.0})
        ambient = readings({"slot": 0, "tempf": None, "humidity": 41.0})

        archive, report = archive_merge.merge(stored, ambient)

        assert at(archive, 0)["tempf"] == 50.0
        assert at(archive, 0)["humidity"] == 41.0
        assert (report.added, report.filled, report.updated) == (0, 0, 1)

    def test_a_column_only_ambient_has_is_kept_and_named(self):
        stored = readings({"slot": 0, "tempf": 50.0})
        ambient = readings({"slot": 0, "tempf": 50.0, "pm25": 7.0})

        archive, report = archive_merge.merge(stored, ambient)

        assert list(archive.columns) == ["tempf", "dateutc", "pm25"]
        assert at(archive, 0)["pm25"] == 7.0
        assert report.ambient_only == ("pm25",)
        assert report.stored_only == ()
        # A new column is neither filled nor updated: there was no cell.
        assert (report.added, report.filled, report.updated) == (0, 0, 0)

    def test_a_column_only_the_stored_side_has_keeps_its_values(self):
        stored = readings(
            {"slot": 0, "tempf": 50.0, "hour": 16},
            {"slot": 1, "tempf": 50.5, "hour": 16},
        )
        ambient = readings({"slot": 1, "tempf": 51.0}, {"slot": 2, "tempf": 52.0})

        archive, report = archive_merge.merge(stored, ambient)

        assert at(archive, 0)["hour"] == 16
        assert at(archive, 1)["hour"] == 16
        assert at(archive, 1)["tempf"] == 51.0
        assert pd.isna(at(archive, 2)["hour"])
        assert report.stored_only == ("hour",)
        assert report.ambient_only == ()
        assert (report.added, report.filled, report.updated) == (1, 0, 1)

    def test_identical_frames_report_nothing_changed(self):
        stored = readings(
            {"slot": 0, "tempf": 50.0, "humidity": None},
            {"slot": 1, "tempf": 50.5, "humidity": 41.0},
        )

        archive, report = archive_merge.merge(stored, stored.copy())

        assert report == archive_merge.MergeReport()
        assert not report.changed
        pd.testing.assert_frame_equal(archive, stored.iloc[::-1].reset_index(drop=True))

    def test_nothing_from_ambient_returns_the_stored_readings(self):
        stored = week().head(5)

        for ambient in (pd.DataFrame(), stored.iloc[0:0]):
            archive, report = archive_merge.merge(stored, ambient)

            pd.testing.assert_frame_equal(archive, stored)
            assert report == archive_merge.MergeReport()

    def test_the_merge_is_newest_first_and_keeps_column_dtypes(self):
        full = week()
        stored = full[full.dateutc < ms("2026-01-09T00:00:00Z")]
        ambient = full[full.dateutc >= ms("2026-01-08T20:00:00Z")]

        archive, report = archive_merge.merge(stored, ambient)

        pd.testing.assert_frame_equal(archive, full)
        assert report.added == len(full) - len(stored)
        assert (report.filled, report.updated) == (0, 0)

    def test_a_column_takes_the_type_a_concat_gives_it(self):
        """The type rule of a whole-frame concat, pinned for a pandas upgrade."""
        stored = readings(
            {"slot": 0, "tempf": 50.0, "count": 1, "battrain": "1"},
            {"slot": 1, "tempf": 51.0, "count": 2, "battrain": "1"},
        )
        ambient = readings(
            {"slot": 1, "tempf": 52, "pm25": 3},
            {"slot": 2, "tempf": 53, "pm25": 4},
        )

        archive, _ = archive_merge.merge(stored, ambient)

        assert archive.dtypes.astype(str).to_dict() == {
            "dateutc": "int64",
            "tempf": "float64",
            "count": "float64",
            "battrain": "object",
            "pm25": "float64",
        }
        assert archive["tempf"].tolist() == [53.0, 52.0, 50.0]
        assert archive["count"].tolist()[1:] == [2.0, 1.0]
        assert archive["pm25"].tolist()[:2] == [4.0, 3.0]

    def test_a_category_text_column_stays_category_through_the_merge(self):
        """
        The archive holds its text as category (#285); Ambient sends text.

        The concat rule would make the column object again, a full copy of
        its strings in every later step; the merge keeps it category, its
        categories grown by any new text, with the same values.
        """
        stored = readings(
            {"slot": 0, "battrain": "1", "loc": "a"},
            {"slot": 1, "battrain": "1", "loc": None},
            {"slot": 2, "battrain": "1", "loc": "b"},
        ).astype({"battrain": "category", "loc": "category"})
        ambient = readings(
            {"slot": 2, "battrain": "1"},
            {"slot": 3, "battrain": "0"},
        )

        archive, report = archive_merge.merge(stored, ambient)

        assert archive["battrain"].dtype == pd.CategoricalDtype(["1", "0"])
        assert archive["loc"].dtype == pd.CategoricalDtype(["a", "b"])
        assert archive["battrain"].tolist() == ["0", "1", "1", "1"]
        assert archive["loc"].astype(object).where(
            archive["loc"].notna(), None
        ).tolist() == [None, "b", None, "a"]
        assert (report.added, report.filled, report.updated) == (1, 0, 0)

    def test_a_changed_text_value_is_an_update_against_a_category(self):
        stored = readings(
            {"slot": 0, "battrain": "1"}, {"slot": 1, "battrain": "1"}
        ).astype({"battrain": "category"})
        ambient = readings({"slot": 1, "battrain": "0"})

        archive, report = archive_merge.merge(stored, ambient)

        assert archive["battrain"].tolist() == ["0", "1"]
        assert archive["battrain"].dtype == pd.CategoricalDtype(["1", "0"])
        assert report.updated == 1

    def test_text_held_as_category_on_both_sides_is_compared_by_value(self):
        stored = readings(
            {"slot": 0, "battrain": "1"}, {"slot": 1, "battrain": "1"}
        ).astype({"battrain": "category"})
        ambient = readings(
            {"slot": 0, "battrain": "1"}, {"slot": 1, "battrain": "0"}
        ).astype({"battrain": pd.CategoricalDtype(["0", "1"])})

        archive, report = archive_merge.merge(stored, ambient)

        assert archive["battrain"].tolist() == ["0", "1"]
        assert (report.filled, report.updated) == (0, 1)

    def test_text_mixed_with_numbers_takes_the_concat_type(self):
        stored = readings(
            {"slot": 0, "battrain": "1"}, {"slot": 1, "battrain": "1"}
        ).astype({"battrain": "category"})
        ambient = readings({"slot": 2, "battrain": 1.0})

        archive, _ = archive_merge.merge(stored, ambient)

        assert archive["battrain"].dtype == object
        assert archive["battrain"].tolist() == [1.0, "1", "1"]

    def test_the_report_describes_itself_for_a_log_line(self):
        report = archive_merge.MergeReport(
            added=3, filled=1, updated=24, stored_only=("hour",), ambient_only=()
        )

        assert report.describe() == (
            "3 added, 1 filled, 24 updated; stored only: hour; Ambient only: none"
        )


class TestSeekOverTimeGap:
    """`seek_over_time_gap`: how a page that does not advance moves the cursor."""

    def test_every_empty_probe_moves_the_cursor_one_page(self):
        """
        Probes 1, 2 and 5 move the cursor by the same 1250 minutes (#132).

        It used to move 5 minutes x records x attempt number from the last
        cursor, so the offsets accumulated and skipped time.
        """
        start = pd.Timestamp("2026-01-08T00:00:00Z").to_pydatetime()

        for done, attempt in ((0, 1), (1, 2), (4, 5)):
            cursor, attempts, stop = awn.seek_over_time_gap(start, done, limit=250)

            assert (attempts, stop) == (attempt, False)
            assert cursor - start == pd.Timedelta(minutes=1250)

    def test_the_step_is_one_page_at_any_limit(self):
        start = pd.Timestamp("2026-01-08T00:00:00Z").to_pydatetime()

        cursor, _, _ = awn.seek_over_time_gap(start, 3, limit=288)

        assert cursor - start == pd.Timedelta(hours=24)

    def test_gives_up_on_the_tenth_attempt_without_moving(self):
        start = pd.Timestamp("2026-01-08T00:00:00Z").to_pydatetime()

        cursor, attempts, stop = awn.seek_over_time_gap(start, 9, limit=250)

        assert (cursor, attempts, stop) == (start, 10, True)


LIMIT = 250  # the controller's default page size
PAGE = pd.Timedelta(minutes=5 * LIMIT)
# A probe from a cursor asks for the readings before cursor + (limit - 3) * 5 min.
PROBE_REACH = pd.Timedelta(minutes=5 * (LIMIT - 3))
OUTAGE_START = pd.Timestamp("2026-01-05T00:00:00Z")
ARCHIVE_START = "2026-01-04T00:00:00Z"

Span = Tuple[pd.Timestamp, pd.Timestamp]


def outage(
    hours: float, after_days: float = 4
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    An archive that ends where an outage of `hours` begins, and the truth.

    :param hours: How long the station sent nothing.
    :param after_days: Days of readings Ambient holds after the outage.
    :return: `(archive, truth, end)`: the archive (rows before the outage),
        everything Ambient holds, and the time after its last reading.
    """
    resume = OUTAGE_START + pd.Timedelta(hours=hours)
    end = resume + pd.Timedelta(days=after_days)
    truth = build_archive(ARCHIVE_START, end, gaps=(Gap(OUTAGE_START, resume),))
    archive = build_archive(ARCHIVE_START, OUTAGE_START)
    return archive, truth, end


def windows(ambient_replay: AmbientReplay, limit: int = LIMIT) -> List[Span]:
    """
    The span of readings each history request asked for, in request order.

    A request ending at `endDate` for `limit` five-minute readings covers
    `[endDate - limit * 5 min, endDate)`.

    :param ambient_replay: The fake Ambient the requests went to.
    :param limit: Records per page the requests asked for.
    :return: `(start, end)` Timestamps, one pair per history request.
    """
    spans = []
    for path, params in ambient_replay.calls:
        if path == "/devices" or "endDate" not in params:
            continue
        end = pd.Timestamp(int(params["endDate"]), unit="ms", tz="UTC")
        spans.append((end - pd.Timedelta(minutes=5 * limit), end))
    return spans


def assert_windows_touch(spans: Sequence[Span]) -> None:
    """
    Each window starts no later than the last one ended, overlapping it by
    at most a page.

    :param spans: Requested windows, in request order.
    """
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        assert next_start <= prev_end, "unrequested time between windows"
        assert prev_end - next_start <= PAGE, "more than a page of overlap"


class TestGapSeekAcrossAnOutage:
    """The forward walk across an outage requests every stretch of time (#132)."""

    def test_windows_of_consecutive_empty_probes_touch(
        self, fake_s3, ambient_replay, device
    ):
        archive, truth, end = outage(hours=150)
        serve(ambient_replay, truth)

        since_last_archive(device, archive, pages=20, end_date=end)

        spans = windows(ambient_replay)
        assert len(spans) >= 6
        assert_windows_touch(spans)

    @pytest.mark.parametrize("hours", [42, 72, 180])
    def test_every_reading_after_the_outage_is_fetched(
        self, fake_s3, ambient_replay, device, hours
    ):
        """
        No reading Ambient holds after the outage is skipped.

        At 42 hours and beyond the old offset left a stretch unrequested
        (244 rows lost at 42 h). 180 h is near the walk's reach.
        """
        archive, truth, end = outage(hours)
        serve(ambient_replay, truth)
        resume = OUTAGE_START + pd.Timedelta(hours=hours)

        result = since_last_archive(device, archive, pages=20, end_date=end)

        newest = result["dateutc"].max()
        assert newest >= ms(str(resume + pd.Timedelta(days=1)))
        held = truth[truth.dateutc <= newest]
        assert set(result["dateutc"]) == set(held["dateutc"])

    def test_an_outage_of_41_hours_makes_the_requests_it_always_made(
        self, fake_s3, ambient_replay, device
    ):
        """
        One seek step crosses 41 hours, and the first step is unchanged.

        The cursor starts at the last archive row, 2026-01-04T23:55Z; each
        request ends 1235 minutes after its cursor. The first page brings
        back the archive's own newest rows (counted as progress against an
        empty interim), the second the same rows (not fresh), then the seek.
        """
        archive, truth, end = outage(hours=41)
        serve(ambient_replay, truth)

        result = since_last_archive(device, archive, pages=4, end_date=end)

        ends = [str(e) for _, e in windows(ambient_replay)]
        assert ends == [
            "2026-01-05 20:30:00+00:00",  # archive rows only
            "2026-01-05 20:35:00+00:00",  # from 23:55 + 5 min: nothing new
            "2026-01-06 17:25:00+00:00",  # one page on; back at 17:00
            "2026-01-07 14:05:00+00:00",  # paging forward from 17:25 + 5 min
        ]
        newest = result["dateutc"].max()
        assert newest == ms("2026-01-07T14:05:00Z")
        held = truth[truth.dateutc <= newest]
        assert set(result["dateutc"]) == set(held["dateutc"])

    @pytest.mark.parametrize("hours", [240, 600])
    def test_an_outage_past_the_walks_reach_is_crossed_from_the_present(
        self, fake_s3, ambient_replay, device, hours
    ):
        """
        #160: past the forward walk's ~208 h reach (#132), the run walks
        back from the end bound to the archive, so a 10- or 25-day outage
        is crossed in one run with nothing after it skipped.
        """
        archive, truth, end = outage(hours, after_days=1)
        serve(ambient_replay, truth)
        # The older model, where a page holds the `limit` readings before its
        # end however far back they lie: Ambient's real 24-hour page window
        # cannot be crossed backward over an outage this long (#753).
        ambient_replay.page_window_ms = None

        result = since_last_archive(device, archive, pages=20, end_date=end)

        assert set(result["dateutc"]) == set(truth["dateutc"])
        assert result["dateutc"].is_unique

    def test_an_outage_that_cannot_be_crossed_in_the_pages_left_is_reported(
        self, fake_s3, ambient_replay, device
    ):
        """
        With four days after a 240 h outage and one page left after the
        forward walk's ten probes, the walk back cannot reach the archive:
        it raises rather than save rows with a hole before them.
        """
        archive, truth, end = outage(hours=240, after_days=4)
        serve(ambient_replay, truth)

        with pytest.raises(awn.CatchupStalled):
            since_last_archive(device, archive, pages=12, end_date=end)

    @pytest.mark.parametrize("pages", [11, 20])
    def test_a_station_still_silent_past_the_walks_reach_adds_nothing(
        self, fake_s3, ambient_replay, device, pages
    ):
        """
        An ongoing 240 h outage: nothing to fetch, and no error, even when
        the ten probes used every page but one (11 pages).
        """
        archive, truth, end = outage(hours=240, after_days=0)
        serve(ambient_replay, truth)

        result = since_last_archive(device, archive, pages=pages, end_date=end)

        assert len(result) == len(archive)

    def test_the_seek_never_probes_from_past_the_end_bound(
        self, fake_s3, ambient_replay, device
    ):
        """
        Every probe starts before `end_date`; the walk stops at the bound.

        A window can still run past the bound by up to a page: that is the
        page width (see `test_end_date_caps_the_cursor_not_the_rows_returned`).
        """
        resume_never = OUTAGE_START + pd.Timedelta(hours=6)
        truth = build_archive(ARCHIVE_START, resume_never)
        archive = build_archive(ARCHIVE_START, OUTAGE_START)
        serve(ambient_replay, truth)
        bound = OUTAGE_START + pd.Timedelta(hours=100)

        since_last_archive(device, archive, pages=20, end_date=bound)

        cursors = [e - PROBE_REACH for _, e in windows(ambient_replay)]
        assert len(cursors) >= 5
        assert all(c < bound for c in cursors)

    def test_the_seek_never_requests_past_the_present(
        self, fake_s3, ambient_replay, device
    ):
        now = pd.Timestamp.now(tz="UTC").floor("5min")
        archive = build_archive(
            now - pd.Timedelta(days=2), now - pd.Timedelta(hours=30)
        )
        serve(ambient_replay, archive)

        since_last_archive(device, archive, pages=20)

        latest = pd.Timestamp.now(tz="UTC")
        spans = windows(ambient_replay)
        assert len(spans) >= 2
        assert all(e <= latest for _, e in spans)


class TestHistorySinceLastArchive:
    """`fetch_since_last_archive`, then `archive_merge.merge`: page forward, merge."""

    def test_an_invalid_archive_fetches_nothing_and_merges_unchanged(
        self, fake_s3, ambient_replay, device
    ):
        for archive in (pd.DataFrame(), pd.DataFrame({"tempf": [1.0]})):
            fetched = awn.fetch_since_last_archive(device, archive)

            assert fetched.empty
            assert not archive_merge.merge(archive, fetched).report.changed
        assert ambient_replay.calls == []

    def test_new_pages_extend_the_archive_without_duplicates(
        self, fake_s3, ambient_replay, device
    ):
        full = week(gaps=())
        archive = full[full.dateutc < ms("2026-01-08T00:00:00Z")]
        serve(ambient_replay, full)

        result = since_last_archive(
            device, archive, end_date=pd.Timestamp("2026-01-08T03:00:00Z")
        )

        assert result["dateutc"].is_unique
        assert result["dateutc"].is_monotonic_decreasing
        # One page of 250 records, four of which the archive already had;
        # `endDate` is inclusive, so the page also holds its end reading.
        assert len(result) == len(archive) + 247
        # Every row the archive had is still there, unchanged.
        kept = result[result.dateutc < ms("2026-01-08T00:00:00Z")]
        pd.testing.assert_frame_equal(
            kept.reset_index(drop=True)[archive.columns],
            archive.reset_index(drop=True),
            check_dtype=False,
        )
        # The rows it added carry the same values the station reported.
        new = result[result.dateutc >= ms("2026-01-08T00:00:00Z")]
        expected = full.set_index("dateutc").loc[new.dateutc]
        assert (new.set_index("dateutc")[COUNTERS] == expected[COUNTERS]).all().all()

    def test_end_date_caps_the_cursor_not_the_rows_returned(
        self, fake_s3, ambient_replay, device
    ):
        """
        Held finding: rows past `end_date` are kept.

        The page request ends at the cursor plus `(limit - 3) * 5` minutes, not
        at `end_date`, so a short `end_date` still brings in later rows.
        """
        full = week(gaps=())
        archive = full[full.dateutc < ms("2026-01-08T00:00:00Z")]
        serve(ambient_replay, full)
        end_date = pd.Timestamp("2026-01-08T03:00:00Z")

        result = since_last_archive(device, archive, end_date=end_date)

        # The page ends at cursor + 1235 minutes, 2026-01-08T20:30Z at the
        # last row, and `endDate` is inclusive.
        assert result["dateutc"].max() == ms("2026-01-08T20:30:00Z")

    def test_archive_already_at_end_date_merges_one_page_ending_now(
        self, fake_s3, ambient_replay, device
    ):
        full = week(gaps=())
        archive = full[full.dateutc < ms("2026-01-11T07:00:00Z")]
        serve(ambient_replay, full)
        # The station is live "now": the real clock's page holds its newest rows.
        ambient_replay.page_window_ms = None

        result = since_last_archive(
            device, archive, end_date=pd.Timestamp("2026-01-10T00:00:00Z")
        )

        pd.testing.assert_frame_equal(
            result[full.columns].reset_index(drop=True), full, check_dtype=False
        )

    def test_nothing_newer_returns_the_archive_rows(
        self, fake_s3, ambient_replay, device
    ):
        archive = week(gaps=())
        serve(ambient_replay, archive)

        result = since_last_archive(
            device, archive, end_date=pd.Timestamp("2026-01-12T00:00:00Z")
        )

        pd.testing.assert_frame_equal(
            result[archive.columns].reset_index(drop=True), archive, check_dtype=False
        )

    def test_known_corrections_are_not_applied_to_what_it_returns(
        self, fake_s3, ambient_replay, device
    ):
        """
        The combined archive comes back raw, catalog or not (#95).

        Rows the archive had come back as handed; rows fetched come back as
        the station reported them. The carryover day keeps its raw counters.
        """
        carried = scenario_archive()
        rain_corrections.save_catalog(
            {"corrections": rain_corrections.detect_carryovers(carried)}, FAKE_MAC
        )
        archive = carried[carried.dateutc < ms("2026-01-09T12:00:00Z")]
        serve(ambient_replay, carried)

        result = since_last_archive(
            device, archive, end_date=pd.Timestamp("2026-01-10T12:00:00Z")
        )

        merged = result.merge(carried, on="dateutc", suffixes=("", "_raw"))
        assert len(merged) == len(result)
        assert merged["dateutc"].min() < ms("2026-01-09T12:00:00Z")
        assert merged["dateutc"].max() >= ms("2026-01-10T00:00:00Z")
        for col in COUNTERS:
            assert (merged[col] - merged[col + "_raw"]).abs().max() < 1e-9


class TestFillArchiveGap:
    """`fill_archive_gap`: fetch a missing stretch; the caller merges it."""

    def test_fetches_the_gap_from_the_station_history(
        self, fake_s3, ambient_replay, device
    ):
        archive = week()
        truth = week(gaps=(CARRY_GAP,))
        serve(ambient_replay, truth)

        result = awn.fill_archive_gap(device, archive, PLAIN_GAP.start, PLAIN_GAP.end)

        assert result.status == "fetched"
        missing = set(truth["dateutc"]) - set(archive["dateutc"])
        assert missing <= set(result.fetched["dateutc"])
        filled, report = archive_merge.merge(archive, result.fetched)
        assert report.added == len(truth) - len(archive)
        assert len(filled) == len(truth)
        assert filled["dateutc"].is_unique
        assert filled["dateutc"].is_monotonic_decreasing
        assert set(filled["dateutc"]) == set(truth["dateutc"])

    def test_the_fill_merges_nothing_into_the_archive_it_was_handed(
        self, fake_s3, ambient_replay, device
    ):
        archive = week()
        before = archive.copy()
        serve(ambient_replay, week(gaps=(CARRY_GAP,)))

        result = awn.fill_archive_gap(device, archive, PLAIN_GAP.start, PLAIN_GAP.end)

        pd.testing.assert_frame_equal(archive, before)
        assert not result.fetched.empty

    def test_an_interior_fill_drops_no_archive_row_and_warns_nothing(
        self, fake_s3, ambient_replay, device, caplog
    ):
        """
        The slice before the gap keeps `dateutc` as int ms.

        It used to be sliced from a copy converted to Timestamps, so the
        merge of the fetched rows saw a mixed column and `normalize` dropped
        every archive row ("dropped N of M").
        """
        archive = week()
        serve(ambient_replay, week(gaps=(CARRY_GAP,)))
        seen = []
        real = awn.fetch_since_last_archive

        def spy(device, archive_df, **kwargs):
            seen.append(archive_df["dateutc"].dtype)
            result = real(device, archive_df, **kwargs)
            seen.append(result["dateutc"].dtype)
            return result

        with caplog.at_level("WARNING", logger="lookout.utils.dateutc"):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(awn, "fetch_since_last_archive", spy)
                result = awn.fill_archive_gap(
                    device, archive, PLAIN_GAP.start, PLAIN_GAP.end
                )
            filled, _ = archive_merge.merge(archive, result.fetched)

        assert result.status == "fetched"
        assert seen == ["int64", "int64"]
        assert set(archive["dateutc"]) <= set(filled["dateutc"])
        assert not [r for r in caplog.records if "dateutc.normalize" in r.message]

    def test_fill_leaves_a_raw_archive_raw(self, fake_s3, ambient_replay, device):
        """
        A fill applies no rain corrections (#95), so a raw archive saves raw.

        Neither the archive rows nor the fetched page (Saturday 03:15 local
        to the end of the week) lose the carryover in the catalog.
        """
        carried = scenario_archive()
        rain_corrections.save_catalog(
            {"corrections": rain_corrections.detect_carryovers(carried)}, FAKE_MAC
        )
        truth = week(gaps=(CARRY_GAP,))
        serve(ambient_replay, truth)

        fetched = awn.fill_archive_gap(
            device, carried, PLAIN_GAP.start, PLAIN_GAP.end
        ).fetched
        filled = archive_merge.merge(carried, fetched).archive

        merged = filled.merge(truth, on="dateutc", suffixes=("", "_raw"))
        assert len(merged) == len(filled) == len(truth)
        for col in COUNTERS:
            assert (merged[col] - merged[col + "_raw"]).abs().max() < 1e-9

    def test_a_gap_ambient_has_nothing_for_fetches_nothing(
        self, fake_s3, ambient_replay, device
    ):
        archive = week()
        ambient_replay.history = []

        result = awn.fill_archive_gap(device, archive, PLAIN_GAP.start, PLAIN_GAP.end)

        assert result.status == "fetched"
        assert result.fetched.empty
        assert not archive_merge.merge(archive, result.fetched).report.changed
        assert result.start == pd.Timestamp(PLAIN_GAP.start, tz="UTC")
        assert result.end == pd.Timestamp(PLAIN_GAP.end, tz="UTC")

    def test_an_overshooting_fetch_merges_updates_and_keeps_omitted_values(
        self, fake_s3, ambient_replay, device
    ):
        """
        The April case: the fetch runs past the gap's end into stored rows.

        Ambient updates one value there and omits another; the update lands,
        the omitted stored value stays, and the report counts it.
        """
        archive = week()
        archive["hum"] = 50.0
        truth = week(gaps=(CARRY_GAP,)).copy()
        truth["tempf"] = truth["tempf"] + 1.0
        records = to_ambient_records(truth)
        for record in records:
            record.pop("hum", None)
        ambient_replay.history = sorted(
            records, key=lambda r: r["dateutc"], reverse=True
        )

        fetched = awn.fill_archive_gap(
            device, archive, PLAIN_GAP.start, PLAIN_GAP.end
        ).fetched
        filled, report = archive_merge.merge(archive, fetched)

        assert report.added == len(truth) - len(archive)
        assert report.updated > 0
        filled = filled.set_index("dateutc")
        stored = archive.set_index("dateutc")
        overlap = stored.index.intersection(filled.index)
        assert (filled.loc[overlap, "hum"] == 50.0).all()
        moved = overlap[filled.loc[overlap, "tempf"] != stored.loc[overlap, "tempf"]]
        assert len(moved) == report.updated
        expected = truth.set_index("dateutc").loc[moved, "tempf"]
        assert (filled.loc[moved, "tempf"] - expected).abs().max() < 1e-6

    def test_an_inverted_gap_is_refused_without_a_request(
        self, fake_s3, ambient_replay, device
    ):
        archive = week()

        result = awn.fill_archive_gap(device, archive, PLAIN_GAP.end, PLAIN_GAP.start)

        assert result.status == "refused"
        assert result.fetched.empty
        assert ambient_replay.calls == []

    def test_a_gap_before_all_archive_data_is_refused(
        self, fake_s3, ambient_replay, device
    ):
        archive = week()

        result = awn.fill_archive_gap(
            device, archive, "2025-12-01T00:00:00Z", "2025-12-01T04:00:00Z"
        )

        assert result.status == "refused"
        assert result.fetched.empty
        assert ambient_replay.calls == []


class TestArchiveReplace:
    """`archive_merge.replace`: a deliberate correction, not a merge."""

    def test_the_windows_readings_are_swapped_whole(self):
        stored = readings(
            {"slot": 0, "tempf": 50.0, "humidity": 40.0},
            {"slot": 1, "tempf": 51.0, "humidity": 41.0},
            {"slot": 2, "tempf": 52.0, "humidity": 42.0},
        )
        fixed = readings({"slot": 1, "tempf": 60.0, "humidity": None})

        archive, report = archive_merge.replace(stored, T0 + STEP, T0 + 2 * STEP, fixed)

        assert list(archive["dateutc"]) == [T0 + 2 * STEP, T0 + STEP, T0]
        assert at(archive, 1)["tempf"] == 60.0
        assert pd.isna(at(archive, 1)["humidity"])
        assert at(archive, 0)["humidity"] == 40.0
        assert at(archive, 2)["humidity"] == 42.0
        assert (report.replaced, report.written) == (1, 1)

    def test_a_stored_reading_the_replacement_lacks_is_dropped(self):
        stored = readings({"slot": 0, "tempf": 50.0}, {"slot": 1, "tempf": 51.0})

        archive, report = archive_merge.replace(
            stored, T0, T0 + 2 * STEP, readings({"slot": 0, "tempf": 50.0})
        )

        assert list(archive["dateutc"]) == [T0]
        assert (report.replaced, report.written) == (2, 1)
        assert archive_merge.loss(stored, archive).dropped == 1

    def test_readings_outside_the_window_are_untouched_and_replacements_there_ignored(
        self,
    ):
        stored = readings({"slot": 0, "tempf": 50.0}, {"slot": 3, "tempf": 53.0})
        fixed = readings({"slot": 0, "tempf": 99.0}, {"slot": 1, "tempf": 61.0})

        archive, report = archive_merge.replace(stored, T0 + STEP, T0 + 2 * STEP, fixed)

        assert at(archive, 0)["tempf"] == 50.0
        assert at(archive, 1)["tempf"] == 61.0
        assert at(archive, 3)["tempf"] == 53.0
        assert (report.replaced, report.written) == (0, 1)

    def test_an_empty_replacement_clears_the_window(self):
        stored = readings({"slot": 0, "tempf": 50.0}, {"slot": 1, "tempf": 51.0})

        archive, report = archive_merge.replace(
            stored, T0, T0 + STEP, readings({"slot": 5, "tempf": 1.0})
        )

        assert list(archive["dateutc"]) == [T0 + STEP]
        assert (report.replaced, report.written) == (1, 0)

    def test_a_replacement_only_column_is_kept(self):
        stored = readings({"slot": 0, "tempf": 50.0})

        archive, _ = archive_merge.replace(
            stored, T0, T0 + STEP, readings({"slot": 0, "tempf": 50.0, "uv": 3.0})
        )

        assert list(archive.columns) == ["tempf", "dateutc", "uv"]

    def test_the_report_describes_itself(self):
        report = archive_merge.ReplaceReport(replaced=120, written=118)

        assert report.describe() == "replaced 120 readings with 118"

    def test_an_empty_archive_takes_the_replacement_in_the_window(self):
        fixed = readings({"slot": 0, "tempf": 50.0}, {"slot": 9, "tempf": 1.0})

        archive, report = archive_merge.replace(pd.DataFrame(), T0, T0 + STEP, fixed)

        assert list(archive["dateutc"]) == [T0]
        assert (report.replaced, report.written) == (0, 1)


# ---------- the merge leaves the stored archive ----------

DERIVED = ["value_bin", "direction_bin", "hour"]


def fetched(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of a stored frame as Ambient sends them: no derived columns."""
    return df.drop(columns=[c for c in DERIVED if c in df.columns])


class TestMergeLeavesTheStoredArchive:
    """`archive_merge.merge` writes into its own copy, never `stored`."""

    def test_changing_the_merged_archive_leaves_the_stored_one(self):
        stored = load_real_slice()
        before = stored.copy()

        archive, _ = archive_merge.merge(stored, fetched(stored.head(10)))
        archive["tempf"] = 0.0
        archive.loc[0, "battrain"] = "x"

        pd.testing.assert_frame_equal(stored, before)


# ---------- the save guard ----------


def loss_cases() -> List[Tuple[str, pd.DataFrame, pd.DataFrame]]:
    """
    `(case, stored, new)` for the save guard tests.

    On the real slice, newest first with the archive's own dtypes, and the
    stored side oldest first as `storj.load_archive` returns it.
    """
    real = load_real_slice()
    stored = real.iloc[::-1].reset_index(drop=True)
    raw = fetched(real)

    blanked = raw.copy()
    blanked.loc[blanked.index[::7], "tempf"] = float("nan")
    blanked.loc[blanked.index[::11], "battrain"] = None
    blanked.loc[blanked.index[:5], "date"] = None

    stored_holes = stored.copy()
    stored_holes.loc[stored_holes.index[::5], ["tempf", "battrain"]] = None
    refilled = fetched(stored_holes)
    refilled.loc[refilled.index[1::5], "tempf"] = float("nan")

    without = raw.drop(columns=["dewPoint", "battrain"])
    with_extra = raw.copy()
    with_extra["pm25_in"] = 7.0

    invalid = raw.copy()
    invalid.loc[invalid.index[:4], "dateutc"] = 12345  # below the 2020 floor
    as_text = raw.astype({"dateutc": "str"})
    as_time = raw.assign(dateutc=pd.to_datetime(raw["dateutc"], unit="ms", utc=True))
    newer = raw.iloc[:1].assign(dateutc=raw["dateutc"].iloc[0] + STEP)
    swapped = pd.concat([newer, raw.iloc[1:]], ignore_index=True)
    reindexed = raw.set_axis(range(1000, 1000 + len(raw)))

    derived = stored.assign(hour=16, direction_bin="N", value_bin="0-1")
    derived_blank = real.assign(hour=float("nan"))

    stored_repeats = pd.concat([stored, stored.iloc[:10]])
    stored_repeats.loc[stored_repeats.index[:2], "dateutc"] = 12345

    # The archive holds its text as category (#285): the first save over a
    # stored archive of plain strings, and a category value blanked.
    held = raw.astype({"battrain": "category"})
    stored_held = stored.astype({"battrain": "category"})
    held_blanked = held.copy()
    held_blanked.loc[held_blanked.index[::13], "battrain"] = None

    window = (int(real["dateutc"].iloc[300]), int(real["dateutc"].iloc[250]))
    repaired, _ = archive_merge.replace(stored, *window, raw.iloc[260:280])
    merged, _ = archive_merge.merge(stored.iloc[30:], raw.head(40))

    return [
        ("a clean save of the merge", stored.iloc[30:], merged),
        ("the same archive", stored, real),
        ("the same archive, raw", stored, raw),
        ("a dropped reading", stored, raw.iloc[1:]),
        ("dropped readings inside", stored, raw.drop(raw.index[100:140])),
        ("a swapped reading", stored, swapped),
        ("a blanked value", stored, blanked),
        ("a value missing on both sides", stored_holes, refilled),
        ("an explicit repair", stored, repaired),
        ("a column only the stored side holds", stored, without),
        ("a column only the new side holds", stored, with_extra),
        ("a stored derived column the new frame lacks", derived, raw),
        ("a stored derived value blank in the new frame", derived, derived_blank),
        ("new oldest first", stored, raw.iloc[::-1]),
        ("new with a non-default index", stored, reindexed),
        ("new rows normalize rejects", stored, invalid),
        ("new dateutc as text", stored, as_text),
        ("new dateutc as a tz-aware time", stored, as_time),
        ("stored rows normalize repairs", stored_repeats, raw),
        ("an empty new archive", stored, pd.DataFrame()),
        ("a new archive without dateutc", stored, raw.drop(columns=["dateutc"])),
        ("an empty new archive with columns", stored, raw.iloc[0:0]),
        ("nothing stored", pd.DataFrame(), raw),
        ("category text over plain text", stored, held),
        ("plain text over category text", stored_held, raw),
        ("a blanked category value", stored_held, held_blanked),
    ]


# What the pre-#284 save guard found on each case, recorded from it before it
# was deleted; the overlap guard matched it on every case and on the full
# real archive (#284).
EXPECTED_LOSS = {
    "a clean save of the merge": (0, 0, ()),
    "the same archive": (0, 0, ()),
    "the same archive, raw": (0, 0, ()),
    "a dropped reading": (1, 0, ()),
    "dropped readings inside": (40, 0, ()),
    "a swapped reading": (1, 0, ()),
    "a blanked value": (0, 128, ("tempf", "battrain", "date")),
    "a value missing on both sides": (0, 104, ("tempf",)),
    "an explicit repair": (30, 0, ()),
    "a column only the stored side holds": (0, 1040, ("battrain", "dewPoint")),
    "a column only the new side holds": (0, 0, ()),
    "a stored derived column the new frame lacks": (0, 0, ()),
    "a stored derived value blank in the new frame": (0, 0, ()),
    "new oldest first": (0, 0, ()),
    "new with a non-default index": (0, 0, ()),
    "new rows normalize rejects": (4, 0, ()),
    "new dateutc as text": (0, 0, ()),
    "new dateutc as a tz-aware time": (0, 0, ()),
    "stored rows normalize repairs": (0, 0, ()),
    "an empty new archive": (520, 0, ()),
    "a new archive without dateutc": (520, 0, ()),
    "an empty new archive with columns": (520, 0, ()),
    "nothing stored": (0, 0, ()),
    # Added with #285, after the old guard was deleted: by hand, every 13th
    # of the 520 readings blanked.
    "category text over plain text": (0, 0, ()),
    "plain text over category text": (0, 0, ()),
    "a blanked category value": (0, 40, ("battrain",)),
}


class TestSaveGuard:
    """`archive_merge.loss`: dropped readings and blanked raw values only."""

    @pytest.mark.parametrize(
        "case,stored,new",
        [pytest.param(c, s, n, id=c) for c, s, n in loss_cases()],
    )
    def test_finds_what_the_save_would_lose(self, case, stored, new):
        stored_before, new_before = stored.copy(), new.copy()

        lost = archive_merge.loss(stored, new)

        dropped, blanked, columns = EXPECTED_LOSS[case]
        assert lost == archive_merge.Loss(dropped, blanked, columns)
        pd.testing.assert_frame_equal(stored, stored_before)
        pd.testing.assert_frame_equal(new, new_before)

    def test_every_case_has_an_expected_loss(self):
        assert [case for case, _, _ in loss_cases()] == list(EXPECTED_LOSS)

    def test_a_reading_new_repeats_is_compared_once(self):
        real = load_real_slice()
        stored = real.iloc[::-1].reset_index(drop=True)
        raw = fetched(real)
        tempf = raw.columns.get_loc("tempf")
        first_blank = pd.concat([raw.iloc[:1], raw], ignore_index=True)
        first_blank.iloc[0, tempf] = float("nan")
        second_blank = pd.concat([raw.iloc[:1], raw], ignore_index=True)
        second_blank.iloc[1, tempf] = float("nan")

        losses = [archive_merge.loss(stored, n) for n in (first_blank, second_blank)]

        assert all(lost.dropped == 0 for lost in losses)
        assert sorted(lost.blanked for lost in losses) == [0, 1]
