"""
The archive pull (`lookout.cli.pull_archive`) on named Ambient accounts (#749).

The fixture station is on account `matt` and Salmon Run on `kurt`, both in
the station inventory and the moto bucket (`with_second_station`). The pull
writes its parquet under `tmp_path`, never the checkout's `data/`.
"""

from pathlib import Path
from typing import List

import pandas as pd
import pytest

from lookout.cli import pull_archive
from tests.fixtures.ambient import KURT_KEY, MATT_KEY, on_two_accounts
from tests.fixtures.archive import FAKE_MAC
from tests.fixtures.storage import BUCKET
from tests.test_catchup import catchup_station  # noqa: F401 (a fixture)
from tests.test_diagnostics_cli import (  # noqa: F401 (seed is a fixture)
    SECOND_ROWS,
    seed,
    with_second_station,
)
from tests.test_refresh import SECOND_MAC


def pull(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, args: List[str]
) -> str:
    """
    Run the pull as the shell does.

    :param monkeypatch: Sets `sys.argv`.
    :param capsys: pytest's capture.
    :param args: Arguments after the program name; `--bucket` is added.
    :return: What it printed.
    """
    monkeypatch.setattr("sys.argv", ["pull_archive.py", "--bucket", BUCKET, *args])
    capsys.readouterr()
    pull_archive.main()
    out = capsys.readouterr()
    return out.out + out.err


@pytest.fixture
def two_accounts(seed, monkeypatch, tmp_path):  # noqa: F811 (seed is a fixture)
    """
    Both stations seeded, split over two accounts; the pull's `data/` under
    `tmp_path`.

    :return: The seeded fixture station.
    """
    station = seed()
    with_second_station(station)
    on_two_accounts(monkeypatch, station.replay, [FAKE_MAC], [SECOND_MAC])
    monkeypatch.setattr(pull_archive, "DATA_DIR", tmp_path)
    return station


@pytest.mark.parametrize("flag", ["--station", "--device-mac"])
def test_pulls_a_station_on_the_second_account(
    two_accounts, monkeypatch, capsys, caplog, tmp_path, flag
):
    with caplog.at_level("INFO"):
        out = pull(monkeypatch, capsys, [flag, SECOND_MAC])

    local = Path(tmp_path) / f"{SECOND_MAC.replace(':', '-')}.parquet"
    assert f"Archive pulled to: {local}" in out
    assert len(pd.read_parquet(local)) == SECOND_ROWS
    assert [params["apiKey"] for _, params in two_accounts.replay.calls] == [
        MATT_KEY,
        KURT_KEY,
    ]
    for key in (MATT_KEY, KURT_KEY):
        assert key not in out and key not in caplog.text


def test_without_station_the_default_station_is_pulled(
    two_accounts, monkeypatch, capsys, tmp_path
):
    out = pull(monkeypatch, capsys, [])

    local = Path(tmp_path) / f"{FAKE_MAC.replace(':', '-')}.parquet"
    assert f"Archive pulled to: {local}" in out
    assert len(pd.read_parquet(local)) == len(two_accounts.archive)
